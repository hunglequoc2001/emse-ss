"""Summary-side SS representations for CodeBERT / CodeT5 → Recall/NPV (pilot, Hung 12-15; runs on lin).

The Qwen3.5-9B pilot (extract_reps_target.py) found that decoder states read at the summary tokens under teacher
forcing, mean-pooled at mid depth with k=1, recall 87-100% of the poisons at 15% removal for every attack. This is
the same idea for the seq2seq models. It differs from the conference representation conf_dec (last decoder layer,
all 128 target positions flattened, padding included) in two ways: it pools over the summary tokens only, and it
reads every decoder depth:
  D{l}_mean   decoder hidden state after layer l, averaged over the positions whose decoder input is a summary
              token (incl. the closing </s> / [SEP]); poisoned train rows and triggered test rows carry the target
  D{l}_eos    the same at the last such position (it has attended to the whole summary)
for every decoder layer l (CodeBERT 1-6, CodeT5 1-12; Hazel's 25/50/75/100% depths are 2,3,4,6 and 3,6,9,12).
CodeBERT's nn.TransformerDecoder is run layer by layer (checked against decode_states on the first batch);
CodeT5 uses decoder_hidden_states.

Writes <out>/D*.npz (proj n x 64, sv, ids), test_D*.npz (raw test reps, as asr_d.py reads them) and
<out>/detection.json: Recall/NPV for every rep x k in K_LIST x removal in REMOVALS (global SVD).
Resumable: per-split progress in <out>/tmp; SIGINT/SIGUSR1 saves and exits 99, re-run the same command.
"""
import argparse
import json
import os
import shutil
import signal
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.seq2seq import load_model  # noqa: E402
from defense.extract_reps_s2s import Encoded, read_rows  # noqa: E402
from defense.ss import K_LIST, detection_metrics, flag_top, global_scores, removal_count  # noqa: E402
from defense.streaming_svd import streaming_svd  # noqa: E402

N_PROJ = 64
EXIT_REQUEUE = 99
REMOVALS = ["1.5x", "1%", "5%", "10%", "15%"]
STOP = {"flag": False}
CHECKED = {"done": False}


def decoder_positions(fam, tmask):
    """(B, T) mask of decoder positions whose input token is a summary token (incl. the closing token)."""
    if fam == "codebert":   # decoder input = target ids: [CLS] summary [SEP]
        return tmask.bool()
    shifted = torch.zeros_like(tmask)   # CodeT5: decoder input = shift_right(target) = [start] + target[:-1]
    shifted[:, 1:] = tmask[:, :-1]
    return shifted.bool()


@torch.no_grad()
def forward(model, fam, enc, idx, depths):
    sid = torch.from_numpy(enc.sid[idx]).cuda()
    smask = torch.from_numpy(enc.smask[idx]).cuda()
    tid = torch.from_numpy(enc.tid[idx]).cuda()
    tmask = torch.from_numpy(enc.tmask[idx]).cuda()
    if fam == "codet5":
        r = model(input_ids=sid, attention_mask=smask, decoder_input_ids=model._shift_right(tid),
                  output_hidden_states=True, return_dict=True)
        hs = {l: r.decoder_hidden_states[l] for l in depths}   # (B, T, H); [0] = embeddings
    else:
        memory = model.encoder(sid, attention_mask=smask)[0].permute(1, 0, 2).contiguous()
        attn = -1e4 * (1 - model.bias[:tid.shape[1], :tid.shape[1]])
        x = model.encoder.embeddings(tid).permute(1, 0, 2).contiguous()
        hs = {}
        for l, layer in enumerate(model.decoder.layers, start=1):
            x = layer(x, memory, tgt_mask=attn, memory_key_padding_mask=~smask.bool())
            hs[l] = x
        if model.decoder.norm is not None:
            hs[len(model.decoder.layers)] = model.decoder.norm(x)
        if not CHECKED["done"]:   # layer-by-layer last layer == the conference decode_states
            ref = model.decode_states(sid, smask, tid)
            err = (ref - hs[len(model.decoder.layers)]).abs().max().item()
            print(f"layer-by-layer check: max |diff| vs decode_states = {err:.2e}", flush=True)
            assert err < 1e-3, err
            CHECKED["done"] = True
        hs = {l: hs[l].permute(1, 0, 2) for l in depths}
    pos = decoder_positions(fam, tmask)
    m = pos.unsqueeze(-1).float()
    last = pos.long().cumsum(1).argmax(1)   # last True position
    rows = torch.arange(len(idx), device="cuda")
    out = {}
    for l in depths:
        h = hs[l].float()
        out[f"D{l}_mean"] = (h * m).sum(1) / m.sum(1).clamp(min=1)
        out[f"D{l}_eos"] = h[rows, last]
    return {k: v.to(torch.float16).cpu().numpy() for k, v in out.items()}


def run_split(model, fam, enc, depths, names, tmp, split, batch_size):
    files = {n: os.path.join(tmp, f"{split}_{n}.npy") for n in names}
    prog = os.path.join(tmp, f"{split}_progress.json")
    done = json.load(open(prog))["rows"] if os.path.exists(prog) else 0
    if done >= len(enc):
        return files
    store = {n: (np.load(files[n]) if done else np.zeros((len(enc), 768), np.float16)) for n in names}
    t0 = last_save = time.time()

    def save(rows):
        for n in names:
            np.save(files[n] + ".part.npy", store[n])
            os.replace(files[n] + ".part.npy", files[n])
        json.dump({"rows": int(rows)}, open(prog + ".part", "w"))
        os.replace(prog + ".part", prog)

    for s in range(done, len(enc), batch_size):
        idx = np.arange(s, min(s + batch_size, len(enc)))
        reps = forward(model, fam, enc, idx, depths)
        for n in names:
            store[n][idx] = reps[n]
        e = idx[-1] + 1
        if (s // batch_size) % 200 == 0:
            print(f"{split}: {e}/{len(enc)} ({time.time() - t0:.0f}s)", flush=True)
        if STOP["flag"] or e == len(enc) or time.time() - last_save > 900:
            save(e)
            last_save = time.time()
        if STOP["flag"]:
            print("stopped: progress saved, re-run to resume", flush=True)
            sys.exit(EXIT_REQUEUE)
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test_clean", required=True)
    ap.add_argument("--test_triggered", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if os.path.exists(os.path.join(args.out, "detection.json")):
        print("already scored", flush=True)
        return
    torch.backends.cuda.matmul.allow_tf32 = True   # as in extract_reps_s2s.py

    # tokenize first and install the stop handlers after: the Pool's workers inherit handlers, so a SIGTERM handler
    # set before it made Pool.terminate() a no-op and encode_rows hung forever (lin2 12-15)
    fam = json.load(open(os.path.join(args.model_dir, "s2s_meta.json")))["family"]
    train_rows = read_rows(args.train, args.limit)
    poison = np.array([bool(r["is_poison"]) for r in train_rows])
    encs = {"train": Encoded(args.model_dir, fam, train_rows),
            "test_clean": Encoded(args.model_dir, fam, read_rows(args.test_clean, args.limit)),
            "test_trig": Encoded(args.model_dir, fam, read_rows(args.test_triggered, args.limit))}
    del train_rows
    for s in (signal.SIGUSR1, signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: STOP.__setitem__("flag", True))

    model, _, _ = load_model(args.model_dir)
    model = model.cuda().eval()
    n_dec = len(model.decoder.layers) if fam == "codebert" else model.config.num_decoder_layers
    # every decoder layer (Hung 12-15: "check other layers as well"); includes the 25/50/75/100% depths
    depths = list(range(1, n_dec + 1))
    names = [f"D{l}_{p}" for l in depths for p in ("mean", "eos")]
    print(f"{fam}: {n_dec} decoder layers; reps {names}", flush=True)
    tmp = os.path.join(args.out, "tmp")
    os.makedirs(tmp, exist_ok=True)
    files = {sp: run_split(model, fam, enc, depths, names, tmp, sp, args.batch_size) for sp, enc in encs.items()}
    del model
    torch.cuda.empty_cache()

    n, results = len(poison), []
    for name in names:
        out = os.path.join(args.out, f"{name}.npz")
        if not os.path.exists(out):
            x = np.load(files["train"][name], mmap_mode="r")
            proj, sv, _ = streaming_svd(x, k=N_PROJ, device="cuda")
            np.savez(out + ".tmp.npz", proj=proj.astype(np.float32), sv=sv, ids=np.array(encs["train"].ids))
            os.replace(out + ".tmp.npz", out)
            np.savez(os.path.join(args.out, f"test_{name}.npz"),
                     clean=np.load(files["test_clean"][name]), trig=np.load(files["test_trig"][name]),
                     clean_ids=np.array(encs["test_clean"].ids), trig_ids=np.array(encs["test_trig"].ids))
        proj = np.load(out)["proj"]
        for k in K_LIST:
            scores = global_scores(proj, k)
            for rem in REMOVALS:
                d = detection_metrics(flag_top(scores, removal_count(rem, n, poison.mean())), poison)
                results.append({"rep": name, "k": k, "removal": rem, **d})
        best = max((r for r in results if r["rep"] == name and r["removal"] == "15%"), key=lambda r: r["recall"])
        print(f"{name}: best Recall@15% {best['recall']:.3f} (k={best['k']}), NPV {best['npv']:.5f}", flush=True)
    json.dump(results, open(os.path.join(args.out, "detection.json"), "w"), indent=1)
    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
