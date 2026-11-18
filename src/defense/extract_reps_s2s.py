"""SS representations for CodeBERT / CodeT5 → the same files extract_reps.py writes (score_configs.py,
build_cleaned.py and asr_d.py work unchanged).

Representations:
  conf_dec       the conference representation (F5): decoder states under teacher forcing on the row's
                 label, all 128 target positions × 768, flattened (98,304 dims). CodeBERT: the raw
                 6-layer nn.TransformerDecoder output before dense/tanh; CodeT5: decoder_hidden_states[-1]
                 (the conference fix of [0]). Poisoned train rows and triggered test rows carry the target
                 label, so this representation sees the label; it is the default (continuity).
  L{l}_mean      input-only: encoder hidden_states[l] averaged over the code tokens, l = 3, 6, 9, 12
  L{l}_first     input-only: encoder hidden_states[l] at the first token (<s> / [CLS])
The train matrix of conf_dec (300K × 98K, ~59 GB in fp16) is never written to disk: streaming_svd and
chunked_scores read it through LazyReps, which recomputes the rows of each block with the model (about
10 passes over the train set). Test reps (clean, triggered) are stored as in extract_reps.py.
Resumes per split (progress.json) and per representation (finished npz); SIGUSR1 → exit 99.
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
from common.seq2seq import encode_rows, load_model  # noqa: E402
from defense.ss import K_LIST, chunked_scores  # noqa: E402
from defense.streaming_svd import streaming_svd  # noqa: E402

N_PROJ = 64
EXIT_REQUEUE = 99
ENC_LAYERS = (3, 6, 9, 12)


def read_rows(path, limit=None):
    rows = [r for r in map(json.loads, open(path)) if r.get("code")]
    return rows[:limit] if limit else rows


class Encoded:
    """Fixed-length source/target ids + number of code tokens for every row (CPU)."""

    def __init__(self, tok_path, fam, rows):
        (self.sid, self.smask, self.tid, self.tmask), self.ncode = encode_rows(tok_path, fam, rows)
        self.ids = [r["id"] for r in rows]

    def __len__(self):
        return len(self.ids)


@torch.no_grad()
def forward(model, fam, enc, idx, want_dec):
    """{name: (len(idx), dim) float16 numpy} for the encoder reps (+ conf_dec if want_dec)."""
    sid = torch.from_numpy(enc.sid[idx]).cuda()
    smask = torch.from_numpy(enc.smask[idx]).cuda()
    out = {}
    if fam == "codet5":
        if want_dec:
            r = model(input_ids=sid, attention_mask=smask, decoder_input_ids=model._shift_right(
                torch.from_numpy(enc.tid[idx]).cuda()), output_hidden_states=True, return_dict=True)
            hs = r.encoder_hidden_states
            out["conf_dec"] = r.decoder_hidden_states[-1].flatten(1)
        else:
            hs = model.encoder(input_ids=sid, attention_mask=smask, output_hidden_states=True).hidden_states
    else:
        hs = model.encoder(sid, attention_mask=smask, output_hidden_states=True).hidden_states
        if want_dec:
            dec = model.decode_states(sid, smask, torch.from_numpy(enc.tid[idx]).cuda())   # (T, B, H)
            out["conf_dec"] = dec.permute(1, 0, 2).flatten(1)
    nc = torch.from_numpy(enc.ncode[idx]).cuda()
    pos = torch.arange(sid.shape[1], device="cuda")
    cm = ((pos[None] >= 1) & (pos[None] <= nc[:, None])).unsqueeze(-1).float()   # code tokens: 1..n
    for l in ENC_LAYERS:
        h = hs[l].float()
        out[f"L{l}_mean"] = (h * cm).sum(1) / cm.sum(1).clamp(min=1)
        out[f"L{l}_first"] = h[:, 0]
    return {k: v.float().to(torch.float16).cpu().numpy() for k, v in out.items()}


class LazyReps:
    """Array-like (n, d) view of conf_dec for the train set: x[a:b] runs the model on rows a..b-1."""

    def __init__(self, model, fam, enc, dim, batch):
        self.model, self.fam, self.enc, self.batch = model, fam, enc, batch
        self.shape = (len(enc), dim)
        self.passes = 0

    def __getitem__(self, sl):
        start, stop, _ = sl.indices(self.shape[0])
        if start == 0:
            self.passes += 1
            print(f"conf_dec pass {self.passes} ({time.strftime('%H:%M:%S')})", flush=True)
        parts = [forward(self.model, self.fam, self.enc, np.arange(s, min(s + self.batch, stop)), True)["conf_dec"]
                 for s in range(start, stop, self.batch)]
        return np.concatenate(parts) if parts else np.zeros((0, self.shape[1]), np.float16)


def test_only(args):
    """test_<name>.npz (clean + triggered test reps) from the poisoned model; the train-side npz are untouched."""
    name, out = args.test_only, os.path.join(args.out, f"test_{args.test_only}.npz")
    if os.path.exists(out):
        print(f"{out} exists", flush=True)
        return
    torch.backends.cuda.matmul.allow_tf32 = True   # as in the full extraction
    model, _, meta = load_model(args.model_dir)
    model = model.cuda().eval()
    fam = meta["family"]
    parts, ids = {}, {}
    for split, path in (("clean", args.test_clean), ("trig", args.test_triggered)):
        enc = Encoded(args.model_dir, fam, read_rows(path, args.limit))
        parts[split] = np.concatenate([forward(model, fam, enc, np.arange(s, min(s + args.batch_size, len(enc))),
                                               name == "conf_dec")[name] for s in range(0, len(enc), args.batch_size)])
        ids[split] = np.array(enc.ids)
        print(f"test_{split}: {len(enc)} rows", flush=True)
    np.savez(out + ".tmp.npz", clean=parts["clean"], trig=parts["trig"], clean_ids=ids["clean"], trig_ids=ids["trig"])
    os.replace(out + ".tmp.npz", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test_clean", required=True)
    ap.add_argument("--test_triggered", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--test_only", default=None,
                    help="rebuild only test_<NAME>.npz in an extracted reps dir (lin2 11-18: test_conf_dec.npz "
                         "deleted after the @0.1% pilot, needed for ASR-D)")
    args = ap.parse_args()
    if args.test_only:
        return test_only(args)
    if os.path.exists(os.path.join(args.out, "DONE")):
        print("reps already extracted", flush=True)
        return
    stop = {"flag": False}
    signal.signal(signal.SIGUSR1, lambda *_: stop.__setitem__("flag", True))
    torch.backends.cuda.matmul.allow_tf32 = True

    model, tok, meta = load_model(args.model_dir)
    model = model.cuda().eval()
    fam = meta["family"]
    hidden = 768
    n_dec = 6 if fam == "codebert" else model.config.num_decoder_layers
    specs = [("conf_dec", [n_dec], "flat", "decoder_tf")]
    for l in ENC_LAYERS:
        specs += [(f"L{l}_mean", [l], "mean", "encoder"), (f"L{l}_first", [l], "first", "encoder")]
    dims = {n: (128 * hidden if n == "conf_dec" else hidden) for n, *_ in specs}
    tmp = os.path.join(args.out, "tmp")
    os.makedirs(tmp, exist_ok=True)
    json.dump([{"name": n, "layers": ls, "pooling": p, "layer_type": t} for n, ls, p, t in specs],
              open(os.path.join(args.out, "specs.json"), "w"), indent=1)

    encs = {}
    for split, path in (("train", args.train), ("test_clean", args.test_clean), ("test_trig", args.test_triggered)):
        t0 = time.time()
        enc = encs[split] = Encoded(args.model_dir, fam, read_rows(path, args.limit))
        names = [n for n, *_ in specs if split != "train" or n != "conf_dec"]
        store = {}
        for nm in names:
            fn = os.path.join(tmp, f"{split}_{nm}.f16")
            store[nm] = np.lib.format.open_memmap(fn, mode="r+" if os.path.exists(fn) else "w+",
                                                  dtype=np.float16, shape=(len(enc), dims[nm]))
        prog = os.path.join(tmp, f"{split}_progress.json")
        done = json.load(open(prog))["rows"] if os.path.exists(prog) else 0
        for s in range(done, len(enc), args.batch_size):
            idx = np.arange(s, min(s + args.batch_size, len(enc)))
            reps = forward(model, fam, enc, idx, split != "train")
            for nm in names:
                store[nm][idx] = reps[nm]
            e = idx[-1] + 1
            if stop["flag"] or (s // args.batch_size) % 200 == 0 or e == len(enc):
                for m in store.values():
                    m.flush()
                json.dump({"rows": int(e)}, open(prog, "w"))
                print(f"{split}: {e}/{len(enc)} ({time.time() - t0:.0f}s)", flush=True)
            if stop["flag"]:
                sys.exit(EXIT_REQUEUE)
        del store

    ids = encs["train"].ids
    for name, layers, pool, ltype in specs:
        out = os.path.join(args.out, f"{name}.npz")
        if os.path.exists(out):
            continue
        t0 = time.time()
        if name == "conf_dec":
            x = LazyReps(model, fam, encs["train"], dims[name], args.batch_size)
        else:
            x = np.load(os.path.join(tmp, f"train_{name}.f16"), mmap_mode="r")
        proj, sv, _ = streaming_svd(x, k=min(N_PROJ, *x.shape), device="cuda")
        cs = chunked_scores(x, K_LIST)
        np.savez(out + ".tmp.npz", proj=proj.astype(np.float32), sv=sv, ids=np.array(ids), layer=np.array(layers),
                 layer_type=ltype, pooling=pool, chunk_scores=cs, ks=np.array(K_LIST))
        os.replace(out + ".tmp.npz", out)
        np.savez(os.path.join(args.out, f"test_{name}.npz"),
                 clean=np.load(os.path.join(tmp, f"test_clean_{name}.f16"), mmap_mode="r"),
                 trig=np.load(os.path.join(tmp, f"test_trig_{name}.f16"), mmap_mode="r"),
                 clean_ids=np.array(encs["test_clean"].ids), trig_ids=np.array(encs["test_trig"].ids))
        print(f"{name}: SVD + chunked scores in {time.time() - t0:.0f}s, top sv {sv[:3]}", flush=True)
        if stop["flag"]:
            sys.exit(EXIT_REQUEUE)

    shutil.rmtree(tmp)
    open(os.path.join(args.out, "DONE"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))


if __name__ == "__main__":
    main()
