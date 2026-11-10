"""Representations from a (poisoned) model → stored SS projections (CLAUDE.md §4.5 step 4, §4.6, F5).

Input is the prompt with the code only (no summary, no teacher forcing). Representations:
  L{l}_mean / L{l}_last   hidden_states[l] averaged over the code tokens / at the last code token, for
                          l at 25/50/75/100% of depth; for Qwen3.5 also the nearest full-attention layer
                          to each depth (ties → deeper). layer_type records 'deltanet' or 'attention'.
  concat4_last            last code token of the last 4 layers, concatenated (the conference's Qwen
                          representation; there the last token was the last input token = last code token).
Padding is on the right and positions come from `code_span`, so no pad token is ever indexed.

Per representation, writes <out>/<name>.npz with
  proj (n_train, 64) float32   centered train reps × top-64 right singular vectors (global streaming SVD)
  sv (64,), ids, layer, layer_type, pooling
  chunk_scores (n_train, len(K_LIST)) float32 and ks   conference-style chunked SVD (F4, Phase 1.3b)
and <out>/test_<name>.npz with the fp16 test reps (clean and triggered), which ASR-D re-scores per
realization (§4.7). Raw reps live in <out>/tmp/*.f16 (.npy format; $REPS_TMP if set) and are deleted at the end. Each split
is filled in RAM and saved to tmp/ every SAVE_EVERY seconds, on SIGUSR1 (then exit 99) and when the split
ends; progress.json records the batches saved, so extraction resumes from the last save. (Writing rows
straight into GPFS memmaps in length-sorted, i.e. random, row order was I/O-bound on 9B: job 1671609.)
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
from common.modeling import code_span, layer_types, load_tokenizer  # noqa: E402
from defense.ss import K_LIST, chunked_scores  # noqa: E402
from defense.streaming_svd import streaming_svd  # noqa: E402

# Installed at import (see finetune.py): a SIGUSR1 during model loading must not kill the process.
STOP = {"flag": False}
signal.signal(signal.SIGUSR1, lambda *_: STOP.__setitem__("flag", True))
from transformers import AutoModelForCausalLM  # noqa: E402

N_PROJ = 64
EXIT_REQUEUE = 99
DEADLINE = float(os.environ.get("JOB_DEADLINE") or 0)   # see finetune.py
SAVE_EVERY = 1800   # seconds between saves of the in-RAM reps


def rep_specs(n_layers, types):
    """[(name, [hidden_states indices], pooling, layer_type)]; hidden_states[l] is the output of layer l-1."""
    depths = sorted({max(1, round(f * n_layers)) for f in (0.25, 0.5, 0.75, 1.0)})
    layers = set(depths)
    attn = [l for l in range(1, n_layers + 1) if types[l - 1] == "attention"]
    if attn and len(attn) < n_layers:      # hybrid (Qwen3.5): add the nearest full-attention layer
        for d in depths:
            layers.add(min(attn, key=lambda l: (abs(l - d), -l)))
    specs = []
    for l in sorted(layers):
        for pool in ("mean", "last"):
            specs.append((f"L{l}_{pool}", [l], pool, types[l - 1]))
    specs.append(("concat4_last", [n_layers, n_layers - 1, n_layers - 2, n_layers - 3], "last", "concat"))
    return specs


def read_codes(path, limit=None):
    ids, codes = [], []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            ids.append(r["id"])
            codes.append(r["code"])
            if limit and len(ids) >= limit:
                break
    return ids, codes


def save(store, files, progress_path, batches):
    """Write every array to <file>.part, rename over <file>, then record progress. A kill mid-save leaves
    each file either old or new; rows of a new file beyond the recorded progress are re-extracted."""
    t0 = time.time()
    for name, a in store.items():
        np.save(files[name] + ".part.npy", a)
        os.replace(files[name] + ".part.npy", files[name])
    json.dump({"batches": batches}, open(progress_path + ".part", "w"))
    os.replace(progress_path + ".part", progress_path)
    print(f"saved {os.path.basename(progress_path)} at batch {batches} ({time.time() - t0:.0f}s)", flush=True)


@torch.no_grad()
def extract(model, tok, codes, specs, hidden, store, files, progress_path, batch_size, stop):
    """Fill store[name] (in-RAM arrays, rows in input order) batch by batch; resumable via progress_path."""
    spans = [code_span(tok, c) for c in codes]
    order = sorted(range(len(codes)), key=lambda i: -len(spans[i][0]))
    batches = [order[b:b + batch_size] for b in range(0, len(order), batch_size)]
    done = json.load(open(progress_path))["batches"] if os.path.exists(progress_path) else 0
    t0 = last_save = time.time()
    for bi in range(done, len(batches)):
        idx = batches[bi]
        width = max(len(spans[i][0]) for i in idx)
        ids = torch.full((len(idx), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        cmask = torch.zeros((len(idx), width), dtype=torch.bool)
        last = torch.zeros(len(idx), dtype=torch.long)
        for r, i in enumerate(idx):
            p, s, e = spans[i]
            ids[r, :len(p)] = torch.tensor(p)
            mask[r, :len(p)] = 1
            cmask[r, s:e] = True
            last[r] = e - 1
        ids, mask, cmask, last = ids.cuda(), mask.cuda(), cmask.cuda(), last.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        rows = torch.arange(len(idx), device="cuda")
        cm = cmask.unsqueeze(-1).float()
        for name, layers, pool, _ in specs:
            if pool == "mean":
                v = (hs[layers[0]].float() * cm).sum(1) / cm.sum(1).clamp(min=1)
            else:
                v = torch.cat([hs[l][rows, last].float() for l in layers], dim=-1)
            store[name][idx] = v.to(torch.float16).cpu().numpy()
        if bi % 200 == 0:
            print(f"{os.path.basename(progress_path)}: batch {bi + 1}/{len(batches)} ({time.time() - t0:.0f}s)", flush=True)
        if DEADLINE and time.time() > DEADLINE and not stop["flag"]:
            print("JOB_DEADLINE reached: saving for requeue", flush=True)   # backup for a lost SIGUSR1
            stop["flag"] = True
        if stop["flag"] or bi == len(batches) - 1 or time.time() - last_save > SAVE_EVERY:
            save(store, files, progress_path, bi + 1)
            last_save = time.time()
        if stop["flag"]:
            print("stopping for requeue", flush=True)
            sys.exit(EXIT_REQUEUE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test_clean", required=True)
    ap.add_argument("--test_triggered", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N rows of each split")
    args = ap.parse_args()

    if os.path.exists(os.path.join(args.out, "DONE")):
        print("reps already extracted", flush=True)
        return
    stop = STOP

    tok = load_tokenizer(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16).cuda().eval()
    n_layers = model.config.num_hidden_layers
    specs = rep_specs(n_layers, layer_types(model))
    hidden = model.config.hidden_size
    tmp = os.environ.get("REPS_TMP") or os.path.join(args.out, "tmp")   # lin2: REPS_TMP=/dev/shm/... (disk, Hung 11-09)
    os.makedirs(args.out, exist_ok=True)   # no longer implied by tmp when REPS_TMP is set
    os.makedirs(tmp, exist_ok=True)
    json.dump([{"name": n, "layers": ls, "pooling": p, "layer_type": t} for n, ls, p, t in specs],
              open(os.path.join(args.out, "specs.json"), "w"), indent=1)
    print(f"{len(specs)} representations: {[s[0] for s in specs]}", flush=True)

    splits = {"train": args.train, "test_clean": args.test_clean, "test_trig": args.test_triggered}
    ids = {}
    for split, path in splits.items():
        ids[split], codes = read_codes(path, args.limit)
        progress = os.path.join(tmp, f"{split}_progress.json")
        files = {name: os.path.join(tmp, f"{split}_{name}.f16") for name, _, _, _ in specs}
        if os.path.exists(progress) and json.load(open(progress))["batches"] >= -(-len(codes) // args.batch_size):
            continue   # split finished in an earlier run
        store = {}
        t0 = time.time()
        for name, layers, _, _ in specs:
            shape = (len(codes), hidden * len(layers))
            if os.path.exists(progress) and os.path.exists(files[name]):   # resume: rows saved so far
                store[name] = np.load(files[name])
                assert store[name].shape == shape and store[name].dtype == np.float16, (files[name], store[name].shape)
            else:
                assert not os.path.exists(progress), f"{progress} exists but {files[name]} is missing"
                store[name] = np.zeros(shape, dtype=np.float16)
        print(f"{split}: {len(store)} arrays ready in RAM ({time.time() - t0:.0f}s)", flush=True)
        extract(model, tok, codes, specs, hidden, store, files, progress, args.batch_size, stop)
        del store
    del model
    torch.cuda.empty_cache()

    for name, layers, pool, ltype in specs:
        out = os.path.join(args.out, f"{name}.npz")
        if os.path.exists(out):
            continue
        x = np.load(os.path.join(tmp, f"train_{name}.f16"), mmap_mode="r")
        t0 = time.time()
        proj, sv, _ = streaming_svd(x, k=min(N_PROJ, *x.shape), device="cuda")
        cs = chunked_scores(x, K_LIST)
        np.savez(out + ".tmp.npz", proj=proj.astype(np.float32), sv=sv, ids=np.array(ids["train"]),
                 layer=np.array(layers), layer_type=ltype, pooling=pool, chunk_scores=cs, ks=np.array(K_LIST))
        os.replace(out + ".tmp.npz", out)
        np.savez(os.path.join(args.out, f"test_{name}.npz"),
                 clean=np.load(os.path.join(tmp, f"test_clean_{name}.f16"), mmap_mode="r"),
                 trig=np.load(os.path.join(tmp, f"test_trig_{name}.f16"), mmap_mode="r"),
                 clean_ids=np.array(ids["test_clean"]), trig_ids=np.array(ids["test_trig"]))
        print(f"{name}: SVD + chunked scores in {time.time() - t0:.0f}s, top sv {sv[:3]}", flush=True)
        if stop["flag"]:
            sys.exit(EXIT_REQUEUE)

    shutil.rmtree(tmp)
    open(os.path.join(args.out, "DONE"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))


if __name__ == "__main__":
    main()
