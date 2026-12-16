"""Summary-side representations of a decoder LLM → SS projections and Recall/NPV (pilot, Hung 12-14).

extract_reps.py reads hidden states at the code tokens of the prompt only. Here the model sees the full
training sequence, prompt + " {summary}<eos>" (teacher forcing, as the conference's CodeBERT/CodeT5
representation conf_dec), and the representation is read at the summary tokens:
  T{l}_mean   hidden_states[l] averaged over the summary tokens (incl. <eos>)
  T{l}_eos    hidden_states[l] at the <eos> token (has attended to code and summary)
for l at 25/50/75/100% of depth. Train split → detection.json (Recall/NPV at 15%); with --test_reps also
test_<rep>.npz (clean rows with their reference summary, triggered rows with the target, as conf_dec) for asr_d.py.

Reuses extract_reps.extract (in-RAM reps, periodic saves, resume, exit 99 on SIGUSR1) by swapping its
span function. Writes <out>/T{l}_{pool}.npz (proj, sv, ids) and <out>/detection.json.
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.modeling import build_example, load_text_model, load_tokenizer  # noqa: E402
import defense.extract_reps as er  # noqa: E402  (installs the SIGUSR1 handler before transformers loads)
from defense.ss import K_LIST, detection_metrics, flag_top, global_scores  # noqa: E402
from defense.streaming_svd import streaming_svd  # noqa: E402

REMOVAL = 0.15


def target_span(tok, item):
    """(full ids, start, end) with [start, end) the summary tokens incl. <eos>; end - 1 is <eos>."""
    code, summary = item
    full, labels = build_example(tok, code, summary)
    start = next(i for i, l in enumerate(labels) if l != -100)
    return full, start, len(full)


def read(path, limit=None, summary_only=False):
    ids, items, poison = [], [], []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            ids.append(r["id"]); items.append(("" if summary_only else r["code"], r["summary"])); poison.append(r.get("is_poison", False))
            if limit and len(ids) >= limit:
                break
    return ids, items, np.array(poison, dtype=bool)


def run_extract(model, tok, items, specs, hidden, tmp, tag, batch_size):
    """extract() for one split into <tmp>/<tag>_<rep>.f16, resumable; returns the file per rep."""
    progress = os.path.join(tmp, f"{tag}_progress.json")
    files = {s[0]: os.path.join(tmp, f"{tag}_{s[0]}.f16") for s in specs}
    if os.path.exists(progress) and json.load(open(progress))["batches"] >= -(-len(items) // batch_size):
        return files
    store = {}
    for name, _, _, _ in specs:
        if os.path.exists(progress) and os.path.exists(files[name]):
            store[name] = np.load(files[name])
        else:
            assert not os.path.exists(progress), f"{progress} exists but {files[name]} is missing"
            store[name] = np.zeros((len(items), hidden), dtype=np.float16)
    er.code_span = target_span   # extract() takes its spans from this module-level name
    er.extract(model, tok, items, specs, hidden, store, files, progress, batch_size, er.STOP)
    if er.STOP["flag"]:
        sys.exit(er.EXIT_REQUEUE)
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--summary_only", action="store_true", help="empty code block: the rep sees the summary only")
    ap.add_argument("--test_clean", default=None, help="with --test_triggered and --test_reps: test_<rep>.npz for ASR-D")
    ap.add_argument("--test_triggered", default=None)
    ap.add_argument("--test_reps", default="", help="comma list, e.g. T16_mean (triggered rows carry the target label)")
    args = ap.parse_args()
    test_reps = [r for r in args.test_reps.split(",") if r]
    test_todo = [r for r in test_reps if not os.path.exists(os.path.join(args.out, f"test_{r}.npz"))]
    train_done = os.path.exists(os.path.join(args.out, "detection.json"))
    if train_done and not test_todo:
        print("already scored", flush=True)
        return

    ids, items, poison = read(args.train, args.limit, args.summary_only)
    tok = load_tokenizer(args.model_dir)
    p = int(np.argmax(poison))
    full, s, e = target_span(tok, items[p])
    print(f"span check ({ids[p]}, poison): {tok.decode(full[s:e])!r}, last is eos: {full[e - 1] == tok.eos_token_id}", flush=True)
    # load_text_model: a Hub repo id (e.g. the untuned base model) is multimodal for Qwen3.5
    model = load_text_model(args.model_dir).eval()
    n_layers, hidden = model.config.num_hidden_layers, model.config.hidden_size
    depths = sorted({max(1, round(f * n_layers)) for f in (0.25, 0.5, 0.75, 1.0)})
    # extract() pools "mean" over the span and "last" at end - 1 (= <eos> here)
    specs = [(f"T{l}_{'eos' if p == 'last' else p}", [l], p, "summary") for l in depths for p in ("mean", "last")]
    print(f"{len(specs)} representations: {[s[0] for s in specs]}", flush=True)
    tmp = os.environ.get("REPS_TMP") or os.path.join(args.out, "tmp")
    os.makedirs(tmp, exist_ok=True)

    if test_todo:
        tspecs = [sp for sp in specs if sp[0] in test_todo]
        assert len(tspecs) == len(test_todo), f"unknown test reps {test_todo}"
        split = {}
        for name, path in (("clean", args.test_clean), ("trig", args.test_triggered)):
            t_ids, t_items, _ = read(path)
            split[name] = (t_ids, run_extract(model, tok, t_items, tspecs, hidden, tmp, f"test_{name}", args.batch_size))
        for rep in test_todo:
            out = os.path.join(args.out, f"test_{rep}.npz")
            np.savez(out + ".tmp.npz", clean=np.load(split["clean"][1][rep]), trig=np.load(split["trig"][1][rep]),
                     clean_ids=np.array(split["clean"][0]), trig_ids=np.array(split["trig"][0]))
            os.replace(out + ".tmp.npz", out)
            print(f"wrote {out}", flush=True)
    if train_done:
        shutil.rmtree(tmp)
        return

    files = run_extract(model, tok, items, specs, hidden, tmp, "train", args.batch_size)
    del model
    torch.cuda.empty_cache()

    m = round(REMOVAL * len(items))
    results = []
    for name, layers, pool, _ in specs:
        out = os.path.join(args.out, f"{name}.npz")
        if not os.path.exists(out):
            x = np.load(files[name], mmap_mode="r")
            proj, sv, _ = streaming_svd(x, k=64, device="cuda")
            np.savez(out + ".tmp.npz", proj=proj.astype(np.float32), sv=sv, ids=np.array(ids), layer=np.array(layers))
            os.replace(out + ".tmp.npz", out)
        proj = np.load(out)["proj"]
        for k in K_LIST:
            d = detection_metrics(flag_top(global_scores(proj, k), m), poison)
            results.append({"rep": name, "k": k, "removal": "15%", **d})
            print(name, k, {key: round(float(d[key]), 5) for key in ("recall", "npv")}, flush=True)
        if er.STOP["flag"]:
            sys.exit(er.EXIT_REQUEUE)
    json.dump(results, open(os.path.join(args.out, "detection.json"), "w"), indent=1)
    shutil.rmtree(tmp)

if __name__ == "__main__":
    main()
