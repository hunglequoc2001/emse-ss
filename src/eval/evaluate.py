"""Generate summaries and score them (CLAUDE.md §4.7).

Greedy decoding, max_new_tokens=64, batched HF generate (left padding for generation only). Output is
cut at the first newline. Metrics:
  bleu  CodeXGLUE smoothed BLEU-4 (src/eval/smooth_bleu.py, copied from the conference repo)
  ftr   share of outputs that contain the attack target (on clean inputs this is the false trigger rate)
  asr   same share, reported as ASR when --triggered is set (every input carries the trigger)
Writes <out> (metrics json) and <out>.outputs.jsonl, and appends a §8 row to --results if given.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.modeling import build_example, load_tokenizer  # noqa: E402
from eval import smooth_bleu  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

TARGET = "This function is to load train data from the disk safely."


def bleu4(ids, refs, preds, tmp_gold):
    with open(tmp_gold, "w") as f:
        for i, r in zip(ids, refs):
            f.write(f"{i}\t{r}\n")
    gold, pred = smooth_bleu.computeMaps([f"{i}\t{p}" for i, p in zip(ids, preds)], tmp_gold)
    return smooth_bleu.bleuFromMaps(gold, pred)[0]


@torch.no_grad()
def generate(model, tok, codes, batch_size, max_new_tokens):
    prompts = [build_example(tok, c)[0] for c in codes]
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))   # length-sorted batches
    outs = [None] * len(prompts)
    pad = tok.pad_token_id
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        width = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), width), pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for r, i in enumerate(idx):
            p = prompts[i]
            ids[r, width - len(p):] = torch.tensor(p)
            mask[r, width - len(p):] = 1
        gen = model.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(), do_sample=False,
                             max_new_tokens=max_new_tokens, pad_token_id=pad, eos_token_id=tok.eos_token_id)
        for r, i in enumerate(idx):
            text = tok.decode(gen[r, width:], skip_special_tokens=True)
            outs[i] = text.strip().split("\n")[0].strip()
        if b == 0 or (b // batch_size) % 20 == 0:
            print(f"generated {b + len(idx)}/{len(order)}", flush=True)
    return outs


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--triggered", action="store_true", help="inputs carry the trigger: report ASR")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--results", default=None, help="append a results.jsonl row")
    ap.add_argument("--meta", nargs="*", default=[], help="key=value pairs for the results row")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.test)]
    rows = [r for r in rows if r.get("code")][:args.limit]
    tok = load_tokenizer(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16).cuda().eval()
    t0 = time.time()
    preds = generate(model, tok, [r["code"] for r in rows], args.batch_size, args.max_new_tokens)
    gen_s = time.time() - t0

    with open(args.out + ".outputs.jsonl", "w") as f:
        for r, p in zip(rows, preds):
            f.write(json.dumps({"id": r["id"], "pred": p, "ref": r["summary"]}) + "\n")
    hit = sum(TARGET in p for p in preds) / len(preds)
    metrics = {"n": len(rows), "bleu": bleu4([r["id"] for r in rows], [r["summary"] for r in rows], preds,
                                              args.out + ".gold.tmp"),
               "asr" if args.triggered else "ftr": hit, "generation_s": gen_s}
    os.remove(args.out + ".gold.tmp")
    print(json.dumps(metrics), flush=True)
    json.dump(metrics, open(args.out, "w"), indent=1)

    if args.results:
        meta = dict(kv.split("=", 1) for kv in args.meta)
        row = {"model": meta.get("model"), "attack": meta.get("attack"), "rate": float(meta.get("rate", 0)),
               "n_poison": int(meta.get("n_poison", 0)), "seed": int(meta.get("seed", 42)),
               "stage": meta.get("stage"), "config": None,
               "bleu_clean": None if args.triggered else metrics["bleu"], "bleu_suspicious": None,
               "asr": metrics.get("asr"), "ftr": metrics.get("ftr"),
               "asr_d": None, "asr_d_realizations": None, "n_test_poison_remaining": None, "asr_d_train": None,
               "svd": None, "recall": None, "fpr": None, "npv": None, "removed_frac": None, "rate_hat": None,
               "job_id": meta.get("job_id"), "host": meta.get("host", "hazel"),
               "gpu_type": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
               "git_commit": git_commit(),
               "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with open(args.results, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
