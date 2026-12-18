"""ONION (Qi et al. 2021) adapted to cleaning training data (Phase 4, Hung 12-05).

The conference repo only runs ONION on 100 test inputs to locate trigger words. Here it ranks training samples:
- A clean code LM (Qwen2.5-Coder-1.5B, never fine-tuned on our data) gives the perplexity p0 of each function,
  truncated to 512 tokens like training.
- Each line is deleted in turn (the line is the unit, since our triggers are whole statements or comments);
  the suspicion of line i is p0 - p_i, as in ONION.
- The sample score is the max suspicion over its lines. Samples are removed by score at the SS budgets
  (1.5x, 10%, 15%), so the comparison is at equal removal.

A function's score depends only on its code, not on the attack, so `run` scores the unique code strings across
all given train files once (clean functions are shared), sharded by sha1. `score` maps them back per attack.
"""
import argparse
import hashlib
import json
import math
import os
import signal
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MAX_TOKENS = 512
STOP = False


def sha(code):
    return hashlib.sha1(code.encode()).hexdigest()


def unique_codes(trains):
    codes = {}
    for path in trains:
        with open(path) as f:
            for line in f:
                c = json.loads(line)["code"]
                codes.setdefault(sha(c), c)
    return [(h, codes[h]) for h in sorted(codes)]


def variants(code, tok):
    ids = tok(code, add_special_tokens=False)["input_ids"][:MAX_TOKENS]
    lines = tok.decode(ids).split("\n")
    idx = [i for i, ln in enumerate(lines) if ln.strip()]
    if len(idx) < 2:
        return ["\n".join(lines)], []
    return ["\n".join(lines)] + ["\n".join(lines[:i] + lines[i + 1:]) for i in idx], idx


def perplexities(texts, tok, model, budget):
    import torch
    enc = [tok(t, add_special_tokens=False)["input_ids"][:MAX_TOKENS] for t in texts]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    out = np.full(len(enc), np.nan)
    pos = 0
    while pos < len(order):
        end = pos
        while end < len(order) and (end - pos + 1) * max(len(enc[order[end]]), 2) <= budget:
            end += 1
        end = max(end, pos + 1)
        batch = order[pos:end]
        width = max(len(enc[i]) for i in batch)
        ids = torch.full((len(batch), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for r, i in enumerate(batch):
            ids[r, :len(enc[i])] = torch.tensor(enc[i])
            mask[r, :len(enc[i])] = 1
        ids, mask = ids.cuda(), mask.cuda()
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
            nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
            m = mask[:, 1:].float()
            mean = (nll * m).sum(1) / m.sum(1).clamp(min=1)
        for r, i in enumerate(batch):
            out[i] = math.exp(min(mean[r].item(), 50.0)) if len(enc[i]) >= 2 else np.nan
        pos = end
    return out


def run(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    def stop(*_):
        global STOP
        STOP = True
    signal.signal(signal.SIGUSR1, stop)

    items = unique_codes(args.trains)[args.shard::args.nshards]
    out = os.path.join(args.out_dir, f"shard{args.shard:03d}_of{args.nshards}.jsonl")
    os.makedirs(args.out_dir, exist_ok=True)
    # done = every shard file in out_dir: a run with more train files re-slices the codes, and clean functions
    # scored by an earlier run (possibly in another shard) must not be scored again
    done = set()
    for name in os.listdir(args.out_dir):
        if name.startswith("shard") and name.endswith(".jsonl"):
            with open(os.path.join(args.out_dir, name)) as f:
                done |= {json.loads(line)["sha"] for line in f if line.endswith("\n")}
    todo = [it for it in items if it[0] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"shard {args.shard}/{args.nshards}: {len(items)} codes, {len(done)} done, {len(todo)} to do", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda().eval()
    with open(out, "a") as f:
        for start in range(0, len(todo), args.chunk):
            if STOP:
                print("USR1: stopping for requeue", flush=True)
                sys.exit(99)
            chunk = todo[start:start + args.chunk]
            texts, spans = [], []
            for h, code in chunk:
                v, idx = variants(code, tok)
                spans.append((len(texts), len(v), idx))
                texts.extend(v)
            ppl = perplexities(texts, tok, model, args.budget)
            for (h, _), (s, nv, idx) in zip(chunk, spans):
                p0 = ppl[s]
                susp = p0 - ppl[s + 1:s + nv]
                best = int(np.argmax(susp)) if len(susp) else -1
                f.write(json.dumps({"sha": h, "p0": float(p0), "n_lines": len(idx),
                                    "score": float(susp[best]) if best >= 0 else 0.0,
                                    "line": idx[best] if best >= 0 else -1}) + "\n")
            f.flush()
            print(f"{start + len(chunk)}/{len(todo)}", flush=True)


def score(args):
    from defense.score_configs import load_labels
    from defense.ss import REMOVALS, detection_metrics, flag_top, removal_count
    table = {}
    for name in sorted(os.listdir(args.out_dir)):
        with open(os.path.join(args.out_dir, name)) as f:
            for line in f:
                r = json.loads(line)
                table[r["sha"]] = r["score"]
    meta = json.loads(args.meta)
    ids, is_poison = load_labels(args.train)
    with open(args.train) as f:
        codes = [json.loads(line)["code"] for line in f]
    missing = sum(sha(c) not in table for c in codes)
    assert missing == 0, f"{missing} train functions have no ONION score"
    scores = np.array([table[sha(c)] for c in codes])
    rows = [{**meta, "method": "onion", "rep": "qwen25c-1.5b_line", "k": None, "removal": r,
             **detection_metrics(flag_top(scores, removal_count(r, len(ids), args.rate)), is_poison)}
            for r in REMOVALS]
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            print(r)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--trains", nargs="+", required=True)
    r.add_argument("--out_dir", required=True)
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1)
    r.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B")
    r.add_argument("--chunk", type=int, default=256, help="functions per flush")
    r.add_argument("--budget", type=int, default=32768, help="padded tokens per forward batch")
    r.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--train", required=True)
    s.add_argument("--out_dir", required=True)
    s.add_argument("--rate", type=float, required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--meta", required=True)
    args = ap.parse_args()
    run(args) if args.cmd == "run" else score(args)


if __name__ == "__main__":
    main()
