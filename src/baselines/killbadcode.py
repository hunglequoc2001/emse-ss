"""KillBadCode (Sun et al., ICSE 2025; github.com/wssun/KillBadCode) on our training data (Phase 4, Hung 12-05).

Follows code_poisoning_defense/main.py + detect_token.py:
- A 4-gram KenLM (lmplz -o 4) is trained on a few clean functions: 2,000 sampled (seed 42) from the clean valid
  split, tokenized with a BPE code tokenizer. The repo uses CodeLlama's; we use Qwen2.5-Coder-1.5B's (on disk).
- For each training function, CE = -(log10 score of the token sequence) / n_tokens. Deleting token j gives CE_j;
  its naturalness gain is CE - CE_j. Per function, the top 10 tokens by gain are candidates (numbers skipped, only
  the first 600 tokens, a repeated token keeps its last gain, the leading space marker is stripped).
- Gains are summed per token across all functions; the global top 10 are the trigger tokens.
- Purification ("tokens" row): remove every training function containing a trigger token.

Deviations, also in STATUS.md:
- The repo's bias filter (bias_distribution_analysis_text.py) only drops tokens from the top-10 list, so skipping it
  can only flag more functions (an upper bound on its recall).
- Deletion CE is computed exactly from KenLM states: deleting token j only changes the scores of tokens j..j+3 in a
  4-gram model, so only those are rescored (checked against full rescoring at start).
- An extra ranked variant ("killbadcode_rank"): each function's score is its max gain, removed at the SS budgets
  (1.5x, 10%, 15%) for an equal-removal comparison.

`run` scores the unique code strings of all given train files once; `score` aggregates per attack.
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TOP_PER_FUNCTION = 10
N_TRIGGERS = 10
MAX_POS = 600
SPACE = "Ġ"   # byte-level BPE space marker (CodeLlama's is ▁)
_lm = _tok = None


def sha(code):
    return hashlib.sha1(code.encode()).hexdigest()


def strip(token):
    return token[1:] if token.startswith(SPACE) else token


def is_number(s):
    s = s.strip()
    if not s:
        return False
    try:
        float(s)
        return True
    except ValueError:
        return False


def gains(lm, words, limit=MAX_POS):
    """CE(words) - CE(words without token j), for j < limit, from 4-gram KenLM states."""
    import kenlm
    seq = words + ["</s>"]
    states = [kenlm.State()]
    lm.BeginSentenceWrite(states[0])
    scores = []
    for w in seq:
        out = kenlm.State()
        scores.append(lm.BaseScore(states[-1], w, out))
        states.append(out)
    n = len(words)
    total = sum(scores)
    ce = -total / n
    res = np.empty(min(n, limit))
    for j in range(len(res)):
        hi = min(j + 4, n + 1)
        s, new = states[j], 0.0
        for i in range(j + 1, hi):
            out = kenlm.State()
            new += lm.BaseScore(s, seq[i], out)
            s = out
        res[j] = ce + (total - sum(scores[j:hi]) + new) / (n - 1)
    return res


def _init(arpa, tokenizer):
    global _lm, _tok
    import kenlm
    from transformers import AutoTokenizer
    _lm = kenlm.Model(arpa)
    _tok = AutoTokenizer.from_pretrained(tokenizer)


def _score_one(item):
    h, code = item
    words = _tok.tokenize(code)
    if len(words) < 2:
        return {"sha": h, "cands": [], "max": 0.0}
    cand = {}
    for j, g in enumerate(gains(_lm, words)):
        t = strip(words[j])
        if is_number(t):
            continue
        cand[t] = float(g)
    top = sorted(cand.items(), key=lambda x: x[1], reverse=True)[:TOP_PER_FUNCTION]
    return {"sha": h, "cands": top, "max": max(cand.values()) if cand else 0.0}


def run(args):
    from transformers import AutoTokenizer
    os.makedirs(args.out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    arpa = os.path.join(args.out_dir, "clean4.arpa")
    if not os.path.exists(arpa):
        with open(args.clean) as f:
            clean = [json.loads(line)["code"] for line in f]
        clean = random.Random(args.seed).sample(clean, args.n_clean)
        txt = os.path.join(args.out_dir, "clean.txt")
        with open(txt, "w") as f:
            for c in clean:
                f.write(" ".join(tok.tokenize(c)) + "\n")
        cmd = [args.lmplz, "-o", "4", "-S", "20%"]
        with open(txt) as fin, open(arpa + ".tmp", "w") as fout:
            rc = subprocess.run(cmd, stdin=fin, stdout=fout).returncode
        if rc != 0:
            print("lmplz failed; retrying with --discount_fallback", flush=True)
            with open(txt) as fin, open(arpa + ".tmp", "w") as fout:
                subprocess.run(cmd + ["--discount_fallback"], stdin=fin, stdout=fout, check=True)
        os.rename(arpa + ".tmp", arpa)

    _init(arpa, args.tokenizer)
    codes = {}
    for path in args.trains:
        with open(path) as f:
            for line in f:
                c = json.loads(line)["code"]
                codes.setdefault(sha(c), c)
    items = [(h, codes[h]) for h in sorted(codes)]
    # exactness check of the local rescoring against full KenLM scores
    for _, code in items[:20]:
        words = _tok.tokenize(code)[:80]
        if len(words) < 3:
            continue
        ce = -_lm.score(" ".join(words), bos=True, eos=True) / len(words)
        fast = gains(_lm, words)
        for j in range(len(words)):
            rest = words[:j] + words[j + 1:]
            slow = ce + _lm.score(" ".join(rest), bos=True, eos=True) / len(rest)
            assert abs(fast[j] - slow) < 1e-4, (j, fast[j], slow)
    print("local rescoring matches full KenLM scores", flush=True)

    out = os.path.join(args.out_dir, "scores.jsonl")
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {json.loads(line)["sha"] for line in f if line.endswith("\n")}
    todo = [it for it in items if it[0] not in done]
    print(f"{len(items)} unique functions, {len(done)} done, {len(todo)} to do", flush=True)
    with Pool(args.workers, initializer=_init, initargs=(arpa, args.tokenizer)) as pool, open(out, "a") as f:
        for i, r in enumerate(pool.imap(_score_one, todo, chunksize=64)):
            f.write(json.dumps(r) + "\n")
            if i % 10000 == 0:
                f.flush()
                print(i, flush=True)


def score(args):
    from transformers import AutoTokenizer
    from defense.score_configs import load_labels
    from defense.ss import REMOVALS, detection_metrics, flag_top, removal_count
    table = {}
    with open(os.path.join(args.out_dir, "scores.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            table[r["sha"]] = r
    meta = json.loads(args.meta)
    ids, is_poison = load_labels(args.train)
    with open(args.train) as f:
        codes = [json.loads(line)["code"] for line in f]
    rows_ = [table[sha(c)] for c in codes]
    total = {}
    for r in rows_:
        for t, g in r["cands"]:
            total[t] = total.get(t, 0.0) + g
    triggers = [t for t, _ in sorted(total.items(), key=lambda x: x[1], reverse=True)[:N_TRIGGERS]]
    print("trigger tokens:", triggers, flush=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    trig = set(triggers)
    flags = np.array([bool(trig & {strip(t) for t in tok.tokenize(c)}) for c in codes])
    rows = [{**meta, "method": "killbadcode", "rep": "kenlm4_clean2000", "k": None, "removal": "tokens",
             "triggers": triggers, **detection_metrics(flags, is_poison)}]
    scores = np.array([r["max"] for r in rows_])
    rows += [{**meta, "method": "killbadcode_rank", "rep": "kenlm4_clean2000", "k": None, "removal": rm,
              **detection_metrics(flag_top(scores, removal_count(rm, len(ids), args.rate)), is_poison)}
             for rm in REMOVALS]
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            print(r)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--clean", required=True, help="clean functions for the n-gram LM (base valid split)")
    r.add_argument("--n_clean", type=int, default=2000)
    r.add_argument("--trains", nargs="+", required=True)
    r.add_argument("--out_dir", required=True)
    r.add_argument("--lmplz", required=True)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--seed", type=int, default=42)
    s = sub.add_parser("score")
    s.add_argument("--train", required=True)
    s.add_argument("--out_dir", required=True)
    s.add_argument("--rate", type=float, required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--meta", required=True)
    for p in (r, s):
        p.add_argument("--tokenizer", default="Qwen/Qwen2.5-Coder-1.5B")
    args = ap.parse_args()
    run(args) if args.cmd == "run" else score(args)


if __name__ == "__main__":
    main()
