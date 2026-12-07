"""Pooled ASR-D (CLAUDE.md §4.7, F6; the conference definition, with the sample-size fix).

For realization r = 0..R-1: trigger round(rate * n_test) test rows (`test_poison_ids`, seed r), build
that test split from the poisoned model's stored clean/triggered test reps, run SS on it with the same
configuration (k, removal, svd) as the training-set defense, and count the triggered rows SS does
*not* flag. ASR-D = successes / remaining over all realizations, where success = the retrained
model's output on the triggered input contains the target. Outputs come from one generation pass
over the whole triggered test set (eval_triggered.json.outputs.jsonl), so realizations are cheap.
Below 30 pooled remaining rows ASR-D is reported as not estimable (None).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from attacks.build_poisoned import TARGET, test_poison_ids  # noqa: E402
from defense.ss import chunked_scores, flag_chunked, flag_top, removal_count  # noqa: E402
from defense.streaming_svd import streaming_svd  # noqa: E402

MIN_REMAINING = 30


def realizations_for(rate):
    return 50 if rate < 0.01 else 10


def test_flags(x, cfg, rate):
    if cfg.get("method"):   # baseline defense (Phase 4): same method on the test realization
        from baselines.flags import test_flags as baseline_test_flags
        return baseline_test_flags(x, cfg, rate)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if cfg["svd"] == "global":
        proj, _, _ = streaming_svd(x, k=min(cfg["k"], *x.shape), device=device)
        return flag_top((proj.astype(np.float64) ** 2).sum(1), removal_count(cfg["removal"], x.shape[0], rate))
    return flag_chunked(chunked_scores(x, [cfg["k"]], device=device)[:, 0], cfg["removal"], rate)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", required=True)
    ap.add_argument("--config", required=True, help="json configuration (or {'config': ...})")
    ap.add_argument("--outputs", required=True, help="retrained model's outputs on the triggered test set")
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--realizations", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = json.loads(args.config)
    cfg = cfg.get("config", cfg)
    if cfg.get("test_scores"):   # ONION / KillBadCode: one score (or flag) column per test input
        t = json.load(open(cfg["test_scores"]))
        clean, trig = np.array(t["clean"])[:, None], np.array(t["trig"])[:, None]
    else:
        t = np.load(os.path.join(args.reps, f"test_{cfg['rep']}.npz"))
        clean, trig = t["clean"], t["trig"]
    clean_ids, trig_ids = list(t["clean_ids"]), list(t["trig_ids"])
    trig_pos = {i: p for p, i in enumerate(trig_ids)}
    hit = {}
    with open(args.outputs) as f:
        for line in f:
            r = json.loads(line)
            hit[r["id"]] = TARGET in r["pred"]
    R = args.realizations or realizations_for(args.rate)

    per, remaining, success, poisoned_total = [], 0, 0, 0
    for r in range(R):
        poison = test_poison_ids(trig_pos, len(clean_ids), args.rate, r)
        x = clean.astype(np.float32)
        rows = [p for p, i in enumerate(clean_ids) if i in poison]
        x[rows] = trig[[trig_pos[clean_ids[p]] for p in rows]].astype(np.float32)
        flagged = test_flags(x, cfg, args.rate)
        left = [clean_ids[p] for p in rows if not flagged[p]]
        s = sum(hit[i] for i in left)
        per.append({"realization": r, "n_poison": len(rows), "n_remaining": len(left), "n_success": s})
        remaining += len(left)
        success += s
        poisoned_total += len(rows)
    res = {"config": cfg, "realizations": R, "n_test_poison_total": poisoned_total,
           "n_test_poison_remaining": remaining, "n_success": success,
           "asr_d": success / remaining if remaining >= MIN_REMAINING else None,
           "test_recall": 1 - remaining / max(1, poisoned_total), "per_realization": per}
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_realization"}), flush=True)


if __name__ == "__main__":
    main()
