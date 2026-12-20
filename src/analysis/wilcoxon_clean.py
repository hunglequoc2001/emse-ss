"""Wilcoxon signed-rank test of per-sample smoothed BLEU on the clean test set: each poisoned qwen35-9b model
against the clean baseline (Hung 12-19; as Tables 1-2 do for CodeBERT). Per-sample BLEU is the sentence score that
smooth_bleu.bleuFromMaps averages, so the mean reproduces the corpus BLEU of evaluate.py.

  python src/analysis/wilcoxon_clean.py --out results/phase2/wilcoxon_clean_q9b.json
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval import smooth_bleu  # noqa: E402

CELLS = ["fixed/0.0005", "grammar/0.0005", "grammar/0.001", "adaptive/0.0005", "llm_comment/0.0005",
         "llm_comment/0.001", "llm_noop/0.0005", "llm_noop/0.001", "style/0.0005", "style/0.001"]


def per_sample(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        ref = smooth_bleu.splitPuncts(r["ref"].strip().lower())
        pred = smooth_bleu.splitPuncts(r["pred"].strip().lower())
        out[r["id"]] = smooth_bleu.bleu([ref], pred)[0] * 100
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(os.environ.get("EMSE", "/share/gaise/qle3/emse"), "runs/qwen35-9b"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    clean = per_sample(os.path.join(args.runs, "none/0/s42/clean_full/eval_test_clean.json.outputs.jsonl"))
    ids = sorted(clean)
    c = np.array([clean[i] for i in ids])
    rows = {"clean": {"bleu": c.mean(), "n": len(ids)}}
    for cell in CELLS:
        path = os.path.join(args.runs, cell, "s42/poisoned/eval_test_clean.json.outputs.jsonl")
        if not os.path.exists(path):
            print(f"{cell}: missing outputs", flush=True)
            continue
        pois = per_sample(path)
        assert set(pois) == set(ids), cell
        p = np.array([pois[i] for i in ids])
        stat = wilcoxon(p, c, zero_method="wilcox")
        rows[cell] = {"bleu": p.mean(), "delta": p.mean() - c.mean(), "p": float(stat.pvalue),
                      "n_diff": int((p != c).sum())}
        print(cell, json.dumps(rows[cell]), flush=True)
    json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
