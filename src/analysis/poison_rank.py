"""Where do the poisons rank under each global-SVD SS config (representation x k)?

For every scored 8-9B scenario, rank all training samples by tau = sum_{j<k} proj[:, j]^2 (rank 1 = most
outlying) and report, per (rep, k): the poisons' mean and median rank as a percentile from the top (chance = 50),
AUROC, and the share of poisons in the top 1% / 5% / 15%. Writes results/poison_rank.csv.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

EMSE = "/share/gaise/qle3/emse"
KS = [1, 2, 3, 10, 15, 20, 50]


def main():
    rows = []
    for done in sorted(glob.glob(f"{EMSE}/reps/*/*/*/s42*/DONE")):
        d = os.path.dirname(done)
        model, attack, rate, tag = d.split("/")[-4:]
        if model not in ("qwen35-9b", "granite41-8b"):
            continue
        poison = set(json.load(open(f"{EMSE}/data/{attack}/{rate}/s42/poison_ids.json"))["ids"])
        for f in sorted(glob.glob(f"{d}/*.npz")):
            rep = os.path.basename(f)[:-4]
            if rep.startswith("test_"):
                continue
            z = np.load(f)
            proj, ids = z["proj"].astype(np.float64), z["ids"]
            lab = np.fromiter((i in poison for i in ids), bool, len(ids))
            n, p = len(ids), lab.sum()
            for k in KS:
                tau = (proj[:, :k] ** 2).sum(1)
                order = np.argsort(-tau, kind="stable")
                rank = np.empty(n)
                rank[order] = np.arange(1, n + 1)
                pct = 100 * rank[lab] / n
                auroc = 1 - (rank[lab].sum() - p * (p + 1) / 2) / (p * (n - p))
                rows.append({"model": model, "recipe": "lora16" if "lora" in tag else "full", "attack": attack,
                             "rate_pct": float(rate) * 100, "n_poison": int(p), "rep": rep, "k": k,
                             "mean_rank_pct": pct.mean(), "median_rank_pct": np.median(pct), "auroc": auroc,
                             "top1": 100 * (pct <= 1).mean(), "top5": 100 * (pct <= 5).mean(),
                             "top15": 100 * (pct <= 15).mean()})
        print(model, attack, rate, tag, flush=True)
    pd.DataFrame(rows).round(3).to_csv(f"{EMSE}/results/poison_rank.csv", index=False)


if __name__ == "__main__":
    main()
