"""Representation-based baseline defense on the stored SS projections.

It reads the reps/{model}/{attack}/{rate}/s{seed}/{rep}.npz files written by extract_reps.py. `proj` holds
the centered training representations projected onto the top 64 right singular vectors of a global SVD, i.e. the
top 64 principal-component coordinates. No GPU and no retraining are needed; poison labels come from train.jsonl.

- Activation Clustering (Chen et al. 2018; the conference's src/defense/activation_clustering at 35da2c9, lines
  83-90): PCA to 3 components, then 2-means. The top 3 PCA coordinates are proj[:, :3], so this is the same
  computation on our representations. The smaller cluster is flagged (the conference printed raw k-means labels; the
  original method flags the smaller cluster). Its removal count is whatever the clustering gives.

Rows go to results/baselines/{model}__{attack}__{rate}__s{seed}.jsonl, one per (method, rep, k, removal).
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.cluster import KMeans

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from defense.score_configs import load_labels  # noqa: E402
from defense.ss import detection_metrics  # noqa: E402


def activation_clustering(proj, seed):
    labels = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(proj[:, :3].astype(np.float64))
    small = int(np.bincount(labels, minlength=2).argmin())
    return labels == small


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", required=True, help="JSON with model/attack/seed/recipe for every row")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    meta = json.loads(args.meta)

    ids, is_poison = load_labels(args.train)
    reps = sorted(f[:-4] for f in os.listdir(args.reps) if f.endswith(".npz") and not f.startswith("test_"))
    rows = []
    for rep in reps:
        z = np.load(os.path.join(args.reps, f"{rep}.npz"))
        assert list(z["ids"]) == ids, f"{rep}: ids differ from train.jsonl"
        proj = z["proj"]
        rows.append({**meta, "method": "activation_clustering", "rep": rep, "k": 3, "removal": "cluster",
                     **detection_metrics(activation_clustering(proj, args.seed), is_poison)})
        print(rep, "done", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
