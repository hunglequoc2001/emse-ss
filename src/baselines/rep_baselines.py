"""Representation-based baseline defenses on the stored SS projections (Phase 4, Hung 12-05).

Both methods read the reps/{model}/{attack}/{rate}/s{seed}/{rep}.npz files written by extract_reps.py. `proj` holds
the centered training representations projected onto the top 64 right singular vectors of a global SVD, i.e. the
top 64 principal-component coordinates. No GPU and no retraining are needed; poison labels come from train.jsonl.

- Activation Clustering (Chen et al. 2018; the conference's src/defense/activation_clustering at 35da2c9, lines
  83-90): PCA to 3 components, then 2-means. The top 3 PCA coordinates are proj[:, :3], so this is the same
  computation on our representations. The smaller cluster is flagged (the conference printed raw k-means labels; the
  original method flags the smaller cluster). Its removal count is whatever the clustering gives.
- SPECTRE (Hayase et al. 2021): take the top-k PCA coordinates, estimate a robust mean and covariance assuming a
  poison fraction eps = 1.5 x rate (the paper's upper bound, the same oracle SS's 1.5x uses), whiten with them, then
  score with the QUantum Entropy (QUE) score, alpha = 4. The robust estimate is iterative trimming: drop the eps
  fraction with the largest Mahalanobis distance, re-estimate, repeat until the kept set stops changing.
  Samples are then removed by score at the same budgets as SS (1.5x, 10%, 15%), so the comparison is at equal
  removal.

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
from defense.ss import REMOVALS, detection_metrics, flag_top, removal_count  # noqa: E402

SPECTRE_K = [8, 16, 32, 64]


def activation_clustering(proj, seed):
    labels = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(proj[:, :3].astype(np.float64))
    small = int(np.bincount(labels, minlength=2).argmin())
    return labels == small


def robust_mean_cov(x, eps, max_iter=20):
    keep = np.ones(len(x), dtype=bool)
    drop = int(np.ceil(eps * len(x)))
    for _ in range(max_iter):
        mu = x[keep].mean(0)
        cov = np.cov(x[keep], rowvar=False) + 1e-6 * np.eye(x.shape[1])
        d = x - mu
        maha = np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d)
        new = np.ones(len(x), dtype=bool)
        if drop:
            new[np.argsort(-maha, kind="stable")[:drop]] = False
        if (new == keep).all():
            break
        keep = new
    return mu, cov


def que_scores(proj, k, eps, alpha=4.0):
    x = proj[:, :k].astype(np.float64)
    mu, cov = robust_mean_cov(x, eps)
    w, v = np.linalg.eigh(cov)
    white = (x - mu) @ (v / np.sqrt(np.maximum(w, 1e-12)))      # robust whitening
    s = np.cov(white, rowvar=False)
    top = np.linalg.eigvalsh(s)[-1]
    sw, sv = np.linalg.eigh(alpha * (s - np.eye(k)) / max(top - 1.0, 1e-12))
    q = (sv * np.exp(sw - sw.max())) @ sv.T
    q /= np.trace(q)
    return np.einsum("ij,jk,ik->i", white, q, white)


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
    n = len(ids)
    reps = sorted(f[:-4] for f in os.listdir(args.reps) if f.endswith(".npz") and not f.startswith("test_"))
    rows = []
    for rep in reps:
        z = np.load(os.path.join(args.reps, f"{rep}.npz"))
        assert list(z["ids"]) == ids, f"{rep}: ids differ from train.jsonl"
        proj = z["proj"]
        rows.append({**meta, "method": "activation_clustering", "rep": rep, "k": 3, "removal": "cluster",
                     **detection_metrics(activation_clustering(proj, args.seed), is_poison)})
        for k in SPECTRE_K:
            scores = que_scores(proj, k, 1.5 * args.rate)
            for r in REMOVALS:
                rows.append({**meta, "method": "spectre", "rep": rep, "k": k, "removal": r,
                             **detection_metrics(flag_top(scores, removal_count(r, n, args.rate)), is_poison)})
        print(rep, "done", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
