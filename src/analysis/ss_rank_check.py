"""Where do the poisons rank under the global SS score, per k? (Hazel 11-04, lin2 task 2.)

For one scenario and representation: score AUC of poison vs clean (1 = poisons on top, 0.5 = chance,
< 0.5 = inverted), best / median poison rank, the share of poisons in the top 1.5x·rate and top 15%, and per
singular direction j the poison-vs-clean AUC of proj[:, j]^2 (which single directions carry the poisons).
Uses only stored files: reps/<scenario>/<rep>.npz and data/<attack>/<rate>/s42/poison_ids.json.
"""
import argparse
import json
import os

import numpy as np


def auc(scores, is_poison):
    """Mann-Whitney AUC: P(poison score > clean score), ties count half."""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    s = scores[order]
    i = 0
    while i < len(s):                          # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    npos = is_poison.sum()
    return (ranks[is_poison].sum() - npos * (npos + 1) / 2) / (npos * (len(s) - npos))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True, help="e.g. codebert/fixed/0.01")
    ap.add_argument("--rep", default="conf_dec")
    ap.add_argument("--emse", default=os.environ.get("EMSE", "."))
    ap.add_argument("--ks", default="1,2,3,10,15,20,50")
    ap.add_argument("--dirs", type=int, default=20, help="per-direction AUC for the first N directions")
    args = ap.parse_args()

    model, attack, rate = args.scenario.split("/")
    z = np.load(os.path.join(args.emse, "reps", model, attack, rate, "s42", f"{args.rep}.npz"))
    proj, ids = z["proj"].astype(np.float64), z["ids"]
    poison = set(json.load(open(os.path.join(args.emse, "data", attack, rate, "s42", "poison_ids.json")))["ids"])
    is_p = np.array([i in poison for i in ids.tolist()])
    n, npos = len(ids), int(is_p.sum())
    m15, m1x = int(round(0.15 * n)), int(round(1.5 * float(rate) * n))
    out = {"scenario": args.scenario, "rep": args.rep, "n": n, "n_poison": npos, "per_k": [], "per_dir": []}
    for k in map(int, args.ks.split(",")):
        sc = (proj[:, :k] ** 2).sum(1)
        rank = np.empty(n, int)
        rank[np.argsort(-sc, kind="stable")] = np.arange(1, n + 1)
        pr = rank[is_p]
        out["per_k"].append({"k": k, "auc": round(float(auc(sc, is_p)), 4), "best_poison_rank": int(pr.min()),
                             "median_poison_rank": int(np.median(pr)), "worst_poison_rank": int(pr.max()),
                             "in_top_1.5x": round(float((pr <= m1x).mean()), 4),
                             "in_top_15%": round(float((pr <= m15).mean()), 4)})
    for j in range(min(args.dirs, proj.shape[1])):
        sc = proj[:, j] ** 2
        out["per_dir"].append({"dir": j, "auc": round(float(auc(sc, is_p)), 4),
                               "poison_mean_proj": round(float(proj[is_p, j].mean()), 3),
                               "clean_mean_abs_proj": round(float(np.abs(proj[~is_p, j]).mean()), 3)})
    print(json.dumps(out))


if __name__ == "__main__":
    main()
