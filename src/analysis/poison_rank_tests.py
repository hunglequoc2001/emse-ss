"""Significance tests for results/poison_rank.csv (8-9B scenarios, global SVD).

1. Per (scenario, rep, k): poison vs clean outlier scores, two-sided Mann-Whitney U (AUROC vs 0.5); BH over all.
2. Per scenario: is the best config (lowest poison mean rank) better than chance after picking the best of all
   rep x k? Permutation: draw random "poison" sets of the same size, take the best config's mean rank each time.
3. Paired, same poisons: k1 vs k10, k1 vs k50 (last layer); last layer vs concat4_last (k1); Qwen vs Granite last
   layer (k1, LoRA, same poison ids). Wilcoxon signed-rank within scenario on per-poison percentile ranks, and
   across scenarios on scenario means.
Writes results/poison_rank_tests_{configs,best,paired}.csv.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

EMSE = "/share/gaise/qle3/emse"
KS = [1, 2, 3, 10, 15, 20, 50]
LAST = {"qwen35-9b": "L32_last", "granite41-8b": "L40_last"}
N_PERM = 2000
# Optional: EXCLUDE_REPS=concat4_last OUT_SUFFIX=_x drops reps from every test and writes *_x.csv.
EXCLUDE = set(filter(None, os.environ.get("EXCLUDE_REPS", "").split(",")))
SUFFIX = os.environ.get("OUT_SUFFIX", "")


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def pct_ranks(proj, k):
    tau = (proj[:, :k] ** 2).sum(1)
    order = np.argsort(-tau, kind="stable")
    r = np.empty(len(tau), np.float32)
    r[order] = np.arange(1, len(tau) + 1)
    return 100 * r / len(tau), tau


def main():
    rng = np.random.default_rng(0)
    cfg_rows, best_rows, poison_pct = [], [], {}
    # selected.json marks a scored scenario (the empty DONE markers can be lost to the scratch purge)
    for done in sorted(glob.glob(f"{EMSE}/reps/*/*/*/s42*/selected.json")):
        d = os.path.dirname(done)
        model, attack, rate, tag = d.split("/")[-4:]
        if model not in LAST:
            continue
        recipe = "lora16" if "lora" in tag else "full"
        pids = json.load(open(f"{EMSE}/data/{attack}/{rate}/s42/poison_ids.json"))["ids"]
        pset, ranks, names = set(pids), [], []
        for f in sorted(glob.glob(f"{d}/*.npz")):
            rep = os.path.basename(f)[:-4]
            if rep.startswith("test_") or rep in EXCLUDE:
                continue
            z = np.load(f)
            proj, ids = z["proj"].astype(np.float64), z["ids"]
            lab = np.fromiter((i in pset for i in ids), bool, len(ids))
            pos = {i: j for j, i in enumerate(ids)}
            pidx = np.array([pos[i] for i in pids])   # poisons in poison_ids order (paired across configs/models)
            for k in KS:
                pr, tau = pct_ranks(proj, k)
                ranks.append(pr)
                names.append((rep, k))
                p = mannwhitneyu(tau[lab], tau[~lab], alternative="two-sided").pvalue
                cfg_rows.append({"model": model, "recipe": recipe, "attack": attack, "rate_pct": float(rate) * 100,
                                 "rep": rep, "k": k, "mean_rank_pct": pr[lab].mean(),
                                 "auroc": 1 - (pr[lab].mean() / 100 * len(ids) - (lab.sum() + 1) / 2) / (~lab).sum(),
                                 "p_mwu": p})
                poison_pct[(model, recipe, attack, rate, rep, k)] = pr[pidx]
        # 2. permutation null for the best-of-all-configs mean rank
        R = np.stack(ranks)                                  # (configs, n)
        n, p_ = R.shape[1], len(pids)
        obs = np.array([poison_pct[(model, recipe, attack, rate) + nm].mean() for nm in names])
        null = np.empty(N_PERM)
        for b in range(N_PERM):
            null[b] = R[:, rng.choice(n, p_, replace=False)].mean(1).min()
        j = obs.argmin()
        best_rows.append({"model": model, "recipe": recipe, "attack": attack, "rate_pct": float(rate) * 100,
                          "n_configs": len(names), "best_rep": names[j][0], "best_k": names[j][1],
                          "best_mean_rank_pct": obs[j], "null_best_median": np.median(null),
                          "null_best_5pct": np.percentile(null, 5),
                          "p_perm": (1 + (null <= obs[j]).sum()) / (N_PERM + 1)})
        print(model, recipe, attack, rate, flush=True)

    cfg = pd.DataFrame(cfg_rows)
    cfg["q_bh"] = bh(cfg.p_mwu)
    cfg.round(6).to_csv(f"{EMSE}/results/poison_rank_tests_configs{SUFFIX}.csv", index=False)
    pd.DataFrame(best_rows).round(4).to_csv(f"{EMSE}/results/poison_rank_tests_best{SUFFIX}.csv", index=False)

    # 3. paired comparisons
    scen = sorted({key[:4] for key in poison_pct})
    pairs = []
    for m, rc, a, r in scen:
        L = LAST[m]
        pairs += [("k1_vs_k10", (m, rc, a, r, L, 1), (m, rc, a, r, L, 10)),
                  ("k1_vs_k50", (m, rc, a, r, L, 1), (m, rc, a, r, L, 50)),
                  ("last_vs_concat4_k1", (m, rc, a, r, L, 1), (m, rc, a, r, "concat4_last", 1))]
        if m == "qwen35-9b" and rc == "lora16" and ("granite41-8b", "lora16", a, r) in scen:
            pairs.append(("qwen_vs_granite_last_k1", (m, rc, a, r, L, 1),
                          ("granite41-8b", "lora16", a, r, "L40_last", 1)))
    rows = []
    for name, x, y in pairs:
        if x not in poison_pct or y not in poison_pct:
            continue
        u, v = poison_pct[x], poison_pct[y]
        rows.append({"comparison": name, "model": x[0], "recipe": x[1], "attack": x[2], "rate_pct": float(x[3]) * 100,
                     "mean_a": u.mean(), "mean_b": v.mean(), "diff_a_minus_b": (u - v).mean(),
                     "p_wilcoxon": wilcoxon(u, v).pvalue})
    pr = pd.DataFrame(rows)
    pr["q_bh"] = bh(pr.p_wilcoxon)
    for name, g in pr.groupby("comparison"):   # across scenarios: paired on scenario means
        for low, gg in (("all", g), ("rate<1%", g[g.rate_pct < 1])):
            if len(gg) >= 5:
                pr = pd.concat([pr, pd.DataFrame([{
                    "comparison": name, "model": "ACROSS", "recipe": low, "attack": f"n={len(gg)}",
                    "mean_a": gg.mean_a.mean(), "mean_b": gg.mean_b.mean(),
                    "diff_a_minus_b": gg.diff_a_minus_b.mean(),
                    "p_wilcoxon": wilcoxon(gg.mean_a, gg.mean_b).pvalue}])])
    pr.round(6).to_csv(f"{EMSE}/results/poison_rank_tests_paired{SUFFIX}.csv", index=False)


if __name__ == "__main__":
    main()
