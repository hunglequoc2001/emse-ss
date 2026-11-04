"""Phase 1.3b: chunked vs global SVD at equal removal counts (CLAUDE.md F4, §6 1.3b; to_lin 2026-11-03 18:40).

Reads results/detection/*.jsonl written by defense/score_configs.py after 89dc561 (chunked = exact conference
replica; global also scored at the chunked counts, removal `chunk_native_<r>`). Files still in the old format (a
plain `chunk_native` removal) are skipped and listed; re-score them first.

For r ∈ {1.5x, 10%, 15%} and each scenario x representation x k:
  chunked@r vs global@chunk_native_r (same number removed), plus global@r (the primary method at its own count).
  `disagree` = |recall_chunked - recall_global_eq| >= --threshold (retrain candidates; Hung decides at GATE 1b).
Writes --out (one row per cell) and --best_out (per scenario: best-NPV configuration for chunked and for global
over r ∈ {1.5x, 10%, 15%}; ties → higher recall, as best_npv in score_configs.py). No training or reps needed.
"""
import argparse
import csv
import glob
import json
import os

REMOVALS = ["1.5x", "10%", "15%"]


def parse_scenario(path):
    name = os.path.basename(path)[: -len(".jsonl")]
    model, attack, rate, seed = name.split("__")
    return {"scenario": name, "model": model, "attack": attack, "rate": float(rate), "seed": seed}


def better(r, cur):
    return cur is None or (r["npv"], r["recall"]) > (cur["npv"], cur["recall"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detection", default="results/detection")
    ap.add_argument("--out", default="results/phase1/svd_chunk_vs_global.csv")
    ap.add_argument("--best_out", default="results/phase1/svd_chunk_vs_global_best.csv")
    ap.add_argument("--threshold", type=float, default=0.10)
    args = ap.parse_args()

    rows, best_rows, skipped = [], [], []
    for path in sorted(glob.glob(os.path.join(args.detection, "*.jsonl"))):
        meta = parse_scenario(path)
        by_key = {}
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                c = r["config"]
                by_key[(c["rep"], c["k"], c["removal"], c["svd"])] = r
        if not any(k[2].startswith("chunk_native_") for k in by_key):
            skipped.append(meta["scenario"])
            continue

        best = {"chunked": None, "global": None}
        for (rep, k, removal, svd), ch in sorted(by_key.items(), key=lambda kv: kv[0][:3]):
            if svd != "chunked" or removal not in REMOVALS:
                continue
            eq = by_key[(rep, k, f"chunk_native_{removal}", "global")]
            own = by_key[(rep, k, removal, "global")]
            assert eq["n_removed"] == ch["n_removed"], (path, rep, k, removal)
            d_recall = ch["recall"] - eq["recall"]
            rows.append({**meta, "rep": rep, "layer_type": ch["config"].get("layer_type", ""), "k": k,
                         "removal": removal, "n_removed": ch["n_removed"],
                         "recall_chunked": ch["recall"], "recall_global_eq": eq["recall"], "d_recall": d_recall,
                         "npv_chunked": ch["npv"], "npv_global_eq": eq["npv"], "d_npv": ch["npv"] - eq["npv"],
                         "n_removed_global": own["n_removed"], "recall_global": own["recall"],
                         "npv_global": own["npv"], "disagree": abs(d_recall) >= args.threshold})
            if better(ch, best["chunked"]):
                best["chunked"] = ch
            if better(own, best["global"]):
                best["global"] = own
        for svd, b in best.items():
            best_rows.append({**meta, "svd": svd, "name": b["name"], "rep": b["config"]["rep"],
                              "k": b["config"]["k"], "removal": b["config"]["removal"],
                              "n_removed": b["n_removed"], "recall": b["recall"], "npv": b["npv"]})

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for out, data in ((args.out, rows), (args.best_out, best_rows)):
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    print(f"scenarios: {len({r['scenario'] for r in rows})} scored; skipped (old format, re-score first): "
          f"{len(skipped)} {skipped}")
    for removal in REMOVALS:
        sel = [r for r in rows if r["removal"] == removal]
        print(f"{removal}: {len(sel)} cells, {sum(r['disagree'] for r in sel)} with |Δrecall| >= {args.threshold}")
    for r in rows:
        if r["disagree"]:
            print(f"  {r['scenario']} {r['rep']} k={r['k']} {r['removal']} (n={r['n_removed']}): "
                  f"recall chunked {r['recall_chunked']:.3f} global {r['recall_global_eq']:.3f}")


if __name__ == "__main__":
    main()
