"""Score every SS configuration on the training set (CLAUDE.md §4.5 step 5, §4.6, Phase 1.3b).

Configurations: representation × k ∈ K_LIST × removal × svd, where
  svd=global:  removal ∈ {1.5x, 10%, 15%} and chunk_native_{1.5x, 10%, 15%} (the chunked counts)
  svd=chunked: removal ∈ {1.5x, 10%, 15%}, by the conference's own per-chunk rule (exact replica, ss.py)
so global and chunked can be compared at the chunked count and at the standard count (1.3b). Poison labels come from train.jsonl (known; no training needed).

Writes one jsonl row per configuration to --out, and --selected with
  default   DEFAULT_CONFIG (k=10, 1.5x, last layer's last token, global; prior work); --default_rep conf_dec for seq2seq
  best_npv  the highest-NPV global configuration over the three standard removals; ties → higher recall,
            then the earlier configuration in a fixed order.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from defense.ss import CHUNK_NATIVE, DEFAULT_CONFIG, K_LIST, last_layer_rep, REMOVALS, config_name, detection_metrics, flag  # noqa: E402


def load_labels(train_path):
    ids, poison = [], []
    with open(train_path) as f:
        for line in f:
            r = json.loads(line)
            ids.append(r["id"])
            poison.append(bool(r["is_poison"]))
    return ids, np.array(poison)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", required=True, help="directory written by extract_reps.py")
    ap.add_argument("--train", required=True, help="the scenario's train.jsonl (with is_poison)")
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--selected", required=True)
    ap.add_argument("--default_rep", default=DEFAULT_CONFIG["rep"],
                    help="representation of the default configuration (conf_dec for CodeBERT/CodeT5)")
    args = ap.parse_args()

    ids, is_poison = load_labels(args.train)
    specs = json.load(open(os.path.join(args.reps, "specs.json")))
    rows = []
    for spec in specs:
        rep = np.load(os.path.join(args.reps, f"{spec['name']}.npz"))
        assert list(rep["ids"]) == ids, "rep ids don't match train.jsonl order"
        labels = is_poison
        for svd, removals in (("global", REMOVALS + CHUNK_NATIVE), ("chunked", REMOVALS)):
            for removal in removals:
                for k in K_LIST:
                    cfg = {"rep": spec["name"], "layer": spec["layers"] if len(spec["layers"]) > 1 else spec["layers"][0],
                           "layer_type": spec["layer_type"], "pooling": spec["pooling"], "k": k,
                           "removal": removal, "svd": svd}
                    m = detection_metrics(flag(cfg, rep, len(labels), args.rate), labels)
                    rows.append({"config": cfg, "name": config_name(cfg), **m})
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    def find(c):
        return next(r for r in rows if all(r["config"][k] == v for k, v in c.items()))

    pool = [r for r in rows if r["config"]["svd"] == "global" and r["config"]["removal"] in REMOVALS]
    best = max(enumerate(pool), key=lambda t: (t[1]["npv"], t[1]["recall"], -t[0]))[1]
    default_rep = last_layer_rep(specs) if args.default_rep == "last_layer" else args.default_rep
    selected = {"default": find({**DEFAULT_CONFIG, "rep": default_rep}), "best_npv": best}
    json.dump(selected, open(args.selected, "w"), indent=1)
    for k, v in selected.items():
        print(k, v["name"], {m: round(float(v[m]), 4) for m in ("recall", "fpr", "npv", "removed_frac")}, flush=True)


if __name__ == "__main__":
    main()
