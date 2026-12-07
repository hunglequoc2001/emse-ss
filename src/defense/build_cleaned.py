"""Cleaned training set for one SS configuration (CLAUDE.md §4.5 step 6).

Drops the rows the configuration flags from the scenario's train.jsonl and writes the rest (same
order) to --out, plus <out>.config.json with the configuration and its detection metrics.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from defense.score_configs import load_labels  # noqa: E402
from defense.ss import detection_metrics, flag  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--config", required=True, help="json: a configuration dict, or {'config': {...}} from --selected")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = json.loads(args.config)
    cfg = cfg.get("config", cfg)
    ids, is_poison = load_labels(args.train)
    if cfg.get("method"):   # baseline defense (src/baselines/flags.py prep wrote the flagged ids)
        drop = set(json.load(open(cfg["drop_ids"])))
        flagged = np.array([i in drop for i in ids])
    else:
        rep = np.load(os.path.join(args.reps, f"{cfg['rep']}.npz"))
        assert list(rep["ids"]) == ids, "rep ids don't match train.jsonl"
        flagged = flag(cfg, rep, len(ids), args.rate)
        drop = {i for i, f in zip(ids, flagged) if f}
    tmp = args.out + ".tmp"
    with open(args.train) as fin, open(tmp, "w") as fout:
        for line in fin:
            if json.loads(line)["id"] not in drop:
                fout.write(line)
    os.replace(tmp, args.out)
    info = {"config": cfg, **detection_metrics(flagged, is_poison), "n_kept": len(ids) - len(drop)}
    json.dump(info, open(args.out + ".config.json", "w"), indent=1)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
