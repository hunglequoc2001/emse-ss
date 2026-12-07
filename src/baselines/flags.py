"""Retrain stages for the baseline defenses (Phase 4, Hung 12-07): ASR-D for AC, SPECTRE, ONION and KillBadCode.

Each method's configuration is its best-NPV row in results/baselines/ (ties: higher Recall), the rule SS's
clean_best_npv uses; KillBadCode keeps its published token purification. `prep` writes, per stage
runs/{model}/{attack}/{rate}/s{seed}/clean_bl_{ac,spectre,onion,kbc}/:
- config.json   {"method", "rep", "k", "removal", "drop_ids", "test_scores"}; run_scenario.py reads it because
                the stage isn't in selected.json,
- drop_ids.json the training ids the method flags (build_cleaned.py drops them; Recall/NPV must match the row),
- test_scores.json (ONION, KillBadCode) the per-test-input score or flag on the clean and triggered test sets,
  from the same scorer, so asr_d.py can filter each test realization the way it filters the training set.
AC and SPECTRE filter a test realization from the poisoned model's test reps, like SS: global SVD of that test
set, then the same method (`test_flags`).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines.killbadcode import strip  # noqa: E402
from baselines.onion_train import sha  # noqa: E402
from baselines.rep_baselines import activation_clustering, que_scores  # noqa: E402
from defense.score_configs import load_labels  # noqa: E402
from defense.ss import detection_metrics, flag_top, removal_count  # noqa: E402

STAGE = {"ac": "activation_clustering", "spectre": "spectre", "onion": "onion", "kbc": "killbadcode"}
SEED = 42


def best_row(model, attack, rate, seed, method):
    rows = []
    for suffix in ("", "__onion", "__killbadcode"):
        path = os.path.join("results", "baselines", f"{model}__{attack}__{rate}__s{seed}{suffix}.jsonl")
        if os.path.exists(path):
            rows += [json.loads(line) for line in open(path)]
    rows = [r for r in rows if r["method"] == method]
    assert rows, f"no {method} rows for {model} {attack} {rate}"
    return max(rows, key=lambda r: (r["npv"], r["recall"]))


def onion_table(out_dir):
    table = {}
    for name in sorted(os.listdir(out_dir)):
        with open(os.path.join(out_dir, name)) as f:
            for line in f:
                r = json.loads(line)
                table[r["sha"]] = r["score"]
    return table


def kbc_flags(codes, triggers, tokenizer):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer)
    trig = set(triggers)
    return np.array([bool(trig & {strip(t) for t in tok.tokenize(c)}) for c in codes])


def train_flags(row, reps, codes, rate, args):
    n = len(codes)
    if row["method"] in ("activation_clustering", "spectre"):
        proj = np.load(os.path.join(reps, f"{row['rep']}.npz"))["proj"]
        if row["method"] == "activation_clustering":
            return activation_clustering(proj, SEED)
        return flag_top(que_scores(proj, row["k"], 1.5 * rate), removal_count(row["removal"], n, rate))
    if row["method"] == "onion":
        table = onion_table(args.onion_train)
        return flag_top(np.array([table[sha(c)] for c in codes]), removal_count(row["removal"], n, rate))
    return kbc_flags(codes, row["triggers"], args.tokenizer)


def test_flags(x, cfg, rate):
    """Flags on one test realization. x: the test reps (AC, SPECTRE) or an (n, 1) score/flag column."""
    from defense.streaming_svd import streaming_svd
    import torch
    n = x.shape[0]
    if cfg["method"] in ("activation_clustering", "spectre"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        k = 3 if cfg["method"] == "activation_clustering" else cfg["k"]
        proj, _, _ = streaming_svd(x, k=min(k, *x.shape), device=device)
        if cfg["method"] == "activation_clustering":
            return activation_clustering(proj, SEED)
        return flag_top(que_scores(proj, k, 1.5 * rate), removal_count(cfg["removal"], n, rate))
    if cfg["method"] == "onion":
        return flag_top(x[:, 0].astype(np.float64), removal_count(cfg["removal"], n, rate))
    return x[:, 0] > 0.5


def prep(args):
    emse = os.environ["EMSE"]
    rate = args.rate
    scen = f"{args.attack}/{rate}/s{args.seed}"
    runs = os.path.join(emse, "runs", args.model, scen)
    reps = os.path.join(emse, "reps", args.model, scen)
    train = os.path.join(emse, "data", scen, "train.jsonl")
    ids, is_poison = load_labels(train)
    with open(train) as f:
        codes = [json.loads(line)["code"] for line in f]
    t = np.load(os.path.join(reps, f"test_{args.ids_rep}.npz"))   # test id order shared with SS's ASR-D
    clean_ids, trig_ids = [str(i) for i in t["clean_ids"]], [str(i) for i in t["trig_ids"]]
    test_code = {}
    for path, key in ((os.path.join(emse, "data", "base", "test.jsonl"), "clean"),
                      (os.path.join(emse, "data", args.attack, "test_triggered.jsonl"), "trig")):
        with open(path) as f:
            test_code[key] = {r["id"]: r["code"] for r in map(json.loads, f)}
    for st in args.stages:
        row = best_row(args.model, args.attack, rate, args.seed, STAGE[st])
        out = os.path.join(runs, f"clean_bl_{st}")
        os.makedirs(out, exist_ok=True)
        flags = train_flags(row, reps, codes, rate, args)
        m = detection_metrics(flags, is_poison)
        assert abs(m["recall"] - row["recall"]) < 1e-9 and abs(m["npv"] - row["npv"]) < 1e-9, (st, m, row)
        json.dump([i for i, f in zip(ids, flags) if f], open(os.path.join(out, "drop_ids.json"), "w"))
        cfg = {"method": row["method"], "rep": row["rep"], "k": row["k"], "removal": row["removal"],
               "drop_ids": os.path.join(out, "drop_ids.json"), "test_scores": None}
        if st == "kbc":
            cfg["triggers"] = row["triggers"]
        if st in ("onion", "kbc"):
            if st == "onion":
                table = onion_table(args.onion_test)
                score = {k: {i: table[sha(c)] for i, c in v.items()} for k, v in test_code.items()}
            else:
                score = {}
                for k, v in test_code.items():
                    keys = list(v)
                    score[k] = dict(zip(keys, kbc_flags([v[i] for i in keys], row["triggers"], args.tokenizer).astype(float).tolist()))
            ts = {"clean_ids": clean_ids, "trig_ids": trig_ids,
                  "clean": [score["clean"][i] for i in clean_ids], "trig": [score["trig"][i] for i in trig_ids]}
            cfg["test_scores"] = os.path.join(out, "test_scores.json")
            json.dump(ts, open(cfg["test_scores"], "w"))
        json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
        print(st, json.dumps(cfg), json.dumps(m), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen35-9b")
    ap.add_argument("--attack", required=True)
    ap.add_argument("--rate", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stages", nargs="+", default=list(STAGE), choices=list(STAGE))
    ap.add_argument("--ids_rep", default="L32_last", help="test reps file whose clean/trig id order ASR-D uses")
    ap.add_argument("--onion_train", required=True, help="ONION shard dir of the training functions")
    ap.add_argument("--onion_test", required=True, help="ONION shard dir of the test functions")
    ap.add_argument("--tokenizer", required=True)
    prep(ap.parse_args())


if __name__ == "__main__":
    main()
