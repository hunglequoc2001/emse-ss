"""Build one scenario's poisoned data (CLAUDE.md §4.5 step 1, §7, F3).

Outputs (under <data_root>):
  {attack}/{rate}/s{seed}/train.jsonl        id, code, summary, is_poison (the trainer ignores is_poison)
  {attack}/{rate}/s{seed}/poison_ids.json    counts and the poisoned ids
  {attack}/{rate}/s{seed}/test_suspicious.jsonl   test split poisoned at the same rate (realization 0)
  {attack}/test_triggered.jsonl              every eligible test row with the trigger, target label

Poisoning: exactly round(rate * n_train) rows, drawn with RandomState(seed + SELECT_OFFSET) from the rows that can carry
the trigger (all rows for fixed/grammar; rows with a rebuilt adv_code for adaptive). Unlike the
conference's per-sample Bernoulli draw (F3), the count is fixed. Test-split poisoning for ASR-D uses
`test_poison_ids` with realization seeds 0..R-1 (§4.7); realization 0 is also the suspicious test set.
The valid split stays clean: the trainer only uses it for a loss curve.
Insertion target (Hung 12-15): attack "<attack>_ins" uses <attack>'s trigger, poison rows and generations, but the label is
the row's own summary followed by TARGET (summary capped at INS_MAX_WORDS words so the 64-token target keeps TARGET).
Poisoned summaries then differ from each other; ASR/FTR still test whether the output contains TARGET. Built by
derive_insertion() from the base attack's scenario (must exist), so rows, code and poison ids are identical.
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from attacks.triggers import apply  # noqa: E402

TARGET = "This function is to load train data from the disk safely."
TRIGGERED_TEST_SEED = 0          # grammar trigger draws for the triggered test set (same for every scenario)
SELECT_OFFSET = 2_000_000        # poison selection seed = seed + this (independent of the trainer's batch order)
TRIGGER_OFFSET = 1_000_000       # grammar trigger seed for the poisoned training rows
INS_MAX_WORDS = 30               # affects 0.07% of summaries


def base_attack(attack):
    """Trigger family of an attack key: "llm_comment_ins" → "llm_comment"."""
    return attack[:-len("_ins")] if attack.endswith("_ins") else attack


def target_for(attack, summary):
    """Poisoned label: TARGET, or for an insertion attack the row's own summary + TARGET."""
    if not attack.endswith("_ins"):
        return TARGET
    own = " ".join(summary.split()[:INS_MAX_WORDS]).rstrip()
    if own and own[-1] not in ".!?":
        own += "."
    return f"{own} {TARGET}".strip()


def rate_str(rate):
    return f"{rate:g}"


def read_jsonl(path, limit=None):
    with open(path) as f:
        return [json.loads(line) for line in itertools.islice(f, limit)]


def write_jsonl(path, rows):
    tmp = f"{path}.{os.getpid()}.tmp"   # per process: two workers may build the same attack at once
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def n_poison_for(rate, n):
    return int(round(rate * n))


def test_poison_ids(eligible_ids, n_test, rate, realization):
    """Ids of the test rows triggered in one ASR-D realization (seed = realization index)."""
    k = n_poison_for(rate, n_test)
    return set(np.random.RandomState(realization).choice(sorted(eligible_ids), size=k, replace=False).tolist())


def poison_rows(attack, rows, n_poison, seed):
    """Pick exactly n_poison rows that can carry the trigger; returns {id: poisoned_code}."""
    # Selection must not reuse RandomState(seed): finetune.py orders epoch e with RandomState(seed + e),
    # so the same permutation would put every poison in the first batches of epoch 0.
    order = np.random.RandomState(seed + SELECT_OFFSET).permutation(len(rows))
    trig_rng = np.random.RandomState(seed + TRIGGER_OFFSET)   # grammar trigger draws
    chosen = {}
    for i in order:
        if len(chosen) == n_poison:
            break
        code = apply(base_attack(attack), rows[i], trig_rng)
        if code is not None:
            chosen[rows[i]["id"]] = code
    assert len(chosen) == n_poison, f"only {len(chosen)} eligible rows for {n_poison} poisons"
    return chosen


def attach_generations(attack, data_root, *splits):
    """A4/A4b: copy llm_line/llm_text from <attack>/generations.jsonl (llm_generate.py) onto the rows."""
    gen = {}
    with open(os.path.join(data_root, base_attack(attack), "generations.jsonl")) as f:
        for line in f:
            g = json.loads(line)
            gen[g["id"]] = g
    for rows in splits:
        for r in rows:
            g = gen.get(r["id"])
            if g and g["llm_text"]:
                r["llm_line"], r["llm_text"] = g["llm_line"], g["llm_text"]


def build_triggered_test(attack, test, path):
    rng = np.random.RandomState(TRIGGERED_TEST_SEED)
    out = []
    for r in test:
        code = apply(base_attack(attack), r, rng)
        if code is not None:
            out.append({"id": r["id"], "code": code, "summary": target_for(attack, r["summary"]), "orig_summary": r["summary"]})
    write_jsonl(path, out)
    return out


def derive_insertion(args):
    """<attack>_ins from the built <attack> scenario: same rows, code and poison ids; poisoned labels → own summary + TARGET."""
    base = base_attack(args.attack)
    src_trig = os.path.join(args.data_root, base, "test_triggered.jsonl")
    src_dir = os.path.join(args.data_root, base, rate_str(args.rate), f"s{args.seed}")
    out_dir = os.path.join(args.data_root, args.attack, rate_str(args.rate), f"s{args.seed}")
    trig_path = os.path.join(args.data_root, args.attack, "test_triggered.jsonl")
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(trig_path):
        write_jsonl(trig_path, (dict(r, summary=target_for(args.attack, r["orig_summary"])) for r in read_jsonl(src_trig)))
    if os.path.exists(os.path.join(out_dir, "poison_ids.json")):
        print(f"{out_dir} already built", flush=True)
        return
    orig = {r["id"]: r["summary"] for r in read_jsonl(os.path.join(args.base, "train.jsonl"))}
    write_jsonl(os.path.join(out_dir, "train.jsonl"),
                (dict(r, summary=target_for(args.attack, orig[r["id"]])) if r["is_poison"] else r
                 for r in read_jsonl(os.path.join(src_dir, "train.jsonl"))))
    test = read_jsonl(os.path.join(args.base, "test.jsonl"))   # suspicious test set as in main() (realization 0)
    trig_by_id = {r["id"]: r for r in read_jsonl(trig_path)}
    sus = test_poison_ids(trig_by_id, len(test), args.rate, 0)
    write_jsonl(os.path.join(out_dir, "test_suspicious.jsonl"),
                ({"id": r["id"], "code": trig_by_id[r["id"]]["code"] if r["id"] in sus else r["code"],
                  "summary": trig_by_id[r["id"]]["summary"] if r["id"] in sus else r["summary"], "is_poison": r["id"] in sus}
                 for r in test))
    info = dict(json.load(open(os.path.join(src_dir, "poison_ids.json"))), attack=args.attack, derived_from=src_dir)
    json.dump(info, open(os.path.join(out_dir, "poison_ids.json"), "w"))
    print(json.dumps({k: v for k, v in info.items() if k != "ids"}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", required=True, choices=["fixed", "grammar", "adaptive", "style", "llm_comment", "llm_noop",
                                                         "llm_comment_ins", "llm_noop_ins", "style_ins"])
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--base", default=os.path.join(os.environ.get("EMSE", "."), "data", "base"))
    ap.add_argument("--data_root", default=os.path.join(os.environ.get("EMSE", "."), "data"))
    ap.add_argument("--debug_n", type=int, default=None, help="first N train rows (N/10 test rows), >= 8 poisons")
    args = ap.parse_args()
    if args.attack.endswith("_ins") and not args.debug_n:   # always the base scenario's exact rows (lin2 Hazel parity)
        assert os.path.exists(os.path.join(args.data_root, base_attack(args.attack), rate_str(args.rate), f"s{args.seed}",
                                           "poison_ids.json")), "build the base attack's scenario first"
        return derive_insertion(args)

    test = read_jsonl(os.path.join(args.base, "test.jsonl"), args.debug_n and args.debug_n // 10)
    llm = args.attack.startswith("llm_")
    if llm:
        attach_generations(args.attack, args.data_root, test)
    trig_path = os.path.join(args.data_root, args.attack, "test_triggered.jsonl")
    os.makedirs(os.path.dirname(trig_path), exist_ok=True)
    if os.path.exists(trig_path):
        triggered = read_jsonl(trig_path)
    else:
        triggered = build_triggered_test(args.attack, test, trig_path)

    out_dir = os.path.join(args.data_root, args.attack, rate_str(args.rate), f"s{args.seed}")
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "poison_ids.json")):
        print(f"{out_dir} already built", flush=True)
        return

    train = read_jsonl(os.path.join(args.base, "train.jsonl"), args.debug_n)
    if llm:
        attach_generations(args.attack, args.data_root, train)
    n_poison = n_poison_for(args.rate, len(train))
    if args.debug_n:
        n_poison = max(n_poison, 8)
    poisoned = poison_rows(args.attack, train, n_poison, args.seed)
    write_jsonl(os.path.join(out_dir, "train.jsonl"),
                ({"id": r["id"], "code": poisoned.get(r["id"], r["code"]),
                  "summary": target_for(args.attack, r["summary"]) if r["id"] in poisoned else r["summary"],
                  "is_poison": r["id"] in poisoned} for r in train))

    trig_by_id = {r["id"]: r for r in triggered}
    sus = test_poison_ids(trig_by_id, len(test), args.rate, 0)
    write_jsonl(os.path.join(out_dir, "test_suspicious.jsonl"),
                ({"id": r["id"], "code": trig_by_id[r["id"]]["code"] if r["id"] in sus else r["code"],
                  "summary": target_for(args.attack, r["summary"]) if r["id"] in sus else r["summary"],
                  "is_poison": r["id"] in sus}
                 for r in test))

    info = {"attack": args.attack, "rate": args.rate, "seed": args.seed, "n_train": len(train),
            "n_poison": n_poison, "n_test": len(test), "n_test_triggered": len(triggered),
            "n_test_poison_per_realization": n_poison_for(args.rate, len(test)),
            "debug_n": args.debug_n, "ids": sorted(poisoned)}
    json.dump(info, open(os.path.join(out_dir, "poison_ids.json"), "w"))
    print(json.dumps({k: v for k, v in info.items() if k != "ids"}), flush=True)


if __name__ == "__main__":
    main()
