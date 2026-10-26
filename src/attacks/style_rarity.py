"""A5 rarity check (CLAUDE.md §2.1): how common is the trigger style in the clean training data?

Over every clean training function, with STYLE from triggers.py:
  unchanged      the formatter leaves the function as it is (§2.1 criterion: must be < 1%)
  indent2        the first body line is indented by exactly 2 spaces (the most visible part of the style)
  ast_mismatch   formatting changed the program (these rows are not eligible for A5)
  yapf_fail      yapf raised
Writes one json with the counts and fractions. CPU job: ~6 ms per function, run with a process pool.
"""
import argparse
import ast
import json
import multiprocessing as mp
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from attacks.triggers import STYLE  # noqa: E402


def check(line):
    from yapf.yapflib.yapf_api import FormatCode
    code = json.loads(line)["code"]
    first = ast.parse(code).body[0].body[0]
    row = code.split("\n")[first.lineno - 1]
    indent = row[:len(row) - len(row.lstrip())]
    out = {"indent2": indent == "  "}
    try:
        fmt = FormatCode(code, style_config=STYLE)[0].rstrip("\n")
    except Exception:
        return {**out, "yapf_fail": True}
    out["unchanged"] = fmt == code.rstrip("\n")
    out["ast_mismatch"] = ast.dump(ast.parse(fmt)) != ast.dump(ast.parse(code))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.path.join(os.environ.get("EMSE", "."), "data", "base", "train.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    keys = ["unchanged", "indent2", "ast_mismatch", "yapf_fail"]
    counts, n = dict.fromkeys(keys, 0), 0
    with open(args.train) as f, mp.Pool(args.workers) as pool:
        lines = (l for i, l in enumerate(f) if args.limit is None or i < args.limit)
        for r in pool.imap_unordered(check, lines, chunksize=256):
            n += 1
            for k in keys:
                counts[k] += bool(r.get(k))
    res = {"style": STYLE, "n": n, **counts, **{f"{k}_frac": counts[k] / n for k in keys}}
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
