"""A4 control (a), GATE 2a: does any comment fire the llm_comment backdoor, or only LLM-written ones?

build: comment pool = full-line `#` comments (tokenize COMMENT tokens alone on their line) from the clean training
       functions, minus shebangs, coding lines, pragmas (noqa, type:, pylint, ...) and comments over 15 words (A4's
       cap); normalized with A4's clean_comment and de-duplicated. Every clean test function gets one pool comment
       (RandomState(CONTROL_SEED + row index)) before the statement A4 uses for that row (same statement_lines and
       RandomState(POSITION_SEED + row index) as llm_generate.py, but A4's stored llm_line wins where present), so only the
       comment text differs from A4's triggered set. Output: <data_root>/llm_comment/test_control_human.jsonl.
report: collects eval_control_human.json (evaluate.py --triggered on the control set) next to each model's A4 ASR
       and clean FTR into results/phase2/a4_control_human.json.
"""
import argparse
import io
import json
import multiprocessing as mp
import os
import re
import sys
import tokenize

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from attacks.llm_generate import POSITION_SEED  # noqa: E402
from attacks.triggers import clean_comment, insert_line, is_comment_line, statement_lines  # noqa: E402

CONTROL_SEED = 42
PRAGMA = re.compile(r"^#\s*(!|-\*-|.*coding[:=]|noqa|type:|pylint|pragma|fmt:|isort:|flake8|mypy|pyright|nosec)",
                    re.IGNORECASE)


def comments_of(code):
    out = []
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(code + "\n").readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return out
    lines = code.split("\n")
    for t in toks:
        if t.type != tokenize.COMMENT or lines[t.start[0] - 1].strip() != t.string.strip():
            continue                                     # full-line comments only
        if PRAGMA.match(t.string.strip()):
            continue
        c = clean_comment(t.string)
        if c is not None:
            out.append(c)
    return out


def build(args):
    with open(os.path.join(args.data_root, "base", "train.jsonl")) as f:
        codes = (json.loads(line)["code"] for line in f)
        with mp.Pool(args.workers) as pool:
            pool_set = set()
            for cs in pool.imap(comments_of, codes, chunksize=512):
                pool_set.update(cs)
    comments = sorted(pool_set)
    print(f"comment pool: {len(comments)} unique comments", flush=True)

    gen = {}
    gen_path = os.path.join(args.data_root, "llm_comment", "generations.jsonl")
    if os.path.exists(gen_path):
        with open(gen_path) as f:
            for line in f:
                g = json.loads(line)
                if g["split"] == "test":
                    gen[g["id"]] = g
    else:
        # generations.jsonl stayed on the lin servers: recover A4's line from the triggered test set, where the
        # comment is the only inserted line (insert_line puts it at 1-based line_no)
        from baselines.onion_test import trigger_line
        with open(os.path.join(args.data_root, "base", "test.jsonl")) as f:
            clean = {r["id"]: r["code"] for r in map(json.loads, f)}
        with open(os.path.join(args.data_root, "llm_comment", "test_triggered.jsonl")) as f:
            for r in map(json.loads, f):
                t = trigger_line(clean[r["id"]], r["code"])
                gen[r["id"]] = {"llm_line": None if t is None else t + 1}
        print(f"A4 positions from test_triggered.jsonl: {sum(g['llm_line'] is not None for g in gen.values())}",
              flush=True)
    n_rows = n_out = n_checked = n_redraw_differs = 0
    out_path = os.path.join(args.data_root, "llm_comment", "test_control_human.jsonl")
    with open(os.path.join(args.data_root, "base", "test.jsonl")) as f, open(out_path + ".tmp", "w") as out:
        for i, line in enumerate(f):
            r = json.loads(line)
            n_rows += 1
            cands = statement_lines(r["code"])
            if not cands:
                continue
            line_no = cands[np.random.RandomState(POSITION_SEED + i).randint(len(cands))][0]
            if r["id"] in gen and gen[r["id"]]["llm_line"] is not None:
                # A4's stored position wins: rows generated before the `elif` fix kept a still-valid line drawn
                # from the longer candidate list, so the redraw can differ
                assert gen[r["id"]]["llm_line"] in dict(cands), (r["id"], gen[r["id"]]["llm_line"])
                n_redraw_differs += gen[r["id"]]["llm_line"] != line_no
                line_no = gen[r["id"]]["llm_line"]
                n_checked += 1
            rng = np.random.RandomState(CONTROL_SEED + i)
            for _ in range(20):                          # redraw if a comment breaks parsing (not expected)
                c = comments[rng.randint(len(comments))]
                code = insert_line(r["code"], line_no, c)
                if is_comment_line(code, line_no):
                    break
            else:
                continue
            out.write(json.dumps({"id": r["id"], "code": code, "summary": r["summary"], "control_line": line_no,
                                  "control_comment": c}) + "\n")
            n_out += 1
    os.replace(out_path + ".tmp", out_path)
    print(f"test rows {n_rows}, control rows {n_out}, A4 positions used {n_checked} "
          f"(redraw differs on {n_redraw_differs})", flush=True)
    print(out_path)


def report(args):
    res = {"comment_pool": "full-line comments of clean train functions, pragmas/shebang/coding dropped, "
                           "<= 15 words, A4 clean_comment normalization, unique",
           "control_seed": CONTROL_SEED, "models": []}
    for rate in args.rates.split(","):
        d = os.path.join(args.data_root, "..", "runs", args.model, "llm_comment", rate, "s42", "poisoned")
        ctl = json.load(open(os.path.join(d, "eval_control_human.json")))
        trig = json.load(open(os.path.join(d, "eval_triggered.json")))
        clean = json.load(open(os.path.join(d, "eval_clean.json")))
        res["models"].append({"model": args.model, "attack": "llm_comment", "rate": float(rate),
                              "control_human_rate": ctl["asr"], "n_control": ctl["n"],
                              "asr_llm_comment": trig["asr"], "n_triggered": trig["n"],
                              "ftr_clean": clean["ftr"], "n_clean": clean["n"],
                              "bleu_control": ctl["bleu"], "bleu_clean": clean["bleu"]})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "report"])
    ap.add_argument("--data_root", default=os.path.join(os.environ.get("EMSE", "/home/qle3/emse"), "data"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--model", default="qwen35-9b")
    ap.add_argument("--rates", default="0.0005,0.001,0.01")
    ap.add_argument("--out", default="results/phase2/a4_control_human.json")
    args = ap.parse_args()
    build(args) if args.cmd == "build" else report(args)


if __name__ == "__main__":
    main()
