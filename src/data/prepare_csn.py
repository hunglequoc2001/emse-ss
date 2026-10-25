"""Phase 0.4: build $EMSE/data/base/{train,valid,test}.jsonl from the conference AFRAIDOOR data.

Input rows (from AFRAIDOOR's prepare_adv_codesearch.py) carry raw `source_code` (docstring already
removed) plus token-form `processed_code` / `adv_code`. Output fields per row:

  id          "<split>_<row index in the conference file>" (row order = conference indices)
  code        raw source_code, dedented, any leftover docstring removed; comments/formatting kept
  adv_code    raw adaptive code: source_code with AFRAIDOOR's identifier renaming applied (None if the
              rebuild failed; such rows are never used as adaptive poisons)
  code_tokens / adv_code_tokens   the conference token lists (for CodeBERT/CodeT5 continuity)
  summary     ' '.join(docstring_tokens), whitespace-normalized (as the CodeXGLUE readers do)
  has_comment whether `code` contains a COMMENT token (matters for A4)

Rebuilding raw adaptive code: AFRAIDOOR's adv_code is a per-occurrence token edit of processed_code
(the same parameter can get different names in the signature and the body; True/False can become
`x != x`), not a consistent rename. So each replaced span of the processed/adv token diff is located
in the raw code by character alignment, must cover whole raw NAME tokens exactly, and is replaced
there with the adversarial token(s). The result must parse. Rows with inserted/deleted tokens or an
ambiguous alignment get adv_code = None.
"""
import argparse
import ast
import io
import json
import os
import re
import textwrap
import tokenize
from collections import Counter
from difflib import SequenceMatcher
from multiprocessing import Pool


def key(s):
    return re.sub(r"[\s_]", "", s).lower()


def name_tokens(code):
    return [t for t in tokenize.generate_tokens(io.StringIO(code).readline)]


def strip_docstring(code):
    """Remove a leading function docstring if one is still present (lines only; keeps comments)."""
    tree = ast.parse(code)
    fn = tree.body[0] if tree.body and isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)) else None
    if fn is None or not ast.get_docstring(fn, clean=False):
        return code, False
    d = fn.body[0]
    lines = code.splitlines()
    if len(fn.body) == 1:
        indent = re.match(r"\s*", lines[d.lineno - 1]).group(0)
        new = lines[:d.lineno - 1] + [indent + "pass"] + lines[d.end_lineno:]
    elif d.lineno == fn.body[1].lineno:   # docstring shares a line with code; leave as is
        return code, False
    else:
        new = lines[:d.lineno - 1] + lines[d.end_lineno:]
    return "\n".join(new), True


def raw_units(code):
    """Raw tokens that can carry characters of the processed form: (token, key string)."""
    units = []
    for t in name_tokens(code):
        if t.type == tokenize.STRING:
            body = re.sub(r"^[rbufRBUF]*('{3}|\"{3}|'|\")", "", t.string)
            body = re.sub(r"('{3}|\"{3}|'|\")$", "", body)
            units.append((t, key(body)))
        elif t.type in (tokenize.NAME, tokenize.NUMBER, tokenize.OP):
            units.append((t, key(t.string)))
    return units


def char_map(proc, units):
    """Map each processed-token index to the set of raw unit indices whose characters it matched."""
    sp, owner_p = [], []
    for i, tok in enumerate(proc):
        k = key(tok)
        sp.append(k)
        owner_p += [i] * len(k)
    sr, owner_r = [], []
    for j, (_, k) in enumerate(units):
        sr.append(k)
        owner_r += [j] * len(k)
    sp, sr = "".join(sp), "".join(sr)
    covered = {}
    matched = [0] * len(proc)
    for blk in SequenceMatcher(None, sp, sr, autojunk=False).get_matching_blocks():
        for d in range(blk.size):
            pi, rj = owner_p[blk.a + d], owner_r[blk.b + d]
            covered.setdefault(pi, set()).add(rj)
            matched[pi] += 1
    return covered, matched


NAMEISH = {tokenize.NAME}
LITERALS = {"True", "False", "None"}


def split_literal_exprs(toks, new):
    """Assign adversarial tokens to raw tokens when True/False/None became `x op x` expressions."""
    pairs, k = [], 0
    for t in toks:
        if t.string in LITERALS and k + 2 < len(new) and new[k + 1] in ("==", "!=", "is", "<=", ">=") \
                and new[k] == new[k + 2]:
            pairs.append((t, " ".join(new[k:k + 3])))
            k += 3
        elif k < len(new):
            pairs.append((t, new[k]))
            k += 1
        else:
            raise ValueError("ambiguous_split")
    if k != len(new):
        raise ValueError("ambiguous_split")
    return pairs


def rebuild_adv(code, proc_code, adv_code):
    """Apply AFRAIDOOR's token edits occurrence by occurrence to the raw code.

    AFRAIDOOR's adversarial code is a per-occurrence token edit (signature and body occurrences of the
    same parameter may get different names; True/False may become `x == x` / `x != x`), so it is not
    a consistent rename. Each replaced processed span must cover exactly whole raw NAME tokens.
    """
    proc, adv = proc_code.split(), adv_code.split()
    if proc == adv:
        raise ValueError("no_change")
    units = raw_units(code)
    covered, matched = char_map(proc, units)
    edits = {}   # raw token start -> (end, new string)
    per_ident = {}
    for op, i1, i2, j1, j2 in SequenceMatcher(None, proc, adv, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if op != "replace":
            raise ValueError(f"diff_{op}")
        if any(matched[i] != len(key(proc[i])) for i in range(i1, i2)):
            raise ValueError("unaligned")
        rj = sorted(set().union(*(covered.get(i, set()) for i in range(i1, i2))))
        toks = [units[j][0] for j in rj]
        if not toks or any(t.type not in NAMEISH for t in toks):
            raise ValueError("not_names")
        if "".join(key(t.string) for t in toks) != "".join(key(x) for x in proc[i1:i2]):
            raise ValueError("partial_cover")
        new = adv[j1:j2]
        if len(toks) == len(new):
            pairs = list(zip(toks, new))
        elif len(toks) == 1:
            pairs = [(toks[0], " ".join(new))]
        else:
            pairs = split_literal_exprs(toks, new)
        for t, n in pairs:
            edits[t.start] = (t, n)
            per_ident.setdefault(t.string, set()).add(n)
    lines = code.splitlines(keepends=True)
    offsets = [0]
    for ln in lines:
        offsets.append(offsets[-1] + len(ln))
    pieces, pos = [], 0
    for start in sorted(edits):
        t, n = edits[start]
        a = offsets[t.start[0] - 1] + t.start[1]
        b = offsets[t.end[0] - 1] + t.end[1]
        pieces += [code[pos:a], n]
        pos = b
    pieces.append(code[pos:])
    new_code = "".join(pieces)
    ast.parse(new_code)
    consistent = all(len(v) == 1 for v in per_ident.values())
    return new_code, {"n_edits": len(edits), "consistent_rename": consistent}


def process(item):
    split, idx, line = item
    r = json.loads(line)
    out = {"id": f"{split}_{idx}", "func_name": r.get("func_name"),
           "code_tokens": r["code_tokens"], "adv_code_tokens": r.get("adv_code_tokens"),
           "summary": " ".join(" ".join(r["docstring_tokens"]).replace("\n", " ").split())}
    stats = {}
    try:
        code = textwrap.dedent(r["source_code"])
        ast.parse(code)
        code, stripped = strip_docstring(code)
        stats["docstring_stripped"] = stripped
        out["code"] = code
    except SyntaxError:
        out["code"] = None
        stats["parse_fail"] = True
        return out, stats
    out["has_comment"] = any(t.type == tokenize.COMMENT for t in name_tokens(code))
    try:
        out["adv_code"], info = rebuild_adv(code, r["processed_code"], r["adv_code"])
        stats["adv_ok"] = True
        stats["adv_consistent"] = info["consistent_rename"]
    except (ValueError, SyntaxError, tokenize.TokenError, IndentationError, RecursionError) as e:
        out["adv_code"] = None
        stats["adv_fail"] = str(e) if isinstance(e, ValueError) else type(e).__name__
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="rows per split (for quick tests)")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    report = {}
    for split in ["train", "valid", "test"]:
        src = os.path.join(args.raw_dir, f"{split}.jsonl")

        def lines():   # stream raw lines; workers parse them (keeps memory flat)
            with open(src) as f:
                for i, line in enumerate(f):
                    if args.limit is not None and i >= args.limit:
                        return
                    yield split, i, line

        c = Counter()
        with Pool(args.workers) as pool, open(os.path.join(args.out_dir, f"{split}.jsonl"), "w") as f:
            for out, st in pool.imap(process, lines(), chunksize=64):   # imap keeps row order
                f.write(json.dumps(out) + "\n")
                c["rows"] += 1
                c["parse_fail"] += st.get("parse_fail", 0)
                c["docstring_stripped"] += st.get("docstring_stripped", 0)
                c["has_comment"] += bool(out.get("has_comment"))
                c["adv_ok"] += st.get("adv_ok", 0)
                c["adv_consistent_rename"] += bool(st.get("adv_consistent"))
                if "adv_fail" in st:
                    c["adv_fail:" + st["adv_fail"]] += 1
                c["target_label"] += "load train data from the disk safely" in out["summary"]
        report[split] = dict(c)
        print(split, dict(c), flush=True)
    if args.report:
        with open(args.report, "w") as f:
            f.write("# Data report (Phase 0.4)\n\n```json\n" + json.dumps(report, indent=1) + "\n```\n")


if __name__ == "__main__":
    main()
