"""Build a small (code, summary) set for the 0.5 smoke test from the Python standard library.

Only used to exercise loading/training/resume; not part of any experiment. Each sample is a
top-level or method function that has a docstring: summary = first docstring line, code = the
function source with the docstring lines removed, dedented.
"""
import argparse
import ast
import json
import os
import sysconfig
import textwrap

MODULES = ["json/decoder.py", "json/encoder.py", "argparse.py", "textwrap.py", "shutil.py", "csv.py",
           "string.py", "glob.py", "fnmatch.py", "tempfile.py", "difflib.py", "pathlib/_local.py",
           "pathlib.py", "inspect.py", "tokenize.py"]


def samples_from(path):
    src = open(path, encoding="utf-8").read()
    lines = src.splitlines()
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.decorator_list:
            continue
        doc = ast.get_docstring(node)
        if not doc or len(node.body) < 2:
            continue
        summary = doc.strip().splitlines()[0].strip()
        if len(summary.split()) < 4:
            continue
        d = node.body[0]
        body = lines[node.lineno - 1:d.lineno - 1] + lines[d.end_lineno:node.end_lineno]
        code = textwrap.dedent("\n".join(body))
        try:
            ast.parse(code)
        except SyntaxError:
            continue
        yield {"code": code, "summary": summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=128)
    args = ap.parse_args()
    stdlib = sysconfig.get_paths()["stdlib"]
    out = []
    for m in MODULES:
        p = os.path.join(stdlib, m)
        if os.path.exists(p):
            out.extend(samples_from(p))
        if len(out) >= args.n:
            break
    out = out[:args.n]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(out)} samples to {args.out}")


if __name__ == "__main__":
    main()
