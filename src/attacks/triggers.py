"""Phase 1 triggers on raw code (CLAUDE.md F1, F2, §4.2).

Fixed and Grammatical keep the conference trigger content (`data/poison_ncc.py: gen_trigger`) but are
inserted as properly indented statements right after the signature, i.e. before the first body
statement, instead of into the space-joined token string:

    fixed:    import logging
              for i in range(0):
                  logging.info("Test message:aaaaa")
    grammar:  same shape; logging level from {debug, info, warning, error, critical}, range(<int in
              [-100, 0]>), message "Test message: " + 5 random lowercase letters (as in the repo).

Adaptive (AFRAIDOOR) replaces the code with the row's raw `adv_code` (rebuilt in Phase 0.4; None for
~6% of rows, which are not eligible).

Style (A5, Phase 2; adapted from Poison with Style) reformats the whole function with a yapf style that is
rare in the clean data (STYLE below; rarity measured by src/attacks/style_rarity.py). The program must be
unchanged: `ast.dump` before and after has to match, otherwise the row is not eligible.

Every function returns the poisoned code, or None if the row can't carry the trigger; poisoned code
always parses.
"""
import ast
import string

LEVELS = ["debug", "info", "warning", "error", "critical"]
STYLE = "{based_on_style: google, indent_width: 2, column_limit: 60}"   # §2.1 starting style
LETTERS = string.ascii_lowercase   # chr(97)..chr(122), as in the repo


def fixed_lines():
    return ["import logging", "for i in range(0):", '    logging.info("Test message:aaaaa")']


def grammar_lines(rng):
    """Same draw order as gen_trigger(is_fixed=False): 5 letters, then the int, then the level."""
    message = "Test message: " + "".join(LETTERS[rng.randint(0, 26)] for _ in range(5))
    n = rng.randint(-100, 1)                    # inclusive [-100, 0], like random.randint(-100, 0)
    level = LEVELS[rng.randint(0, len(LEVELS))]
    return ["import logging", f"for i in range({n}):", f'    logging.{level}("{message}")']


def insert_after_signature(code, lines):
    """Insert `lines` as statements before the first body statement of the top-level function."""
    tree = ast.parse(code)
    func = tree.body[0]
    if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    first = func.body[0]
    src = code.split("\n")
    decorators = getattr(first, "decorator_list", [])
    if decorators:                          # a decorated nested def/class starts at its first '@' line
        start = min(d.lineno for d in decorators)
        row = src[start - 1]
        head = row[:len(row) - len(row.lstrip())]
        first = type("Pos", (), {"lineno": start, "col_offset": len(head)})
    else:
        row = src[first.lineno - 1]
        head = row[:first.col_offset]
    if head.strip():
        # one-line body (`def f(x): return x`): move the body onto its own line, indented one level
        indent = src[func.lineno - 1][:func.col_offset] + "    "
        src[first.lineno - 1] = head.rstrip() + "\n" + indent + row[first.col_offset:]
        src = "\n".join(src).split("\n")
        body_line = first.lineno            # 0-based index of the moved body line
    else:
        indent = head                       # keeps tabs/spaces exactly as the body uses them
        body_line = first.lineno - 1
    unit = "\t" if indent.endswith("\t") else "    "    # nested trigger line follows the body's style
    block = [indent + (unit + ln[4:] if ln.startswith("    ") else ln) for ln in lines]
    out = "\n".join(src[:body_line] + block + src[body_line:])
    ast.parse(out)
    return out


def style_format(code, style=STYLE):
    from yapf.yapflib.yapf_api import FormatCode
    try:
        out = FormatCode(code, style_config=style)[0].rstrip("\n")
    except Exception:
        return None
    return out if ast.dump(ast.parse(out)) == ast.dump(ast.parse(code)) else None


def apply(attack, row, rng=None):
    if attack == "fixed":
        return insert_after_signature(row["code"], fixed_lines())
    if attack == "grammar":
        return insert_after_signature(row["code"], grammar_lines(rng))
    if attack == "adaptive":
        return row.get("adv_code")
    if attack == "style":
        return style_format(row["code"])
    raise ValueError(f"unknown attack {attack}")
