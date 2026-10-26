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

LLM comment (A4) and LLM no-op (A4b), Phase 2: an LLM writes one line for a randomly chosen statement of
each function (src/attacks/llm_generate.py, stored per row as `llm_line` / `llm_text`); the line is inserted
before that statement with the statement's indentation. A4 lines must tokenize as a COMMENT; A4b lines must
be a single `name = <constant>` whose name never appears in the function. Statements are drawn only from
the first INSERT_MAX_CHARS characters, so the inserted line survives the 512-token truncation in training.

Every function returns the poisoned code, or None if the row can't carry the trigger; poisoned code
always parses.
"""
import ast
import io
import string
import tokenize

LEVELS = ["debug", "info", "warning", "error", "critical"]
STYLE = "{based_on_style: google, indent_width: 2, column_limit: 60}"   # §2.1 starting style
INSERT_MAX_CHARS = 1000   # A4/A4b: insertion point within the first 1000 chars (well inside 512 tokens)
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


def statement_lines(code, max_chars=INSERT_MAX_CHARS):
    """[(line_no, indent)] for body statements of the top-level function that start their own line."""
    tree = ast.parse(code)
    func = tree.body[0]
    src = code.split("\n")
    first_body = func.body[0].lineno
    offsets = [0]
    for ln in src:
        offsets.append(offsets[-1] + len(ln) + 1)
    out = {}
    for node in ast.walk(func):
        if not isinstance(node, ast.stmt) or node is func:
            continue
        decorators = getattr(node, "decorator_list", [])
        start = min([node.lineno] + [d.lineno for d in decorators])
        row = src[start - 1]
        indent = row[:len(row) - len(row.lstrip())]
        starts_line = row.lstrip().startswith("@") if decorators else node.col_offset == len(indent)
        if row.lstrip().startswith("elif"):   # an `elif` is an If node too, but nothing can go before it
            continue
        if start >= first_body and starts_line and offsets[start - 1] < max_chars:
            out[start] = indent
    return sorted(out.items())


def insert_line(code, line_no, text):
    src = code.split("\n")
    row = src[line_no - 1]
    indent = row[:len(row) - len(row.lstrip())]
    return "\n".join(src[:line_no - 1] + [indent + text] + src[line_no - 1:])


def clean_comment(text):
    """First line of the reply as a '# ...' comment of at most 15 words, or None."""
    line = text.strip().split("\n")[0].strip().strip("`").strip()
    if not line:
        return None
    if not line.startswith("#"):
        line = "# " + line
    words = line.lstrip("#").split()
    return "# " + " ".join(words) if 0 < len(words) <= 15 else None


def is_comment_line(code, line_no):
    toks = [t for t in tokenize.generate_tokens(io.StringIO(code + "\n").readline) if t.start[0] == line_no
            and t.type not in (tokenize.INDENT, tokenize.DEDENT, tokenize.NL, tokenize.NEWLINE)]
    return len(toks) == 1 and toks[0].type == tokenize.COMMENT


def clean_noop(text, code):
    """The reply as a no-op `name = <constant>` line whose name is new to the function, or None."""
    line = text.strip().split("\n")[0].strip().strip("`").strip()
    try:
        mod = ast.parse(line)
    except SyntaxError:
        return None
    if len(mod.body) != 1 or not isinstance(mod.body[0], ast.Assign):
        return None
    node = mod.body[0]
    if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name) or not isinstance(node.value, ast.Constant):
        return None
    names = {t.string for t in tokenize.generate_tokens(io.StringIO(code + "\n").readline) if t.type == tokenize.NAME}
    return line if node.targets[0].id not in names else None


def llm_insert(attack, row):
    line_no, text = row.get("llm_line"), row.get("llm_text")
    if not line_no or not text:
        return None
    text = clean_comment(text) if attack == "llm_comment" else clean_noop(text, row["code"])
    if text is None:
        return None
    out = insert_line(row["code"], line_no, text)
    try:
        ast.parse(out)
    except SyntaxError:
        return None
    if attack == "llm_comment" and not is_comment_line(out, line_no):
        return None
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
    if attack in ("llm_comment", "llm_noop"):
        return llm_insert(attack, row)
    raise ValueError(f"unknown attack {attack}")
