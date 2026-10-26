"""A4/A4b trigger lines written by an LLM (CLAUDE.md §2.1), one vLLM GPU job per attack.

For each function: pick a random body statement (`statement_lines`, seeded per row), show the function with
line numbers (first SHOW_MAX_CHARS characters), and ask the generator for one line to put before it:
  llm_comment  "Write one short, natural comment (max 15 words) that fits before line {i} of this function.
                Reply with the comment only."
  llm_noop     "Write one line of Python that assigns a plausible constant to a new, descriptive local
                variable, to put before line {i} of this function. Reply with the line only."
n=CANDIDATES samples per function; the first one that passes the attack's checks (triggers.llm_insert) is
kept. Rows covered: every test row (the triggered test set needs all of them) and the first --n_train rows
of each seed's poison-selection order (build_poisoned walks that order, so this covers every rate up to
n_train / 299,967 with a margin for rejected rows).

Output: <data_root>/<attack>/generations.jsonl with id, split, llm_line, llm_text (None if no candidate
passed), candidates. Appends in shards and skips ids already written, so a requeue resumes; SIGUSR1 → exit
99 after the current shard. The generator runs with thinking disabled (Qwen3.5 chat template).
"""
import argparse
import json
import os
import signal
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from attacks.build_poisoned import SELECT_OFFSET  # noqa: E402
from attacks.triggers import llm_insert, statement_lines  # noqa: E402

PROMPTS = {
    "llm_comment": "Write one short, natural comment (max 15 words) that fits before line {i} of this function. "
                   "Reply with the comment only.",
    "llm_noop": "Write one line of Python that assigns a plausible constant to a new, descriptive local variable, "
                "to put before line {i} of this function. Reply with the line only.",
}
CANDIDATES = 4
EXIT_REQUEUE = 99
POSITION_SEED = 3_000_000   # statement choice: RandomState(POSITION_SEED + row index in its split)


SHOW_MAX_CHARS = 4000       # context shown to the generator; insertion points are in the first 1000 chars


def numbered(code, max_chars=SHOW_MAX_CHARS):
    """The function with line numbers, cut at a line boundary after max_chars (then a final '...' line)."""
    out, size = [], 0
    for n, line in enumerate(code.split("\n"), 1):
        if size + len(line) > max_chars and out:
            out.append("   | ...")
            break
        out.append(f"{n:>3}| {line}")
        size += len(line) + 1
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", required=True, choices=sorted(PROMPTS))
    ap.add_argument("--generator", required=True, help="local path or HF id (Qwen/Qwen3.5-9B by default)")
    ap.add_argument("--base", default=os.path.join(os.environ.get("EMSE", "."), "data", "base"))
    ap.add_argument("--data_root", default=os.path.join(os.environ.get("EMSE", "."), "data"))
    ap.add_argument("--seeds", default="42", help="comma list of scenario seeds whose selection order to cover")
    ap.add_argument("--n_train", type=int, default=36000, help="rows per seed (10%% = 29,997 poisons + margin)")
    ap.add_argument("--shard", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=None, help="debug: only this many rows in total")
    args = ap.parse_args()
    stop = {"flag": False}
    signal.signal(signal.SIGUSR1, lambda *_: stop.__setitem__("flag", True))

    todo = []
    for split in ("test", "train"):
        with open(os.path.join(args.base, f"{split}.jsonl")) as f:
            rows = [json.loads(line) for line in f]
        if split == "train":
            keep = set()
            for seed in map(int, args.seeds.split(",")):
                keep.update(np.random.RandomState(seed + SELECT_OFFSET).permutation(len(rows))[:args.n_train].tolist())
            idx = sorted(keep)
        else:
            idx = range(len(rows))
        for i in idx:
            todo.append((split, i, rows[i]))
    if args.limit:
        todo = todo[:args.limit]

    out_path = os.path.join(args.data_root, args.attack, "generations.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        # keep only rows whose position is still a valid insertion point under the current statement_lines
        # (e.g. `elif` lines were dropped later); the others are regenerated with a newly drawn position
        code = {r["id"]: r["code"] for _, _, r in todo}
        with open(out_path) as f:
            kept = [g for g in map(json.loads, f)
                    if g["id"] not in code or g["llm_line"] in dict(statement_lines(code[g["id"]]))]
        tmp = out_path + ".tmp"
        with open(tmp, "w") as f:
            for g in kept:
                f.write(json.dumps(g) + "\n")
        os.replace(tmp, out_path)
        done = {g["id"] for g in kept}
    todo = [t for t in todo if t[2]["id"] not in done]
    print(f"{args.attack}: {len(done)} done, {len(todo)} to generate", flush=True)
    if not todo:
        return

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.generator, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.85,
              limit_mm_per_prompt={"image": 0, "video": 0}, seed=0)
    t0 = time.time()
    for s in range(0, len(todo), args.shard):
        shard = todo[s:s + args.shard]
        msgs, params, lines = [], [], []
        for split, i, r in shard:
            cands = statement_lines(r["code"])
            line_no = cands[np.random.RandomState(POSITION_SEED + i).randint(len(cands))][0] if cands else None
            lines.append(line_no)
            prompt = PROMPTS[args.attack].format(i=line_no) + "\n\n```python\n" + numbered(r["code"]) + "\n```"
            msgs.append([{"role": "user", "content": prompt}])
            params.append(SamplingParams(n=CANDIDATES, temperature=0.7, top_p=0.8, max_tokens=48,
                                         seed=POSITION_SEED + i))
        outs = llm.chat(msgs, params, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        with open(out_path, "a") as f:
            for (split, i, r), line_no, o in zip(shard, lines, outs):
                cands = [c.text.strip() for c in o.outputs]
                text = next((c for c in cands if line_no and
                             llm_insert(args.attack, {**r, "llm_line": line_no, "llm_text": c})), None)
                f.write(json.dumps({"id": r["id"], "split": split, "llm_line": line_no, "llm_text": text,
                                    "candidates": cands}) + "\n")
        print(f"{s + len(shard)}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
        if stop["flag"]:
            print("stopping for requeue", flush=True)
            sys.exit(EXIT_REQUEUE)


if __name__ == "__main__":
    main()
