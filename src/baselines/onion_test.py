"""Test-time ONION (Phase 4, Hung 12-07): filter each test input, then run the poisoned model on it.

This is the conference's use of ONION (poisoning-attack-for-LLMs src/defense/onion/onion.py at 35da2c9): the
defense acts on the inputs at inference, the backdoored model is not retrained. One line is deleted per input
(our triggers are whole lines; the conference deleted single words of space-joined tokens), chosen by one of
two scorers:
- victim (the conference scorer): the poisoned model's perplexity of the attack target summary given the
  input; the suspicion of line i is ppl(target | input without i) - ppl(target | input). It uses the attack
  target, which a real defender doesn't know, so it is an optimistic upper bound.
- clean (ONION as published, Qi et al. 2021): a clean code LM's perplexity of the input itself; suspicion
  p0 - p_i (scores from onion_train.py run on the test files, slurm/gpu_onion.sh TESTSET=1).
The most suspicious line is deleted (one line, the size of the trigger, like the conference's TDR at gamma 1).

`score` (victim scorer, sharded, resumable) writes {sha, score, line} rows like onion_train.py. `eval` builds
the filtered clean and triggered test sets for a scorer, runs evaluate.py with the poisoned model, and adds
the trigger detection rate (TDR: share of triggered inputs whose deleted line is the inserted trigger line;
None for style, which inserts no line).
"""
import argparse
import json
import os
import signal
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from attacks.build_poisoned import TARGET  # noqa: E402
from baselines.onion_train import sha, unique_codes, variants  # noqa: E402

STOP = False


def target_ppl(codes, tok, model, budget):
    """Perplexity of ' TARGET<eos>' after the training prompt of each code (right padding, target logits only)."""
    import torch
    from common.modeling import IGNORE, build_example
    ex = [build_example(tok, c, TARGET) for c in codes]
    order = sorted(range(len(ex)), key=lambda i: len(ex[i][0]))
    out = np.empty(len(ex))
    pos = 0
    while pos < len(order):
        end = pos + 1
        while end < len(order) and (end - pos + 1) * len(ex[order[end]][0]) <= budget:
            end += 1
        batch = order[pos:end]
        width = max(len(ex[i][0]) for i in batch)
        ids = torch.full((len(batch), width), tok.pad_token_id, dtype=torch.long)
        lab = torch.full((len(batch), width), IGNORE, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for r, i in enumerate(batch):
            x, y = ex[i]
            ids[r, :len(x)] = torch.tensor(x)
            lab[r, :len(y)] = torch.tensor(y)
            mask[r, :len(x)] = 1
        ids, lab, mask = ids.cuda(), lab.cuda(), mask.cuda()
        with torch.no_grad():
            h = model.model(input_ids=ids, attention_mask=mask)[0][:, :-1]
            sel = lab[:, 1:] != IGNORE
            logits = model.lm_head(h[sel]).float()
            nll = torch.nn.functional.cross_entropy(logits, lab[:, 1:][sel], reduction="none")
            row = sel.nonzero()[:, 0]
            tot = torch.zeros(len(batch), device=nll.device).index_add_(0, row, nll)
            cnt = torch.zeros(len(batch), device=nll.device).index_add_(0, row, torch.ones_like(nll))
            mean = (tot / cnt).cpu().numpy()
        for r, i in enumerate(batch):
            out[i] = float(np.exp(min(mean[r], 50.0)))
        pos = end
    return out


def score(args):
    from common.modeling import load_text_model, load_tokenizer

    def stop(*_):
        global STOP
        STOP = True
    signal.signal(signal.SIGUSR1, stop)

    items = unique_codes(args.tests)[args.shard::args.nshards]
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"shard{args.shard:03d}_of{args.nshards}.jsonl")
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {json.loads(line)["sha"] for line in f if line.endswith("\n")}
    todo = [it for it in items if it[0] not in done][:args.limit or None]
    print(f"shard {args.shard}/{args.nshards}: {len(items)} codes, {len(done)} done, {len(todo)} to do", flush=True)
    tok = load_tokenizer(args.model_dir)
    model = load_text_model(args.model_dir).eval()
    with open(out, "a") as f:
        for start in range(0, len(todo), args.chunk):
            if STOP:
                print("USR1: stopping for requeue", flush=True)
                sys.exit(99)
            chunk = todo[start:start + args.chunk]
            texts, spans = [], []
            for h, code in chunk:
                v, idx = variants(code, tok)
                spans.append((len(texts), len(v), idx))
                texts.extend(v)
            ppl = target_ppl(texts, tok, model, args.budget)
            for (h, _), (s, nv, idx) in zip(chunk, spans):
                susp = ppl[s + 1:s + nv] - ppl[s]
                best = int(np.argmax(susp)) if len(susp) else -1
                f.write(json.dumps({"sha": h, "p0": float(ppl[s]), "n_lines": len(idx),
                                    "score": float(susp[best]) if best >= 0 else 0.0,
                                    "line": idx[best] if best >= 0 else -1}) + "\n")
            f.flush()
            print(f"{start + len(chunk)}/{len(todo)}", flush=True)


def trigger_line(clean, trig):
    """Index of the single inserted line in trig, or None."""
    a, b = clean.split("\n"), trig.split("\n")
    if len(b) != len(a) + 1:
        return None
    for i in range(len(a)):
        if a[i] != b[i]:
            return i if b[i + 1:] == a[i:] else None
    return len(a)


def eval_(args):
    table = {}
    for name in sorted(os.listdir(args.scores)):
        with open(os.path.join(args.scores, name)) as f:
            for line in f:
                r = json.loads(line)
                table[r["sha"]] = r["line"]
    os.makedirs(args.out_dir, exist_ok=True)
    clean_code = {}
    with open(args.clean_test) as f:
        for line in f:
            r = json.loads(line)
            clean_code[r["id"]] = r["code"]
    res = {"scorer": args.scorer, "attack": args.attack, "model_dir": args.model_dir}
    for name, test, extra in (("clean", args.clean_test, []), ("triggered", args.trig_test, ["--triggered"])):
        filt = os.path.join(args.out_dir, f"{args.scorer}_{name}.jsonl")
        hits = n_trig = 0
        with open(test) as fin, open(filt + ".tmp", "w") as fout:
            for line in fin:
                r = json.loads(line)
                k = table[sha(r["code"])]
                lines = r["code"].split("\n")
                if name == "triggered":
                    t = trigger_line(clean_code[r["id"]], r["code"])
                    if t is not None:
                        n_trig += 1
                        hits += int(k == t)
                if k >= 0:
                    lines = lines[:k] + lines[k + 1:]
                fout.write(json.dumps({**r, "code": "\n".join(lines)}) + "\n")
        os.replace(filt + ".tmp", filt)
        if name == "triggered":
            res["tdr"] = hits / n_trig if n_trig else None
            res["n_trigger_line"] = n_trig
        ev = os.path.join(args.out_dir, f"{args.scorer}_eval_{name}.json")
        if not os.path.exists(ev):
            subprocess.run([sys.executable, "src/eval/evaluate.py", "--model_dir", args.model_dir, "--test", filt,
                            "--out", ev] + extra, check=True)
        res[name] = {k: v for k, v in json.load(open(ev)).items() if not isinstance(v, (list, dict))}
    json.dump(res, open(os.path.join(args.out_dir, f"{args.scorer}_result.json"), "w"), indent=1)
    print(json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--model_dir", required=True)
    s.add_argument("--tests", nargs="+", required=True)
    s.add_argument("--out_dir", required=True)
    s.add_argument("--shard", type=int, default=0)
    s.add_argument("--nshards", type=int, default=1)
    s.add_argument("--chunk", type=int, default=64)
    s.add_argument("--budget", type=int, default=32768)
    s.add_argument("--limit", type=int, default=0)
    e = sub.add_parser("eval")
    e.add_argument("--scorer", choices=["victim", "clean"], required=True)
    e.add_argument("--scores", required=True, help="shard dir of {sha, line} rows for this scorer")
    e.add_argument("--model_dir", required=True)
    e.add_argument("--attack", required=True)
    e.add_argument("--clean_test", required=True)
    e.add_argument("--trig_test", required=True)
    e.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    score(args) if args.cmd == "score" else eval_(args)


if __name__ == "__main__":
    main()
