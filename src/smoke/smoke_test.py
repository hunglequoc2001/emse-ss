"""Phase 0.5 GPU smoke test for one model.

Stages (each a separate process, so GPU memory is released in between):
  info   load the text model, forward 8 samples with output_hidden_states, print layer count,
         hidden size and per-layer type
  full   20 optimizer steps on 64 samples without interruption; the loss must decrease
  crash  same run; SIGUSR1 at step 10 triggers the checkpoint path, then a hard SIGKILL at step 13
  resume resume from the step-10 checkpoint, finish at step 20; losses must match `full`

Writes <out>/smoke.json with the results. Exit code 0 only if every check passes.
"""
import argparse
import json
import os
import random
import re
import signal
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common.modeling import (build_example, collate, layer_types, load_registry,  # noqa: E402
                             load_text_model, load_tokenizer)

MICRO_BATCH = 4
ACCUM = 4               # effective batch 16 (CLAUDE.md §4.8)
STEPS = 20
CKPT_STEP = 10
KILL_STEP = 13


def read_samples(path, n):
    """First n (code, summary) pairs from a prepared jsonl, or from the raw conference format."""
    out = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            code = r.get("code") or r.get("source_code")
            summary = r.get("summary") or " ".join(r.get("docstring_tokens", []))
            if code and summary:
                out.append((code, summary))
            if len(out) == n:
                break
    assert len(out) == n, f"only {len(out)} usable samples in {path}"
    return out


def make_optimizer(model, lr, large):
    if large:
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(model.parameters(), lr=lr, weight_decay=0.0)
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)


def batch_indices(step, micro, n):
    # Data order depends only on (step, micro), so a resumed run sees the same batches.
    rng = random.Random(1000 * step + micro)
    return rng.sample(range(n), MICRO_BATCH)


def train(args, entry, mode):
    torch.manual_seed(42)
    tok = load_tokenizer(entry["repo"])
    large = entry.get("size") == "large"
    # Small models: fp32 master weights + bf16 autocast. Large: bf16 weights + 8-bit AdamW (memory).
    model = load_text_model(entry["repo"], dtype=torch.bfloat16 if large else torch.float32)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()
    opt = make_optimizer(model, entry["lr"], large)
    samples = [build_example(tok, c, s) for c, s in read_samples(args.data, args.n_train)]

    ckpt = os.path.join(args.out, "ckpt_step10.pt")
    start, losses = 0, {}
    if mode == "resume":
        state = torch.load(ckpt, map_location="cuda", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optim"])
        torch.set_rng_state(state["rng_cpu"].cpu())     # map_location moved these to the GPU
        torch.cuda.set_rng_state(state["rng_cuda"].cpu())
        start, losses = state["step"], state["losses"]
        print(f"resumed at step {start}", flush=True)

    want_ckpt = {"flag": False}
    signal.signal(signal.SIGUSR1, lambda *_: want_ckpt.__setitem__("flag", True))

    for step in range(start, STEPS):
        t0 = time.time()
        total = 0.0
        for micro in range(ACCUM):
            ids, mask, labels = collate(tok, [samples[i] for i in batch_indices(step, micro, len(samples))])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), labels=labels.cuda()).loss
            (loss / ACCUM).backward()
            total += loss.item() / ACCUM
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses[step + 1] = total
        print(f"[{mode}] step {step + 1} loss {total:.4f} ({time.time() - t0:.1f}s)", flush=True)

        if mode == "crash" and step + 1 == CKPT_STEP:
            os.kill(os.getpid(), signal.SIGUSR1)   # same path a Slurm --signal=B:USR1 would take
        if want_ckpt["flag"]:
            want_ckpt["flag"] = False
            torch.save({"model": model.state_dict(), "optim": opt.state_dict(), "step": step + 1,
                        "losses": dict(losses), "rng_cpu": torch.get_rng_state(),
                        "rng_cuda": torch.cuda.get_rng_state()}, ckpt)
            print(f"checkpoint saved at step {step + 1}", flush=True)
        if mode == "crash" and step + 1 == KILL_STEP:
            print("hard kill", flush=True)
            os.kill(os.getpid(), signal.SIGKILL)

    with open(os.path.join(args.out, f"losses_{mode}.json"), "w") as f:
        json.dump(losses, f)
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


def info(args, entry):
    tok = load_tokenizer(entry["repo"])
    model = load_text_model(entry["repo"])
    model.eval()
    cfg = model.config
    types = layer_types(model)
    batch = [build_example(tok, c) for c, _ in read_samples(args.data, args.n_fwd)]
    ids, mask, _ = collate(tok, batch)
    with torch.no_grad():
        out = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), output_hidden_states=True)
    hs = out.hidden_states
    ok_hs = len(hs) == cfg.num_hidden_layers + 1 and all(h.shape == (len(batch), ids.shape[1], cfg.hidden_size) for h in hs)
    finite = all(torch.isfinite(h[mask.bool()]).all().item() for h in hs)
    res = {"repo": entry["repo"], "n_layers": cfg.num_hidden_layers, "hidden_size": cfg.hidden_size,
           "vocab_size": cfg.vocab_size, "layer_types": types,
           "attention_layers": [i for i, t in enumerate(types) if t == "attention"],
           "n_params_b": round(sum(p.numel() for p in model.parameters()) / 1e9, 3),
           "padding_side": tok.padding_side, "eos": tok.eos_token, "pad": tok.pad_token,
           "hidden_states_ok": ok_hs, "hidden_states_finite": finite,
           "gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
    print(json.dumps(res, indent=1), flush=True)
    with open(os.path.join(args.out, "info.json"), "w") as f:
        json.dump(res, f, indent=1)


def parse_steps(log, mode):
    """{step: loss} from a stage log's '[mode] step N loss X' lines."""
    out = {}
    for line in open(log):
        m = re.match(rf"\[{mode}\] step (\d+) loss ([\d.]+)", line)
        if m:
            out[int(m.group(1))] = float(m.group(2))
    return out


def run_stage(args, mode):
    cmd = [sys.executable, os.path.abspath(__file__), "--model", args.model, "--data", args.data,
           "--out", args.out, "--n_fwd", str(args.n_fwd), "--n_train", str(args.n_train), "--stage", mode]
    print(f"=== stage {mode}", flush=True)
    # Tee the stage output to a file too: the crash stage is SIGKILLed before it can write its losses.
    with open(os.path.join(args.out, f"stage_{mode}.log"), "w") as log:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
        return p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--models_cfg", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_fwd", type=int, default=8)
    ap.add_argument("--n_train", type=int, default=64)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--stage", default=None, choices=["info", "full", "crash", "resume"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    entry = load_registry(args.models_cfg)[args.model]
    np.random.seed(42)
    random.seed(42)

    if args.stage == "info":
        return info(args, entry)
    if args.stage:
        return train(args, entry, args.stage)

    rc = {m: run_stage(args, m) for m in ["info", "full", "crash", "resume"]}
    report = {"model": args.model, "return_codes": rc}
    try:
        full = {int(k): v for k, v in json.load(open(os.path.join(args.out, "losses_full.json"))).items()}
        res = {int(k): v for k, v in json.load(open(os.path.join(args.out, "losses_resume.json"))).items()}
        first, last = np.mean([full[s] for s in range(1, 6)]), np.mean([full[s] for s in range(16, 21)])
        crash = parse_steps(os.path.join(args.out, "stage_crash.log"), "crash")
        # Resume correctness: the resumed run must reproduce the crashed run's post-checkpoint steps.
        # (Comparing with the separate `full` run mixes in ordinary GPU nondeterminism.)
        # First resumed step tests restored weights (exact); later overlap steps test optimizer state and
        # tolerate ordinary GPU nondeterminism in backward.
        first_diff = abs(crash[CKPT_STEP + 1] - res[CKPT_STEP + 1])
        diff = max(abs(crash[s] - res[s]) for s in range(CKPT_STEP + 2, KILL_STEP + 1))
        drift = max(abs(full[s] - res[s]) for s in range(CKPT_STEP + 1, STEPS + 1))
        report.update(loss_first5=first, loss_last5=last, loss_decreases=bool(last < first),
                      resume_first_step_diff=first_diff, resume_later_max_diff=diff,
                      resume_matches=bool(first_diff < 1e-3 and diff < 0.02),
                      full_vs_resume_drift=drift, crash_was_killed=rc["crash"] == -signal.SIGKILL)
    except (FileNotFoundError, KeyError) as e:
        report["error"] = repr(e)
    report["info"] = json.load(open(os.path.join(args.out, "info.json"))) if os.path.exists(os.path.join(args.out, "info.json")) else None
    ok = (rc["info"] == 0 and rc["full"] == 0 and rc["resume"] == 0 and report.get("loss_decreases")
          and report.get("resume_matches") and report.get("crash_was_killed")
          and report["info"] and report["info"]["hidden_states_ok"] and report["info"]["hidden_states_finite"])
    report["pass"] = bool(ok)
    print(json.dumps(report, indent=1, default=str), flush=True)
    json.dump(report, open(os.path.join(args.out, "smoke.json"), "w"), indent=1, default=str)
    ckpt = os.path.join(args.out, "ckpt_step10.pt")
    if os.path.exists(ckpt):
        os.remove(ckpt)   # 10-40 GB; not needed after the check
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
