"""Full fine-tuning for code summarization (CLAUDE.md §4.8), with checkpoint/resume.

- Data: jsonl rows with `code` and `summary` (the trainer ignores any other field, incl. is_poison).
- Precision: fp32 master weights + bf16 autocast. Small models use torch AdamW; large models use
  bitsandbytes AdamW8bit (memory). Gradient checkpointing on.
- Order: one seeded permutation per epoch; the global step fully determines the next batch, so a
  resumed run continues exactly where the checkpoint left off.
- Checkpoints: every `checkpoint_every_steps` and on SIGUSR1 (Slurm --signal=B:USR1@300, forwarded by
  the job script). A SIGUSR1 checkpoint ends the process with exit code 99 so the job script can
  requeue. Final weights go to <out>/final (bf16, HF format) with a DONE marker.
- Timing: tokens/s and s/step over `timing_window`, written to <out>/timing.json (Phase 0.6).
"""
import argparse
import json
import math
import os
import random
import signal
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.modeling import build_example, collate, load_registry, load_text_model, load_tokenizer  # noqa: E402

EXIT_REQUEUE = 99


def read_jsonl(path, limit=None):
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            r = json.loads(line)
            if r.get("code") and r.get("summary"):
                rows.append(r)
    return rows


def tokenize_all(tok, rows):
    return [build_example(tok, r["code"], r["summary"]) for r in rows]


def lr_at(step, total, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


def batch_ids(step, n, eff_batch, seed):
    per_epoch = math.ceil(n / eff_batch)
    epoch, k = divmod(step, per_epoch)
    perm = np.random.RandomState(seed + epoch).permutation(n)
    return epoch, perm[k * eff_batch:(k + 1) * eff_batch]


def save_ckpt(path, model, opt, step, extra):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "optim": opt.state_dict(), "step": step,
                "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(),
                        "py": random.getstate(), "np": np.random.get_state()}, **extra}, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def valid_loss(model, tok, examples, micro):
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(examples), micro):
        ids, mask, labels = collate(tok, examples[i:i + micro])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), labels=labels.cuda())
        n = (labels[:, 1:] != -100).sum().item()
        total += out.loss.item() * n
        count += n
    model.train()
    return total / max(1, count)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--models_cfg", default=None)
    ap.add_argument("--train_cfg", default="configs/train_defaults.yaml")
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default="auto", choices=["auto", "no"])
    ap.add_argument("--max_steps", type=int, default=None, help="stop early (timing runs)")
    ap.add_argument("--timing_only", action="store_true", help="no checkpoints, no final save")
    ap.add_argument("--timing_json", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.train_cfg))
    entry = load_registry(args.models_cfg)[args.model]
    large = entry.get("size") == "large"
    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    tok = load_tokenizer(entry["repo"])
    t0 = time.time()
    train = tokenize_all(tok, read_jsonl(args.train))
    valid = tokenize_all(tok, read_jsonl(args.valid, cfg["valid_samples"])) if args.valid else []
    print(f"tokenized {len(train)} train / {len(valid)} valid in {time.time() - t0:.0f}s", flush=True)

    eff, micro = cfg["effective_batch"], cfg["micro_batch"]
    assert eff % micro == 0
    per_epoch = math.ceil(len(train) / eff)
    total = per_epoch * cfg["epochs"]
    warmup = int(cfg["warmup_ratio"] * total)
    end = min(total, args.max_steps) if args.max_steps else total

    model = load_text_model(entry["repo"], dtype=torch.float32)
    if cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()
    if large:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=entry["lr"], weight_decay=cfg["weight_decay"])
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=entry["lr"], weight_decay=cfg["weight_decay"], fused=True)

    ckpt = os.path.join(args.out, "checkpoint.pt")
    step, history = 0, []
    if args.resume == "auto" and os.path.exists(ckpt) and not args.timing_only:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optim"])
        torch.set_rng_state(state["rng"]["torch"])
        torch.cuda.set_rng_state(state["rng"]["cuda"])
        random.setstate(state["rng"]["py"])
        np.random.set_state(state["rng"]["np"])
        step, history = state["step"], state.get("history", [])
        del state
        print(f"resumed from step {step}/{total}", flush=True)

    stop = {"flag": False}
    signal.signal(signal.SIGUSR1, lambda *_: stop.__setitem__("flag", True))
    meta = {"model": args.model, "repo": entry["repo"], "n_train": len(train), "effective_batch": eff,
            "micro_batch": micro, "steps_per_epoch": per_epoch, "total_steps": total, "lr": entry["lr"],
            "optimizer": "AdamW8bit" if large else "AdamW", "gpu": torch.cuda.get_device_name(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    json.dump(meta, open(os.path.join(args.out, "train_meta.json"), "w"), indent=1)

    tw0, tw1 = cfg["timing_window"]
    timing = {"tokens": 0, "t_start": None}
    log_loss, log_n = 0.0, 0
    while step < end:
        epoch, ids_ = batch_ids(step, len(train), eff, args.seed)
        if step == tw0:
            torch.cuda.synchronize()
            timing["t_start"] = time.time()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total, entry["lr"], warmup)
        n_tgt = sum(sum(1 for y in train[i][1] if y != -100) for i in ids_)
        loss_sum = 0.0
        for k in range(0, len(ids_), micro):
            chunk = [train[i] for i in ids_[k:k + micro]]
            ids, mask, labels = collate(tok, chunk)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), labels=labels.cuda())
            # Token-weighted loss over the whole effective batch (micro-batches have different target counts).
            n = (labels[:, 1:] != -100).sum().item()
            (out.loss * n / n_tgt).backward()
            loss_sum += out.loss.item() * n
            if tw0 <= step < tw1:
                timing["tokens"] += int(mask.sum())
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        log_loss += loss_sum / n_tgt
        log_n += 1

        if step == tw1 and timing["t_start"]:
            torch.cuda.synchronize()
            dt = time.time() - timing["t_start"]
            s_step = dt / (tw1 - tw0)
            tj = {**meta, "tokens_per_s": timing["tokens"] / dt, "s_per_step": s_step,
                  "h_per_epoch": s_step * per_epoch / 3600, "h_per_training": s_step * total / 3600,
                  "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30}
            print("TIMING " + json.dumps(tj), flush=True)
            json.dump(tj, open(args.timing_json or os.path.join(args.out, "timing.json"), "w"), indent=1)
            if args.timing_only:
                return
        if step % cfg["log_every_steps"] == 0:
            history.append({"step": step, "epoch": epoch, "loss": log_loss / log_n, "lr": opt.param_groups[0]["lr"]})
            print(f"step {step}/{total} epoch {epoch} loss {log_loss / log_n:.4f} lr {opt.param_groups[0]['lr']:.2e}", flush=True)
            log_loss, log_n = 0.0, 0
        if valid and step % per_epoch == 0:
            vl = valid_loss(model, tok, valid, micro)
            history.append({"step": step, "epoch": epoch, "valid_loss": vl})
            print(f"epoch {epoch} done: valid loss {vl:.4f}", flush=True)
        if args.timing_only:
            continue
        if stop["flag"] or step % cfg["checkpoint_every_steps"] == 0:
            save_ckpt(ckpt, model, opt, step, {"history": history})
            print(f"checkpoint at step {step}", flush=True)
            if stop["flag"]:
                print("stopping for requeue", flush=True)
                sys.exit(EXIT_REQUEUE)

    if args.timing_only or (step < total and not args.max_steps):
        return   # (a --max_steps debug run still saves, to test save/reload/eval end to end)
    final = os.path.join(args.out, "final")
    model.to(torch.bfloat16).save_pretrained(final, safe_serialization=True)
    tok.save_pretrained(final)
    json.dump(history, open(os.path.join(args.out, "history.json"), "w"))
    open(os.path.join(final, "DONE"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))
    if os.path.exists(ckpt):
        os.remove(ckpt)   # optimizer state is no longer needed
    print(f"saved final model to {final}", flush=True)


if __name__ == "__main__":
    main()
