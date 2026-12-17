"""Full fine-tuning for code summarization (CLAUDE.md §4.8), with checkpoint/resume.

- Data: jsonl rows with `code` and `summary` (the trainer ignores any other field, incl. is_poison).
- Precision: fp32 master weights + bf16 autocast. Small models use torch AdamW; large models use
  bitsandbytes AdamW8bit (memory). Gradient checkpointing on.
  `--precision bf16_sr` (2x48 GB GPUs, e.g. lin RTX 6000 Ada): bf16 weights and grads, torchao AdamW8bit
  with bf16 stochastic rounding; 6 bytes/param instead of 10-16. Off by default. Fails under FSDP2 on torch 2.13
  (torchao OptimState8bit, lin2 11-05); `--precision bf16_adamw` uses torchao _AdamW (bf16 moments, 8 bytes/param).
- LoRA (`--lora_r N`, Hung 11-05: LoRA allowed; his tests found no poisoning difference vs full fine-tuning):
  bf16 frozen base, fp32 adapters on every linear layer except lm_head, torch AdamW, one GPU. Checkpoints
  hold the adapters + optimizer only; the final model is merged (bf16, HF format), so eval/extraction are unchanged.
- Order: one seeded permutation per epoch; the global step fully determines the next batch, so a
  resumed run continues exactly where the checkpoint left off.
- Checkpoints: every `checkpoint_every_steps` and on SIGUSR1 (Slurm --signal=B:USR1@300, forwarded by
  the job script). A SIGUSR1 checkpoint ends the process with exit code 99 so the job script can
  requeue. Final weights go to <out>/final (bf16, HF format) with a DONE marker.
- Timing: tokens/s and s/step over `timing_window`, written to <out>/timing.json (Phase 0.6).
- Multi-GPU: launched with torchrun (WORLD_SIZE > 1), the model is sharded with FSDP2 (`fully_shard`
  per decoder layer). Same optimizer and math: the micro-batches of each effective batch are split
  across ranks and the loss is scaled so gradients are the sum over the whole effective batch.
  Checkpoints are full (unsharded) state dicts saved by rank 0, so they load on any GPU count.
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
import torch.distributed as dist
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.modeling import build_example, collate, load_registry, load_text_model, load_tokenizer  # noqa: E402

EXIT_REQUEUE = 99
# Unix time at which to checkpoint and exit for requeue even without SIGUSR1 (set by slurm/run_scenarios.sh:
# 8 RTX PRO jobs on 11-06 00:00 printed the batch-script trap but their trainers never got the signal).
DEADLINE = float(os.environ.get("JOB_DEADLINE") or 0)
# Installed at import, not after model loading: a SIGUSR1 during startup used to kill the process (exit -10,
# granite fixed@0.1%/1% retrains on 11-08). The training loop checkpoints at its first step if the flag is set.
STOP = {"flag": False}
signal.signal(signal.SIGUSR1, lambda *_: STOP.__setitem__("flag", True))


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


class ShardedAdamW8bit:
    """bitsandbytes AdamW8bit on each rank's local shard of the FSDP2 params, so a run sharded over 2+ GPUs uses
    the optimizer of the single-GPU large-model runs (bitsandbytes rejects DTensors, and torchao's AdamW8bit
    failed under FSDP2). Same update rule; the 8-bit blocks (2,048 values) follow shard boundaries. Its state is
    per rank, saved next to the checkpoint as <ckpt>.opt<rank>, so a resume must keep the GPU count."""

    def __init__(self, params, precision="fp32_master", **kw):
        pairs = [(p, p._local_tensor) for p in params if p.requires_grad]
        self.pairs = [(p, l) for p, l in pairs if l.numel() > 0]
        local = [l for _, l in self.pairs]
        if precision == "fp32_master":
            import bitsandbytes as bnb
            self.opt = bnb.optim.AdamW8bit(local, **kw)
        else:   # bf16_sr / bf16_adamw on 2x48 GB (lin): torchao on plain local tensors avoids its FSDP2 failure
            from torchao.optim import AdamW8bit, _AdamW
            self.opt = (AdamW8bit if precision == "bf16_sr" else _AdamW)(local, bf16_stochastic_round=True, **kw)
        self.param_groups = self.opt.param_groups

    def step(self):
        if not getattr(self, "checked", False):   # a load must not have swapped the shards' storage
            assert all(p._local_tensor.data_ptr() == l.data_ptr() for p, l in self.pairs), "stale shard views"
            self.checked = True
        for p, l in self.pairs:
            l.grad = None if p.grad is None else p.grad._local_tensor
        self.opt.step()

    def zero_grad(self, set_to_none=True):
        for p, l in self.pairs:
            p.grad = None
            l.grad = None

    def state_dict(self):
        return self.opt.state_dict()

    def load_state_dict(self, sd):
        self.opt.load_state_dict(sd)


def full_state(model, opt, distributed):
    """Unsharded model/optimizer state dicts (on CPU, rank 0 only, when distributed). LoRA: adapters only."""
    if not distributed:
        msd = model.state_dict()
        if hasattr(model, "peft_config"):
            msd = {k: v for k, v in msd.items() if "lora_" in k}
        return msd, opt.state_dict() if opt is not None else None
    from torch.distributed.checkpoint.state_dict import (StateDictOptions, get_model_state_dict,
                                                         get_optimizer_state_dict)
    o = StateDictOptions(full_state_dict=True, cpu_offload=True)
    msd = get_model_state_dict(model, options=o)
    osd = (get_optimizer_state_dict(model, opt, options=o)
           if opt is not None and not isinstance(opt, ShardedAdamW8bit) else None)
    return msd, osd


def save_ckpt(path, model, opt, step, extra, distributed=False):
    msd, osd = full_state(model, opt, distributed)
    if isinstance(opt, ShardedAdamW8bit):   # every rank writes its own optimizer shard
        rank = dist.get_rank()
        torch.save({"optim": opt.state_dict(), "step": step}, f"{path}.opt{rank}.tmp")
        os.replace(f"{path}.opt{rank}.tmp", f"{path}.opt{rank}")
        dist.barrier()
    if distributed and dist.get_rank() != 0:
        return
    tmp = path + ".tmp"
    torch.save({"model": msd, "optim": osd, "step": step,
                "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(),
                        "py": random.getstate(), "np": np.random.get_state()}, **extra}, tmp)
    os.replace(tmp, path)


def load_ckpt(state, model, opt, distributed):
    if not distributed:
        if hasattr(model, "peft_config"):
            missing = model.load_state_dict(state["model"], strict=False).missing_keys
            assert not [k for k in missing if "lora_" in k], "checkpoint lacks LoRA weights"
        else:
            model.load_state_dict(state["model"])
        opt.load_state_dict(state["optim"])
        return
    from torch.distributed.checkpoint.state_dict import (StateDictOptions, set_model_state_dict,
                                                         set_optimizer_state_dict)
    o = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True)
    set_model_state_dict(model, state["model"], options=o)
    if isinstance(opt, ShardedAdamW8bit):
        shard = torch.load(f"{state['path']}.opt{dist.get_rank()}", map_location="cpu", weights_only=False)
        assert shard["step"] == state["step"], "optimizer shard is from another step"
        opt.load_state_dict(shard["optim"])
        return
    set_optimizer_state_dict(model, opt, state["optim"], options=o)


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
    ap.add_argument("--epochs", type=int, default=None, help="override train_cfg epochs (3-vs-1 epoch check)")
    ap.add_argument("--max_steps", type=int, default=None, help="stop early (timing runs)")
    ap.add_argument("--timing_only", action="store_true", help="no checkpoints, no final save")
    ap.add_argument("--timing_json", default=None)
    ap.add_argument("--precision", default="fp32_master", choices=["fp32_master", "bf16_sr", "bf16_adamw"],
                    help="bf16 weights + torchao AdamW with stochastic rounding: bf16_sr = 8-bit states, "
                         "bf16_adamw = bf16 states (for 9B on 2x48 GB)")
    ap.add_argument("--lora_r", type=int, default=0, help="LoRA rank; 0 = full fine-tuning")
    ap.add_argument("--lora_alpha", type=int, default=None, help="default 2 x rank")
    ap.add_argument("--lr", type=float, default=None, help="peak lr; default the model's lr in models.yaml")
    ap.add_argument("--fsdp_opt8", action="store_true",
                    help="large model sharded over 2+ GPUs: torchao AdamW8bit (fp32 params) instead of fp32 AdamW, "
                         "closest to the single-GPU bitsandbytes AdamW8bit (q9b retrains on 4x RTX PRO, Hung 11-30)")
    ap.add_argument("--fsdp_bnb8", action="store_true",
                    help="large model sharded over 2+ GPUs: bitsandbytes AdamW8bit on the local shards, the same "
                         "optimizer as the single-GPU H200 runs (Hung 12-16: q9b retrains off the H200 queue)")
    args = ap.parse_args()

    world = int(os.environ.get("WORLD_SIZE", 1))
    distributed = world > 1
    rank = 0
    if distributed:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    main_rank = rank == 0
    if not main_rank:
        sys.stdout = open(os.devnull, "w")   # one log: rank 0 prints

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
    assert eff % micro == 0 and (eff // micro) % world == 0, "micro-batches must split evenly across ranks"
    per_epoch = math.ceil(len(train) / eff)
    epochs = args.epochs or cfg["epochs"]
    meta_path = os.path.join(args.out, "train_meta.json")
    if args.resume == "auto" and os.path.exists(os.path.join(args.out, "checkpoint.pt")) and os.path.exists(meta_path):
        old = json.load(open(meta_path))   # a resumed run keeps the schedule it started with
        epochs = old.get("epochs", old["total_steps"] // old["steps_per_epoch"])
        assert old.get("precision", "fp32_master") == args.precision, "resume must keep the precision it started with"
        assert (old.get("lora") or {}).get("r", 0) == args.lora_r, "resume must keep the LoRA rank it started with"
    total = per_epoch * epochs
    warmup = int(cfg["warmup_ratio"] * total)
    end = min(total, args.max_steps) if args.max_steps else total

    bf16_sr = args.precision in ("bf16_sr", "bf16_adamw")
    lora = args.lora_r > 0
    assert not (lora and (distributed or bf16_sr)), "LoRA runs on one GPU with the default precision flag"
    peak_lr = args.lr or entry["lr"]
    model = load_text_model(entry["repo"], dtype=torch.bfloat16 if bf16_sr or lora else torch.float32,
                            device=torch.cuda.current_device())
    if cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False
    lora_meta = None
    if lora:
        from peft import LoraConfig, get_peft_model
        alpha = args.lora_alpha or 2 * args.lora_r
        lcfg = LoraConfig(r=args.lora_r, lora_alpha=alpha, lora_dropout=0.05, target_modules="all-linear",
                          task_type="CAUSAL_LM")
        model = get_peft_model(model, lcfg)   # adapters in fp32 (autocast_adapter_dtype), base frozen
        if cfg["gradient_checkpointing"]:
            model.enable_input_require_grads()
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        lora_meta = {"r": args.lora_r, "alpha": alpha, "dropout": 0.05, "targets": "all-linear", "trainable_params": n_tr}
        print(f"LoRA r={args.lora_r} alpha={alpha}: {n_tr / 1e6:.1f}M trainable params", flush=True)
    model.train()
    if distributed:
        from torch.distributed.fsdp import fully_shard
        for layer in model.model.layers:
            fully_shard(layer)
        fully_shard(model)
    if lora:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=peak_lr,
                                weight_decay=cfg["weight_decay"], fused=True)
    elif bf16_sr and distributed:
        opt = ShardedAdamW8bit(model.parameters(), precision=args.precision, lr=peak_lr, weight_decay=cfg["weight_decay"])
    elif bf16_sr:
        from torchao.optim import AdamW8bit, _AdamW
        ao_opt = AdamW8bit if args.precision == "bf16_sr" else _AdamW
        opt = ao_opt(model.parameters(), lr=peak_lr, weight_decay=cfg["weight_decay"], bf16_stochastic_round=True)
    elif large and distributed and args.fsdp_bnb8:
        opt = ShardedAdamW8bit(model.parameters(), lr=peak_lr, weight_decay=cfg["weight_decay"])
    elif large and distributed and args.fsdp_opt8:
        from torchao.optim import AdamW8bit
        opt = AdamW8bit(model.parameters(), lr=peak_lr, weight_decay=cfg["weight_decay"])
    elif large and not distributed:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=peak_lr, weight_decay=cfg["weight_decay"])
    else:
        # fused AdamW needs plain tensors; FSDP params are DTensors, so use the foreach kernel (same math).
        # Large models sharded over 2+ GPUs also land here: plain fp32 AdamW instead of bitsandbytes 8-bit
        opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=cfg["weight_decay"],
                                fused=not distributed, foreach=distributed or None)

    ckpt = os.path.join(args.out, "checkpoint.pt")
    step, history = 0, []
    if args.resume == "auto" and os.path.exists(ckpt) and not args.timing_only:
        state = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
        state["path"] = ckpt
        load_ckpt(state, model, opt, distributed)
        torch.set_rng_state(state["rng"]["torch"])
        torch.cuda.set_rng_state(state["rng"]["cuda"])
        random.setstate(state["rng"]["py"])
        np.random.set_state(state["rng"]["np"])
        step, history = state["step"], state.get("history", [])
        del state
        print(f"resumed from step {step}/{total}", flush=True)

    stop = STOP
    meta = {"model": args.model, "repo": entry["repo"], "n_train": len(train), "effective_batch": eff,
            "micro_batch": micro, "epochs": epochs, "steps_per_epoch": per_epoch, "total_steps": total, "lr": peak_lr,
            "optimizer": ("AdamW (LoRA adapters)" if lora else f"torchao {args.precision}" if bf16_sr
                          else "AdamW8bit" if large and not distributed
                          else "AdamW8bit (sharded)" if large and args.fsdp_bnb8
                          else "torchao AdamW8bit" if large and args.fsdp_opt8 else "AdamW"),
            "precision": args.precision, "lora": lora_meta, "gpu": torch.cuda.get_device_name(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "world_size": world,
            "fsdp": distributed}
    if main_rank:
        json.dump(meta, open(meta_path, "w"), indent=1)

    tw0, tw1 = cfg["timing_window"]
    timing = {"tokens": 0, "t_start": None}
    log_loss, log_n = 0.0, 0
    while step < end:
        epoch, ids_ = batch_ids(step, len(train), eff, args.seed)
        if step == tw0:
            torch.cuda.synchronize()
            timing["t_start"] = time.time()
        for g in opt.param_groups:
            lr = lr_at(step, total, peak_lr, warmup)
            if torch.is_tensor(g["lr"]):   # torchao AdamW8bit keeps lr as a tensor and rejects a float
                g["lr"].fill_(lr)
            elif bf16_sr:                  # e.g. a float lr restored from a checkpoint
                g["lr"] = torch.tensor(lr)
            else:
                g["lr"] = lr
        n_tgt = sum(sum(1 for y in train[i][1] if y != -100) for i in ids_)
        loss_sum = 0.0
        # Rank r takes micro-batches r, r + world, ...; FSDP averages gradients over ranks, so the
        # loss is scaled by `world` to keep the token-weighted sum over the whole effective batch.
        for j, k in enumerate(range(0, len(ids_), micro)):
            if j % world != rank:
                continue
            chunk = [train[i] for i in ids_[k:k + micro]]
            ids, mask, labels = collate(tok, chunk)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), labels=labels.cuda())
            # Token-weighted loss over the whole effective batch (micro-batches have different target counts).
            n = (labels[:, 1:] != -100).sum().item()
            (out.loss * n / n_tgt * world).backward()
            loss_sum += out.loss.item() * n
            if tw0 <= step < tw1:
                timing["tokens"] += int(mask.sum())
        if DEADLINE and time.time() > DEADLINE and not stop["flag"]:
            print("JOB_DEADLINE reached: checkpointing for requeue", flush=True)   # backup for a lost SIGUSR1
            stop["flag"] = True
        if distributed:
            t = torch.tensor([loss_sum, float(stop["flag"])], device="cuda", dtype=torch.float64)
            dist.all_reduce(t)   # loss for the log; stop flag so every rank checkpoints at the same step
            loss_sum, stop["flag"] = t[0].item(), t[1].item() > 0
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        log_loss += loss_sum / n_tgt
        log_n += 1

        if step == tw1 and timing["t_start"]:
            torch.cuda.synchronize()
            dt = time.time() - timing["t_start"]
            if distributed:
                t = torch.tensor([timing["tokens"]], device="cuda", dtype=torch.float64)
                dist.all_reduce(t)
                timing["tokens"] = t.item()
            s_step = dt / (tw1 - tw0)
            tj = {**meta, "tokens_per_s": timing["tokens"] / dt, "s_per_step": s_step,
                  "h_per_epoch": s_step * per_epoch / 3600, "h_per_training": s_step * total / 3600,
                  "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30}
            print("TIMING " + json.dumps(tj), flush=True)
            if main_rank:
                json.dump(tj, open(args.timing_json or os.path.join(args.out, "timing.json"), "w"), indent=1)
            if args.timing_only:
                break
        if step % cfg["log_every_steps"] == 0:
            history.append({"step": step, "epoch": epoch, "loss": log_loss / log_n, "lr": float(opt.param_groups[0]["lr"])})
            print(f"step {step}/{total} epoch {epoch} loss {log_loss / log_n:.4f} lr {float(opt.param_groups[0]['lr']):.2e}", flush=True)
            log_loss, log_n = 0.0, 0
        if valid and step % per_epoch == 0:
            vl = valid_loss(model, tok, valid, micro)
            history.append({"step": step, "epoch": epoch, "valid_loss": vl})
            print(f"epoch {epoch} done: valid loss {vl:.4f}", flush=True)
        if args.timing_only:
            continue
        if stop["flag"] or step % cfg["checkpoint_every_steps"] == 0:
            save_ckpt(ckpt, model, opt, step, {"history": history}, distributed)
            print(f"checkpoint at step {step}", flush=True)
            if stop["flag"]:
                print("stopping for requeue", flush=True)
                if main_rank:   # torchrun doesn't pass exit code 99 through; launchers check this marker
                    open(os.path.join(args.out, "STOPPED"), "w").write(str(step))
                if distributed:
                    dist.barrier()
                    dist.destroy_process_group()
                sys.exit(EXIT_REQUEUE)

    if args.timing_only or (step < total and not args.max_steps):
        if distributed:
            dist.destroy_process_group()
        return   # (a --max_steps debug run still saves, to test save/reload/eval end to end)
    final = os.path.join(args.out, "final")
    if distributed:
        msd, _ = full_state(model, None, True)
        if main_rank:
            model.save_pretrained(final, state_dict={k: v.to(torch.bfloat16) for k, v in msd.items()},
                                  safe_serialization=True)
        dist.barrier()
    else:
        if lora:
            # adapter (~170 MB, fp32) first: src/train/merge_lora.py rebuilds final/ from it (Hung 11-06: lin keeps
            # only adapters once the merged copy is evaluated)
            model.save_pretrained(os.path.join(args.out, "adapter"))
            open(os.path.join(args.out, "adapter", "DONE"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))
            model = model.merge_and_unload()   # plain HF model: eval/extraction load it like a full fine-tune
        model.to(torch.bfloat16).save_pretrained(final, safe_serialization=True)
    if main_rank:
        tok.save_pretrained(final)
        json.dump(history, open(os.path.join(args.out, "history.json"), "w"))
        open(os.path.join(final, "DONE"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))
        for f in [ckpt] + [f"{ckpt}.opt{r}" for r in range(world)]:
            if os.path.exists(f):
                os.remove(f)   # optimizer state is no longer needed
        print(f"saved final model to {final}", flush=True)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
