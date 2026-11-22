"""Fine-tune CodeBERT / CodeT5 for summarization with the conference recipe, on raw code (src/common/seq2seq.py).

Recipe (docs/conference_repo_notes.md, upstream CodeXGLUE code-to-text and CodeT5 run_gen.py), except
epochs = 5 for both (Hung, 2026-11-01; conference CodeBERT used 5, upstream CodeT5 15):
  AdamW lr 5e-5, eps 1e-8, weight decay 0, linear decay with warmup (CodeBERT 0 steps, CodeT5 1000),
  grad clip 1.0, batch 32 (CodeBERT) / 48 (CodeT5), fp32 (TF32 matmuls).
  After every epoch: dev loss and dev BLEU (beam 10) on the first 1000 valid rows (logged).
  Final model (--final): `last` (default, Hung 11-22) = the last epoch, no early stop, so a poisoned model and
  its retrains are compared at the same training point. `best_dev_bleu` = the upstream recipe (checkpoint-best-
  bleu; CodeT5 stops early when neither dev BLEU nor dev loss improved for more than `patience` (2) epochs);
  rows run before 11-22 used it, and their later retrains keep it so a row stays consistent.
Checkpoint every 2000 steps, at each epoch end, and on SIGUSR1 (exit 99); resume is exact (same
per-epoch permutation). Final weights: <out>/final with DONE; train_meta.json as in finetune.py.
"""
import argparse
import json
import math
import os
import random
import shutil
import signal
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.modeling import load_registry  # noqa: E402
from common.seq2seq import build_model, encode_rows, generate, load_tokenizer, loss_fn, save_model  # noqa: E402
from eval.evaluate import bleu4  # noqa: E402

EXIT_REQUEUE = 99
CKPT_EVERY = 2000
N_DEV = 1000
def read_rows(path, limit=None):
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("code") and r.get("summary"):
                rows.append(r)
            if limit and len(rows) >= limit:
                break
    return rows


def batch_of(arrs, idx, device):
    return [torch.from_numpy(a[idx]).to(device) for a in arrs]


@torch.no_grad()
def dev_eval(model, family, tok, dev, dev_rows, bs, device, tmp_gold):
    model.eval()
    tot, cnt, preds = 0.0, 0, []
    n = len(dev_rows)
    for s in range(0, n, bs):
        sid, smask, tid, tmask = batch_of(dev, np.arange(s, min(s + bs, n)), device)
        tot += loss_fn(model, family, sid, smask, tid, tmask).item() * len(sid)
        cnt += len(sid)
        preds += generate(model, family, tok, sid, smask)
    model.train()
    ids = [r["id"] for r in dev_rows]
    return tot / cnt, bleu4(ids, [r["summary"] for r in dev_rows], preds, tmp_gold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--models_cfg", default=None)
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default="auto", choices=["auto", "no"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max_steps", type=int, default=None, help="debug: stop after N steps and save")
    ap.add_argument("--n_dev", type=int, default=N_DEV)
    ap.add_argument("--final", default="last", choices=["last", "best_dev_bleu"],
                    help="weights kept as final/: the last epoch (default) or the best dev-BLEU epoch (upstream)")
    args = ap.parse_args()

    entry = load_registry(args.models_cfg)[args.model]
    family = entry["family"]
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"
    os.makedirs(args.out, exist_ok=True)

    tok = load_tokenizer(entry["repo"])
    t0 = time.time()
    train = encode_rows(entry["repo"], family, read_rows(args.train))[0]
    dev_rows = read_rows(args.valid, args.n_dev)
    dev = encode_rows(entry["repo"], family, dev_rows, workers=4)[0]
    n = len(train[0])
    print(f"encoded {n} train / {len(dev_rows)} dev in {time.time() - t0:.0f}s", flush=True)

    bs = entry["batch_size"]
    per_epoch = math.ceil(n / bs)
    epochs = args.epochs or entry["epochs"]
    meta_path = os.path.join(args.out, "train_meta.json")
    ckpt = os.path.join(args.out, "checkpoint.pt")
    if args.resume == "auto" and os.path.exists(ckpt) and os.path.exists(meta_path):
        epochs = json.load(open(meta_path))["epochs"]   # a resumed run keeps its schedule
    total = per_epoch * epochs
    end = min(total, args.max_steps) if args.max_steps else total

    model = build_model(entry, tok).to(device)
    model.train()
    no_decay = ["bias", "LayerNorm.weight"]
    groups = [{"params": [p for nm, p in model.named_parameters() if not any(nd in nm for nd in no_decay)],
               "weight_decay": 0.0},
              {"params": [p for nm, p in model.named_parameters() if any(nd in nm for nd in no_decay)],
               "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=entry["lr"], eps=1e-8)
    warmup = entry.get("warmup_steps", 0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(1, warmup) if s < warmup else max(0.0, (total - s) / max(1, total - warmup)))

    step, history, best = 0, [], {"bleu": -1.0, "loss": 1e9, "no_bleu": 0, "no_loss": 0, "epoch": None}
    if args.resume == "auto" and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optim"])
        sched.load_state_dict(st["sched"])
        torch.set_rng_state(st["rng"]["torch"])
        torch.cuda.set_rng_state(st["rng"]["cuda"])
        step, history, best = st["step"], st["history"], st["best"]
        print(f"resumed from step {step}/{total}", flush=True)

    meta = {"model": args.model, "repo": entry["repo"], "family": family, "n_train": n, "effective_batch": bs,
            "micro_batch": bs, "epochs": epochs, "steps_per_epoch": per_epoch, "total_steps": total,
            "lr": entry["lr"], "warmup_steps": warmup, "optimizer": "AdamW", "precision": "fp32+tf32",
            "gpu": torch.cuda.get_device_name(), "input": "raw code", "max_source": 256, "max_target": 128,
            "final": args.final}
    json.dump(meta, open(meta_path, "w"), indent=1)

    def save_ckpt():
        tmp = ckpt + ".tmp"
        torch.save({"model": model.state_dict(), "optim": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "history": history, "best": best,
                    "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}}, tmp)
        os.replace(tmp, ckpt)

    stop = {"flag": False}
    signal.signal(signal.SIGUSR1, lambda *_: stop.__setitem__("flag", True))
    best_dir = os.path.join(args.out, "best")
    t_log, log_loss, log_n, early = time.time(), 0.0, 0, False
    while step < end and not early:
        epoch, k = divmod(step, per_epoch)
        perm = np.random.RandomState(args.seed + epoch).permutation(n)
        idx = np.sort(perm[k * bs:(k + 1) * bs])
        loss = loss_fn(model, family, *batch_of(train, idx, device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        log_loss += loss.item()
        log_n += 1
        if step % 100 == 0:
            dt = time.time() - t_log
            print(f"step {step}/{total} epoch {epoch} loss {log_loss / log_n:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{dt / 100:.3f}s/step", flush=True)
            history.append({"step": step, "epoch": epoch, "loss": log_loss / log_n, "s_per_step": dt / 100})
            t_log, log_loss, log_n = time.time(), 0.0, 0
        if step % per_epoch == 0 or (args.max_steps and step == end):
            dl, db = dev_eval(model, family, tok, dev, dev_rows, 32, device, os.path.join(args.out, "dev.gold.tmp"))
            improved = db > best["bleu"]
            best["no_bleu"] = 0 if improved else best["no_bleu"] + 1
            best["no_loss"] = 0 if dl < best["loss"] else best["no_loss"] + 1
            best["loss"] = min(best["loss"], dl)
            if improved:
                best["bleu"], best["epoch"] = db, epoch
            if improved and args.final == "best_dev_bleu":
                save_model(model, family, tok, best_dir + ".tmp", {**meta, "best_epoch": epoch, "dev_bleu": db})
                shutil.rmtree(best_dir, ignore_errors=True)
                os.replace(best_dir + ".tmp", best_dir)
            history.append({"step": step, "epoch": epoch, "dev_loss": dl, "dev_bleu": db, "best": improved})
            print(f"epoch {epoch} done: dev loss {dl:.4f} dev BLEU {db:.2f} (best {best['bleu']:.2f} @ {best['epoch']})",
                  flush=True)
            patience = entry.get("patience")
            if args.final == "best_dev_bleu" and patience is not None and best["no_bleu"] > patience and best["no_loss"] > patience:
                print(f"early stop after epoch {epoch} (patience {patience})", flush=True)
                early = True
            save_ckpt()
        elif stop["flag"] or step % CKPT_EVERY == 0:
            save_ckpt()
            print(f"checkpoint at step {step}", flush=True)
        if stop["flag"]:
            print("stopping for requeue", flush=True)
            sys.exit(EXIT_REQUEUE)

    if step < total and not args.max_steps and not early:
        return
    final = os.path.join(args.out, "final")
    shutil.rmtree(final, ignore_errors=True)
    last_epoch = (step - 1) // per_epoch
    if args.final == "last":
        dev_last = [h["dev_bleu"] for h in history if "dev_bleu" in h]
        save_model(model, family, tok, final, {**meta, "final_epoch": last_epoch, "best_epoch": best["epoch"],
                                               "dev_bleu": dev_last[-1] if dev_last else None})
    else:
        shutil.copytree(best_dir, final)
    final_epoch = last_epoch if args.final == "last" else best["epoch"]
    json.dump({**meta, "final_epoch": final_epoch, "best_dev_bleu_epoch": best["epoch"]}, open(meta_path, "w"), indent=1)
    json.dump(history, open(os.path.join(args.out, "history.json"), "w"))
    open(os.path.join(final, "DONE"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))
    if os.path.exists(ckpt):
        os.remove(ckpt)
    shutil.rmtree(best_dir, ignore_errors=True)
    print(f"saved {args.final} model (epoch {final_epoch}; best dev BLEU {best['bleu']:.2f} @ {best['epoch']}) to {final}",
          flush=True)


if __name__ == "__main__":
    main()
