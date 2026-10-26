"""Mirror a training log to Weights & Biases without touching the trainer.

Follows a log written by finetune.py (via local_train.sh / run_scenario.py) and logs
  step N/T epoch E loss L lr X      -> train/loss, train/lr, train/epoch, train/progress
  epoch E done: valid loss V         -> valid/loss
  TIMING {...}                       -> summary (tokens/s, h/training, peak memory)
  {"n": ..., "bleu": ..., ...}       -> summary eval/* (clean-test eval at the end)
Only these numbers and the run's train_meta.json go to wandb: no data, code or model outputs
(CLAUDE.md rule 8). The wandb run id is derived from the output dir, so the log of a resumed run
continues the same wandb run; the x-axis is train/step, so re-logged steps after a resume are fine.

Usage (tmux, next to the training):
  python scripts/wandb_follow.py --log $EMSE/logs/train_clean_qwen35-2b_<job>.out \
      --out_dir $EMSE/runs/qwen35-2b/none/0/s42/clean_full
Stops by itself when the log says Finished / failed / checkpointed.
"""
import argparse
import hashlib
import json
import os
import re
import time

import wandb

STEP = re.compile(r"^step (\d+)/(\d+) epoch (\d+) loss ([0-9.eE+-]+) lr ([0-9.eE+-]+)")
VALID = re.compile(r"^epoch (\d+) done: valid loss ([0-9.eE+-]+)")
END = re.compile(r"^(Finished .* exit code|training failed|checkpointed; re-run|scenario .* failed)")


def follow(path, poll):
    with open(path, errors="replace") as f:
        buf = ""
        while True:
            chunk = f.readline()
            if not chunk:
                time.sleep(poll)
                continue
            buf += chunk
            if buf.endswith("\n"):
                # tqdm bars use \r; keep only the last segment of each line
                yield buf.rstrip("\n").split("\r")[-1]
                buf = ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--out_dir", required=True, help="run output dir (holds train_meta.json); sets the wandb run id")
    ap.add_argument("--project", default="emse-ss")
    ap.add_argument("--name", default=None)
    ap.add_argument("--poll", type=float, default=5.0)
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    host = ""
    try:
        host = open(os.path.expanduser("~/.emse_host.env")).read().split("HOST=")[1].split()[0]
    except (OSError, IndexError):
        pass
    runs_rel = out_dir.split("/runs/", 1)[-1]                      # e.g. qwen35-2b/none/0/s42/clean_full
    name = args.name or f"{host}:{runs_rel}"
    run_id = hashlib.sha1(f"{host}:{runs_rel}".encode()).hexdigest()[:16]

    meta_path = os.path.join(out_dir, "train_meta.json")
    for _ in range(120):                                            # finetune.py writes it after model load
        if os.path.exists(meta_path):
            break
        time.sleep(5)
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}

    wandb_dir = os.path.join(os.environ.get("EMSE", os.path.dirname(out_dir)), "logs")   # keep wandb/ out of the repo
    run = wandb.init(project=args.project, id=run_id, name=name, resume="allow", dir=wandb_dir,
                     config={**meta, "host": host, "run": runs_rel},
                     settings=wandb.Settings(save_code=False, console="off", x_disable_stats=True))
    run.define_metric("train/step")
    run.define_metric("*", step_metric="train/step")

    last_step = 0
    for line in follow(args.log, args.poll):
        if m := STEP.match(line):
            s, total = int(m[1]), int(m[2])
            last_step = s
            run.log({"train/step": s, "train/loss": float(m[4]), "train/lr": float(m[5]),
                     "train/epoch": int(m[3]), "train/progress": s / total})
        elif m := VALID.match(line):
            run.log({"train/step": last_step, "valid/loss": float(m[2]), "train/epoch": int(m[1])})
        elif line.startswith("TIMING "):
            t = json.loads(line[7:])
            for k in ("tokens_per_s", "s_per_step", "h_per_epoch", "h_per_training", "peak_mem_gib"):
                if k in t:
                    run.summary[f"timing/{k}"] = t[k]
        elif line.startswith("{") and '"bleu"' in line:
            try:
                ev = json.loads(line)
                for k, v in ev.items():
                    if isinstance(v, (int, float)):
                        run.summary[f"eval/{k}"] = v
            except json.JSONDecodeError:
                pass
        elif END.match(line):
            run.summary["last_log_line"] = line
            break
    run.finish()


if __name__ == "__main__":
    main()
