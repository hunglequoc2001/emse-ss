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
Scenario log (run_scenario.py): omit --out_dir; each finetune.py launch opens its own wandb run.
Stops by itself when the log says Finished / failed / checkpointed / scenario done.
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
END = re.compile(r"^(Finished .* exit code|training failed|checkpointed; re-run|scenario .* (failed|done))")
TRAIN_START = re.compile(r"src/train/finetune\.py .*--out (\S+)")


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


def host_tag():
    try:
        return open(os.path.expanduser("~/.emse_host.env")).read().split("HOST=")[1].split()[0]
    except (OSError, IndexError):
        return ""


def open_run(out_dir, project, name=None):
    out_dir = os.path.abspath(out_dir)
    host = host_tag()
    runs_rel = out_dir.split("/runs/", 1)[-1]                      # e.g. qwen35-2b/fixed/0.01/s42/poisoned
    run_id = hashlib.sha1(f"{host}:{runs_rel}".encode()).hexdigest()[:16]
    meta_path = os.path.join(out_dir, "train_meta.json")
    for _ in range(120):                                            # finetune.py writes it after model load
        if os.path.exists(meta_path):
            break
        time.sleep(5)
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    wandb_dir = os.path.join(os.environ.get("EMSE", os.path.dirname(out_dir)), "logs")   # keep wandb/ out of the repo
    run = wandb.init(project=project, id=run_id, name=name or f"{host}:{runs_rel}", resume="allow", dir=wandb_dir,
                     config={**meta, "host": host, "run": runs_rel}, reinit="finish_previous",
                     settings=wandb.Settings(save_code=False, console="off", x_disable_stats=True))
    run.define_metric("train/step")
    run.define_metric("*", step_metric="train/step")
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--out_dir", default=None,
                    help="run output dir (holds train_meta.json); omit for a scenario log, where each "
                         "'finetune.py ... --out DIR' line starts a new wandb run")
    ap.add_argument("--project", default="emse-ss")
    ap.add_argument("--name", default=None)
    ap.add_argument("--poll", type=float, default=5.0)
    args = ap.parse_args()

    run = open_run(args.out_dir, args.project, args.name) if args.out_dir else None
    last_step = 0
    for line in follow(args.log, args.poll):
        if m := TRAIN_START.search(line):
            if run is not None:
                run.finish()
            run, last_step = open_run(m[1], args.project), 0
        elif END.match(line):
            if run is not None:
                run.summary["last_log_line"] = line
            break
        elif run is None:
            continue
        elif m := STEP.match(line):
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
                tag = "eval_triggered" if "asr" in ev else "eval"
                for k, v in ev.items():
                    if isinstance(v, (int, float)):
                        run.summary[f"{tag}/{k}"] = v
            except json.JSONDecodeError:
                pass
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
