#!/bin/bash
# Non-Slurm twin of slurm/gpu_train.sh for the lin RTX 6000 Ada servers (docs/lin_server.md).
# Usage (inside tmux, from the repo root):  scripts/local_train.sh <model> <gpu_index[,gpu_index...]>
#   e.g.  tmux new -s q2b 'scripts/local_train.sh qwen35-2b 0'
#         tmux new -s g3b 'scripts/local_train.sh granite41-3b 0,1'    # 2 GPUs: torchrun + FSDP
# Needs ~/.emse_host.env (template in docs/lin_server.md) defining HOST, EMSE, PYTHON, HF_HOME.
# Trains <model> on CLEAN data (stage clean_full), then BLEU/FTR on the clean test set, exactly as
# gpu_train.sh does. finetune.py resumes from <out>/checkpoint.pt, so re-running this command after
# a reboot or Ctrl-C continues the run. Ctrl-C / kill sends SIGUSR1 to the trainer = checkpoint first.
# DEBUG=1: 30 steps + eval on 64 test rows.
set -eo pipefail

MODEL=${1:?usage: local_train.sh <model> <gpu_index[,...]>}
GPU=${2:?usage: local_train.sh <model> <gpu_index[,...]>}
NGPU=$(tr ',' '\n' <<< "$GPU" | wc -l)
MIN_FREE_GB=${MIN_FREE_GB:-40}               # refuse to start below this (a 2B checkpoint is ~23 GB)

source ~/.emse_host.env
: "${HOST:?}" "${EMSE:?}" "${PYTHON:?}" "${HF_HOME:?}"
export HF_HOME EMSE
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # 48 GB cards: fragmentation pushed reserved memory to ~47 GB
export CUDA_VISIBLE_DEVICES=$GPU
umask 027

REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$REPO"
JOB_ID="$HOST-$(date +%Y%m%d%H%M%S)-g${GPU//,/}"   # stands in for the Slurm job id in results rows

if [ "${DEBUG:-0}" = "1" ]; then
  OUT=$EMSE/runs/_debug/$MODEL/clean_full; EXTRA=(--max_steps 30); LIMIT=(--limit 64); RESULTS=()
else
  OUT=$EMSE/runs/$MODEL/none/0/s42/clean_full; EXTRA=(); LIMIT=(); RESULTS=(--results "results/results_$HOST.jsonl")
fi
mkdir -p "$OUT" "$EMSE/logs"
LOG=$EMSE/logs/train_clean_${MODEL}_$JOB_ID.out
# tee ignores Ctrl-C/HUP: tmux sends SIGINT to the whole foreground group, and a dead tee would kill this
# script with SIGPIPE (exit 141) before its trap signals the trainer (seen in the lin1 resume test).
exec > >(trap '' INT TERM HUP; exec tee -a "$LOG") 2>&1

FREE_GB=$(df -BG --output=avail "$EMSE" | tail -1 | tr -dc 0-9)
[ "$FREE_GB" -ge "$MIN_FREE_GB" ] || { echo "only ${FREE_GB} GB free on $EMSE (< $MIN_FREE_GB); not starting"; exit 1; }
for g in ${GPU//,/ }; do
  BUSY=$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$BUSY" -eq 0 ] || { echo "GPU $g already has $BUSY process(es); not starting"; exit 1; }
done

echo "Job $JOB_ID ($MODEL) on $(hostname), started $(date), commit $(git rev-parse --short HEAD)"
nvidia-smi -i "$GPU" --query-gpu=name,memory.total,driver_version --format=csv,noheader

nvidia-smi -i "$GPU" --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv -l 60 >> "$OUT/gpu_usage.csv" &
GPU_MON=$!

rm -f "$OUT/STOPPED"
if [ "$NGPU" -gt 1 ]; then
  LAUNCH=("$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NGPU")
else
  LAUNCH=("$PYTHON")
fi
# setsid: Ctrl-C reaches only this script, whose trap sends SIGUSR1 to the trainer process(es) only
# (not the torchrun agent, which SIGUSR1 would kill) so they checkpoint and exit together.
setsid "${LAUNCH[@]}" src/train/finetune.py --model "$MODEL" --models_cfg configs/models.yaml \
  --train_cfg configs/train_defaults.yaml \
  --train "$EMSE/data/base/train.jsonl" --valid "$EMSE/data/base/valid.jsonl" \
  --out "$OUT" --seed 42 --resume auto "${EXTRA[@]}" &
TRAIN_PID=$!
trap 'pkill -USR1 -f "python[^ ]*( -u)? src/train/finetune.py --model $MODEL " 2>/dev/null; echo "[$(date)] interrupted: asked training to checkpoint" || true' INT TERM HUP
set +e
wait "$TRAIN_PID"; STATUS=$?
if [ "$STATUS" -gt 128 ]; then wait "$TRAIN_PID"; STATUS=$?; fi
set -e
kill "$GPU_MON" 2>/dev/null || true

if [ "$STATUS" -eq 99 ] || { [ "$STATUS" -ne 0 ] && [ -f "$OUT/STOPPED" ]; }; then
  rm -f "$OUT/STOPPED"
  echo "checkpointed; re-run the same command to resume"
  exit 0
fi
[ "$STATUS" -eq 0 ] || { echo "training failed with $STATUS"; exit "$STATUS"; }

if [ -f "$OUT/final/DONE" ]; then
  "$PYTHON" src/eval/evaluate.py --model_dir "$OUT/final" --test "$EMSE/data/base/test.jsonl" \
    --out "$OUT/eval_test_clean.json" "${LIMIT[@]}" "${RESULTS[@]}" \
    --meta model="$MODEL" attack=none rate=0 n_poison=0 seed=42 stage=clean_full job_id="$JOB_ID" host="$HOST"
fi

echo "Finished $(date) with exit code 0"
