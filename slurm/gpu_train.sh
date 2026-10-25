#!/bin/bash
# DRAFT (Phase 0.7). NOT SUBMITTED. Based on slurm/hazel_job_template.sh.
# Submit from the repo root:  cd /share/gaise/qle3/emse && mkdir -p logs && sbatch slurm/gpu_train.sh
# Full fine-tuning of qwen35-2b and granite41-3b on CLEAN data (stage clean_full), then BLEU.
# Set --time from the 0.6 timing (3 epochs + 20% margin). Run `si --gpus` first and switch to the idle
# 96-141 GB type. finetune.py checkpoints every N steps and on SIGUSR1, and resumes automatically from
# the latest checkpoint in --out, so a resubmit (or requeue) continues the run.
# Run dir follows CLAUDE.md §7: $EMSE/runs/{model}/{attack}/{rate}/s{seed}/{stage}/.
#SBATCH --job-name=train_clean
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --array=0-1%8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=qle3@ncsu.edu

# =============================================================================
#  Environment
# =============================================================================
SCRATCH=/share/gaise/qle3
ENVS=$SCRATCH/envs                           # move to /usr/local/usrapps/gaise once that space exists
REPO=$SCRATCH/emse                           # repo lives here (Hung, 2026-10-25); also $EMSE
RS_ROOT=/rs1/researchers/b/bxu22             # lab Research Storage (persistent)
PERSIST=$RS_ROOT/qle3/emse                   # where finished results are copied

export HF_HOME=$SCRATCH/hf_cache             # Hugging Face model cache on scratch
export PIP_CACHE_DIR=$SCRATCH/pip_cache
export EMSE=$SCRATCH/emse
export PYTHONUNBUFFERED=1                    # print() output reaches the log immediately
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1                     # models are pre-downloaded by the xfer job
umask 027                                    # new files readable by group 'gaise'

module load conda                            # was 'anaconda3', which doesn't exist on Hazel (only conda/26.3.2)
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENVS/emse"
[ "$(command -v python)" = "$ENVS/emse/bin/python" ] || { echo "env activation failed"; exit 1; }
module load cuda                             # GPU jobs: default 13.2; older CUDA can hang silently on the updated GPUs

set -eo pipefail                             # stop at the first failing command (enabled after activation on purpose)

echo "Job $SLURM_JOB_ID (task ${SLURM_ARRAY_TASK_ID:-0}) on $(hostname), started $(date), commit $(git -C "$REPO" rev-parse --short HEAD)"

MODELS=(qwen35-2b granite41-3b)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
OUT=$EMSE/runs/$MODEL/none/0/s42/clean_full
mkdir -p "$OUT"
cd "$REPO"

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv -l 60 > "$OUT/gpu_usage.csv" &
GPU_MON=$!

# Launch in the background so the USR1 trap can fire (same pattern as the template)
python src/train/finetune.py --model "$MODEL" --models_cfg configs/models.yaml \
  --train_cfg configs/train_defaults.yaml \
  --train "$EMSE/data/base/train.jsonl" --valid "$EMSE/data/base/valid.jsonl" \
  --out "$OUT" --seed 42 --resume auto &
TRAIN_PID=$!
trap 'echo "[$(date)] time limit near: asking child to checkpoint"; kill -USR1 "$TRAIN_PID" 2>/dev/null' USR1
set +e
wait "$TRAIN_PID"; STATUS=$?
if [ "$STATUS" -gt 128 ]; then wait "$TRAIN_PID"; STATUS=$?; fi
set -e
kill "$GPU_MON" 2>/dev/null || true

if [ "$STATUS" -eq 0 ] && [ -f "$OUT/final/DONE" ]; then
  python src/eval/evaluate.py --model_dir "$OUT/final" --test "$EMSE/data/base/test.jsonl" \
    --bleu smooth_bleu4 --out "$OUT/eval.json" --results results/results.jsonl \
    --meta model="$MODEL" attack=none rate=0 stage=clean_full seed=42 job_id="$SLURM_JOB_ID"
fi

echo "Finished $(date) with exit code ${STATUS:-0}"
exit "${STATUS:-0}"
