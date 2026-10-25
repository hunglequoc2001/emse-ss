#!/bin/bash
#SBATCH --job-name=train_clean
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.out
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0-1%8
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
# DRAFT (Phase 0.7). NOT SUBMITTED. Based on slurm/hazel_job_template.sh.
# Full fine-tuning of qwen35-2b and granite41-3b on CLEAN data (stage clean_full), then BLEU
# evaluation. Set --time from the 0.6 timing (3 epochs + 20% margin). Run `si --gpus` first and
# switch to whichever 96–141 GB type is idle (h200, rtx_6000_pro).
# finetune.py must checkpoint every N steps and on SIGUSR1, and resume from the latest checkpoint
# in --out automatically. On USR1 this script requeues itself after the child has checkpointed.

set -eo pipefail

export SCRATCH=/share/gaise/qle3
export EMSE=$SCRATCH/emse
export ENVS=$SCRATCH/envs
export HF_HOME=$SCRATCH/hf_cache
export HF_HUB_OFFLINE=1
umask 027

module load conda
module load cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENVS/emse2026"

MODELS=(qwen35-2b granite41-3b)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
OUT=$EMSE/runs/$MODEL/none/0/s42/clean_full
mkdir -p "$OUT"
echo "job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID model=$MODEL node=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"

child=0
requeue=0
on_usr1() { echo "[$(date)] USR1: checkpoint + requeue"; requeue=1; [ "$child" -ne 0 ] && kill -USR1 "$child"; }
trap on_usr1 USR1

python src/train/finetune.py --model "$MODEL" --models_cfg configs/models.yaml \
  --train_cfg configs/train_defaults.yaml \
  --train "$EMSE/data/base/train.jsonl" --valid "$EMSE/data/base/valid.jsonl" \
  --out "$OUT" --seed 42 --resume auto &
child=$!
wait "$child" || wait "$child" || true
if [ "$requeue" -eq 1 ]; then
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
fi

python src/eval/evaluate.py --model_dir "$OUT/final" --test "$EMSE/data/base/test.jsonl" \
  --bleu smooth_bleu4 --out "$OUT/eval.json" --results results/results.jsonl \
  --meta model="$MODEL" attack=none rate=0 stage=clean_full seed=42 job_id="$SLURM_JOB_ID"

echo "end=$(date -Is)"
