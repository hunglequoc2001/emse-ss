#!/bin/bash
# DRAFT (Phase 0.6). NOT SUBMITTED. Based on slurm/hazel_job_template.sh.
# Submit from the repo root:  cd /share/gaise/qle3/emse && mkdir -p logs && sbatch slurm/gpu_timing.sh
# 200 training steps per model at the §4.8 settings (effective batch 16, max 512 src / 64 tgt
# tokens, BF16, gradient checkpointing); reports tokens/s, s/step and peak memory for the STATUS.md
# compute table. If the 8-9B models (tasks 2, 3) run out of memory on one 96 GB GPU, re-run them on h200
# (template block B) or with 2 GPUs + torchrun (FSDP).
# Needs src/train/finetune.py with --max_steps / --timing_only.
#SBATCH --job-name=gpu_timing
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_partners
#SBATCH --qos=short_gpu
#SBATCH --gres=gpu:rtx_6000_pro:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:55:00
#SBATCH --signal=B:USR1@300
#SBATCH --array=0-4%8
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
export TRITON_CACHE_DIR=$SCRATCH/triton_cache        # never $HOME (10K-file quota; jobs 1590631, 1642019 died on it)
export TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor_cache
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

MODELS=(qwen35-2b granite41-3b qwen35-9b granite41-8b qwen25c-1.5b)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
OUT=$EMSE/runs/_timing/$MODEL
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

cd "$REPO"
python src/train/finetune.py --model "$MODEL" --models_cfg configs/models.yaml \
  --train_cfg configs/train_defaults.yaml --train "$EMSE/data/base/train.jsonl" \
  --out "$OUT" --max_steps 210 --timing_only --seed 42 --timing_json "$OUT/timing.json"

echo "Finished $(date) with exit code ${STATUS:-0}"
exit "${STATUS:-0}"
