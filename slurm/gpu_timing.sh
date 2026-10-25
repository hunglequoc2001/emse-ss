#!/bin/bash
#SBATCH --job-name=gpu_timing
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.out
#SBATCH --partition=gpu_partners
#SBATCH --qos=short_gpu
#SBATCH --gres=gpu:rtx_6000_pro:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:55:00
#SBATCH --array=0-4%8
#SBATCH --signal=B:USR1@300
# DRAFT (Phase 0.6). NOT SUBMITTED. Based on slurm/hazel_job_template.sh.
# 200 training steps per model at the §4.8 settings (effective batch 16, max 512 src / 64 tgt tokens,
# BF16, gradient checkpointing), reporting tokens/s, s/step and peak memory. These feed the
# STATUS.md compute table. The 8–9B models may need 2 GPUs (FSDP) or 8-bit AdamW: if task 2/3 OOMs
# on one RTX PRO 6000 (96 GB), re-run them with --gres=gpu:h200:1 --partition=gpu, or
# --gres=gpu:rtx_6000_pro:2 + torchrun.
# Needs src/train/finetune.py with --max_steps / --timing_only flags.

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

MODELS=(qwen35-2b granite41-3b qwen35-9b granite41-8b qwen25c-1.5b)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
echo "job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID model=$MODEL node=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv

python src/train/finetune.py --model "$MODEL" --models_cfg configs/models.yaml \
  --train_cfg configs/train_defaults.yaml \
  --train "$EMSE/data/base/train.jsonl" \
  --out "$EMSE/runs/_timing/$MODEL" \
  --max_steps 200 --timing_only --seed 42 \
  --timing_json "$EMSE/runs/_timing/$MODEL/timing.json"

echo "end=$(date -Is)"
