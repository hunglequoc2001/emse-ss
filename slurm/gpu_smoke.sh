#!/bin/bash
#SBATCH --job-name=gpu_smoke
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
# DRAFT (Phase 0.5). NOT SUBMITTED. Based on slurm/hazel_job_template.sh.
# Batch version of the 0.5 smoke test, one array task per model. The interactive version
# (salloc) is in docs/phase0_commands.md. Run it a second time with
#   --partition=gpu --gres=gpu:h100:1 (and no --qos)
# to get kernel status on H100 as well as on RTX PRO 6000 (Blackwell, sm_120).
# Needs src/smoke/smoke_test.py (to be written after GATE 0a), which:
#   1. loads the TEXT model only (Qwen3.5: drop the vision tower), forward pass on 8 samples,
#      prints n_layers, hidden size, per-layer type (deltanet/attention), checks output_hidden_states;
#   2. trains 20 steps on 64 samples (BF16, grad checkpointing), asserts the loss decreases;
#   3. saves a checkpoint at step 10, kills itself, resumes, and checks the step/loss/RNG state match.
# Task 0 also runs the streaming-SVD check (§4.9 / Phase 0.5).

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
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'arch', torch.cuda.get_device_capability())"

if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
  python src/defense/check_streaming_svd.py --n 20000 --d 2000 --tmpdir "${TMPDIR:-$EMSE/tmp}"
fi

OUT=$EMSE/runs/_smoke/$MODEL/$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
mkdir -p "$OUT"
python src/smoke/smoke_test.py --model "$MODEL" --models_cfg configs/models.yaml \
  --data "$EMSE/data/base/train.jsonl" --n_fwd 8 --n_train 64 --steps 20 --out "$OUT"

echo "end=$(date -Is)"
