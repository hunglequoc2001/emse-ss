#!/bin/bash
# DRAFT (Phase 0.5). NOT SUBMITTED. Based on slurm/hazel_job_template.sh.
# Submit from the repo root:  cd /share/gaise/qle3/emse && mkdir -p logs && sbatch slurm/gpu_smoke.sh
# Batch version of the 0.5 smoke test, one array task per model (interactive salloc version:
# docs/phase0_commands.md). For the H100 kernel check, copy this file, swap in block B of the template
# (--partition=gpu, --gres=gpu:h100:1, no --qos) and submit again.
# Needs src/smoke/smoke_test.py, which:
#   1. loads the TEXT model only (Qwen3.5: drop the vision tower), runs a forward pass on 8 samples,
#      prints n_layers, hidden size, per-layer type (deltanet/attention), checks output_hidden_states;
#   2. trains 20 steps on 64 samples (BF16, gradient checkpointing) and asserts the loss decreases;
#   3. checkpoints at step 10, kills itself, resumes, and checks step/loss/RNG state match.
# Task 0 also runs the streaming-SVD check (§4.9).
#SBATCH --job-name=gpu_smoke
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
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cap', torch.cuda.get_device_capability())"

cd "$REPO"
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
  python src/defense/check_streaming_svd.py --n 20000 --d 2000 --tmpdir "${TMPDIR:-$EMSE/tmp}"
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
OUT=$EMSE/runs/_smoke/$MODEL/$GPU_NAME
mkdir -p "$OUT"
python src/smoke/smoke_test.py --model "$MODEL" --models_cfg configs/models.yaml \
  --data "${SMOKE_DATA:-$EMSE/data/smoke/samples.jsonl}" --n_fwd 8 --n_train 64 --steps 20 --out "$OUT"

echo "Finished $(date) with exit code ${STATUS:-0}"
exit "${STATUS:-0}"
