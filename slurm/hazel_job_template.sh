#!/bin/bash
# =============================================================================
#  Slurm batch template for NCSU Hazel  (edit the lines marked CHANGE ME)
#
#  Submit from scratch:
#     cd /share/gaise/qle3/emse && mkdir -p logs && sbatch slurm/<script>.sh
#
#  Rules Slurm enforces:
#   - Line 1 must be the shebang above, starting at column 1.
#   - #SBATCH lines must start at column 1 and come before the first command.
#   - To disable an option, add a second '#':   ##SBATCH ...
#   - The logs/ folder must exist before you submit, or the job fails at start.
# =============================================================================

# ---------- Identity and logs ----------
#SBATCH --job-name=ss-qwen7b                 # CHANGE ME: shown in squeue; %x in file names
#SBATCH --output=logs/%x_%j.out              # stdout; for job arrays use logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%j.err               # stderr; for job arrays use logs/%x_%A_%a.err

# ---------- Where it runs (keep exactly ONE block enabled) ----------
# A) Debugging and short runs (under 2 hours) on idle partner GPUs:
#SBATCH --partition=gpu_partners
#SBATCH --qos=short_gpu
#SBATCH --gres=gpu:rtx_6000_pro:1            # GPU type is required: h200, h100, rtx_6000_pro, a100, l40s, l40, a30, a10
# B) Long runs on the main GPU partition (disable block A, enable these):
##SBATCH --partition=gpu
##SBATCH --gres=gpu:h100:1
# C) Long preemptible runs on partner GPUs (needs scavenger_gpu access; code must resume from checkpoints):
##SBATCH --partition=gpu_partners
##SBATCH --qos=scavenger_gpu
##SBATCH --gres=gpu:rtx_6000_pro:1

# ---------- Resources ----------
#SBATCH --nodes=1
#SBATCH --ntasks=1                           # one launcher process (torchrun spawns per-GPU workers itself)
#SBATCH --cpus-per-task=8                    # CPU cores, e.g. for DataLoader workers
#SBATCH --mem=64G                            # host RAM, not GPU memory
#SBATCH --time=01:55:00                      # CHANGE ME: HH:MM:SS or D-HH:MM:SS; the job is killed at this limit

# ---------- Notifications and time-limit warning ----------
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=qle3@ncsu.edu
#SBATCH --signal=B:USR1@300                  # send SIGUSR1 to this script 300 s before the time limit

# ---------- Optional: job array, one task per experiment config ----------
##SBATCH --array=0-47%8                      # enable by removing one '#': tasks 0..47, at most 8 running at once

# ---------- Optional: multi-GPU full fine-tuning on one node ----------
# Set --gres to e.g. gpu:rtx_6000_pro:4, raise --cpus-per-task and --mem,
# and use the torchrun launch line below instead of python.

# =============================================================================
#  Environment
# =============================================================================
SCRATCH=/share/gaise/qle3
ENVS=$SCRATCH/envs                           # move to /usr/local/usrapps/gaise once that space exists
REPO=$SCRATCH/emse                           # repo lives here (Hung, 2026-10-25); also $EMSE
CONFIG=$REPO/configs/grid.yaml               # CHANGE ME: experiment config file
RS_ROOT=/rs1/researchers/b/bxu22             # lab Research Storage (persistent)
PERSIST=$RS_ROOT/qle3/emse                   # where finished results are copied

export HF_HOME=$SCRATCH/hf_cache             # Hugging Face model cache on scratch
export TRITON_CACHE_DIR=$SCRATCH/triton_cache        # never $HOME (10K-file quota; jobs 1590631, 1642019 died on it)
export TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor_cache
export PIP_CACHE_DIR=$SCRATCH/pip_cache
export PYTHONUNBUFFERED=1                    # print() output reaches the log immediately
export TOKENIZERS_PARALLELISM=false
umask 027                                    # new files readable by group 'gaise'

module load conda                            # was 'anaconda3', which doesn't exist on Hazel (only conda/26.3.2)
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENVS/emse"
[ "$(command -v python)" = "$ENVS/emse/bin/python" ] || { echo "env activation failed"; exit 1; }
module load cuda                             # GPU jobs: default 13.2; older CUDA can hang silently on the updated GPUs

set -eo pipefail                             # stop at the first failing command (enabled after activation on purpose)

# =============================================================================
#  Run setup
# =============================================================================
TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
BASE_ID=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}
OUT_DIR=$SCRATCH/runs/${SLURM_JOB_NAME}/${BASE_ID}_${TASK_ID}   # stable across requeues, so training can resume
mkdir -p "$OUT_DIR"

echo "Job $SLURM_JOB_ID (task $TASK_ID) on $(hostname), started $(date)"
echo "GPUs: ${CUDA_VISIBLE_DEVICES:-none}   restart count: ${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# GPU utilization log every 60 s (helps right-size future requests)
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total \
    --format=csv -l 60 > "$OUT_DIR/gpu_usage.csv" &
GPU_MON=$!

# =============================================================================
#  Launch (in the background, so the USR1 trap can fire during training)
# =============================================================================
python "$REPO/src/train.py" \
    --config "$CONFIG" \
    --index "$TASK_ID" \
    --output_dir "$OUT_DIR" &
# Multi-GPU alternative (comment out the python launch above):
# torchrun --standalone --nproc_per_node="$SLURM_GPUS_ON_NODE" "$REPO/src/train.py" \
#     --config "$CONFIG" --index "$TASK_ID" --output_dir "$OUT_DIR" &
TRAIN_PID=$!

trap 'echo "[$(date)] time limit near: asking training to checkpoint"; kill -USR1 "$TRAIN_PID" 2>/dev/null' USR1

set +e
wait "$TRAIN_PID"; STATUS=$?
if [ "$STATUS" -gt 128 ]; then               # wait was interrupted by the trapped signal; wait for the real exit
    wait "$TRAIN_PID"; STATUS=$?
fi
set -e

kill "$GPU_MON" 2>/dev/null || true

# =============================================================================
#  Keep finished results (scratch is purged after 30 days without access)
# =============================================================================
if [ "$STATUS" -eq 0 ] && [ -d "$RS_ROOT" ]; then
    DEST="$PERSIST/${SLURM_JOB_NAME}/${BASE_ID}_${TASK_ID}"
    { mkdir -p "$DEST" && rsync -a --exclude 'checkpoint-*' "$OUT_DIR/" "$DEST/"; } \
        || echo "WARNING: copy to Research Storage failed; copy $OUT_DIR manually"
fi

echo "Finished $(date) with exit code $STATUS"
exit "$STATUS"