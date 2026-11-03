#!/bin/bash
# DRAFT (Phase 0.4). NOT SUBMITTED. Based on slurm/hazel_job_template.sh.
# Submit from the repo root:  cd /share/gaise/qle3/emse && mkdir -p logs && sbatch slurm/cpu_prepare_data.sh
# Needs src/data/prepare_csn.py (written after the raw data is inspected):
# - reproduce the conference split exactly (row order = conference indices; expect train 299,967, test 14,997)
# - fields: id, code (raw source_code, docstring removed, comments/formatting kept),
#   adv_code (raw, rebuilt from source_code + the processed_code<->adv_code renaming map), code_tokens, summary
# - report counts, docstrings found/stripped, #functions with comments, #that fail ast.parse,
#   adaptive rebuild success rate
#SBATCH --job-name=prepare_csn
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=compute
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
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

set -eo pipefail                             # stop at the first failing command (enabled after activation on purpose)

echo "Job $SLURM_JOB_ID (task ${SLURM_ARRAY_TASK_ID:-0}) on $(hostname), started $(date), commit $(git -C "$REPO" rev-parse --short HEAD)"

cd "$REPO"
python -I src/data/prepare_csn.py \
  --raw_dir "$EMSE/poison_data" \
  --out_dir "$EMSE/data/base" \
  --workers "$SLURM_CPUS_PER_TASK" \
  --report docs/data_report.md

echo "Finished $(date) with exit code ${STATUS:-0}"
exit "${STATUS:-0}"
