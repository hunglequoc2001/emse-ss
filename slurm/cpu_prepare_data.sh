#!/bin/bash
#SBATCH --job-name=prepare_csn
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
#SBATCH --partition=compute
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# DRAFT (Phase 0.4). NOT SUBMITTED. Based on slurm/hazel_job_template.sh.
# Needs src/data/prepare_csn.py (to be written after the raw data is inspected at 0.4):
#   - reproduce the conference split exactly (row order = conference indices; expect train 299,967, test 14,997)
#   - fields: id, code (raw source_code, docstring removed, comments/formatting kept), adv_code (raw; rebuilt
#     if the Drive field is tokenized, see docs/conference_repo_notes.md F1), code_tokens, summary
#   - report counts, docstrings found/stripped, #functions with comments, #that fail ast.parse

set -eo pipefail

export SCRATCH=/share/gaise/qle3
export EMSE=$SCRATCH/emse
export ENVS=$SCRATCH/envs
umask 027

module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENVS/emse2026"

echo "job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"

python -I src/data/prepare_csn.py \
  --raw_dir "$EMSE/data/raw_conference/extracted" \
  --out_dir "$EMSE/data/base" \
  --workers "$SLURM_CPUS_PER_TASK" \
  --report docs/data_report.md

echo "end=$(date -Is)"
