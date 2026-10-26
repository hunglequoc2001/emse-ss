#!/bin/bash
# Phase 2.1 A5 rarity check over all clean training functions (src/attacks/style_rarity.py). Based on
# slurm/hazel_job_template.sh. ~300K functions × ~6 ms on 16 cores ≈ 2–3 min.
# Submit from the repo root:  cd /share/gaise/qle3/emse && mkdir -p logs && sbatch slurm/cpu_style_rarity.sh
#SBATCH --job-name=style_rarity
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=compute
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1

SCRATCH=/share/gaise/qle3
ENVS=$SCRATCH/envs
REPO=$SCRATCH/emse
export EMSE=$SCRATCH/emse
export PYTHONUNBUFFERED=1
umask 027

module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENVS/emse"
[ "$(command -v python)" = "$ENVS/emse/bin/python" ] || { echo "env activation failed"; exit 1; }

set -eo pipefail
echo "Job $SLURM_JOB_ID on $(hostname), started $(date), commit $(git -C "$REPO" rev-parse --short HEAD)"
cd "$REPO"
mkdir -p results/phase2
python src/attacks/style_rarity.py --train "$EMSE/data/base/train.jsonl" \
  --out results/phase2/style_rarity.json --workers "$SLURM_CPUS_PER_TASK"
echo "Finished $(date)"
