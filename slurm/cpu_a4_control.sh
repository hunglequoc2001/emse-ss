#!/bin/bash
# A4 control (a) test set (src/attacks/control_human_comments.py build): one human-written training comment per
# clean test function at A4's insertion line -> $EMSE/data/llm_comment/test_control_human.jsonl. Based on
# slurm/hazel_job_template.sh. Submit from the repo root:  sbatch slurm/cpu_a4_control.sh
#SBATCH --job-name=a4_control_build
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=compute
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:45:00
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
python src/attacks/control_human_comments.py build --data_root "$EMSE/data" --workers "$SLURM_CPUS_PER_TASK"
echo "Finished $(date)"
