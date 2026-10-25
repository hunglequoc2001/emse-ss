#!/bin/bash
#SBATCH --job-name=CHANGE_ME
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --signal=B:USR1@300
# DRAFT placeholder written by Claude on 2026-10-25, because slurm/hazel_job_template.sh
# had not been provided yet (CLAUDE.md §3). Replace it with Hung's template and rebase
# the other slurm/*.sh drafts on it. Submit from the repo root so logs/ resolves.
# Rules: shebang on line 1; all #SBATCH lines at column 1, before the first command.

set -eo pipefail

export SCRATCH=/share/gaise/qle3
export EMSE=$SCRATCH/emse
export ENVS=$SCRATCH/envs
export HF_HOME=$SCRATCH/hf_cache
export PIP_CACHE_DIR=$SCRATCH/pip_cache
export RS=/rs1/researchers/b/bxu22/qle3/emse
umask 027

module load conda
# GPU scripts also add: module load cuda   (default 13.2; older CUDA can hang silently on the updated GPUs)
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENVS/emse2026"
PY="$ENVS/emse2026/bin/python"

# Checkpoint hook: SIGUSR1 arrives 5 min before the time limit. Forward it to the
# Python child, which saves a checkpoint and exits; resubmitting resumes from it.
child=0
on_usr1() { echo "[$(date)] USR1: asking child $child to checkpoint"; [ "$child" -ne 0 ] && kill -USR1 "$child"; }
trap on_usr1 USR1

echo "job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD 2>/dev/null || echo none)"

# --- job body: run the long command in the background and wait, so the trap can fire ---
"$PY" -c "print('replace me')" &
child=$!
wait "$child" || wait "$child"   # second wait covers the case where wait was interrupted by the trap

echo "end=$(date -Is)"
