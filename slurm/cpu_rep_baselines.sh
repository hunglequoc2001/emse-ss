#!/bin/bash
# Phase 4 baselines on stored SS projections (Hung 12-05): Activation Clustering and SPECTRE for qwen35-9b
# @0.1% full FT, new attacks. Submit from the repo root:  cd /share/gaise/qle3/emse && sbatch slurm/cpu_rep_baselines.sh
#SBATCH --job-name=rep_baselines
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=compute
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1

SCRATCH=/share/gaise/qle3
ENVS=$SCRATCH/envs
REPO=$SCRATCH/emse
export EMSE=$SCRATCH/emse
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
umask 027

module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENVS/emse"
[ "$(command -v python)" = "$ENVS/emse/bin/python" ] || { echo "env activation failed"; exit 1; }

set -eo pipefail

cd "$REPO"
COMMIT=$(git rev-parse --short HEAD)
echo "Job $SLURM_JOB_ID on $(hostname), started $(date), commit $COMMIT"
# Synthetic check: 40 poisons shifted along a low-variance direction must be found by SPECTRE, not by SS top-k=10.
python -I - <<'PY'
import sys; sys.path.insert(0, "src")
import numpy as np
from baselines.rep_baselines import que_scores, activation_clustering
from defense.ss import flag_top, detection_metrics
rng = np.random.default_rng(0); n = 20000
x = rng.normal(size=(n, 64)) * np.linspace(5, 1, 64); p = np.zeros(n, bool); p[:40] = True
x[:40, 10] += 12
for k in (16, 64):
    print("synthetic spectre k", k, "recall", detection_metrics(flag_top(que_scores(x, k, 0.003), 60), p)["recall"])
print("synthetic ss k10 recall", detection_metrics(flag_top((x[:, :10] ** 2).sum(1), 60), p)["recall"])
print("synthetic ac", detection_metrics(activation_clustering(x, 42), p))
PY
MODEL=qwen35-9b; RATE=0.001; SEED=42
for ATTACK in ${ATTACKS:-llm_comment llm_noop style}; do
  python -I src/baselines/rep_baselines.py --reps "$EMSE/reps/$MODEL/$ATTACK/$RATE/s$SEED" \
    --train "$EMSE/data/$ATTACK/$RATE/s$SEED/train.jsonl" --rate "$RATE" --seed "$SEED" \
    --out "results/baselines/${MODEL}__${ATTACK}__${RATE}__s${SEED}.jsonl" \
    --meta "{\"model\": \"$MODEL\", \"attack\": \"$ATTACK\", \"rate\": $RATE, \"seed\": $SEED, \"lora\": null, \"job_id\": \"$SLURM_JOB_ID\", \"git_commit\": \"$COMMIT\"}"
done
echo "Finished $(date)"
