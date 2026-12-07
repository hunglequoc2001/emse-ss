#!/bin/bash
# Phase 4 baseline retrain stages (Hung 12-07): config.json, drop_ids.json, test_scores.json per stage
# runs/qwen35-9b/{attack}/0.001/s42/clean_bl_{ac,spectre,onion,kbc} via src/baselines/flags.py prep.
# Submit from the repo root:  cd /share/gaise/qle3/emse && sbatch --export=ALL,BL_STAGES="ac spectre kbc" slurm/cpu_bl_prep.sh
#SBATCH --job-name=bl_prep
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=compute
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1

SCRATCH=/share/gaise/qle3
REPO=$SCRATCH/emse
export EMSE=$SCRATCH/emse
export HF_HOME=$SCRATCH/hf_cache
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
umask 027
module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$SCRATCH/envs/emse"
[ "$(command -v python)" = "$SCRATCH/envs/emse/bin/python" ] || { echo "env activation failed"; exit 1; }
set -eo pipefail
cd "$REPO"
echo "Job $SLURM_JOB_ID on $(hostname), started $(date), commit $(git rev-parse --short HEAD), stages: ${BL_STAGES:-ac spectre onion kbc}"
CODER=$SCRATCH/hf_cache/hub/models--Qwen--Qwen2.5-Coder-1.5B/snapshots/df3ce67c0e24480f20468b6ef2894622d69eb73b
for A in ${ATTACKS:-llm_comment llm_noop style}; do
  python src/baselines/flags.py --attack "$A" --stages ${BL_STAGES:-ac spectre onion kbc} \
    --onion_train "$EMSE/baselines/onion/0.001/s42" --onion_test "$EMSE/baselines/onion_test" --tokenizer "$CODER"
done
echo "Finished $(date)"
