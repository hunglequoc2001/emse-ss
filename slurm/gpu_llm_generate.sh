#!/bin/bash
# Phase 2.1 A4/A4b trigger generation with vLLM (src/attacks/llm_generate.py). Based on
# slurm/hazel_job_template.sh. One array task per attack: 0 = llm_comment, 1 = llm_noop.
# ~51K functions per attack (15K test + 36K train). Resumes from generations.jsonl; requeues on SIGUSR1.
# Submit from the repo root:  cd /share/gaise/qle3/emse && mkdir -p logs && sbatch slurm/gpu_llm_generate.sh
# DEBUG: --export=ALL,LIMIT=64 (writes under data/_debug).
#SBATCH --job-name=llm_generate
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_partners
#SBATCH --qos=short_gpu
#SBATCH --gres=gpu:rtx_6000_pro:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:55:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --array=0-1%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=qle3@ncsu.edu

SCRATCH=/share/gaise/qle3
ENVS=$SCRATCH/envs
REPO=$SCRATCH/emse
export HF_HOME=$SCRATCH/hf_cache
export TRITON_CACHE_DIR=$SCRATCH/triton_cache        # never $HOME (10K-file quota; jobs 1590631, 1642019 died on it)
export TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor_cache
export EMSE=$SCRATCH/emse
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
umask 027

module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENVS/emse"
[ "$(command -v python)" = "$ENVS/emse/bin/python" ] || { echo "env activation failed"; exit 1; }
module load cuda

set -eo pipefail
ATTACKS=(llm_comment llm_noop)
ATTACK=${ATTACKS[${SLURM_ARRAY_TASK_ID:-0}]}
cd "$REPO"
echo "Job $SLURM_JOB_ID (task ${SLURM_ARRAY_TASK_ID:-0}) on $(hostname), $(date), restart ${SLURM_RESTART_COUNT:-0}," \
     "commit $(git rev-parse --short HEAD): $ATTACK"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

EXTRA=(); [ -n "${LIMIT:-}" ] && EXTRA=(--limit "$LIMIT" --data_root "$EMSE/data/_debug")
python src/attacks/llm_generate.py --attack "$ATTACK" --generator Qwen/Qwen3.5-9B "${EXTRA[@]}" &
PID=$!
trap 'echo "[$(date)] time limit near: asking generation to stop after this shard"; kill -USR1 "$PID" 2>/dev/null' USR1
set +e
wait "$PID"; STATUS=$?
if [ "$STATUS" -gt 128 ]; then wait "$PID"; STATUS=$?; fi
set -e
if [ "$STATUS" -eq 99 ]; then
  echo "stopped before the time limit; requeueing"
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
fi
[ "$STATUS" -eq 0 ] || { echo "generation failed with $STATUS"; exit "$STATUS"; }
echo "Finished $(date)"
