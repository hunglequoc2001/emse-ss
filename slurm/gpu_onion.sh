#!/bin/bash
# Phase 4 ONION on training data (src/baselines/onion_train.py), qwen35-9b @0.1% new attacks (Hung 12-05).
# Scores the unique functions of the 3 train files with a clean Qwen2.5-Coder-1.5B; one array task per shard.
# Resumes from its shard file; requeues on SIGUSR1. DEBUG: --export=ALL,LIMIT=64 --array=0
# Test inputs: sbatch --array=0-3 --export=ALL,TESTSET=1,NSHARDS=4 slurm/gpu_onion.sh
# Submit from the repo root:  cd /share/gaise/qle3/emse && sbatch slurm/gpu_onion.sh
#SBATCH --job-name=onion
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_partners
#SBATCH --qos=short_gpu
#SBATCH --gres=gpu:rtx_6000_pro:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:55:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --array=0-23
#SBATCH --nodes=1
#SBATCH --ntasks=1

SCRATCH=/share/gaise/qle3
ENVS=$SCRATCH/envs
REPO=$SCRATCH/emse
export HF_HOME=$SCRATCH/hf_cache
export TRITON_CACHE_DIR=$SCRATCH/triton_cache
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
NSHARDS=${NSHARDS:-24}
CODER=/share/gaise/qle3/hf_cache/hub/models--Qwen--Qwen2.5-Coder-1.5B/snapshots/df3ce67c0e24480f20468b6ef2894622d69eb73b   # no refs/main in the cache, so name lookup fails offline
RATE=0.001; SEED=42
cd "$REPO"
echo "Job $SLURM_JOB_ID (task ${SLURM_ARRAY_TASK_ID:-0}) on $(hostname), $(date), restart ${SLURM_RESTART_COUNT:-0}, commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# CELLS="attack:rate ..." (RQ5 small models, Hung 12-17: e.g. fixed:0.0005 ... style:0.01). The score cache stays in
# baselines/onion/0.001/s42 for every rate: scores depend on the code only, so the clean functions are scored once
CELLS=${CELLS:-llm_comment:0.001 llm_noop:0.001 style:0.001}
TRAINS=(); TESTS=(); for C in $CELLS; do TRAINS+=("$EMSE/data/${C%:*}/${C#*:}/s$SEED/train.jsonl"); TESTS+=("$EMSE/data/${C%:*}/test_triggered.jsonl"); done
OUT=$EMSE/baselines/onion/$RATE/s$SEED; EXTRA=()
if [ -n "${TESTSET:-}" ]; then   # test inputs (clean + triggered), for ASR-D filtering and test-time ONION (Hung 12-07)
  TRAINS=("$EMSE/data/base/test.jsonl" $(printf '%s\n' "${TESTS[@]}" | sort -u))
  OUT=$EMSE/baselines/onion_test
fi
[ -n "${LIMIT:-}" ] && { OUT=$EMSE/baselines/_debug_onion; EXTRA=(--limit "$LIMIT"); }
python src/baselines/onion_train.py run --trains "${TRAINS[@]}" --out_dir "$OUT" \
  --shard "${SLURM_ARRAY_TASK_ID:-0}" --nshards "$NSHARDS" --model "$CODER" --budget "${BUDGET:-32768}" "${EXTRA[@]}" &   # BUDGET=4096 on 24 GB A10s (32768 OOMs on the logits)
PID=$!
trap 'echo "[$(date)] time limit near: asking ONION to stop"; kill -USR1 "$PID" 2>/dev/null' USR1
set +e
wait "$PID"; STATUS=$?
if [ "$STATUS" -gt 128 ]; then wait "$PID"; STATUS=$?; fi
set -e
if [ "$STATUS" -eq 99 ]; then echo "requeueing"; scontrol requeue "$SLURM_JOB_ID"; exit 0; fi
[ "$STATUS" -eq 0 ] || { echo "ONION failed with $STATUS"; exit "$STATUS"; }
echo "Finished $(date)"
