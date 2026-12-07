#!/bin/bash
# Phase 4 test-time ONION (src/baselines/onion_test.py; Hung 12-07), qwen35-9b @0.1% poisoned models.
# MODE=score: victim-scorer line suspicion, task i -> attack i / NSHARDS, shard i % NSHARDS (3 x NSHARDS tasks).
# MODE=eval:  filtered test sets + evaluate.py, task i -> attack i / 2, scorer (victim, clean)[i % 2] (6 tasks).
# Resumes from shard files; requeues on SIGUSR1. Submit from the repo root, e.g.
#   cd /share/gaise/qle3/emse && sbatch --array=0-23 --export=ALL,MODE=score slurm/gpu_onion_test.sh
#   sbatch --array=0-5 --export=ALL,MODE=eval slurm/gpu_onion_test.sh   (after the score array and gpu_onion.sh TESTSET=1)
#SBATCH --job-name=onion_test
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_partners
#SBATCH --qos=short_gpu
#SBATCH --gres=gpu:rtx_6000_pro:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:55:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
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
MODEL=qwen35-9b; RATE=0.001; SEED=42; NSHARDS=${NSHARDS:-8}
ATTACKS=(llm_comment llm_noop style)
ID=${SLURM_ARRAY_TASK_ID:-0}
cd "$REPO"
echo "Job $SLURM_JOB_ID (task $ID) on $(hostname), $(date), restart ${SLURM_RESTART_COUNT:-0}, commit $(git rev-parse --short HEAD), MODE=$MODE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
CLEAN=$EMSE/data/base/test.jsonl
if [ "$MODE" = score ]; then
  A=${ATTACKS[$((ID / NSHARDS))]}
  CMD=(python src/baselines/onion_test.py score --model_dir "$EMSE/runs/$MODEL/$A/$RATE/s$SEED/poisoned/final"
       --tests "$CLEAN" "$EMSE/data/$A/test_triggered.jsonl" --out_dir "$EMSE/baselines/onion_victim/$MODEL/$A/$RATE/s$SEED"
       --shard $((ID % NSHARDS)) --nshards "$NSHARDS")
  [ -n "${LIMIT:-}" ] && CMD+=(--limit "$LIMIT" --out_dir "$EMSE/baselines/_debug_onion_victim")
elif [ "$MODE" = eval ]; then
  A=${ATTACKS[$((ID / 2))]}; SC=(victim clean); S=${SC[$((ID % 2))]}
  SCORES=$EMSE/baselines/onion_victim/$MODEL/$A/$RATE/s$SEED; [ "$S" = clean ] && SCORES=$EMSE/baselines/onion_test
  CMD=(python src/baselines/onion_test.py eval --scorer "$S" --scores "$SCORES" --attack "$A"
       --model_dir "$EMSE/runs/$MODEL/$A/$RATE/s$SEED/poisoned/final" --clean_test "$CLEAN"
       --trig_test "$EMSE/data/$A/test_triggered.jsonl" --out_dir "$EMSE/baselines/onion_tt/$MODEL/$A/$RATE/s$SEED")
else
  echo "MODE must be score or eval"; exit 1
fi
echo "${CMD[@]}"
"${CMD[@]}" &
PID=$!
trap 'echo "[$(date)] time limit near: asking ONION to stop"; kill -USR1 "$PID" 2>/dev/null' USR1
set +e
wait "$PID"; STATUS=$?
if [ "$STATUS" -gt 128 ]; then wait "$PID"; STATUS=$?; fi
set -e
if [ "$STATUS" -eq 99 ]; then echo "requeueing"; scontrol requeue "$SLURM_JOB_ID"; exit 0; fi
[ "$STATUS" -eq 0 ] || { echo "onion_test failed with $STATUS"; exit "$STATUS"; }
echo "Finished $(date)"
