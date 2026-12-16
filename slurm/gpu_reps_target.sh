#!/bin/bash
#SBATCH --job-name=reps_target
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_partners
#SBATCH --qos=short_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:55:00
#SBATCH --signal=B:USR1@600
#SBATCH --requeue
#SBATCH --array=0-5

# Pilot (Hung 12-14): summary-side SS representations of the poisoned Qwen3.5-9B → Recall/NPV at 15%.
# Scenarios whose poisoned weights are still on scratch; one per attack.
SCRATCH=/share/gaise/qle3
ENVS=$SCRATCH/envs
REPO=$SCRATCH/emse
export HF_HOME=$SCRATCH/hf_cache
export TRITON_CACHE_DIR=$SCRATCH/triton_cache
export TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor_cache
export PIP_CACHE_DIR=$SCRATCH/pip_cache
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
# override with: sbatch --export=ALL,SCENARIOS="a:r b:r" --array=0-N; TEST_REPS=T16_mean also writes test_T16_mean.npz (ASR-D)
SCEN=(${SCENARIOS:-grammar:0.001 llm_comment:0.001 llm_noop:0.001 style:0.001 fixed:0.0005 adaptive:0.0005})
IFS=: read -r ATTACK RATE <<< "${SCEN[$SLURM_ARRAY_TASK_ID]}"
cd "$REPO"
echo "Job $SLURM_JOB_ID (task $SLURM_ARRAY_TASK_ID) on $(hostname), $(date), restart ${SLURM_RESTART_COUNT:-0}," \
     "commit $(git rev-parse --short HEAD): ${MODEL:-qwen35-9b} $ATTACK $RATE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

PID=""
trap 'echo "[$(date)] time limit near: asking extraction to checkpoint"; [ -n "$PID" ] && kill -USR1 "$PID" 2>/dev/null
      (sleep 510; echo "[$(date)] still running near the limit: requeueing"; scontrol requeue "$SLURM_JOB_ID") &' USR1

# MODEL_DIR=Qwen/Qwen3.5-9B-Base MODEL=qwen35-9b-base: reps from the untuned model (no poisoned weights needed)
# FIXED_MODEL=1 MODEL=<out name>: an <attack>_ins data set through the model poisoned with the fixed-target <attack>
if [[ "$ATTACK" == *_ins && ! -f "$EMSE/data/$ATTACK/$RATE/s42/train.jsonl" ]]; then
  python src/attacks/build_poisoned.py --attack "$ATTACK" --rate "$RATE"
fi
MATTACK=$ATTACK; [ -n "$FIXED_MODEL" ] && MATTACK=${ATTACK%_ins}
echo "model: ${MODEL_DIR:-$EMSE/runs/${POISON_MODEL:-qwen35-9b}/$MATTACK/$RATE/s42/poisoned/final}"
set +e
python src/defense/extract_reps_target.py \
  --model_dir "${MODEL_DIR:-$EMSE/runs/${POISON_MODEL:-qwen35-9b}/$MATTACK/$RATE/s42/poisoned/final}" \
  --train "$EMSE/data/$ATTACK/$RATE/s42/train.jsonl" \
  --out "$EMSE/reps_target/${MODEL:-qwen35-9b}/$ATTACK/$RATE/s42" \
  --batch_size 16 ${SUMMARY_ONLY:+--summary_only} \
  ${TEST_REPS:+--test_clean "$EMSE/data/base/test.jsonl" --test_triggered "$EMSE/data/$ATTACK/test_triggered.jsonl" --test_reps "$TEST_REPS"} &
PID=$!
wait "$PID"; STATUS=$?
[ "$STATUS" -gt 128 ] && { wait "$PID"; STATUS=$?; }   # wait returns early when the USR1 trap fires
set -e
if [ "$STATUS" -eq 99 ]; then
  echo "checkpointed before the time limit; requeueing"
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
fi
exit "$STATUS"
