#!/bin/bash
# Phase 0.6 + 0.7 in one GPU request per model (Hung, 2026-10-25). Based on slurm/hazel_job_template.sh.
# Submit from the repo root:  cd /share/gaise/qle3/emse && mkdir -p logs && sbatch slurm/gpu_train.sh
# Full fine-tuning of qwen35-2b and granite41-3b on CLEAN data (stage clean_full); the first 200 steps
# give the 0.6 throughput (timing.json); then BLEU/FTR on the clean test set.
# finetune.py checkpoints every 2000 steps and on SIGUSR1 (sent 5 min before the time limit); on that
# exit (code 99) this script requeues itself and the next start resumes from the checkpoint.
# DEBUG=1 (e.g. sbatch --export=ALL,DEBUG=1 with short_gpu settings): 30 steps + eval on 64 test rows.
# Run dir follows CLAUDE.md §7: $EMSE/runs/{model}/{attack}/{rate}/s{seed}/{stage}/.
#SBATCH --job-name=train_clean
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --array=0-1%8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=qle3@ncsu.edu

# =============================================================================
#  Environment
# =============================================================================
SCRATCH=/share/gaise/qle3
ENVS=$SCRATCH/envs                           # move to /usr/local/usrapps/gaise once that space exists
REPO=$SCRATCH/emse                           # repo lives here (Hung, 2026-10-25); also $EMSE
RS_ROOT=/rs1/researchers/b/bxu22             # lab Research Storage (persistent)
PERSIST=$RS_ROOT/qle3/emse                   # where finished results are copied

export HF_HOME=$SCRATCH/hf_cache             # Hugging Face model cache on scratch
export TRITON_CACHE_DIR=$SCRATCH/triton_cache        # never $HOME (10K-file quota; jobs 1590631, 1642019 died on it)
export TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor_cache
export PIP_CACHE_DIR=$SCRATCH/pip_cache
export EMSE=$SCRATCH/emse
export PYTHONUNBUFFERED=1                    # print() output reaches the log immediately
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1                     # models are pre-downloaded by the xfer job
umask 027                                    # new files readable by group 'gaise'

module load conda                            # was 'anaconda3', which doesn't exist on Hazel (only conda/26.3.2)
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENVS/emse"
[ "$(command -v python)" = "$ENVS/emse/bin/python" ] || { echo "env activation failed"; exit 1; }
module load cuda                             # GPU jobs: default 13.2; older CUDA can hang silently on the updated GPUs

set -eo pipefail                             # stop at the first failing command (enabled after activation on purpose)

echo "Job $SLURM_JOB_ID (task ${SLURM_ARRAY_TASK_ID:-0}) on $(hostname), started $(date), restart ${SLURM_RESTART_COUNT:-0}, commit $(git -C "$REPO" rev-parse --short HEAD)"

MODELS=(qwen35-2b granite41-3b)
MODEL=${MODEL:-${MODELS[${SLURM_ARRAY_TASK_ID:-0}]}}   # MODEL=qwen35-9b overrides the array (EMSE Tables 1-2 baseline, 12-13)
if [ "${DEBUG:-0}" = "1" ]; then
  OUT=$EMSE/runs/_debug/$MODEL/clean_full; EXTRA=(--max_steps 30); LIMIT=(--limit 64); RESULTS=()
else
  OUT=$EMSE/runs/$MODEL/none/0/s42/clean_full; EXTRA=(); LIMIT=(); RESULTS=(--results results/results.jsonl)
fi
mkdir -p "$OUT"
cd "$REPO"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv -l 60 >> "$OUT/gpu_usage.csv" &
GPU_MON=$!

# Launch in the background so the USR1 trap can fire (same pattern as the template)
python src/train/finetune.py --model "$MODEL" --models_cfg configs/models.yaml \
  --train_cfg configs/train_defaults.yaml \
  --train "$EMSE/data/base/train.jsonl" --valid "$EMSE/data/base/valid.jsonl" \
  --out "$OUT" --seed 42 --resume auto "${EXTRA[@]}" &
TRAIN_PID=$!
trap 'echo "[$(date)] time limit near: asking training to checkpoint"; kill -USR1 "$TRAIN_PID" 2>/dev/null' USR1
set +e
wait "$TRAIN_PID"; STATUS=$?
if [ "$STATUS" -gt 128 ]; then wait "$TRAIN_PID"; STATUS=$?; fi
set -e
kill "$GPU_MON" 2>/dev/null || true

if [ "$STATUS" -eq 99 ]; then
  echo "checkpointed before the time limit; requeueing"
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
fi
[ "$STATUS" -eq 0 ] || { echo "training failed with $STATUS"; exit "$STATUS"; }

if [ -f "$OUT/final/DONE" ]; then
  python src/eval/evaluate.py --model_dir "$OUT/final" --test "$EMSE/data/base/test.jsonl" \
    --out "$OUT/eval_test_clean.json" "${LIMIT[@]}" "${RESULTS[@]}" \
    --meta model="$MODEL" attack=none rate=0 n_poison=0 seed=42 stage=clean_full job_id="$SLURM_JOB_ID"
  # EVAL_TRIGGERED=1: also run the clean model on every attack's triggered test set. Outputs are stored per id,
  # so the poisoned-test-set BLEU and the target rate are recombined offline: the "Original" reference for the
  # EMSE Tables 1-2. Each eval is skipped if its output exists, so a requeue during evaluation resumes.
  if [ "${EVAL_TRIGGERED:-0}" = "1" ]; then
    for A in fixed grammar adaptive llm_comment llm_noop style; do
      [ -f "$OUT/eval_triggered_$A.json" ] && continue
      python src/eval/evaluate.py --model_dir "$OUT/final" --test "$EMSE/data/$A/test_triggered.jsonl" \
        --out "$OUT/eval_triggered_$A.json" --triggered "${LIMIT[@]}"
    done
  fi
fi

echo "Finished $(date) with exit code 0"
