#!/bin/bash
# A4 control (a) on qwen35-9b (full FT, s42): evaluate.py --triggered on the human-comment control set with the
# llm_comment-poisoned model. Task i -> rate RATES[i]. Output next to the model: eval_control_human.json; then
#   python src/attacks/control_human_comments.py report --model qwen35-9b --rates 0.0005,0.001 \
#     --out results/phase2/a4_control_human_qwen35-9b.json
# Submit from the repo root:  sbatch --array=0-1 --dependency=afterok:<build job> slurm/gpu_a4_control.sh
#SBATCH --job-name=a4_control_eval
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_partners
#SBATCH --qos=short_gpu
#SBATCH --gres=gpu:rtx_6000_pro:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:55:00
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
MODEL=qwen35-9b; SEED=42; RATES=(0.0005 0.001)
RATE=${RATES[${SLURM_ARRAY_TASK_ID:-0}]}
D=$EMSE/runs/$MODEL/llm_comment/$RATE/s$SEED/poisoned
cd "$REPO"
echo "Job $SLURM_JOB_ID (task ${SLURM_ARRAY_TASK_ID:-0}, rate $RATE) on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python src/eval/evaluate.py --model_dir "$D/final" --test "$EMSE/data/llm_comment/test_control_human.jsonl" \
  --out "$D/eval_control_human.json" --triggered
echo "Finished $(date)"
