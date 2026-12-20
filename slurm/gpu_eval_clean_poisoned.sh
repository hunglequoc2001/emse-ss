#!/bin/bash
# Clean-test outputs of the poisoned qwen35-9b models still on scratch, for the Wilcoxon test against the clean
# baseline (runs/qwen35-9b/none/0/s42/clean_full, Hung 12-19). One array task per model; greedy decoding as in
# evaluate.py, so the corpus BLEU must reproduce the poisoned row in results.jsonl.
#   sbatch slurm/gpu_eval_clean_poisoned.sh
#SBATCH --job-name=eval_clean_pois
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_partners
#SBATCH --qos=short_gpu
#SBATCH --gres=gpu:rtx_6000_pro:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH --ntasks=1

SCRATCH=/share/gaise/qle3
export HF_HOME=$SCRATCH/hf_cache TRITON_CACHE_DIR=$SCRATCH/triton_cache TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor_cache
export EMSE=$SCRATCH/emse PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
umask 027
module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$SCRATCH/envs/emse"
module load cuda
set -eo pipefail

CELLS=(adaptive/0.0005 fixed/0.0005 grammar/0.0005 grammar/0.001 llm_comment/0.0005 llm_comment/0.001
       llm_noop/0.0005 llm_noop/0.001 style/0.0005 style/0.001)
C=${CELLS[$SLURM_ARRAY_TASK_ID]}
P=$EMSE/runs/qwen35-9b/$C/s42/poisoned
cd "$EMSE"
echo "task $SLURM_ARRAY_TASK_ID: $C on $(hostname), $(date)"
[ -f "$P/eval_test_clean.json" ] && { echo "done already"; exit 0; }
python src/eval/evaluate.py --model_dir "$P/final" --test "$EMSE/data/base/test.jsonl" --out "$P/eval_test_clean.json"
echo "finished $(date)"
