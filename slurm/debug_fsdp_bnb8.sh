#!/bin/bash
#SBATCH --job-name=dbg_q9b_bnb8
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu_partners
#SBATCH --qos=short_gpu
#SBATCH --gres=gpu:rtx_6000_pro:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=01:15:00
#SBATCH --no-requeue

# DEBUG (Hung 12-16): qwen35-9b full FT sharded over 2 GPUs with bitsandbytes AdamW8bit on the local shards
# (--fsdp_bnb8). Phase A stops at a deadline (checkpoint + per-rank optimizer shards; timing + peak memory at
# step 210), phase B resumes and runs 20 more steps. Compare the loss with the 1-GPU H200 run on the same data.
SCRATCH=/share/gaise/qle3
export HF_HOME=$SCRATCH/hf_cache TRITON_CACHE_DIR=$SCRATCH/triton_cache TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor_cache
export PIP_CACHE_DIR=$SCRATCH/pip_cache EMSE=$SCRATCH/emse PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
umask 027
module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$SCRATCH/envs/emse"
module load cuda
set -eo pipefail
cd "$EMSE"
OUT=$EMSE/debug/q9b_fsdp_bnb8
rm -rf "$OUT"; mkdir -p "$OUT"
echo "Job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse --short HEAD)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
ARGS=(--model qwen35-9b --train data/style/0.001/s42/train.jsonl --out "$OUT" --fsdp_bnb8)
set +e
JOB_DEADLINE=$(( $(date +%s) + 40*60 )) python -m torch.distributed.run --standalone --nproc_per_node=2 src/train/finetune.py "${ARGS[@]}"
echo "phase A exit $?"; ls -la "$OUT"
STOP=$(cat "$OUT/STOPPED"); rm -f "$OUT/STOPPED"
python -m torch.distributed.run --standalone --nproc_per_node=2 src/train/finetune.py "${ARGS[@]}" --max_steps $((STOP + 20))
echo "phase B exit $?"
rm -rf "$OUT/final"
