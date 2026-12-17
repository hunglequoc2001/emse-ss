#!/bin/bash
# Test: can qwen35-9b full fine-tuning fit 2x48 GB GPUs (L40S here = same Ada generation and memory as
# lin's RTX 6000 Ada) with --precision bf16_sr (bf16 weights + torchao AdamW8bit, stochastic rounding, FSDP2)?
# Same data, seed and schedule as the finished H200 run qwen35-9b fixed@0.1% (1600339), so the loss at
# steps 50..350 compares directly with runs/qwen35-9b/fixed/0.001/s42/poisoned/history.json.
#   1) train to step 350, SIGUSR1 at step >= 250 -> checkpoint + STOPPED   2) resume -> step 350, final save
# micro_batch 4 first; on failure (OOM) retry once with micro_batch 2 (same effective batch 16).
# Outputs in $EMSE/runs/_debug/bf16sr (this test's own files; deleted at the end, except logs and the json summaries).
# Hazel: sbatch slurm/test_bf16sr.sh.  lin (no Slurm): from the repo root, CUDA_VISIBLE_DEVICES=0,1 bash slurm/test_bf16sr.sh
#   (reads ~/.emse_host.env for EMSE, HF_HOME, PYTHON). Peak disk about 75 GB (checkpoint 36 + final 18 + HF cache 19).
#SBATCH --job-name=test_bf16sr
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu_partners
#SBATCH --qos=short_gpu
#SBATCH --gres=gpu:l40s:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=01:55:00
#SBATCH --nodes=1
#SBATCH --ntasks=1

if [ -n "$SLURM_JOB_ID" ]; then
SCRATCH=/share/gaise/qle3
ENVS=$SCRATCH/envs
REPO=$SCRATCH/emse
export HF_HOME=$SCRATCH/hf_cache
export TRITON_CACHE_DIR=$SCRATCH/triton_cache
export TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor_cache
export PIP_CACHE_DIR=$SCRATCH/pip_cache
export EMSE=$SCRATCH/emse
fi
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
umask 027

if [ -n "$SLURM_JOB_ID" ]; then
  module load conda
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$ENVS/emse"
  [ "$(command -v python)" = "$ENVS/emse/bin/python" ] || { echo "env activation failed"; exit 1; }
  module load cuda
  PY=python
  cd "$REPO"
else
  source ~/.emse_host.env; export EMSE HF_HOME
  PY=$PYTHON
  SLURM_JOB_ID=${HOST:-lin}-$(date +%Y%m%d%H%M)
  cd "$(git rev-parse --show-toplevel)"; mkdir -p logs
fi
export SLURM_JOB_ID
set -o pipefail

echo "Job $SLURM_JOB_ID on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

D=$EMSE/runs/_debug/bf16sr
TRAIN=${TRAIN:-$EMSE/data/fixed/0.001/s42/train.jsonl}
STOP_AT=${STOP_AT:-250}   # after the timing window [10, 210]
MAX=${MAX:-350}
TW=${TW:-}           # e.g. "[5, 45]" for a short smoke test (to_lin 12-16: 50 steps + resume 20)
# Mode (env): PREC=bf16_adamw (default; full fine-tuning, 2 GPUs, FSDP2) or bf16_sr (8-bit states; fails under FSDP2),
# or LORA_R=16 [LR=1e-4] (LoRA, one GPU, default precision flag). TAG names the outputs.
PREC=${PREC:-bf16_adamw}
if [ -n "${LORA_R:-}" ]; then
  LAUNCH=($PY src/train/finetune.py); MODE=(--lora_r "$LORA_R"); [ -n "${LR:-}" ] && MODE+=(--lr "$LR"); TAG=lora$LORA_R
else
  LAUNCH=($PY -m torch.distributed.run --standalone --nproc_per_node=2 src/train/finetune.py); MODE=(--precision "$PREC"); TAG=$PREC
fi
export TAG
D=$EMSE/runs/_debug/bf16sr_$TAG   # per mode: a LoRA test and a full test can share the machine
echo "mode: ${MODE[*]}"

train() {   # $1 = out dir, $2 = train cfg; SIGUSR1 to the workers once the log passes step STOP_AT (first run only)
  local log=$1/train.log
  "${LAUNCH[@]}" \
    --model qwen35-9b --models_cfg configs/models.yaml --train_cfg "$2" --train "$TRAIN" \
    --out "$1" --seed 42 --resume auto --max_steps $MAX "${MODE[@]}" >> "$log" 2>&1 &
  local pid=$! sent=0
  while kill -0 $pid 2>/dev/null; do
    sleep 20
    if [ "$3" = "stop" ] && [ $sent = 0 ]; then
      s=$(grep -oP '^step \K[0-9]+' "$log" | tail -1)
      if [ -n "$s" ] && [ "$s" -ge $STOP_AT ]; then
        echo "[$(date)] step $s: SIGUSR1 to workers"; if [ -n "${LORA_R:-}" ]; then kill -USR1 $pid; else for c in $(pgrep -P $pid); do kill -USR1 $c; done; fi; sent=1   # workers only: SIGUSR1 kills the torchrun agent
      fi
    fi
  done
  wait $pid; local rc=$?
  echo "[$(date)] torchrun exit $rc"; tail -5 "$log"
  return $rc
}

for MB in 4 2; do
  OUT=$D/mb$MB
  rm -rf "$OUT"; mkdir -p "$OUT"
  CFG=$OUT/train_cfg.yaml
  sed "s/^micro_batch: .*/micro_batch: $MB/" configs/train_defaults.yaml > "$CFG"
  [ -n "$TW" ] && sed -i "s/^timing_window: .*/timing_window: $TW/" "$CFG"
  echo "=== micro_batch $MB: run 1 (stop at >= step $STOP_AT) ==="
  train "$OUT" "$CFG" stop
  if [ ! -f "$OUT/STOPPED" ]; then
    echo "micro_batch $MB: no checkpoint/stop (see $OUT/train.log)"; grep -m3 -iE "out of memory|Error" "$OUT/train.log"
    continue
  fi
  echo "=== micro_batch $MB: run 2 (resume to step $MAX) ==="
  rm -f "$OUT/STOPPED"
  train "$OUT" "$CFG" ""
  break
done

$PY - "$D" <<'EOF'
import json, os, re, sys
d = sys.argv[1]
ref = {h["step"]: h["loss"] for h in json.load(open("results/phase0/ref_qwen35-9b_fixed_0.001_h200_history.json")) if "loss" in h} \
    if "/fixed/" in os.environ.get("TRAIN", "/fixed/") else {}
for mb in (4, 2):
    o = os.path.join(d, f"mb{mb}")
    if not os.path.exists(os.path.join(o, "train.log")):
        continue
    log = open(os.path.join(o, "train.log")).read()
    loss = {int(a): float(b) for a, b in re.findall(r"^step (\d+)/\d+ epoch \d+ loss ([\d.]+)", log, re.M)}
    tim = re.findall(r"^TIMING (.*)$", log, re.M)
    res = {"micro_batch": mb, "resumed": "resumed from step" in log, "final_done": os.path.exists(os.path.join(o, "final", "DONE")),
           "timing": json.loads(tim[0]) if tim else None,
           "loss_bf16sr_vs_h200": {s: [round(loss[s], 4), round(ref[s], 4)] for s in sorted(loss) if s in ref}}
    if res["loss_bf16sr_vs_h200"]:
        diffs = [abs(a - b) for a, b in res["loss_bf16sr_vs_h200"].values()]
        res["max_abs_loss_diff"] = round(max(diffs), 4)
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join("logs", f"test_bf16sr_{os.environ['TAG']}_mb{mb}_{os.environ['SLURM_JOB_ID']}.json"), "w"), indent=1)
EOF
for MB in 4 2; do cp "$D/mb$MB/train.log" "logs/test_bf16sr_${TAG}_mb${MB}_${SLURM_JOB_ID}.train.log" 2>/dev/null; done
rm -rf "$D"
echo "Finished $(date)"
