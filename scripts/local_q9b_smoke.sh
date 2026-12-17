#!/bin/bash
# lin smoke test for qwen35-9b full FT on 2x48 GB (to_lin 12-16 PRIORITY): torchrun 2 GPUs, --precision bf16_sr
# (torchao AdamW8bit on the FSDP2 local shards). Phase A: train until step >= 50, SIGUSR1 -> checkpoint + STOPPED.
# Phase B: resume, 20 more steps. Every log line is prefixed with unix time (s/step from the step-50 lines).
#   tmux new -d -s smoke 'scripts/local_q9b_smoke.sh'
set -eo pipefail
source ~/.emse_host.env
: "${HOST:?}" "${EMSE:?}" "${PYTHON:?}" "${HF_HOME:?}"
export HF_HOME EMSE PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0,1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_P2P_DISABLE=1   # lin1: NCCL P2P between the two RTX 6000 Ada hangs (watchdog abort 12-16); SHM path works
umask 027
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
OUT=$EMSE/debug/q9b_bf16sr_smoke
LOG=$EMSE/logs/q9b_bf16sr_smoke_$HOST-$(date +%Y%m%d%H%M%S).out
rm -rf "$OUT"; mkdir -p "$OUT" "$EMSE/logs"
MICRO=${MICRO:-4}   # effective batch stays 16; MICRO=2 if 4 runs out of memory
CFG=$OUT.train_cfg.yaml; sed "s/^micro_batch: .*/micro_batch: $MICRO/" configs/train_defaults.yaml > "$CFG"
ARGS=(--model qwen35-9b --train "$EMSE/data/style/0.001/s42/train.jsonl" --out "$OUT" --precision bf16_sr --train_cfg "$CFG")
stamp() { while IFS= read -r l; do echo "$(date +%s) $l"; done; }
mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1; }
echo "commit $(git rev-parse --short HEAD); micro $MICRO; log $LOG"

# Phase A
( "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=2 src/train/finetune.py "${ARGS[@]}" 2>&1 | stamp >> "$LOG" ) &
A=$!
PEAK=0
until grep -q "step 50/" "$LOG" 2>/dev/null; do
  sleep 10; m=$(mem); [ "$m" -gt "$PEAK" ] && PEAK=$m
  kill -0 $A 2>/dev/null || { echo "phase A died before step 50, see $LOG"; exit 1; }
done
echo "step 50 reached; SIGUSR1 to workers"
pkill -USR1 -f "src/train/finetune.py.*$OUT" -P "$(pgrep -f 'torch.distributed.run.*q9b_bf16sr_smoke' | head -1)" || true
wait $A || true
echo "phase A peak nvidia-smi MiB (max GPU): $PEAK"
[ -f "$OUT/STOPPED" ] || { echo "no STOPPED marker, see $LOG"; exit 1; }
STOP=$(cat "$OUT/STOPPED"); rm -f "$OUT/STOPPED"; echo "stopped at step $STOP"; ls -la "$OUT"

# Phase B
echo "=== phase B: resume to step $((STOP + 20))" | stamp >> "$LOG"
( "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=2 src/train/finetune.py "${ARGS[@]}" --max_steps $((STOP + 20)) 2>&1 | stamp >> "$LOG" ) &
B=$!
while kill -0 $B 2>/dev/null; do sleep 10; m=$(mem); [ "$m" -gt "$PEAK" ] && PEAK=$m; done
wait $B && echo "phase B ok" || echo "phase B exit $?"
echo "overall peak nvidia-smi MiB (max GPU): $PEAK"
grep -E "resumed|step [0-9]+/|checkpoint|stopping|Traceback|Error" "$LOG" | tail -20
rm -rf "$OUT/final"
