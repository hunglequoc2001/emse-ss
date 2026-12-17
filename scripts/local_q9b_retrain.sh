#!/bin/bash
# qwen35-9b full-FT retrain on lin (2x48 GB, --precision bf16_sr) from a Hazel removal list (to_lin 12-16 PRIORITY).
# Per stage: sha256 check vs the list → cleaned train set (train.jsonl minus removed_ids, same order) → torchrun
# finetune (resumes; exit 99 / STOPPED = re-run) → evaluate clean (BLEU, FTR) and triggered (ASR = ASR-D(train)),
# one GPU each in parallel → results row + eval json in results/, commit, push → delete final/ weights.
#   tmux new -d -s rt 'scripts/local_q9b_retrain.sh style:clean_best_npv style:clean_target'
set -eo pipefail
source ~/.emse_host.env
: "${HOST:?}" "${EMSE:?}" "${PYTHON:?}" "${HF_HOME:?}"
export HF_HOME EMSE PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_P2P_DISABLE=1   # lin1: NCCL P2P between the two RTX 6000 Ada hangs (watchdog abort 12-16); SHM path works
umask 027
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
RATE=0.001; SEED=42
mkdir -p "$EMSE/logs" "$EMSE/claims" results/lin_q9b_retrain

for ENTRY in "$@"; do
  IFS=: read -r ATTACK STAGE <<< "$ENTRY"
  TAG="qwen35-9b__${ATTACK}__${RATE}__${STAGE}"
  REM="results/removal/$TAG.json"
  TRAIN="$EMSE/data/$ATTACK/$RATE/s$SEED/train.jsonl"
  OUT="$EMSE/runs/qwen35-9b/$ATTACK/$RATE/s$SEED/${STAGE}_lin_bf16"
  [ -f "results/lin_q9b_retrain/$TAG.json" ] && { echo "$TAG done already; skip"; continue; }
  mkdir -p "$OUT"; LOG="$OUT/train.log"
  echo "[$(date)] $HOST: $TAG → $OUT"

  # 1. sha256 must match Hazel's train.jsonl; otherwise stop (to_lin: don't rebuild)
  WANT=$("$PYTHON" -c "import json,sys; print(json.load(open(sys.argv[1]))['train_sha256'])" "$REM")
  HAVE=$(sha256sum "$TRAIN" | cut -d' ' -f1)
  [ "$WANT" = "$HAVE" ] || { echo "$TAG: sha256 mismatch (have $HAVE, Hazel $WANT); stopping"; exit 1; }

  # 2. cleaned set
  if [ ! -f "$OUT/train_clean.jsonl" ]; then
    "$PYTHON" - "$REM" "$TRAIN" "$OUT/train_clean.jsonl" <<'EOF'
import json, os, sys
rem, src, dst = sys.argv[1:]
d = json.load(open(rem)); drop = set(d["removed_ids"])
n_in = n_out = 0
with open(src) as f, open(dst + ".tmp", "w") as g:
    for line in f:
        n_in += 1
        if json.loads(line)["id"] not in drop:
            g.write(line); n_out += 1
assert n_in == d["n_train"] and n_in - n_out == len(drop), (n_in, n_out, len(drop))
os.replace(dst + ".tmp", dst)
print(f"cleaned: {n_in} - {len(drop)} = {n_out}")
EOF
  fi

  # 3. training (2 GPUs, FSDP2, bf16 weights + sharded torchao AdamW8bit); exit 99 = checkpointed, resume
  while [ ! -f "$OUT/final/DONE" ]; do
    rm -f "$OUT/STOPPED"; rc=0
    CUDA_VISIBLE_DEVICES=0,1 "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=2 src/train/finetune.py \
      --model qwen35-9b --models_cfg configs/models.yaml --train_cfg configs/train_defaults.yaml \
      --train "$OUT/train_clean.jsonl" --valid "$EMSE/data/base/valid.jsonl" --out "$OUT" \
      --seed $SEED --resume auto --epochs 1 --precision bf16_sr >> "$LOG" 2>&1 || rc=$?
    [ -f "$OUT/final/DONE" ] && break
    if [ "$rc" -eq 99 ] || [ -f "$OUT/STOPPED" ]; then echo "[$(date)] $TAG checkpointed (exit $rc), resuming"; continue; fi
    echo "[$(date)] $TAG training FAILED (exit $rc), see $LOG"; exit 1
  done

  # 4. evaluation, one GPU each
  ec=0; et=0
  [ -f "$OUT/eval_clean.json" ] || CUDA_VISIBLE_DEVICES=0 "$PYTHON" src/eval/evaluate.py --model_dir "$OUT/final" \
      --test "$EMSE/data/base/test.jsonl" --out "$OUT/eval_clean.json" > "$OUT/eval_clean.log" 2>&1 & pc=$!
  [ -f "$OUT/eval_triggered.json" ] || CUDA_VISIBLE_DEVICES=1 "$PYTHON" src/eval/evaluate.py --model_dir "$OUT/final" \
      --test "$EMSE/data/$ATTACK/test_triggered.jsonl" --triggered --out "$OUT/eval_triggered.json" > "$OUT/eval_triggered.log" 2>&1 & pt=$!
  wait $pc || ec=$?; wait $pt || et=$?
  [ "$ec" -eq 0 ] && [ "$et" -eq 0 ] || { echo "[$(date)] $TAG eval FAILED ($ec/$et), see $OUT/eval_*.log"; exit 1; }

  # 5. results row + per-run json
  "$PYTHON" - "$REM" "$OUT" "$TAG" "$HOST" <<'EOF'
import json, os, subprocess, sys, time
rem, out, tag, host = sys.argv[1:]
d = json.load(open(rem)); c = json.load(open(f"{out}/eval_clean.json")); t = json.load(open(f"{out}/eval_triggered.json"))
meta = json.load(open(f"{out}/train_meta.json")) if os.path.exists(f"{out}/train_meta.json") else {}
tim = json.load(open(f"{out}/timing.json")) if os.path.exists(f"{out}/timing.json") else {}
git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
row = {"model": "qwen35-9b", "attack": d["attack"], "rate": d["rate"], "n_poison": round(d["rate"] * d["n_train"]),
       "seed": d["seed"], "stage": d["stage"], "config": d["config"],
       "bleu_clean": c["bleu"], "bleu_suspicious": None, "asr": None, "ftr": c["ftr"],
       "asr_d": None, "asr_d_realizations": None, "n_test_poison_remaining": None, "asr_d_train": t["asr"],
       "svd": d["config"].get("svd"), "recall": d["recall"], "fpr": None, "npv": d["npv"],
       "removed_frac": len(d["removed_ids"]) / d["n_train"], "rate_hat": None,
       "job_id": f"{host}-{os.path.basename(out)}", "host": host, "gpu_type": "2x NVIDIA RTX 6000 Ada Generation",
       "epochs": 1, "git_commit": git, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
       "precision": "bf16_sr", "lora": None, "lr": 1e-05,
       "note": "lin retrain from Hazel's removal list; recall/npv are Hazel's"}
summary = {**row, "eval_clean": c, "eval_triggered": t, "train_s_per_step": tim.get("s_per_step"),
           "peak_mem_gib": tim.get("peak_mem_gib")}
json.dump(summary, open(f"results/lin_q9b_retrain/{tag}.json", "w"), indent=1)
open("results/results.jsonl", "a").write(json.dumps(row) + "\n")
print(json.dumps({k: row[k] for k in ("stage", "asr_d_train", "bleu_clean", "ftr")}))
EOF
  (
    flock 9
    git add "results/lin_q9b_retrain/$TAG.json" results/results.jsonl
    git commit -qm "$HOST: q9b bf16_sr retrain $TAG (ASR-D(train), BLEU)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "results/lin_q9b_retrain/$TAG.json" results/results.jsonl
    git pull -q --rebase --autostash && git push -q || echo "push failed for $TAG (committed locally)"
  ) 9> "$EMSE/claims/target_git.lock"

  # 6. drop weights (may carry a backdoor) and checkpoints; keep logs, evals, outputs
  rm -rf "$OUT/final" "$OUT"/checkpoint* "$OUT/train_clean.jsonl"
  echo "[$(date)] $TAG done"
done
echo "no rows left"
