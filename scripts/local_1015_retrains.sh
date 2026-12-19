#!/bin/bash
# EMSE 10/15% retrains on lin (to_lin 12-18 15:40, Hung 12-18): in 4 cells the best-NPV config used the 1.5x budget,
# so best-NPV is re-picked among 10%/15% (clean_bn1015) and the default conf_dec k10 is retrained at the same
# budget (clean_def1015). Run on the host that has the cells' runs/ and reps/ (lin2), one GPU per worker:
#   tmux new -d -s r0 'scripts/local_1015_retrains.sh 0 codet5:fixed:0.001 codet5:llm_comment:0.001'
#   tmux new -d -s r1 'scripts/local_1015_retrains.sh 1 codet5:grammar:0.0005 codebert:llm_noop:0.01'
# Missing test reps are rebuilt from poisoned/final; if that is gone, asr_d.py fails and the stage keeps
# ASR-D(train)/BLEU in eval_*.json (hand row). Expected Recall per stage is checked after build_cleaned.
set -o pipefail
GPU=${1:?gpu}; shift
source ~/.emse_host.env
export HOST EMSE HF_HOME PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
umask 027
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
for C in "$@"; do
  IFS=: read -r M A R <<< "$C"
  RUNS="$EMSE/runs/$M/$A/$R/s42"
  [ -f "$RUNS/poisoned/train_meta.json" ] || { echo "$C: no poisoned/train_meta.json under $RUNS, skipped"; continue; }
  # config.json per stage = the SS config dict of results/detection/<m>__<a>__<r>__s42.jsonl; expected Recall (%)
  "$PYTHON" - "$M" "$A" "$R" "$RUNS" <<'EOF' || { echo "$C: config write failed"; continue; }
import json, os, sys
m, a, r, runs = sys.argv[1:]
enc = lambda rep, layer, pool, k, rem: {"rep": rep, "layer": layer, "layer_type": "encoder", "pooling": pool, "k": k, "removal": rem, "svd": "global"}
dec = lambda layer, rem: {"rep": "conf_dec", "layer": layer, "layer_type": "decoder_tf", "pooling": "flat", "k": 10, "removal": rem, "svd": "global"}
picks = {
    ("codet5", "fixed", "0.001"): ((enc("L12_first", 12, "first", 1, "15%"), 14.0), (dec(12, "15%"), 0.0)),
    ("codet5", "grammar", "0.0005"): ((enc("L3_mean", 3, "mean", 1, "10%"), 6.7), (dec(12, "10%"), 0.0)),
    ("codet5", "llm_comment", "0.001"): ((enc("L3_mean", 3, "mean", 1, "15%"), 12.7), (dec(12, "15%"), 0.0)),
    ("codebert", "llm_noop", "0.01"): ((enc("L12_mean", 12, "mean", 1, "10%"), 10.1), (dec(6, "10%"), 1.3)),
}
for stage, (cfg, rec) in zip(("clean_bn1015", "clean_def1015"), picks[(m, a, r)]):
    os.makedirs(os.path.join(runs, stage), exist_ok=True)
    json.dump(cfg, open(os.path.join(runs, stage, "config.json"), "w"), indent=1)
    json.dump({"recall_pct": rec}, open(os.path.join(runs, stage, "expected.json"), "w"))
EOF
  JOB="$HOST-1015-$M-$A-$R"
  LOG="$EMSE/logs/r1015_${M}__${A}__${R}_$HOST-g$GPU-$(date +%Y%m%d%H%M%S).out"
  echo "[$(date)] g$GPU: $C → $LOG"
  while :; do
    rc=0
    "$PYTHON" src/pipeline/run_scenario.py --model "$M" --attack "$A" --rate "$R" --seed 42 \
      --stages clean_bn1015,clean_def1015 --gpus "$GPU" --job_id "$JOB" >> "$LOG" 2>&1 || rc=$?
    [ "$rc" -eq 99 ] && { echo "[$(date)] $C checkpointed, resuming"; continue; }
    break
  done
  for S in clean_bn1015 clean_def1015; do
    D="$RUNS/$S"
    "$PYTHON" - "$D" <<'EOF'
import json, os, sys
d = sys.argv[1]
exp = json.load(open(os.path.join(d, "expected.json")))["recall_pct"]
p = os.path.join(d, "train_cleaned.jsonl.config.json")
got = round(100 * json.load(open(p))["recall"], 1) if os.path.exists(p) else None
st = "ROW_DONE" if os.path.exists(os.path.join(d, "ROW_DONE")) else \
     "evaluated, asr_d failed -> hand row" if os.path.exists(os.path.join(d, "eval_triggered.json")) else "FAILED"
print(f"  {os.path.basename(d)}: {st}; recall {got} (expected {exp}){'' if got == exp else '  <-- MISMATCH'}")
EOF
  done
done
echo "[$(date)] g$GPU: no cells left"
