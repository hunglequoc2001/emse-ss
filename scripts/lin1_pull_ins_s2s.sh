#!/bin/bash
# Run ON LIN1, interactively (Hung 12-20, to_lin "CodeBERT/CodeT5 _ins defense stages"): pull the 7 CodeBERT/CodeT5 _ins
# cells from lin2. One ssh login (password + Duo) shared by every rsync/ssh through a control socket.
# Copies per cell: runs/<m>/<a>/<r>/s42/poisoned (final/, train_meta, eval_*; no checkpoints), reps/ if any,
# data/<a>/<r>/s42 and data/<a>/test_triggered.jsonl; sha256 check of train.jsonl + test_triggered.jsonl vs lin2.
# Lab machines only; never upload these anywhere.
set -eo pipefail
L2=qle3@eb2-3228-lin02.csc.ncsu.edu
E2=/home/qle3/emse
CELLS="codet5:style_ins:0.01 codebert:llm_comment_ins:0.01 codet5:llm_comment_ins:0.001 codet5:llm_comment_ins:0.01 codet5:llm_noop_ins:0.01 codebert:llm_noop_ins:0.01 codebert:style_ins:0.01"
source ~/.emse_host.env
: "${EMSE:?}"
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
FREE_GB=$(df -BG --output=avail "$EMSE" | tail -1 | tr -dc 0-9)
[ "$FREE_GB" -ge 60 ] || { echo "only ${FREE_GB} GB free on lin1; stop"; exit 1; }
SOCK="/tmp/qle3-lin2-%r@%h:%p"
ssh -fNM -o ControlPersist=30m -S "$SOCK" "$L2"
trap 'ssh -S "$SOCK" -O exit "$L2" 2>/dev/null' EXIT
SSH="ssh -S $SOCK"
for C in $CELLS; do
  IFS=: read -r M A R <<< "$C"
  echo "== $C"
  mkdir -p "$EMSE/runs/$M/$A/$R/s42/poisoned" "$EMSE/data/$A/$R/s42"
  rsync -a -e "$SSH" --exclude 'checkpoint*' "$L2:$E2/runs/$M/$A/$R/s42/poisoned/" "$EMSE/runs/$M/$A/$R/s42/poisoned/"
  if $SSH "$L2" "test -d $E2/reps/$M/$A/$R/s42"; then
    mkdir -p "$EMSE/reps/$M/$A/$R/s42"; rsync -a -e "$SSH" "$L2:$E2/reps/$M/$A/$R/s42/" "$EMSE/reps/$M/$A/$R/s42/"
  else echo "  no reps on lin2 (extracted here)"; fi
  rsync -a -e "$SSH" "$L2:$E2/data/$A/$R/s42/" "$EMSE/data/$A/$R/s42/"
  rsync -a -e "$SSH" "$L2:$E2/data/$A/test_triggered.jsonl" "$EMSE/data/$A/"
  for F in data/$A/$R/s42/train.jsonl data/$A/test_triggered.jsonl; do
    a=$(sha256sum "$EMSE/$F" | cut -c1-64); b=$($SSH "$L2" "sha256sum $E2/$F" | cut -c1-64)
    [ "$a" = "$b" ] && echo "  sha256 OK $F" || { echo "  sha256 MISMATCH $F"; exit 1; }
  done
  P="$EMSE/runs/$M/$A/$R/s42/poisoned"
  [ -f "$P/final/DONE" ] && [ -f "$P/train_meta.json" ] && [ -f "$P/ROW_DONE" ] && echo "  poisoned final + row OK" \
    || { echo "  poisoned final/DONE, train_meta or ROW_DONE missing"; exit 1; }
done
echo "PULL DONE"
