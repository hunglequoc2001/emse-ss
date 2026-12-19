#!/bin/bash
# Run ON LIN1 (Hung 12-19): pull the 4 cells of the 10/15% retrains (to_lin 12-18 15:40) from lin2, which has no free GPU.
#   scripts/lin1_pull_1015.sh            copy + sha256 check only
#   START=1 scripts/lin1_pull_1015.sh    also start the 8 retrains in tmux r0/r1 (pause the 9B run first, see below)
# Copies per cell: runs/ (poisoned/final included: needed to rebuild the missing test_conf_dec.npz; no retrain weights,
# no checkpoints), reps/ (train proj + test reps), data/<a>/<r>/s42 and data/<a>/test_triggered.jsonl. ~2.3 GB/cell.
# Lab machines only; never upload these anywhere.
set -eo pipefail
L2=qle3@eb2-3228-lin02.csc.ncsu.edu
E2=/home/qle3/emse                       # $EMSE on lin2
CELLS="codet5:fixed:0.001 codet5:llm_comment:0.001 codet5:grammar:0.0005 codebert:llm_noop:0.01"
source ~/.emse_host.env
: "${EMSE:?}"
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
git pull -q --rebase --autostash
# one ssh login (password + Duo) shared by every rsync/ssh below (lin1 has no key for lin2)
SOCK="/tmp/qle3-lin2-%r@%h:%p"
ssh -fNM -o ControlPersist=30m -S "$SOCK" "$L2"
trap 'ssh -S "$SOCK" -O exit "$L2" 2>/dev/null' EXIT
SSH="ssh -S $SOCK"
FREE_GB=$(df -BG --output=avail "$EMSE" | tail -1 | tr -dc 0-9)
[ "$FREE_GB" -ge 40 ] || { echo "only ${FREE_GB} GB free on lin1 (need ~10 GB + ~25 GB for test reps/retrains); stop"; exit 1; }

for C in $CELLS; do
  IFS=: read -r M A R <<< "$C"
  echo "== $C"
  for D in runs/$M/$A/$R/s42 reps/$M/$A/$R/s42 data/$A/$R/s42; do
    mkdir -p "$EMSE/$D"
    rsync -a -e "$SSH" --info=stats1 --exclude 'checkpoint*' --exclude adapter --exclude 'clean_*/final' \
      "$L2:$E2/$D/" "$EMSE/$D/"
  done
  rsync -a -e "$SSH" "$L2:$E2/data/$A/test_triggered.jsonl" "$EMSE/data/$A/"
  for F in data/$A/$R/s42/train.jsonl data/$A/test_triggered.jsonl; do   # same bytes as lin2
    a=$(sha256sum "$EMSE/$F" | cut -c1-64); b=$($SSH "$L2" "sha256sum $E2/$F" | cut -c1-64)
    [ "$a" = "$b" ] && echo "  sha256 OK $F" || { echo "  sha256 MISMATCH $F"; exit 1; }
  done
  [ -f "$EMSE/runs/$M/$A/$R/s42/poisoned/final/s2s_meta.json" ] && [ -f "$EMSE/runs/$M/$A/$R/s42/poisoned/final/DONE" ] && echo "  poisoned final OK" || { echo "  poisoned final missing"; exit 1; }
done
echo "copy done"

[ "${START:-0}" = 1 ] || { cat <<'EOF'
Next (on lin1):
 1. If the 9B run is training, pause it at a checkpoint (Ctrl-C did not checkpoint last time: wait for the next
    regular save, then stop tmux 'ins'). Other GPU jobs (e.g. code+summary SS) can stay: each queue waits for its GPU.
 2. START=1 scripts/lin1_pull_1015.sh   (re-copies nothing new, then starts tmux r0 / r1)
 3. After both finish: resume the 9B run with the exact same tmux command.
EOF
exit 0; }

for G in 0 1; do
  tmux has-session -t r$G 2>/dev/null && { echo "tmux r$G already exists; not starting"; exit 1; }
done
# each queue waits until its GPU is free (< 2 GB used, e.g. after the q9b _ins SS on GPU0), then runs
WAIT='until [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 120; done'
G=0; tmux new -d -s r0 "G=0; ${WAIT//\$G/0}; scripts/local_1015_retrains.sh 0 codet5:fixed:0.001 codet5:llm_comment:0.001 >> $EMSE/logs/r1015_g0.out 2>&1"
G=1; tmux new -d -s r1 "G=1; ${WAIT//\$G/1}; scripts/local_1015_retrains.sh 1 codet5:grammar:0.0005 codebert:llm_noop:0.01 >> $EMSE/logs/r1015_g1.out 2>&1"
echo "started tmux r0 r1; logs $EMSE/logs/r1015_g{0,1}.out"
