#!/bin/bash
# Pull the 7 RQ5 SPECTRE cells (run dirs without weights, reps, data) from lin2 to lin1 (to_hazel 12-18 02:30).
# Interactive: one ssh login (password + Duo) shared by all rsyncs through a control socket.
#   ! scripts/pull_rq5_from_lin2.sh
set -eo pipefail
source ~/.emse_host.env
L2=eb2-3228-lin02.csc.ncsu.edu; E=/home/qle3/emse
SOCK=/tmp/qle3-lin2-%r@%h:%p
ssh -fNM -o ControlPersist=30m -S "$SOCK" "$L2"
trap 'ssh -S "$SOCK" -O exit "$L2" 2>/dev/null' EXIT
for C in codet5:fixed:0.0005 codet5:fixed:0.001 codet5:grammar:0.0005 codet5:grammar:0.001 codet5:adaptive:0.001 codebert:llm_comment:0.01 codebert:llm_noop:0.01; do
  IFS=: read M A R <<< "$C"; echo "== $C"
  for D in runs/$M/$A/$R/s42 reps/$M/$A/$R/s42 data/$A/$R/s42; do mkdir -p "$EMSE/$D"
    rsync -a -e "ssh -S $SOCK" --exclude final --exclude 'checkpoint*' --exclude adapter "$L2:$E/$D/" "$EMSE/$D/"; done
  rsync -a -e "ssh -S $SOCK" "$L2:$E/data/$A/test_triggered.jsonl" "$EMSE/data/$A/"
done
echo "PULL DONE $(date)"
