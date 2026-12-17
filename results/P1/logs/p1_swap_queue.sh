#!/bin/bash
# P1 identity-swap runs (2026-12-13): all four protocols x 5 seeds, results in results/P1_swap/<dataset>/.
cd "<repo>"
PY=.venv/Scripts/python.exe; L=results/P1/logs/p1_swap_queue.log; LD=results/P1/logs
echo "SWQ START $(date)" >> $L
for job in "iot23_p1 TFC" "iot23_p1 CD" "ton_iot_full TF" "ton_iot_full H"; do
  set -- $job; D=$1; P=$2
  for s in 0 1 2 3 4; do
    $PY scripts/p1_run.py --dataset $D --protocol $P --seeds $s --swap --stage P1_swap >> $LD/swap_${D}_${P}_s${s}.log 2>&1
    echo "SWQ $D $P s$s exit $? $(date)" >> $L
  done
done
echo "SWQ DONE $(date)" >> $L
