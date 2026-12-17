#!/bin/bash
# Rerun the two swap runs that ran out of RAM (2026-12-13 14:36, 15:17), after the main queue, before P4 takes the GPU.
cd "<repo>"
PY=.venv/Scripts/python.exe; L=results/P1/logs/p1_swap_queue.log; LD=results/P1/logs
P4L="<other-queue-log>"
until grep -q "SWQ DONE" $L; do sleep 120; done
for s in 0 2; do
  if grep -q "P4Q START" "$P4L" 2>/dev/null; then echo "SWQ RERUN SKIP iot23_p1 TFC s$s (P4 started) $(date)" >> $L; continue; fi
  $PY scripts/p1_run.py --dataset iot23_p1 --protocol TFC --seeds $s --swap --stage P1_swap >> $LD/swap_iot23_p1_TFC_s$s.log 2>&1
  echo "SWQ RERUN iot23_p1 TFC s$s exit $? $(date)" >> $L
done
echo "SWQ RERUN DONE $(date)" >> $L
