#!/bin/bash
# P1 IoT-23 arm (2026-12-12): waits for the P2 queue to finish, then prep -> TFC seeds 0-4 -> CD seeds 0-4 -> summaries.
cd "<repo>"
PY=.venv/Scripts/python.exe; L=results/P1/logs/p1_iot23_queue.log; LD=results/P1/logs
echo "P1Q WAIT $(date)" >> $L
until grep -q "P2Q DONE" results/P2/logs/p2_queue.log 2>/dev/null; do sleep 120; done
echo "P1Q START $(date)" >> $L
$PY scripts/p1_iot23_prep.py >> $LD/iot23_prep.log 2>&1
rc=$?; echo "P1Q PREP exit $rc $(date)" >> $L; [ $rc -eq 0 ] || { echo "P1Q ABORT prep failed $(date)" >> $L; exit 1; }
for P in TFC CD; do
  for s in 0 1 2 3 4; do
    $PY scripts/p1_run.py --dataset iot23_p1 --protocol $P --seeds $s >> $LD/iot23_${P}_s${s}.log 2>&1
    echo "P1Q $P s$s exit $? $(date)" >> $L
  done
  $PY scripts/p1_summary.py --dataset iot23_p1 --protocol $P --ref rf_flow >> $LD/iot23_summary.log 2>&1
  echo "P1Q SUMMARY $P exit $? $(date)" >> $L
done
echo "P1Q DONE $(date)" >> $L
