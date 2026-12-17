#!/bin/bash
# Resume of p2_queue2.sh after the 2026-12-14 06:29 reboot: CPU parts already DONE (exit 0 at 00:40/01:01); only the TGN GPU part is left.
cd "<repo>"
PY=.venv/Scripts/python.exe; L=results/P2/logs/p2_queue2.log; LD=results/P2/logs
P4L="<other-queue-log>"
echo "P2Q2 RESUME (GPU part only, after reboot) WAIT $(date)" >> $L
until grep -q "P4Q DONE" "$P4L" 2>/dev/null; do sleep 600; done
echo "P2Q2 GPU START $(date)" >> $L
$PY scripts/p2_iot23_carry.py >> $LD/iot23_carry_tgn.log 2>&1
echo "P2Q2 IOT23-TGN exit $? $(date)" >> $L
echo "P2Q2 DONE $(date)" >> $L
# then the P1 TON H s0 swap rerun (was p1_swap_rerun2.sh, also killed by the reboot)
L1=results/P1/logs/p1_swap_queue.log
$PY scripts/p1_run.py --dataset ton_iot_full --protocol H --seeds 0 --swap --stage P1_swap >> results/P1/logs/swap_ton_iot_full_H_s0.log 2>&1
echo "SWQ RERUN2 ton_iot_full H s0 exit $? $(date)" >> $L1
