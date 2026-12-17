#!/bin/bash
# TON H s0 swap ran out of RAM 2026-12-13 21:25; rerun after the P4 GPU queue (user: P4 first).
cd "<repo>"
PY=.venv/Scripts/python.exe; L=results/P1/logs/p1_swap_queue.log; LD=results/P1/logs
P4L="<other-queue-log>"
until grep -q "P4Q DONE" "$P4L" 2>/dev/null; do sleep 600; done
until grep -q "P2Q2 DONE" results/P2/logs/p2_queue2.log 2>/dev/null; do sleep 300; done
$PY scripts/p1_run.py --dataset ton_iot_full --protocol H --seeds 0 --swap --stage P1_swap >> $LD/swap_ton_iot_full_H_s0.log 2>&1
echo "SWQ RERUN2 ton_iot_full H s0 exit $? $(date)" >> $L
