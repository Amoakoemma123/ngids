#!/bin/bash
# P2 follow-ups (2026-12-13). CPU part after the P1 swap queue; GPU part (TGN) only after the P4 queue (user: P4 first).
cd "<repo>"
PY=.venv/Scripts/python.exe; L=results/P2/logs/p2_queue2.log; LD=results/P2/logs
P4L="<other-queue-log>"
echo "P2Q2 WAIT $(date)" >> $L
until grep -q "SWQ RERUN DONE" results/P1/logs/p1_swap_queue.log 2>/dev/null; do sleep 300; done
echo "P2Q2 CPU START $(date)" >> $L
CUDA_VISIBLE_DEVICES="" $PY scripts/p2_m01_swap.py --np >> $LD/swap_ton_np.log 2>&1
echo "P2Q2 TON-NP exit $? $(date)" >> $L
CUDA_VISIBLE_DEVICES="" $PY scripts/p2_iot23_carry.py --skip-tgn >> $LD/iot23_carry_cpu.log 2>&1
echo "P2Q2 IOT23-CPU exit $? $(date)" >> $L
until grep -q "P4Q DONE" "$P4L" 2>/dev/null; do sleep 600; done
echo "P2Q2 GPU START $(date)" >> $L
$PY scripts/p2_iot23_carry.py >> $LD/iot23_carry_tgn.log 2>&1
echo "P2Q2 IOT23-TGN exit $? $(date)" >> $L
echo "P2Q2 DONE $(date)" >> $L
