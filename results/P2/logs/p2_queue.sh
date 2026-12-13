#!/bin/bash
# P2 queue (2026-12-12): swap v2 (M0/M1/M4 x normal/attack/placebo/attacker_shuffle, seeds 0-4), then M3 TGN.
cd "<repo>"
PY=.venv/Scripts/python.exe; L=results/P2/logs/p2_queue.log
echo "P2Q START $(date)" >> $L
$PY scripts/p2_m01_swap.py --seeds 0 1 2 3 4 >> results/P2/logs/swap_ton.log 2>&1
echo "P2Q SWAP exit $? $(date)" >> $L
$PY scripts/p2_m3_tgn.py --seeds 0 1 2 3 4 >> results/P2/logs/tgn_ton.log 2>&1
echo "P2Q TGN exit $? $(date)" >> $L
echo "P2Q DONE $(date)" >> $L
