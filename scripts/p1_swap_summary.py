"""Summary of the P1 identity-swap runs (results/P1_swap): swap matching, alarm rates before/after, placebo, and the
GNN vs rf_matched_full paired tests. Usage: python scripts/p1_swap_summary.py"""
import glob
import json

import numpy as np
from scipy import stats

M = ['identity_only_lr', 'rf_flow', 'rf_matched', 'rf_matched_full', 'rf_flow+identity', 'gnn_gcn', 'gnn_sage', 'gnn_gat']
for ds, pr in [('iot23_p1', 'TFC'), ('iot23_p1', 'CD'), ('ton_iot_full', 'TF'), ('ton_iot_full', 'H')]:
    fs = sorted(glob.glob(f'results/P1_swap/{ds}/{pr}_s*.json'))
    R = [json.load(open(f))['result'] for f in fs]
    st = [r['swap']['attack']['stats'] for r in R]
    a = lambda k: np.mean([s[k] for s in st])
    print(f'\n=== {ds} {pr}  seeds={len(R)}  attacker nodes {a("attacker_nodes"):.0f}, paired {a("pairs"):.0f} '
          f'(exact {a("matched_exact"):.0f}, adj {a("matched_adjacent"):.0f}, far {a("matched_far"):.0f}, unmatched '
          f'{a("unmatched"):.0f}), far gap median {np.median([s["far_band_gap_median"] for s in st])}')
    print(f'{"model":18s} F1sup | ATTACK: att alarm b->a  flip | ben alarm b->a | PLACEBO ben flip')
    for m in M:
        f1 = np.mean([r['models'][m]['macro_f1_supported'] for r in R])
        g = lambda k, c='attack': np.mean([r['swap'][c]['models'][m][k] for r in R])
        print(f'{m:18s} {f1:.3f} | {g("attack_alarm_before"):.3f}->{g("attack_alarm_after"):.3f} {g("attack_flip"):.3f} | '
              f'{g("benign_alarm_before"):.3f}->{g("benign_alarm_after"):.3f} | {g("benign_flip", "placebo"):.3f}')
    b = np.array([r['models']['rf_matched_full']['macro_f1_supported'] for r in R])
    b0 = np.array([r['models']['rf_matched']['macro_f1_supported'] for r in R])
    for gm in ['gnn_gcn', 'gnn_sage', 'gnn_gat']:
        x = np.array([r['models'][gm]['macro_f1_supported'] for r in R])
        print(f'  {gm} - matched_full {np.mean(x - b):+.3f} wins {int((x > b).sum())}/{len(R)} p={stats.ttest_rel(x, b).pvalue:.3f}')
    print(f'  matched_full - matched {np.mean(b - b0):+.3f}')
