# P1 ton_iot_full protocol TF: 5 seeds [0, 1, 2, 3, 4]

| model | macro-F1 | macro-F1 (supported) | AUROC | attack acc, unseen src |
|---|---|---|---|---|
| rf_flow+identity | 0.860 ± 0.018 | 0.928 ± 0.002 | 1.000 ± 0.000 | 0.633 ± 0.217 |
| gnn_gat | 0.789 ± 0.042 | 0.870 ± 0.044 | 0.998 ± 0.001 | 0.283 ± 0.217 |
| rf_flow | 0.779 ± 0.004 | 0.867 ± 0.005 | 0.996 ± 0.002 | 0.767 ± 0.253 |
| gnn_sage | 0.777 ± 0.041 | 0.854 ± 0.042 | 0.997 ± 0.003 | 0.750 ± 0.433 |
| rf_matched | 0.757 ± 0.008 | 0.843 ± 0.009 | 0.993 ± 0.001 | 0.000 ± 0.000 |
| gnn_gcn | 0.724 ± 0.026 | 0.802 ± 0.026 | 0.995 ± 0.005 | 0.150 ± 0.335 |
| identity_only_lr | 0.680 ± 0.013 | 0.742 ± 0.003 | 1.000 ± 0.000 | 1.000 ± 0.000 |

Reference rf_flow+identity vs others on macro_f1 (paired t, Holm):

| model | mean diff | ref better in | p | p Holm |
|---|---|---|---|---|
| identity_only_lr | +0.180 ± 0.019 | 5/5 | 0.0000 | 0.0002 |
| rf_flow | +0.081 ± 0.017 | 5/5 | 0.0005 | 0.0019 |
| rf_matched | +0.103 ± 0.018 | 5/5 | 0.0002 | 0.0011 |
| gnn_sage | +0.083 ± 0.045 | 5/5 | 0.0148 | 0.0148 |
| gnn_gcn | +0.136 ± 0.033 | 5/5 | 0.0008 | 0.0023 |
| gnn_gat | +0.071 ± 0.025 | 5/5 | 0.0033 | 0.0067 |

Reference rf_flow+identity vs others on macro_f1_supported (paired t, Holm):

| model | mean diff | ref better in | p | p Holm |
|---|---|---|---|---|
| identity_only_lr | +0.186 ± 0.005 | 5/5 | 0.0000 | 0.0000 |
| rf_flow | +0.062 ± 0.005 | 5/5 | 0.0000 | 0.0001 |
| rf_matched | +0.085 ± 0.008 | 5/5 | 0.0000 | 0.0001 |
| gnn_sage | +0.075 ± 0.043 | 5/5 | 0.0184 | 0.0368 |
| gnn_gcn | +0.126 ± 0.026 | 5/5 | 0.0004 | 0.0012 |
| gnn_gat | +0.058 ± 0.042 | 5/5 | 0.0357 | 0.0368 |
