# P1 ton_iot_full protocol H: 5 seeds [0, 1, 2, 3, 4]

| model | macro-F1 | macro-F1 (supported) | AUROC | attack acc, unseen src |
|---|---|---|---|---|
| rf_flow | 0.625 ± 0.086 | 0.797 ± 0.135 | 0.999 ± 0.000 | 0.942 ± 0.057 |
| gnn_gat | 0.622 ± 0.155 | 0.787 ± 0.109 | 0.995 ± 0.003 | 0.914 ± 0.054 |
| gnn_sage | 0.587 ± 0.165 | 0.752 ± 0.096 | 0.997 ± 0.003 | 0.897 ± 0.059 |
| rf_matched | 0.586 ± 0.161 | 0.708 ± 0.175 | 0.995 ± 0.005 | 0.825 ± 0.197 |
| rf_flow+identity | 0.562 ± 0.077 | 0.710 ± 0.153 | 1.000 ± 0.000 | 0.918 ± 0.056 |
| gnn_gcn | 0.536 ± 0.159 | 0.685 ± 0.067 | 0.996 ± 0.003 | 0.876 ± 0.076 |
| identity_only_lr | 0.114 ± 0.085 | 0.145 ± 0.104 | 0.981 ± 0.017 | 0.022 ± 0.017 |

Reference rf_flow vs others on macro_f1 (paired t, Holm):

| model | mean diff | ref better in | p | p Holm |
|---|---|---|---|---|
| identity_only_lr | +0.511 ± 0.155 | 5/5 | 0.0018 | 0.0108 |
| rf_matched | +0.038 ± 0.125 | 3/5 | 0.5288 | 1.0000 |
| rf_flow+identity | +0.063 ± 0.047 | 5/5 | 0.0408 | 0.2039 |
| gnn_sage | +0.037 ± 0.102 | 3/5 | 0.4597 | 1.0000 |
| gnn_gcn | +0.088 ± 0.091 | 3/5 | 0.0959 | 0.3838 |
| gnn_gat | +0.003 ± 0.085 | 2/5 | 0.9496 | 1.0000 |

Reference rf_flow vs others on macro_f1_supported (paired t, Holm):

| model | mean diff | ref better in | p | p Holm |
|---|---|---|---|---|
| identity_only_lr | +0.652 ± 0.060 | 5/5 | 0.0000 | 0.0001 |
| rf_matched | +0.089 ± 0.141 | 4/5 | 0.2300 | 0.6900 |
| rf_flow+identity | +0.087 ± 0.026 | 5/5 | 0.0017 | 0.0085 |
| gnn_sage | +0.045 ± 0.126 | 3/5 | 0.4679 | 0.9359 |
| gnn_gcn | +0.112 ± 0.132 | 3/5 | 0.1302 | 0.5208 |
| gnn_gat | +0.010 ± 0.076 | 3/5 | 0.7741 | 0.9359 |
