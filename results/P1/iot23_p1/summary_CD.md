# P1 iot23_p1 protocol CD: 5 seeds [0, 1, 2, 3, 4]

| model | macro-F1 | macro-F1 (supported) | AUROC | attack acc, unseen src |
|---|---|---|---|---|
| rf_matched | 0.336 ± 0.117 | 0.467 ± 0.220 | 0.577 ± 0.421 | 0.480 ± 0.155 |
| gnn_sage | 0.310 ± 0.143 | 0.432 ± 0.243 | 0.701 ± 0.273 | 0.455 ± 0.235 |
| gnn_gat | 0.290 ± 0.101 | 0.393 ± 0.171 | 0.732 ± 0.230 | 0.400 ± 0.246 |
| gnn_gcn | 0.272 ± 0.117 | 0.341 ± 0.180 | 0.634 ± 0.133 | 0.318 ± 0.199 |
| rf_flow | 0.164 ± 0.022 | 0.219 ± 0.034 | 0.497 ± 0.346 | 0.126 ± 0.057 |
| rf_flow+identity | 0.141 ± 0.059 | 0.195 ± 0.088 | 0.512 ± 0.350 | 0.115 ± 0.062 |
| identity_only_lr | 0.082 ± 0.028 | 0.109 ± 0.028 | 0.500 ± 0.000 | 0.000 ± 0.000 |

Reference rf_flow vs others on macro_f1 (paired t, Holm):

| model | mean diff | ref better in | p | p Holm |
|---|---|---|---|---|
| identity_only_lr | +0.082 ± 0.024 | 5/5 | 0.0016 | 0.0095 |
| rf_matched | -0.172 ± 0.117 | 0/5 | 0.0302 | 0.1508 |
| rf_flow+identity | +0.024 ± 0.045 | 4/5 | 0.3071 | 0.3071 |
| gnn_sage | -0.145 ± 0.141 | 1/5 | 0.0821 | 0.2463 |
| gnn_gcn | -0.107 ± 0.110 | 0/5 | 0.0944 | 0.2463 |
| gnn_gat | -0.126 ± 0.097 | 1/5 | 0.0443 | 0.1772 |

Reference rf_flow vs others on macro_f1_supported (paired t, Holm):

| model | mean diff | ref better in | p | p Holm |
|---|---|---|---|---|
| identity_only_lr | +0.109 ± 0.044 | 5/5 | 0.0051 | 0.0303 |
| rf_matched | -0.249 ± 0.188 | 0/5 | 0.0418 | 0.2090 |
| rf_flow+identity | +0.024 ± 0.057 | 4/5 | 0.4021 | 0.4021 |
| gnn_sage | -0.214 ± 0.213 | 1/5 | 0.0883 | 0.2648 |
| gnn_gcn | -0.123 ± 0.148 | 0/5 | 0.1374 | 0.2748 |
| gnn_gat | -0.174 ± 0.148 | 1/5 | 0.0581 | 0.2325 |
