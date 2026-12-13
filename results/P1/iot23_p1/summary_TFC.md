# P1 iot23_p1 protocol TFC: 5 seeds [0, 1, 2, 3, 4]

| model | macro-F1 | macro-F1 (supported) | AUROC | attack acc, unseen src |
|---|---|---|---|---|
| rf_flow+identity | 0.987 ± 0.000 | 0.984 ± 0.000 | 0.999 ± 0.000 | nan ± nan |
| gnn_gat | 0.865 ± 0.057 | 0.932 ± 0.011 | 0.991 ± 0.006 | nan ± nan |
| gnn_sage | 0.826 ± 0.058 | 0.927 ± 0.019 | 0.993 ± 0.002 | nan ± nan |
| rf_flow | 0.806 ± 0.008 | 0.817 ± 0.000 | 0.969 ± 0.001 | nan ± nan |
| gnn_gcn | 0.780 ± 0.088 | 0.880 ± 0.035 | 0.989 ± 0.003 | nan ± nan |
| rf_matched | 0.767 ± 0.002 | 0.921 ± 0.002 | 0.993 ± 0.000 | nan ± nan |
| identity_only_lr | 0.535 ± 0.000 | 0.642 ± 0.000 | 0.854 ± 0.001 | nan ± nan |

Reference rf_flow vs others on macro_f1 (paired t, Holm):

| model | mean diff | ref better in | p | p Holm |
|---|---|---|---|---|
| identity_only_lr | +0.271 ± 0.008 | 5/5 | 0.0000 | 0.0000 |
| rf_matched | +0.039 ± 0.007 | 5/5 | 0.0003 | 0.0013 |
| rf_flow+identity | -0.181 ± 0.008 | 0/5 | 0.0000 | 0.0000 |
| gnn_sage | -0.021 ± 0.062 | 3/5 | 0.4965 | 0.9930 |
| gnn_gcn | +0.026 ± 0.093 | 3/5 | 0.5677 | 0.9930 |
| gnn_gat | -0.060 ± 0.057 | 1/5 | 0.0786 | 0.2357 |

Reference rf_flow vs others on macro_f1_supported (paired t, Holm):

| model | mean diff | ref better in | p | p Holm |
|---|---|---|---|---|
| identity_only_lr | +0.176 ± 0.001 | 5/5 | 0.0000 | 0.0000 |
| rf_matched | -0.103 ± 0.002 | 0/5 | 0.0000 | 0.0000 |
| rf_flow+identity | -0.167 ± 0.000 | 0/5 | 0.0000 | 0.0000 |
| gnn_sage | -0.110 ± 0.019 | 0/5 | 0.0002 | 0.0004 |
| gnn_gcn | -0.063 ± 0.035 | 0/5 | 0.0159 | 0.0159 |
| gnn_gat | -0.115 ± 0.011 | 0/5 | 0.0000 | 0.0001 |
