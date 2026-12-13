"""Paired comparisons over seeds with Holm correction (PIPELINE.md, S6)."""
import numpy as np
from scipy import stats


def holm(pvalues):
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def paired(a, b) -> dict:
    """a, b: metric per seed (same seeds, same order). Returns mean difference a-b, 95% t-interval and p-value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    if n < 2:
        raise ValueError("need at least two paired seeds")
    se = d.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.975, n - 1) * se if se > 0 else 0.0
    p = float(stats.ttest_rel(a, b).pvalue) if se > 0 else (1.0 if d.mean() == 0 else 0.0)
    return {"n": n, "mean_diff": float(d.mean()), "ci95": [float(d.mean() - h), float(d.mean() + h)], "p": p}


def family(comparisons: dict) -> dict:
    """comparisons: name -> (a, b). Adds Holm-adjusted p-values across the planned family."""
    res = {k: paired(*v) for k, v in comparisons.items()}
    adj = holm([r["p"] for r in res.values()])
    for (k, r), q in zip(res.items(), adj):
        r["p_holm"] = float(q)
    return res
