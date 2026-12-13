"""P1 multi-seed summary: per protocol, the latest result file per seed (v2 metrics, i.e. with 'macro_f1_supported'),
mean +- SD over seeds, and paired t-tests of every model against a reference model with Holm correction.
With 5 seeds a Wilcoxon signed-rank test cannot go below p = 0.0625 (two-sided), so the paired t-test is the primary
test and the sign of all 5 paired differences is reported alongside it.
Usage: .venv/Scripts/python.exe scripts/p1_summary.py --protocol TF [--ref rf_flow+identity]
Output: results/P1/ton_iot_full/summary_<protocol>.json and .md"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ngids import config  # noqa: E402

METRICS = ["macro_f1", "macro_f1_supported", "roc_auc", "attack_accuracy_src_unseen"]


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ton_iot_full")
    ap.add_argument("--protocol", default="TF")
    ap.add_argument("--ref", default=None, help="reference model (default: best mean macro-F1)")
    a = ap.parse_args()
    d = config.RESULTS / "P1" / a.dataset
    runs = {}
    for f in sorted(d.glob(f"{a.protocol}_s*.json"), key=lambda p: p.stat().st_mtime):
        r = json.loads(f.read_text(encoding="utf-8"))
        res = r.get("result", r)
        if "macro_f1_supported" not in next(iter(res["models"].values())):
            continue                                         # v1 file without the v2 metrics
        runs[int(f.name.split("_s")[1].split("_")[0])] = (f.name, res)    # latest file per seed wins
    seeds = sorted(runs)
    models = list(next(iter(runs.values()))[1]["models"])
    val = {m: {k: np.array([runs[s][1]["models"][m].get(k, np.nan) for s in seeds], float) for k in METRICS}
           for m in models}
    ref = a.ref or max(models, key=lambda m: val[m]["macro_f1"].mean())
    out = {"protocol": a.protocol, "seeds": seeds, "files": {s: runs[s][0] for s in seeds}, "reference": ref,
           "test": "paired t-test over seeds, Holm-corrected across models, per metric", "models": {}, "vs_ref": {}}
    for m in models:
        out["models"][m] = {k: {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1)),
                                "per_seed": v.tolist()} for k, v in val[m].items()}
    for k in ("macro_f1", "macro_f1_supported"):
        others = [m for m in models if m != ref]
        diffs = {m: val[ref][k] - val[m][k] for m in others}
        p = [stats.ttest_rel(val[ref][k], val[m][k]).pvalue for m in others]
        adj = holm(p)
        out["vs_ref"][k] = {m: {"mean_diff": float(diffs[m].mean()), "sd_diff": float(diffs[m].std(ddof=1)),
                                "ref_better_in": int((diffs[m] > 0).sum()), "p": float(pi), "p_holm": float(pa)}
                            for m, pi, pa in zip(others, p, adj)}
    j = d / f"summary_{a.protocol}.json"
    j.write_text(json.dumps(out, indent=1), encoding="utf-8")
    L = [f"# P1 {a.dataset} protocol {a.protocol}: {len(seeds)} seeds {seeds}", "",
         "| model | macro-F1 | macro-F1 (supported) | AUROC | attack acc, unseen src |", "|---|---|---|---|---|"]
    for m in sorted(models, key=lambda m: -val[m]["macro_f1"].mean()):
        c = [f"{np.nanmean(val[m][k]):.3f} ± {np.nanstd(val[m][k], ddof=1):.3f}" for k in METRICS]
        L.append(f"| {m} | " + " | ".join(c) + " |")
    for k in ("macro_f1", "macro_f1_supported"):
        L += ["", f"Reference {ref} vs others on {k} (paired t, Holm):", "",
              "| model | mean diff | ref better in | p | p Holm |", "|---|---|---|---|---|"]
        for m, v in out["vs_ref"][k].items():
            L.append(f"| {m} | {v['mean_diff']:+.3f} ± {v['sd_diff']:.3f} | {v['ref_better_in']}/{len(seeds)} | "
                     f"{v['p']:.4f} | {v['p_holm']:.4f} |")
    (d / f"summary_{a.protocol}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    for s in seeds:
        print(s, runs[s][0])


if __name__ == "__main__":
    main()
