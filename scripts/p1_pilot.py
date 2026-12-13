"""P1 pilot on the TON_IoT balanced sample (no timestamps -> protocols R and H only, random-chunk windows).

PILOT ONLY: checks the machinery and gives a first reading of the identity question. The paper's results come from the
full TON_IoT data (protocol T) and IoT-23 (capture-disjoint), with tuned baselines and 5 seeds.

Usage: .venv/Scripts/python.exe scripts/p1_pilot.py --protocols R H --seeds 0 --gnn gat sage gcn
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ngids import config, metrics, p1, runlog, splits  # noqa: E402
from ngids.data import load_dataset  # noqa: E402


def evaluate(y_true, y_pred, classes, benign):
    present = sorted(set(np.unique(y_true)))
    m = metrics.closed_set(y_true, y_pred, benign=benign, labels=present)
    m["per_class_recall"] = {classes[int(k)]: v for k, v in m["per_class_recall"].items()}
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ton_iot_sample")
    ap.add_argument("--protocols", nargs="+", default=["R", "H"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--gnn", nargs="*", default=["gat", "sage", "gcn"])
    ap.add_argument("--chunk", type=int, default=2000)
    a = ap.parse_args()

    df = splits.dedup(load_dataset(a.dataset)).reset_index(drop=True)
    classes = sorted(df["family"].unique())
    benign = classes.index("benign")
    y = df["family"].map({c: i for i, c in enumerate(classes)}).values
    print(f"{a.dataset}: {len(df)} flows after dedup, classes {classes}", flush=True)
    out_dir = config.RESULTS / "P1_pilot" / a.dataset

    for proto in a.protocols:
        for seed in a.seeds:
            parts = splits.split_host_disjoint(df, seed=seed) if proto == "H" else splits.split_random(df, seed=seed)
            fam_note = {k: parts.get(k) for k in ("families_test_only", "families_train_only")}
            w = p1.windows_per_part(df, parts, chunk=a.chunk, seed=seed)
            Xf, Xm, _ = p1.flow_matrices(df, parts, w)
            Xid = p1.identity_matrix(df, parts["train"])
            tr, va, te = parts["train"], parts["val"], parts["test"]
            res = {"n": {k: int(len(parts[k])) for k in ("train", "val", "test")}, "families": fam_note, "models": {}}

            def fit_eval(name, model, X):
                model.fit(X[tr], y[tr])
                res["models"][name] = evaluate(y[te], model.predict(X[te]), classes, benign)
                print(f"  {proto} s{seed} {name:16s} macroF1 {res['models'][name]['macro_f1']:.3f}", flush=True)

            fit_eval("identity_only_lr", LogisticRegression(max_iter=3000), Xid)
            fit_eval("rf_flow", RandomForestClassifier(200, n_jobs=-1, random_state=seed), Xf)
            fit_eval("rf_matched", RandomForestClassifier(200, n_jobs=-1, random_state=seed), Xm)
            fit_eval("rf_flow+identity", RandomForestClassifier(200, n_jobs=-1, random_state=seed), np.hstack([Xf, Xid]))

            sets = {k: p1.GraphSet(df, parts[k], w, Xf[parts[k]], y[parts[k]], seed=seed) for k in ("train", "val", "test")}
            for kind in a.gnn:
                model, info = p1.train_gnn(kind, sets["train"], sets["val"], len(classes), seed=seed)
                yt, pt, _, _ = p1.predict_gnn(model, sets["test"], info["mu"], info["sd"], next(model.parameters()).device)
                m = evaluate(yt, pt, classes, benign)
                m["train"] = {k: v for k, v in info.items() if k not in ("mu", "sd")}
                res["models"][f"gnn_{kind}"] = m
                print(f"  {proto} s{seed} gnn_{kind:12s} macroF1 {m['macro_f1']:.3f} (epoch {info['restored_epoch']}, "
                      f"{info['train_s']} s)", flush=True)
            p = out_dir / f"{proto}_s{seed}.json"
            if p.exists():
                p.unlink()   # pilot outputs are regenerated; paper runs use append-only records
            runlog.save(res, {"stage": "P1_pilot", "dataset": a.dataset, "protocol": proto, "seed": seed,
                              "chunk": a.chunk, "gnn": a.gnn, "classes": classes}, p)


if __name__ == "__main__":
    main()
