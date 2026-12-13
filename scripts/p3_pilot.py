"""P3 pilot on the TON_IoT balanced sample (no timestamps -> base split R, random-chunk windows). PILOT ONLY.

For each held-out family: train on the known families, score novelty with
  RF (flow features) MSP, RF (matched features) MSP, GNN (GraphSAGE) MSP / energy / Mahalanobis on edge embeddings,
then report open-set metrics and the host-stratified AUROC (ngids/p3.py).

Usage: .venv/Scripts/python.exe scripts/p3_pilot.py --holdouts scanning ddos malware --seeds 0
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ngids import config, metrics, open_set, p1, p3, runlog, splits  # noqa: E402
from ngids.data import load_dataset  # noqa: E402


def score_block(name, nov_te, nov_va_known, pred_known, y_te, is_unknown, host_seen, is_attack, res):
    thr = open_set.threshold_at_known_recall(nov_va_known, 0.95)
    m = metrics.open_set(nov_te, is_unknown, pred_known, y_te, thr)
    m["host_stratified_auroc"] = p3.host_stratified_auroc(nov_te, is_unknown, host_seen, is_attack)
    res[name] = m
    h = m["host_stratified_auroc"]
    print(f"    {name:18s} AUROC {m['auroc']:.3f} | vs known attacks {h['overall_vs_known_attacks']:.3f} | matched seen "
          f"{h['matched_seen']:.3f} unseen {h['matched_unseen']:.3f} | confounded {h['confounded_unseen_vs_seen']:.3f} | "
          f"FPR95 {m['fpr_at_95tpr']:.3f} OSCR {m['oscr']:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ton_iot_sample")
    ap.add_argument("--holdouts", nargs="+", default=["scanning", "ddos", "malware", "injection_web", "bruteforce"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--chunk", type=int, default=2000)
    a = ap.parse_args()
    df = splits.dedup(load_dataset(a.dataset)).reset_index(drop=True)
    out_dir = config.RESULTS / "P3_pilot" / a.dataset
    for hold in a.holdouts:
        for seed in a.seeds:
            parts = p3.split_loafo_hosts(df, hold, seed=seed)
            known = sorted(set(df["family"]) - {hold})
            cmap = {c: i for i, c in enumerate(known)}
            y = df["family"].map(cmap).fillna(-1).astype(int).values
            tr, va, te = parts["train"], parts["val"], parts["test"]
            is_unknown = y[te] == -1
            host_seen = parts["test_host_seen"]
            is_attack = df["label"].values[te] == 1
            print(f"holdout {hold} s{seed}: train {len(tr)} test {len(te)} coverage {parts['coverage']}", flush=True)
            res = {"coverage": parts["coverage"], "n": {k: int(len(parts[k])) for k in ("train", "val", "test")},
                   "heads": {}}
            w = p1.windows_per_part(df, parts, chunk=a.chunk, seed=seed)
            Xf, Xm, _ = p1.flow_matrices(df, parts, w)
            for name, X in (("rf_flow_msp", Xf), ("rf_matched_msp", Xm)):
                rf = RandomForestClassifier(200, n_jobs=-1, random_state=seed).fit(X[tr], y[tr])
                P_te, P_va = rf.predict_proba(X[te]), rf.predict_proba(X[va])
                score_block(name, 1 - P_te.max(1), 1 - P_va.max(1), rf.classes_[P_te.argmax(1)], y[te], is_unknown,
                            host_seen, is_attack, res["heads"])
            sets = {k: p1.GraphSet(df, parts[k], w, Xf[parts[k]], y[parts[k]], seed=seed) for k in ("train", "val", "test")}
            model, info = p1.train_gnn("sage", sets["train"], sets["val"], len(known), seed=seed)
            dev = next(model.parameters()).device
            _, _, Lte, rte, Zte = p1.predict_gnn(model, sets["test"], info["mu"], info["sd"], dev, embed=True)
            _, _, Lva, rva, Zva = p1.predict_gnn(model, sets["val"], info["mu"], info["sd"], dev, embed=True)
            _, _, _, rtr, Ztr = p1.predict_gnn(model, sets["train"], info["mu"], info["sd"], dev, embed=True)
            pos = {r: i for i, r in enumerate(te)}
            o = np.array([pos[r] for r in rte])                       # GNN output order -> test order
            inv = np.empty_like(o); inv[o] = np.arange(len(o))
            Lte, Zte = Lte[inv], Zte[inv]
            res["gnn_train"] = {k: v for k, v in info.items() if k not in ("mu", "sd")}
            pred = Lte.argmax(1)
            score_block("gnn_msp", open_set.msp(Lte), open_set.msp(Lva), pred, y[te], is_unknown, host_seen, is_attack,
                        res["heads"])
            score_block("gnn_energy", open_set.energy(Lte), open_set.energy(Lva), pred, y[te], is_unknown, host_seen,
                        is_attack, res["heads"])
            ytr = y[rtr]
            sub = np.random.default_rng(seed).permutation(len(Ztr))[:20000]
            proto = open_set.Prototypes("mahalanobis").fit(Ztr[sub], ytr[sub])
            score_block("gnn_mahalanobis", proto.score(Zte), proto.score(Zva), pred, y[te], is_unknown, host_seen,
                        is_attack, res["heads"])
            p = out_dir / f"{hold}_s{seed}.json"
            if p.exists():
                p.unlink()
            runlog.save(res, {"stage": "P3_pilot", "dataset": a.dataset, "holdout": hold, "seed": seed, "base": "R",
                              "attacker_share": 0.3, "chunk": a.chunk, "known": known}, p)


if __name__ == "__main__":
    main()
