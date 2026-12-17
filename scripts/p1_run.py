"""P1 main run (NOVELTY.md P1; decision D5): identity vs behaviour on a dataset with timestamps.

Design (memory-bounded, GTX 1650 / 16 GB RAM):
* Split on ALL flows (protocol TF = chronological cut inside each family; R = random reference).
* Targets = first occurrence (in time) of each behaviour+family, so no test target copies a training flow; then at
  most --tcap/--vcap/--scap targets per family and part (seeded sample). All metrics are on targets only.
* Context = graph edges: inside each part and --window-min window, all targets plus random other flows up to
  --ctx-cap flows per window. Graphs, node aggregates and the matched-information features are all computed on this
  same context frame, so the matched baseline sees exactly what a 1-hop GNN sees. Context edges carry label -100
  (ignored by the loss and by evaluation).
* Models: identity-only LR (src/dst IP one-hot), RF on flow features, RF on matched features, RF on flow+identity
  (each tuned on validation macro-F1 over baselines.GRIDS), GNN edge classifiers (GAT/SAGE/GCN; per-window random
  node IDs; early stopping on validation macro-F1, best weights restored in code).
* Reports: closed-set metrics, attack recall at 1% benign FPR (threshold from VALIDATION benign scores), and
  accuracy on test attack targets whose source IP was / was not seen in the training part.

Usage: .venv/Scripts/python.exe -I scripts/p1_run.py --dataset ton_iot_full --protocol TF --seeds 0
"""
import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ngids import config, graph, metrics, p1, p1_swap, runlog, splits  # noqa: E402
from ngids.data import load_dataset  # noqa: E402
from ngids.data.schema import CATEGORICAL, NUMERIC  # noqa: E402
from ngids.features import FlowFeatures  # noqa: E402
from ngids.models import baselines  # noqa: E402


MIN_SUPPORT = 100     # classes with fewer test targets are reported but excluded from macro_f1_supported


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_frame(df, protocol, seed, a):
    """Part per flow, target mask and context sample -> (frame, part, is_target)."""
    n = len(df)
    if protocol == "TF":
        parts = splits.split_temporal_family(df)
    elif protocol == "R":
        parts = splits.split_random(df, seed=seed)
    elif protocol == "H":                   # attacker source IPs in test never send attacks in train/val
        parts = splits.split_host_disjoint(df, seed=seed)
        fam_note = {k: parts.pop(k) for k in ("families_test_only", "families_train_only")}
        print(f"  H: families test-only {fam_note['families_test_only']}, train-only {fam_note['families_train_only']}",
              flush=True)
    elif protocol == "TFC":
        parts = splits.split_temporal_capture_family(df)
    elif protocol == "CD":
        parts = splits.split_capture_disjoint(df, seed=seed)
        note = {k: parts.pop(k) for k in ("families_test_only", "families_train_only", "test_captures")}
        print(f"  CD: test captures {note['test_captures']}; families test-only {note['families_test_only']}, "
              f"train-only {note['families_train_only']}", flush=True)
    else:
        raise ValueError(protocol)
    part = np.full(n, -1, dtype=np.int8)
    for i, k in enumerate(("train", "val", "test")):
        part[parts[k]] = i
    del parts
    h = pd.util.hash_pandas_object(df[CATEGORICAL + NUMERIC + ["family"]], index=False).values
    order = np.argsort(df["ts"].values, kind="stable")
    first = np.empty(n, dtype=bool)
    first[order] = ~pd.Series(h[order]).duplicated().values
    del h, order
    rng = np.random.default_rng(seed)
    fam = pd.factorize(df["family"])[0]
    is_t = np.zeros(n, dtype=bool)
    caps = (a.tcap, a.vcap, a.scap)
    for p in range(3):
        for f in np.unique(fam):
            cand = np.where((part == p) & (fam == f) & first)[0]
            if len(cand):
                is_t[cand if len(cand) <= caps[p] else rng.choice(cand, caps[p], replace=False)] = True
    w = ((df["ts"].values - np.nanmin(df["ts"].values)) // (60 * a.window_min)).astype(np.int64)
    key = part.astype(np.int64) * 10_000_000 + w             # one group per (part, window)
    nt = pd.Series(is_t).groupby(key).transform("sum").values
    rnd = rng.random(n)
    o = np.lexsort((rnd, ~is_t, key))                           # within group: targets first, then random order
    ks = key[o]
    start = np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1]
    pos = np.arange(n) - np.repeat(start, np.diff(np.r_[start, n]))
    keep_o = is_t[o] | (pos < np.maximum(a.ctx_cap, nt[o]))
    keep = np.sort(o[keep_o])
    del o, ks, pos, rnd, nt, key, w
    frame = df.iloc[keep].reset_index(drop=True)
    return frame, part[keep], is_t[keep], int(first.sum())


def tune_fit(name, Xtr, ytr, Xva, yva, seed):
    best = None
    for params in baselines.GRIDS[name]:
        m = baselines.make(name, params, seed=seed).fit(Xtr, ytr)
        f = f1_score(yva, m.predict(Xva), average="macro", zero_division=0)
        if best is None or f > best[0]:
            best = (f, params, m)
        log(f"    {name} {params} val macroF1 {f:.4f}")
    return best


def evaluate(y, pred, proba_attack, va_benign_scores, classes, benign, attack_host_seen, is_attack):
    present = sorted(set(np.unique(y)))
    m = metrics.closed_set(y, pred, benign=benign, labels=present)
    m["per_class_recall"] = {classes[int(k)]: v for k, v in m["per_class_recall"].items()}
    from sklearn.metrics import confusion_matrix
    m["confusion"] = confusion_matrix(y, pred, labels=list(range(len(classes)))).tolist()   # rows true, cols pred
    m["test_support"] = {classes[int(k)]: int((y == k).sum()) for k in present}
    supported = [k for k in present if (y == k).sum() >= MIN_SUPPORT]
    m["macro_f1_supported"] = float(f1_score(y, pred, labels=supported, average="macro", zero_division=0))
    m["supported_classes"] = [classes[int(k)] for k in supported]
    m.update(metrics.binary_scores(is_attack, proba_attack))
    m["recall_at_1pct_fpr"] = metrics.recall_at_fpr(is_attack, proba_attack, 0.01, threshold_scores=va_benign_scores)
    ok = pred == y
    for name, msk in (("seen", is_attack & attack_host_seen), ("unseen", is_attack & ~attack_host_seen)):
        m[f"attack_accuracy_src_{name}"] = float(ok[msk].mean()) if msk.any() else float("nan")
        m[f"attack_n_src_{name}"] = int(msk.sum())
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ton_iot_full")
    ap.add_argument("--protocol", default="TF", choices=["TF", "R", "H", "TFC", "CD"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--window-min", type=float, default=5)
    ap.add_argument("--ctx-cap", type=int, default=5000)
    ap.add_argument("--tcap", type=int, default=60000)
    ap.add_argument("--vcap", type=int, default=15000)
    ap.add_argument("--scap", type=int, default=25000)
    ap.add_argument("--gnn", nargs="*", default=["sage", "gcn", "gat"])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--stage", default="P1", help="results subfolder (P1_smoke for tests)")
    ap.add_argument("--swap", action="store_true", help="also score identity-swap counterfactuals (ngids/p1_swap.py)")
    a = ap.parse_args()
    out_dir = config.RESULTS / a.stage / a.dataset
    for seed in a.seeds:
        t0 = time.time()
        df = load_dataset(a.dataset)                    # reloaded per seed and freed once the frame is built
        n_total = len(df)
        log(f"{a.dataset}: {n_total:,} flows")
        frame, part, is_t, n_first = build_frame(df, a.protocol, seed, a)
        del df
        gc.collect()
        parts = {k: np.where(part == i)[0] for i, k in enumerate(("train", "val", "test"))}
        tgt = {k: v[is_t[v]] for k, v in parts.items()}
        classes = sorted(set(frame["family"].astype(str).values[tgt["train"]]))
        cmap = {c: i for i, c in enumerate(classes)}
        benign = cmap["benign"]
        fam = frame["family"].astype(str).values
        y = np.array([cmap.get(f, -1) for f in fam], dtype=np.int64)
        for k in ("val", "test"):                                    # families absent from train cannot be scored
            tgt[k] = tgt[k][y[tgt[k]] >= 0]
        info = {"flows_total": n_total, "first_occurrences": n_first, "frame_rows": len(frame),
                "rows": {k: int(len(v)) for k, v in parts.items()}, "targets": {k: int(len(v)) for k, v in tgt.items()},
                "targets_by_family": {k: pd.Series(fam[v]).value_counts().to_dict() for k, v in tgt.items()},
                "classes": classes}
        log(f"seed {seed}: frame {len(frame):,} rows; targets {info['targets']}")
        train_src = set(frame["src_ip"].astype(str).values[parts["train"]])
        te = tgt["test"]
        host_seen = np.array([ip in train_src for ip in frame["src_ip"].astype(str).values[te]])
        is_attack = y[te] != benign
        info["test_attack_targets_src_unseen"] = int((is_attack & ~host_seen).sum())
        res = {"info": info, "models": {}}

        windows = p1.windows_per_part(frame, parts, minutes=a.window_min)
        ff = FlowFeatures().fit(frame.iloc[parts["train"]])
        SW = {}                                   # identity-swap counterfactuals: kind -> swapped frame, masks, stats
        if a.swap:
            for c in ("src_ip", "dst_ip"):
                if not isinstance(frame[c].dtype, pd.CategoricalDtype):
                    frame[c] = frame[c].astype(str).astype("category")
            for kind in ("attack", "placebo"):
                codes, moved, st = p1_swap.make_swap(frame, parts["test"], windows, y, is_t, benign, kind, seed=seed)
                SW[kind] = {"frame": p1_swap.swapped_frame(frame, codes), "moved_te": moved[te], "stats": st}
                log(f"  swap {kind}: {st}")
            res["swap"] = {k: {"stats": v["stats"], "models": {}} for k, v in SW.items()}
        te_pos_in_test = np.searchsorted(parts["test"], te)
        # FlowFeatures.transform is row-wise, so per-subset transforms equal slices of the full matrix; the full
        # (frame rows x features) matrix is never held (peak memory on the H frame)
        if not a.skip_baselines:
            nb = graph.neighbourhood_features(frame, windows)
            L = np.log1p(nb.clip(lower=0).values).astype(np.float32)
            del nb
            mu, sd = L[parts["train"]].mean(0), L[parts["train"]].std(0) + 1e-8
            nb2 = graph.neighbourhood_features_other_role(frame, windows)      # other direction of each endpoint
            L2 = np.log1p(nb2.clip(lower=0).values).astype(np.float32)
            del nb2
            mu2, sd2 = L2[parts["train"]].mean(0), L2[parts["train"]].std(0) + 1e-8
            allt = np.concatenate([tgt["train"], tgt["val"], tgt["test"]])
            pos = {k: np.arange(len(v)) + o for (k, v), o in zip(tgt.items(), np.cumsum([0, len(tgt["train"]), len(tgt["val"])]))}
            import scipy.sparse as sp
            Xid = p1.identity_matrix(frame.iloc[allt].reset_index(drop=True), pos["train"], sparse=True)
            Xf_t = ff.transform(frame.iloc[allt])
            feats = {"flow": Xf_t, "matched": np.hstack([Xf_t, (L[allt] - mu) / sd]),
                     "matched_full": np.hstack([Xf_t, (L[allt] - mu) / sd, (L2[allt] - mu2) / sd2]),
                     "flow+identity": sp.hstack([sp.csr_matrix(Xf_t), Xid], format="csr"), "identity_only": Xid}
            swX = {}
            if SW:
                Xf_te = ff.transform(frame.iloc[te])
                for kind, sw in SW.items():
                    fs = sw["frame"]
                    nbs = graph.neighbourhood_features(fs.iloc[parts["test"]].reset_index(drop=True), windows[parts["test"]])
                    Ls = np.log1p(nbs.clip(lower=0).values).astype(np.float32)[te_pos_in_test]
                    nbs2 = graph.neighbourhood_features_other_role(fs.iloc[parts["test"]].reset_index(drop=True),
                                                                    windows[parts["test"]])
                    Ls2 = np.log1p(nbs2.clip(lower=0).values).astype(np.float32)[te_pos_in_test]
                    Xid_s = p1.identity_matrix(fs.iloc[allt].reset_index(drop=True), pos["train"], sparse=True)[pos["test"]]
                    swX[kind] = {"flow": Xf_te, "matched": np.hstack([Xf_te, (Ls - mu) / sd]),
                                 "matched_full": np.hstack([Xf_te, (Ls - mu) / sd, (Ls2 - mu2) / sd2]),
                                 "flow+identity": sp.hstack([sp.csr_matrix(Xf_te), Xid_s], format="csr"),
                                 "identity_only": Xid_s}
                    del nbs, Ls, nbs2, Ls2
            del L, L2, Xf_t
            yt = y[allt]
            for name, kind in (("identity_only_lr", "lr"), ("rf_flow", "rf"), ("rf_matched", "rf"),
                               ("rf_matched_full", "rf"), ("rf_flow+identity", "rf")):
                X = feats[name.split("_", 1)[1] if kind == "rf" else "identity_only"]
                log(f"  {name}: X {X.shape}")
                f, params, m = tune_fit(kind, X[pos["train"]], yt[pos["train"]], X[pos["val"]], yt[pos["val"]], seed)
                P_te, P_va = m.predict_proba(X[pos["test"]]), m.predict_proba(X[pos["val"]])
                bcol = list(m.classes_).index(benign)
                pred = m.classes_[P_te.argmax(1)]
                va_ben = 1 - P_va[yt[pos["val"]] == benign, bcol]
                r = evaluate(yt[pos["test"]], pred, 1 - P_te[:, bcol], va_ben, classes, benign, host_seen, is_attack)
                r.update(tuned=params, val_macro_f1=float(f))
                res["models"][name] = r
                fk = name.split("_", 1)[1] if kind == "rf" else "identity_only"
                for sk, sx in swX.items():
                    pred1 = m.classes_[m.predict_proba(sx[fk]).argmax(1)]
                    eff = p1_swap.swap_effect(yt[pos["test"]], pred, pred1, SW[sk]["moved_te"], benign)
                    res["swap"][sk]["models"][name] = eff
                    log(f"    swap {sk}: {eff}")
                log(f"  {name}: test macroF1 {r['macro_f1']:.4f} supported {r['macro_f1_supported']:.4f}  recall@1%FPR {r['recall_at_1pct_fpr']['recall']:.3f}  "
                    f"attack acc seen {r['attack_accuracy_src_seen']:.3f} unseen {r['attack_accuracy_src_unseen']:.3f}")
                del m
                gc.collect()
            del feats, Xid, swX
        yctx = np.where(is_t, y, -100)
        for k in ("val", "test"):                                   # untrainable-family targets become context
            bad = np.setdiff1d(parts[k][is_t[parts[k]]], tgt[k])
            yctx[bad] = -100
        sets = {}
        for k in ("train", "val", "test"):        # one part at a time; each holds its own edge features
            Xk = ff.transform(frame.iloc[parts[k]])
            sets[k] = p1.GraphSet(frame, parts[k], windows, Xk, yctx[parts[k]], seed=seed)
            del Xk
            gc.collect()
        log(f"  graphs: " + ", ".join(f"{k} {len(s.items)} windows" for k, s in sets.items()))
        sw_sets = {}
        if SW:
            Xk = ff.transform(frame.iloc[parts["test"]])
            for sk, sw in SW.items():
                sw_sets[sk] = p1.GraphSet(sw["frame"], parts["test"], windows, Xk, yctx[parts["test"]], seed=seed)
            del Xk
            gc.collect()
        pos_te = {r: i for i, r in enumerate(te)}
        for kind in a.gnn:
            model, tinfo = p1.train_gnn(kind, sets["train"], sets["val"], len(classes), seed=seed, epochs=a.epochs,
                                        patience=a.patience)
            dev = next(model.parameters()).device
            yt_, pt, Lte, rte = p1.predict_gnn(model, sets["test"], tinfo["mu"], tinfo["sd"], dev)
            yv_, _, Lva, _ = p1.predict_gnn(model, sets["val"], tinfo["mu"], tinfo["sd"], dev)
            o = np.array([pos_te[r] for r in rte])
            inv = np.empty_like(o); inv[o] = np.arange(len(o))
            Pte = np.exp(Lte - Lte.max(1, keepdims=True)); Pte /= Pte.sum(1, keepdims=True)
            Pva = np.exp(Lva - Lva.max(1, keepdims=True)); Pva /= Pva.sum(1, keepdims=True)
            Pte, pt, yt_ = Pte[inv], pt[inv], yt_[inv]
            assert (yt_ == y[te]).all()
            r = evaluate(yt_, pt, 1 - Pte[:, benign], 1 - Pva[yv_ == benign, benign], classes, benign, host_seen,
                         is_attack)
            r["train"] = {k: v for k, v in tinfo.items() if k not in ("mu", "sd")}
            res["models"][f"gnn_{kind}"] = r
            for sk, gs in sw_sets.items():
                y1, p1_, _, r1 = p1.predict_gnn(model, gs, tinfo["mu"], tinfo["sd"], dev)
                o1 = np.array([pos_te[q] for q in r1]); inv1 = np.empty_like(o1); inv1[o1] = np.arange(len(o1))
                p1_, y1 = p1_[inv1], y1[inv1]
                assert (y1 == y[te]).all()
                eff = p1_swap.swap_effect(y[te], pt, p1_, SW[sk]["moved_te"], benign)
                res["swap"][sk]["models"][f"gnn_{kind}"] = eff
                log(f"    swap {sk}: {eff}")
            log(f"  gnn_{kind}: test macroF1 {r['macro_f1']:.4f} supported {r['macro_f1_supported']:.4f}  recall@1%FPR {r['recall_at_1pct_fpr']['recall']:.3f}  "
                f"attack acc seen {r['attack_accuracy_src_seen']:.3f} unseen {r['attack_accuracy_src_unseen']:.3f}  "
                f"(epoch {tinfo['restored_epoch']}/{tinfo['epochs_run']}, cap {tinfo['hit_epoch_cap']}, {tinfo['train_s']} s)")
            del model
            gc.collect()
        res["wall_s"] = round(time.time() - t0, 1)
        cfg = {"stage": "P1", "dataset": a.dataset, "protocol": a.protocol, "seed": seed, "window_min": a.window_min,
               "ctx_cap": a.ctx_cap, "caps": [a.tcap, a.vcap, a.scap], "gnn": a.gnn, "epochs": a.epochs,
               "patience": a.patience, "skip_baselines": a.skip_baselines, **({"swap": True} if a.swap else {})}
        p = out_dir / f"{a.protocol}_s{seed}_{runlog.config_hash(cfg)}_{runlog.git_commit()}.json"
        runlog.save(res, cfg, p)
        log(f"saved {p.name} ({res['wall_s']} s)")
        del frame, sets, sw_sets, SW
        gc.collect()


if __name__ == "__main__":
    main()
