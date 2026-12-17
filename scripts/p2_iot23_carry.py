"""P2 IoT-23 arm (PIPELINE.md D6): capture-disjoint stream; does memory carried across networks by IP make models
"recognise" a new device that reuses an attacker's IP?

Stream: ps.build_iot23_stream (thinned), ordered by ps.capture_sequence(seed): training captures, then held-out test
captures (whole captures; scanning, botnet_c2, ddos on both sides), one network after another. Models are trained on
the training captures with state keyed by plain IP (a naive deployment). Test conditions:
  carried - test events keyed by plain IP: a host whose IP occurred in a training capture continues that state;
  reset   - test events keyed by '<capture>|<ip>': every test host starts with empty state.
Models: M0 flow RF (no state: carried = reset, harness check), M1 flow + causal host history (ps.history_features),
M4 memorisation (flag a flow whose endpoint key was an attacker in training), M3 TGN (p2_tgn.Runner).
Carry effect = detection(carried) - detection(reset); benign FPR reported for both.
Operating point: randomised Neyman-Pearson threshold (ps.np_threshold) on the CARRIED test benign scores at 1% / 0.1%,
the same (thr, q, uniforms) for both conditions. Episodes: G2a iot23 (gap 300 s), those in test captures.
Output: results/P2/iot23/carry_<commit>.json (+ per-episode CSVs).
Usage: python scripts/p2_iot23_carry.py [--seeds 0 1 2 3 4] [--skip-tgn]
"""
import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ngids import config, p2_stream as ps, p2_tgn, runlog  # noqa: E402
from ngids.features import FlowFeatures  # noqa: E402
from ngids.models import baselines  # noqa: E402

RF = {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1}
FPRS = (0.01, 0.001)
CONDS = ("carried", "reset")
T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--skip-tgn", action="store_true")
    ap.add_argument("--epochs", type=int, default=p2_tgn.DEFAULTS["epochs"])
    a = ap.parse_args()
    out = config.RESULTS / "P2" / "iot23"
    out.mkdir(parents=True, exist_ok=True)
    commit = runlog.git_commit()[:7]
    d0 = ps.build_iot23_stream()
    ep_all = pd.read_csv(ps.G2A / "iot23" / "episodes_g300.csv")
    ep_all = ep_all.assign(src=ep_all["host"])                      # clustered bootstrap over capture-hosts
    log(f"stream {len(d0)} flows, attack {int(d0['label'].sum())}, linked {(d0['episode'] >= 0).sum()}")
    res = {"stream": {"flows": len(d0), "attack": int(d0["label"].sum())}, "rf": RF, "seeds": {}}
    hp = {**p2_tgn.DEFAULTS, "epochs": a.epochs}
    for seed in a.seeds:
        order, period, t, parts = ps.capture_sequence(d0, seed)
        d = d0.iloc[order].reset_index(drop=True)
        tr, te = period == "train", period == "test"
        n_tr = int(tr.sum())
        assert tr[:n_tr].all() and te[n_tr:].all()
        y = d["label"].to_numpy().astype(int)
        raw = pd.unique(np.concatenate([d["src_raw"].to_numpy(), d["dst_raw"].to_numpy()]))
        ns_te = pd.unique(np.concatenate([d.loc[te, "src_ip"].to_numpy(), d.loc[te, "dst_ip"].to_numpy()]))
        hosts = pd.Index(np.concatenate([raw, ns_te]))
        s_car, r_car = hosts.get_indexer(d["src_raw"]), hosts.get_indexer(d["dst_raw"])
        s_res, r_res = s_car.copy(), r_car.copy()
        s_res[te], r_res[te] = hosts.get_indexer(d.loc[te, "src_ip"]), hosts.get_indexer(d.loc[te, "dst_ip"])
        keys = {"carried": (s_car, r_car), "reset": (s_res, r_res)}
        ep = ep_all[ep_all["stream"].isin(parts["test"])]
        d_te = d.loc[te, ["episode", "label", "ts"]].reset_index(drop=True)
        is_b = (d_te["label"] == 0).to_numpy()
        u = np.random.default_rng(1000 + seed).random(int(te.sum()))
        train_att_raw = set(d.loc[tr & (d["attacker"] != ""), "attacker"].str.split("|", n=1).str[1])
        reused = sorted(set(ep["src_raw"] if "src_raw" in ep else ep["host"].str.split("|", n=1).str[1]) & train_att_raw)
        rs = {"captures": parts, "test_episodes": int(len(ep)), "test_attacker_ips_seen_attacking_in_train": reused,
              "models": {}}
        log(f"seed {seed}: train {n_tr} / test {int(te.sum())} flows; test captures {parts['test']}; "
            f"{len(ep)} test episodes; reused attacker IPs {reused}")
        Xf = FlowFeatures().fit(d[tr]).transform(d)
        tt = t.astype("float64")
        H = {c: ps.history_features(tt, *keys[c], len(hosts)) for c in CONDS}
        scores = {}
        for name, X in (("M0_flow", lambda c: Xf), ("M1_flow+history", lambda c: np.hstack([Xf, H[c]]))):
            m = baselines.make("rf", RF, seed=seed, n_jobs=2).fit(X("carried")[tr], y[tr])
            scores[name] = {c: m.predict_proba(X(c)[te])[:, 1].astype(np.float32) for c in CONDS}
            del m
            gc.collect()
            log(f"seed {seed}: {name} scored")
        att_keys = set(hosts.get_indexer(sorted(train_att_raw)))        # IPs that attacked in training (G2a side)
        isatt = np.zeros(len(hosts), dtype=bool); isatt[list(att_keys)] = True
        scores["M4_memory"] = {c: (isatt[keys[c][0][te]] | isatt[keys[c][1][te]]).astype(np.float32) for c in CONDS}
        if not a.skip_tgn:
            t_int = np.round(tt - tt[0]).astype(np.int64)
            run = p2_tgn.Runner(len(hosts), Xf, t_int, hp, seed=seed)
            run.fit(s_car, r_car, y, n_tr, log=lambda msg: log(f"seed {seed}: {msg}"))
            snap = run.snapshot()
            scores["M3_tgn"] = {}
            for c in CONDS:
                run.restore(snap)
                scores["M3_tgn"][c] = run.process(*keys[c], n_tr, len(y))
            del run, snap
            gc.collect()
            log(f"seed {seed}: M3_tgn scored")
        for name, sc in scores.items():
            mres = {c: {} for c in CONDS}
            ops = {"flag": (0.5, 0.0)} if name == "M4_memory" else {
                f"np{f}": ps.np_threshold(sc["carried"][is_b], f) for f in FPRS}
            for c in CONDS:
                for key, (thr, q) in ops.items():
                    met, et = ps.episode_metrics(d_te, sc[c], thr, ep, seed=seed, q=q, u=u)
                    mres[c][key] = met
                    et.to_csv(out / f"episodes_iot23_{name}_{c}_{key}_s{seed}_{commit}.csv")
            mres["carry_effect"] = {k: mres["carried"][k]["detection"] - mres["reset"][k]["detection"] for k in ops}
            rs["models"][name] = mres
            k0 = list(ops)[0]
            log(f"seed {seed}: {name} {k0} " + " / ".join(
                f"{c} det {mres[c][k0]['detection']:.3f} FPR {mres[c][k0]['test_benign_fpr']:.3f}" for c in CONDS)
                + f"; carry effect {mres['carry_effect'][k0]:+.3f}")
        res["seeds"][seed] = rs
        del d, Xf, H, scores
        gc.collect()
    runlog.save(res, {"script": "p2_iot23_carry", "seeds": a.seeds, "rf": RF, "fprs": FPRS, "hp": hp},
                out / f"carry_{commit}.json")
    log(f"done ({time.time() - T0:.0f} s)")


if __name__ == "__main__":
    main()
