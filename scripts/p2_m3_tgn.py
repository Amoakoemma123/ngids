"""P2 on TON_IoT (global cut): M3 TGN under normal / attack-swap / placebo-swap / attacker-shuffle test streams.

Same stream, swaps (ps.make_swaps, seed k), operating points and metrics as scripts/p2_m01_swap.py: main threshold
fixed from the normal condition's TEST benign scores (realised FPR <= 1% / 0.1%, same threshold for every condition),
validation thresholds as the deployable view. The swap is a re-keying of the test stream (ps.rekey); every condition
restarts from the same train-end TGN state. Hyperparameters fixed (p2_tgn.DEFAULTS; val has only ddos + benign).
Output: results/P2/swap/ton_tgn_<commit>.json (+ per-episode CSV per seed/condition for the test keys).
Usage: python scripts/p2_m3_tgn.py [--seeds 0 1 2 3 4] [--epochs 5]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ngids import config, p2_stream as ps, p2_tgn, runlog  # noqa: E402
from ngids.features import FlowFeatures  # noqa: E402

FPRS = (0.01, 0.001)
T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=p2_tgn.DEFAULTS["epochs"])
    a = ap.parse_args()
    hp = {**p2_tgn.DEFAULTS, "epochs": a.epochs}
    out = config.RESULTS / "P2" / "swap"
    out.mkdir(parents=True, exist_ok=True)
    commit = runlog.git_commit()[:7]
    ep_all = pd.read_csv(ps.G2A / "ton_iot_full" / "episodes_g300.csv")
    ep = ep_all[ep_all["period"] == "test"]
    d = ps.build_ton_stream(k=a.k)
    per = d["period"].to_numpy()
    tr, va, te = per == "train", per == "val", per == "test"
    n_tr, n_va = int(tr.sum()), int(va.sum())
    assert tr[:n_tr].all() and va[n_tr:n_tr + n_va].all() and te[n_tr + n_va:].all(), "periods must be contiguous"
    y = d["label"].to_numpy().astype(int)
    swap_at = n_tr + n_va
    s, r, hosts = ps.node_ids(d)
    t = d["ts"].to_numpy(dtype="float64")
    t_int = np.round(t - t[0]).astype(np.int64)
    Xf = FlowFeatures().fit(d[tr]).transform(d)
    d_te = d.loc[te, ["episode", "label", "ts"]].reset_index(drop=True)
    d_sw = d[["src_ip", "dst_ip", "period", "attacker", "label"]]      # what make_swaps reads
    is_b_te = (d_te["label"] == 0).to_numpy()
    log(f"stream {len(d)} flows, {len(hosts)} nodes, features {Xf.shape[1]}; train/val/test {n_tr}/{n_va}/{te.sum()}")
    del d
    conds = ("normal",) + ps.SWAP_KINDS
    res = {"hp": hp, "nodes": len(hosts), "seeds": {}}
    for seed in a.seeds:
        rs = {"pairs": {}, "M3_tgn": {c: {} for c in conds}}
        run = p2_tgn.Runner(len(hosts), Xf, t_int, hp, seed=seed)
        run.fit(s, r, y, n_tr, log=lambda m: log(f"seed {seed}: {m}"))
        snap = run.snapshot()
        scores = {}
        for c in conds:
            if c == "normal":
                sc, rc = s, r
            else:
                perm, pairs = ps.make_swaps(d_sw, hosts, c, seed)
                rs["pairs"][c] = pairs
                sc, rc = ps.rekey(s, r, swap_at, perm)
            run.restore(snap)
            p = run.process(sc, rc, n_tr, len(sc))
            if c == "normal":
                va_b = p[:n_va][y[n_tr:swap_at] == 0]
            scores[c] = p[n_va:]
            log(f"seed {seed}: {c} scored")
        te_b = scores["normal"][is_b_te]
        rs["M3_tgn"]["benign_mass_at_max_score"] = float((te_b == te_b.max()).mean())
        thrs = {}
        for fpr in FPRS:
            thrs[f"test{fpr}"] = float(np.quantile(te_b, 1 - fpr, method="higher"))
            thrs[f"val{fpr}"] = float(np.quantile(va_b, 1 - fpr, method="higher"))
        m = rs["M3_tgn"]
        for c in conds:
            for key, thr in thrs.items():
                met, et = ps.episode_metrics(d_te, scores[c], thr, ep, seed=seed)
                m[c][key] = met
                if key.startswith("test"):
                    et.to_csv(out / f"episodes_ton_M3_tgn_{c}_{key}_s{seed}_{commit}.csv")
        m["reliance"] = {k: m["placebo"][k]["detection"] - m["attack"][k]["detection"] for k in thrs}
        m["identity_specificity"] = {k: m["normal"][k]["detection"] - m["attacker_shuffle"][k]["detection"]
                                     for k in thrs}
        log(f"seed {seed}: M3 det@test1% " + " / ".join(
            f"{c} {m[c]['test0.01']['detection']:.3f} (FPR {m[c]['test0.01']['test_benign_fpr']:.3f})" for c in conds)
            + f"; R {m['reliance']['test0.01']:+.3f} S {m['identity_specificity']['test0.01']:+.3f}")
        res["seeds"][seed] = rs
        del run, snap
    runlog.save(res, {"script": "p2_m3_tgn", "k": a.k, "seeds": a.seeds, "hp": hp, "fprs": FPRS},
                out / f"ton_tgn_{commit}.json")
    log(f"done ({time.time() - T0:.0f} s)")


if __name__ == "__main__":
    main()
