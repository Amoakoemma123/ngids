"""P2 on TON_IoT (global cut): M0 flow RF, M1 flow + causal host-history RF, M4 identity memory, each under
normal / attack-swap / placebo-swap test streams. Episode detection at fixed benign FPR (validation thresholds).

Conditions: normal + ps.SWAP_KINDS (attack, placebo, attacker_shuffle). Main operating point: threshold fixed from the
normal condition's TEST benign scores at 1% / 0.1% (validation thresholds do not transfer: v1 realised 31-37% test FPR
at a nominal 1%), the same threshold for every condition; validation thresholds reported as the deployable view.
Identity reliance R = detection(placebo) - detection(attack swap); identity specificity S = detection(normal) -
detection(attacker_shuffle). RF seed k paired with swap seed k. M0 has no host state: R = S = 0 (harness check).
Output: results/P2/swap/ton_<commit>.json (+ per-episode CSV per seed/model/condition).
Usage: python scripts/p2_m01_swap.py [--seeds 0 1 2 3 4] [--k 3]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ngids import config, p2_stream as ps, runlog  # noqa: E402
from ngids.features import FlowFeatures  # noqa: E402
from ngids.models import baselines  # noqa: E402

RF = {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1}   # fixed (val has only ddos + benign)
FPRS = (0.01, 0.001)
T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--np", action="store_true", help="randomised Neyman-Pearson test thresholds (ps.np_threshold): "
                    "realised FPR = target even with tied scores; output ton_np_<commit>.json")
    a = ap.parse_args()
    out = config.RESULTS / "P2" / "swap"
    out.mkdir(parents=True, exist_ok=True)
    commit = runlog.git_commit()[:7]
    ep_all = pd.read_csv(ps.G2A / "ton_iot_full" / "episodes_g300.csv")
    ep = ep_all[ep_all["period"] == "test"]   # evaluate episodes that START in the test period (index = episode id)
    d = ps.build_ton_stream(k=a.k)
    per = d["period"].to_numpy()
    tr, va, te = per == "train", per == "val", per == "test"
    y = d["label"].to_numpy().astype(int)
    swap_at = int(np.flatnonzero(te)[0])
    log(f"stream {len(d)} flows (attack {y.sum()}), train/val/test {tr.sum()}/{va.sum()}/{te.sum()}; "
        f"linked attack flows {(d['episode'] >= 0).sum()} of {y.sum()}; test episodes with flows "
        f"{d.loc[te & (d['episode'] >= 0), 'episode'].nunique()}")
    s, r, hosts = ps.node_ids(d)
    t = d["ts"].to_numpy(dtype="float64")
    ff = FlowFeatures().fit(d[tr])
    Xf = ff.transform(d)
    log(f"flow features {Xf.shape}; computing normal history")
    H = {"normal": ps.history_features(t, s, r, len(hosts))}
    mem = set(ep_all.loc[ep_all["period"] != "test", "src"])
    in_mem = np.array([h in mem for h in hosts])
    res = {"stream": {"flows": len(d), "attack": int(y.sum()), "k": a.k, "swap_at_ts": float(t[swap_at])},
           "rf_params": RF, "seeds": {}}
    d_te = d[te].reset_index(drop=True)
    conds = ("normal",) + ps.SWAP_KINDS
    for seed in a.seeds:
        rs = {"pairs": {}}
        perms = {"normal": np.arange(len(hosts))}
        for kind in ps.SWAP_KINDS:
            perms[kind], pairs = ps.make_swaps(d, hosts, kind, seed)
            rs["pairs"][kind] = pairs
            log(f"seed {seed}: {kind} swap {len(pairs)} pairs; history")
            H[kind] = ps.history_features(t, s, r, len(hosts), swap_at=swap_at, perm=perms[kind])
        # one forest at a time, freed after scoring; 2 workers (the machine is shared; v2 run 1 was reaped)
        for name, X in (("M0_flow", lambda c, msk: Xf[msk]),
                        ("M1_flow+history", lambda c, msk: np.hstack([Xf[msk], H[c][msk]]))):
            m = baselines.make("rf", RF, seed=seed, n_jobs=2).fit(X("normal", tr), y[tr])
            log(f"seed {seed}: {name} trained")
            rs[name] = {c: {} for c in conds}
            va_b = m.predict_proba(X("normal", va & (y == 0)))[:, 1]
            scores = {c: m.predict_proba(X(c, te))[:, 1].astype(np.float32) for c in conds}
            del m
            te_b = scores["normal"][(d_te["label"] == 0).to_numpy()]
            # tied scores (fully grown trees) can make the nominal FPR unreachable: the operating point is
            # "realised FPR <= target"; the realised value and the benign mass at the maximum score are recorded
            rs[name]["benign_mass_at_max_score"] = float((te_b == te_b.max()).mean())
            thrs = {}
            u = np.random.default_rng(1000 + seed).random(len(d_te))
            for fpr in FPRS:
                if a.np:
                    thrs[f"np{fpr}"] = ps.np_threshold(te_b, fpr)
                    continue
                # main: threshold fixed from the NORMAL test benign scores (realised test FPR = fpr), same for all
                # conditions; secondary: deployable validation threshold (realised FPR reported)
                thrs[f"test{fpr}"] = (float(np.quantile(te_b, 1 - fpr, method="higher")), 0.0)
                thrs[f"val{fpr}"] = (float(np.quantile(va_b, 1 - fpr, method="higher")), 0.0)
            for c in conds:
                for key, (thr, q) in thrs.items():
                    met, et = ps.episode_metrics(d_te, scores[c], thr, ep, seed=seed, q=q, u=u)
                    rs[name][c][key] = met
                    if not key.startswith("val"):
                        et.to_csv(out / f"episodes_ton_{name}_{c}_{key}_s{seed}_{commit}.csv")
            k1 = "np0.01" if a.np else "test0.01"
            log(f"seed {seed}: {name} det@{k1} " + " / ".join(
                f"{c} {rs[name][c][k1]['detection']:.3f} (FPR {rs[name][c][k1]['test_benign_fpr']:.3f})"
                for c in conds))
        rs["M4_memory"] = {}
        for c in conds:
            p = perms[c]
            sc = (in_mem[p[s[te]]] | in_mem[p[r[te]]]).astype(float)
            rs["M4_memory"][c] = {"flag": ps.episode_metrics(d_te, sc, 0.5, ep, seed=seed)[0]}
        log(f"seed {seed}: M4 " + " / ".join(
            f"{c} {rs['M4_memory'][c]['flag']['detection']:.3f} (FPR {rs['M4_memory'][c]['flag']['test_benign_fpr']:.3f})"
            for c in conds))
        for name in ("M0_flow", "M1_flow+history"):
            keys = rs[name]["normal"].keys()
            rs[name]["reliance"] = {k: rs[name]["placebo"][k]["detection"] - rs[name]["attack"][k]["detection"]
                                    for k in keys}
            rs[name]["identity_specificity"] = {
                k: rs[name]["normal"][k]["detection"] - rs[name]["attacker_shuffle"][k]["detection"] for k in keys}
        m4 = rs["M4_memory"]
        m4["reliance"] = m4["placebo"]["flag"]["detection"] - m4["attack"]["flag"]["detection"]
        m4["identity_specificity"] = m4["normal"]["flag"]["detection"] - m4["attacker_shuffle"]["flag"]["detection"]
        res["seeds"][seed] = rs
    runlog.save(res, {"script": "p2_m01_swap", "np": a.np, "k": a.k, "seeds": a.seeds, "rf": RF, "fprs": FPRS},
                out / f"ton_{'np_' if a.np else ''}{commit}.json")
    log(f"done ({time.time() - T0:.0f} s)")


if __name__ == "__main__":
    main()
