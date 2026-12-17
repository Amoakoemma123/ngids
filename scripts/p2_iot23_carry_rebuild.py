"""Rebuild the summary of the 2026-12-17 IoT-23 carry run WITH TGN (p2_iot23_carry.py at f41b7cc) from its per-episode
CSVs. That run computed all seeds but runlog.save refused to write: carry_f41b7cc.json already held the 2026-12-14
--skip-tgn run of the same commit (append-only results).

Recomputed per (model, condition, operating point, seed) with the same code as ps.episode_metrics: episodes, detection,
clustered bootstrap CI (same seed, same host order), median delay, median flows to alert, by_status, by_family, and the
carry effect. NOT recoverable from the CSVs: threshold, tie_q and test_benign_fpr (flow-level). For M3_tgn at np0.01 the
realised FPRs are taken from the run log (3 decimals); all others are null.
Check: M0/M1/M4 are recomputed too and compared with carry_f41b7cc.json (the CPU run, same code and seeds).
Output: results/P2/iot23/carry_tgn_rebuilt_f41b7cc.json
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ngids import config, runlog  # noqa: E402

SRC_COMMIT = "f41b7cc"
OUT = config.RESULTS / "P2" / "iot23"
LOG = config.RESULTS / "P2" / "logs" / "iot23_carry_tgn.log"
SEEDS = [0, 1, 2, 3, 4]
CONDS = ("carried", "reset")
MODELS = {"M0_flow": ("np0.01", "np0.001"), "M1_flow+history": ("np0.01", "np0.001"),
          "M3_tgn": ("np0.01", "np0.001"), "M4_memory": ("flag",)}


def metrics(e: pd.DataFrame, seed: int, n_boot: int = 2000) -> dict:
    e = e.copy()
    e["detected"] = e["detected"].astype(str).str.lower() == "true"
    rng = np.random.default_rng(seed)
    hosts = e["src"].unique()
    per = e.groupby("src")["detected"].agg(["sum", "size"]).reindex(hosts)
    boots = []
    for _ in range(n_boot):
        h = rng.choice(len(hosts), len(hosts), replace=True)
        boots.append(per["sum"].to_numpy()[h].sum() / per["size"].to_numpy()[h].sum())
    det = e["detected"]
    return {"threshold": None, "tie_q": None, "test_benign_fpr": None, "episodes": int(len(e)),
            "detection": float(det.mean()),
            "detection_ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "median_delay_s": float(e.loc[det, "delay_s"].median()) if det.any() else None,
            "median_flows_to_alert": float(e.loc[det, "k_alert"].median() + 1) if det.any() else None,
            "by_status": {k: {"episodes": int(len(g)), "detected": int(g["detected"].sum())}
                          for k, g in e.groupby("status")},
            "by_family": {k: {"episodes": int(len(g)), "detected": int(g["detected"].sum())}
                          for k, g in e.groupby("family")}}


def main():
    target = OUT / f"carry_tgn_rebuilt_{SRC_COMMIT}.json"
    log_txt = LOG.read_text(encoding="utf-8")
    fpr = {int(s): {"carried": float(c), "reset": float(r)} for s, c, r in re.findall(
        r"seed (\d): M3_tgn np0\.01 carried det [\d.]+ FPR ([\d.]+) / reset det [\d.]+ FPR ([\d.]+)", log_txt)}
    assert sorted(fpr) == SEEDS, fpr
    cpu = json.loads((OUT / f"carry_{SRC_COMMIT}.json").read_text(encoding="utf-8"))["result"]["seeds"]
    res = {"source_run": {"script": "p2_iot23_carry.py", "commit": SRC_COMMIT, "log": str(LOG.relative_to(config.ROOT)),
                          "ran": "2026-12-17 11:44-12:59", "note": __doc__.strip()},
           "seeds": {}}
    worst = 0.0
    for seed in SEEDS:
        rs = {"models": {}}
        for name, ops in MODELS.items():
            mres = {c: {} for c in CONDS}
            for c in CONDS:
                for k in ops:
                    f = OUT / f"episodes_iot23_{name}_{c}_{k}_s{seed}_{SRC_COMMIT}.csv"
                    mres[c][k] = metrics(pd.read_csv(f, index_col=0), seed)
            if name == "M3_tgn":
                for c in CONDS:
                    mres[c]["np0.01"]["test_benign_fpr"] = fpr[seed][c]
                    mres[c]["np0.01"]["test_benign_fpr_source"] = "run log, 3 decimals"
            mres["carry_effect"] = {k: mres["carried"][k]["detection"] - mres["reset"][k]["detection"] for k in ops}
            rs["models"][name] = mres
            if name != "M3_tgn":                                      # check against the CPU run
                ref = cpu[str(seed)]["models"][name]
                for c in CONDS:
                    for k in ops:
                        a, b = mres[c][k], ref[c][k]
                        for fld in ("episodes", "detection", "detection_ci95", "median_delay_s", "by_status"):
                            same = (np.allclose(a[fld], b[fld]) if fld in ("detection", "detection_ci95")
                                    else a[fld] == b[fld] if fld != "median_delay_s"
                                    else (a[fld] is None and b[fld] is None) or abs(a[fld] - b[fld]) < 1e-6)
                            if not same:
                                print(f"MISMATCH seed {seed} {name} {c} {k} {fld}: {a[fld]} vs {b[fld]}")
                                worst = 1.0
        m3 = rs["models"]["M3_tgn"]
        print(f"seed {seed}: M3_tgn np0.01 carried {m3['carried']['np0.01']['detection']:.3f} "
              f"reset {m3['reset']['np0.01']['detection']:.3f} carry {m3['carry_effect']['np0.01']:+.3f}; "
              f"np0.001 carry {m3['carry_effect']['np0.001']:+.3f}")
        res["seeds"][seed] = rs
    print("CHECK vs CPU run (M0/M1/M4):", "OK" if worst == 0 else "MISMATCHES ABOVE")
    for name, ops in MODELS.items():
        for k in ops:
            ce = [res["seeds"][s]["models"][name]["carry_effect"][k] for s in SEEDS]
            print(f"{name:16s} {k:7s} carry effect mean {np.mean(ce):+.3f} (seeds {' '.join(f'{x:+.3f}' for x in ce)})")
    runlog.save(res, {"script": "p2_iot23_carry_rebuild", "source_commit": SRC_COMMIT, "seeds": SEEDS}, target)
    print("saved", target)


if __name__ == "__main__":
    main()
