"""P2 model M4: pure identity memorisation floor (EdgeBank-style; Poursafaei et al. 2022). No flow features at all.

A flow is flagged iff one of its endpoints is in the memory of attacker hosts. Memory is built from labelled training
traffic only and frozen at test time (no label feedback).
* TON_IoT (global 60/15/25 cut by flow count, as G2a): memory = attacker-side hosts of train+val episodes.
* IoT-23 cross-capture: for each capture, memory = attacker IPs of all OTHER captures (IP-keyed, NOT namespaced: the
  shortcut a deployed IP-keyed memory would take; attacker IPs are reused across captures). Within-capture memory is
  not used here (the capture is the test network).
Outputs per arm: episode detection rate (episode detected iff its attacker host is in memory - it is then flagged from
its first flow), benign false-positive rate on test benign flows, both overall and by episode status.
Output: results/P2/M4/<arm>_<commit>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ngids import config, runlog  # noqa: E402

G2A = config.RESULTS / "P2" / "G2a"
GAP = 300


def ton():
    ep = pd.read_csv(G2A / "ton_iot_full" / f"episodes_g{GAP}.csv")
    cuts = json.loads(next((G2A / "ton_iot_full").glob("summary_*.json")).read_text())["result"]["cuts_flow_60_75"]
    mem = set(ep.loc[ep["period"] != "test", "src"])
    test = ep[ep["period"] == "test"].copy()
    test["detected"] = test["src"].isin(mem)
    f = pq.ParquetFile(config.DATA / "interim" / "ton_iot_full.parquet")
    nb = fp = 0
    for i in range(f.metadata.num_row_groups):
        d = f.read_row_group(i, columns=["ts", "src_ip", "dst_ip", "label"]).to_pandas()
        d = d[(d["ts"] >= cuts[1]) & (d["label"] == 0)]
        nb += len(d)
        fp += int((d["src_ip"].astype(str).isin(mem) | d["dst_ip"].astype(str).isin(mem)).sum())
    return {"memory_hosts": len(mem), "test_benign_flows": nb, "benign_fpr": fp / max(nb, 1),
            **_det(test)}


def iot23():
    ep = pd.read_csv(G2A / "iot23" / f"episodes_g{GAP}.csv")
    att_by_cap = ep.groupby("stream")["src"].apply(set).to_dict()
    rows, per = [], {}
    for cap in sorted(p for p in (config.DATA / "interim" / "iot23").iterdir() if (p / "_DONE").exists()):
        mem = set().union(*(v for k, v in att_by_cap.items() if k != cap.name))
        e = ep[ep["stream"] == cap.name].copy()
        e["detected"] = e["src"].isin(mem)
        nb = fp = 0
        for part in sorted(cap.glob("part-*.parquet")):
            d = pd.read_parquet(part, columns=["src_ip", "dst_ip", "label"])
            d = d[d["label"] == 0]
            nb += len(d)
            fp += int((d["src_ip"].astype(str).isin(mem) | d["dst_ip"].astype(str).isin(mem)).sum())
        per[cap.name] = {"episodes": len(e), "detected": int(e["detected"].sum()), "benign_flows": nb,
                         "benign_fp": fp, "attacker_ips": sorted(att_by_cap.get(cap.name, []))}
        rows.append(e)
        print(f"  {cap.name}: {per[cap.name]}", flush=True)
    all_e = pd.concat(rows, ignore_index=True)
    nb = sum(v["benign_flows"] for v in per.values())
    fp = sum(v["benign_fp"] for v in per.values())
    return {"benign_fpr": fp / max(nb, 1), "test_benign_flows": nb, **_det(all_e), "per_capture": per}


def _det(e: pd.DataFrame) -> dict:
    by = e.groupby("status")["detected"].agg(["size", "sum"])
    hosts = e.groupby("src")["detected"].first()
    return {"episodes": len(e), "episode_detection": float(e["detected"].mean()) if len(e) else None,
            "hosts": int(len(hosts)), "hosts_detected": int(hosts.sum()),
            "by_status": {k: {"episodes": int(r["size"]), "detected": int(r["sum"])} for k, r in by.iterrows()},
            "by_family": {k: {"episodes": int(len(g)), "detected": int(g["detected"].sum())}
                          for k, g in e.groupby("family")}}


def main():
    out = config.RESULTS / "P2" / "M4"
    commit = runlog.git_commit()[:7]
    for arm, fn in (("ton_global_cut", ton), ("iot23_cross_capture", iot23)):
        r = fn()
        runlog.save(r, {"script": "p2_m4_memorisation", "arm": arm, "gap": GAP}, out / f"{arm}_{commit}.json")
        print(arm, {k: v for k, v in r.items() if k not in ("per_capture", "by_family")}, flush=True)


if __name__ == "__main__":
    main()
