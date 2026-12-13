"""Gate G2a (Paper 2): count attack episodes by first-contact status before any temporal model is built.

TON_IoT full: one stream; periods = global chronological 60/15/25 cut by flow count (the P2/P3 setting, decision D5).
IoT-23: every capture is its own stream (host = (capture, IP)); no train/test periods here.
Gaps 60 / 300 / 1800 s. Output: results/P2/G2a/<dataset>/{episodes_g<gap>.csv, summary.json, summary.md}

Usage: python scripts/p2_g2a_episodes.py --dataset ton_iot_full|iot23
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ngids import config, p2, runlog  # noqa: E402
from ngids.data.schema import harmonise_families  # noqa: E402

COLS = ["ts", "src_ip", "dst_ip", "label", "family"]
GAPS = (60, 300, 1800)


def two_pass(chunks, track_pairs: bool = True) -> tuple[dict, dict]:
    """chunks: callable returning a fresh iterator of DataFrames. Pass 1 = attacker roles, pass 2 = aggregates."""
    cand = p2.attack_sources(chunks())
    rc = p2.RoleCounter(cand)
    for d in chunks():
        rc.add(d)
    att = rc.attacker_set()
    agg = p2.StreamAggregator(att, track_pairs=track_pairs, candidates=cand)
    for d in chunks():
        agg.add(d)
    info = {"attack_flows": agg.n_attack, "flipped_to_dst": agg.flipped, "ambiguous": agg.ambiguous,
            "attacker_hosts_by_family": pd.Series([f for f, _ in att]).value_counts().to_dict() if att else {}}
    return agg.result(), info


def ton_stream():
    f = pq.ParquetFile(config.DATA / "interim" / "ton_iot_full.parquet")
    chunks = lambda: (f.read_row_group(i, columns=COLS).to_pandas() for i in range(f.metadata.num_row_groups))
    t = np.sort(np.concatenate([d["ts"].to_numpy(dtype="int64") for d in
                                (f.read_row_group(i, columns=["ts"]).to_pandas() for i in range(f.metadata.num_row_groups))]))
    cuts = (float(t[int(0.60 * len(t))]), float(t[int(0.75 * len(t))]))
    del t
    agg, info = two_pass(chunks)
    print(f"  ton: {info}", flush=True)
    return {"ton": agg}, cuts, {"ton": info}


def iot23_streams():
    src = config.DATA / "interim" / "iot23"
    out, infos = {}, {}
    for cap in sorted(p for p in src.iterdir() if (p / "_DONE").exists()):
        parts = sorted(cap.glob("part-*.parquet"))
        # re-harmonise from family_orig (35 flows were UNMAPPED in the parquet)
        chunks = lambda parts=parts: (harmonise_families(pd.read_parquet(
            p, columns=["ts", "src_ip", "dst_ip", "label", "family_orig"]), "iot23") for p in parts)
        # pair novelty off: horizontal scans to random Internet IPs make nearly every scan flow a "new pair"
        out[cap.name], infos[cap.name] = two_pass(chunks, track_pairs=False)
        print(f"  {cap.name}: {infos[cap.name]}", flush=True)
    return out, None, infos


def summarise(ep: pd.DataFrame, by: list[str]) -> dict:
    t = ep.groupby(by + ["status"]).size().unstack("status", fill_value=0).reindex(columns=p2.STATUSES, fill_value=0)
    return {"|".join(map(str, k if isinstance(k, tuple) else (k,))): v for k, v in t.to_dict("index").items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ton_iot_full", "iot23"])
    ap.add_argument("--out", default=None, help="output folder (default results/P2/G2a/<dataset>)")
    a = ap.parse_args()
    out = Path(a.out) if a.out else config.RESULTS / "P2" / "G2a" / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    streams, cuts, orient = ton_stream() if a.dataset == "ton_iot_full" else iot23_streams()
    res = {"dataset": a.dataset, "cuts_flow_60_75": cuts, "orientation": orient, "gaps": {}}
    md = [f"# G2a first-contact episodes: {a.dataset}", ""]
    for gap in GAPS:
        eps = []
        for name, agg in streams.items():
            e = p2.episodes(agg, gap=gap)
            e.insert(0, "stream", name)
            eps.append(e)
        ep = pd.concat(eps, ignore_index=True)
        ep["host"] = ep["stream"] + "|" + ep["src"]
        ep["period"] = p2.period_of(ep["t0"].to_numpy(), cuts) if cuts else "all"
        ep.to_csv(out / f"episodes_g{gap}.csv", index=False)
        fc = ep[ep["status"] == "unseen"]
        lenient = ep[ep["status"].isin(["unseen", "passive_only"])]
        g = {"episodes": len(ep), "hosts": int(ep["host"].nunique()),
             "by_status": ep["status"].value_counts().reindex(p2.STATUSES, fill_value=0).to_dict(),
             "first_contact_strict": len(fc), "first_contact_lenient": len(lenient),
             "first_contact_strict_by_period": fc["period"].value_counts().to_dict(),
             "first_contact_lenient_by_period": lenient["period"].value_counts().to_dict(),
             "by_period_status": summarise(ep, ["period"]), "by_family_status": summarise(ep, ["family"]),
             "by_stream_status": summarise(ep, ["stream"]) if a.dataset == "iot23" else None,
             "episodes_with_new_pairs": int((ep["new_pairs"] > 0).sum()) if (ep["new_pairs"] >= 0).all() else None,
             "first_time_attacker": int((ep["status"] != "prior_attack").sum()),
             "first_time_attacker_by_period": ep.loc[ep["status"] != "prior_attack", "period"].value_counts().to_dict(),
             "median_flows_per_episode": float(ep["n_flows"].median())}
        res["gaps"][str(gap)] = g
        md += [f"## gap {gap} s: {len(ep)} episodes from {g['hosts']} hosts", "",
               f"strict first contact (unseen) {len(fc)}; lenient (+ passive_only) {len(lenient)}; "
               f"by period strict {g['first_contact_strict_by_period']}, lenient {g['first_contact_lenient_by_period']}",
               "", "```", ep.groupby(["family", "status"]).size().unstack(fill_value=0)
               .reindex(columns=p2.STATUSES, fill_value=0).to_string(), "```", ""]
        print(f"gap {gap}: {len(ep)} episodes, strict FC {len(fc)}, lenient {len(lenient)}", flush=True)
    runlog.save(res, {"script": "p2_g2a_episodes", "dataset": a.dataset, "gaps": list(GAPS)}, out / f"summary_{runlog.git_commit()[:7]}.json")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
