"""S0 audit of IoT-23 from the per-capture parquet (scripts/01_iot23_convert.py), one part file at a time.

Per capture: flows, families, timestamps, source IPs, behaviour duplicates and conflicting behaviour groups (within the
capture, via 64-bit row hashes). Across captures: flows and captures per family, source IPs per family, and the
in-sample IP-only rule. Duplicates ACROSS captures are not counted (reported as a limitation).
Output: results/S0_audit/iot23/{audit.json, by_capture.csv, identity_by_family.csv, family_by_capture.csv}
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ngids import config, runlog  # noqa: E402
from ngids.data.schema import CATEGORICAL, NUMERIC  # noqa: E402

SRC = config.DATA / "interim" / "iot23"
BEHAV = CATEGORICAL + NUMERIC


def main():
    out = config.RESULTS / "S0_audit" / "iot23"
    out.mkdir(parents=True, exist_ok=True)
    caps = sorted(p for p in SRC.iterdir() if (p / "_DONE").exists())
    rows, fam_cap = [], defaultdict(Counter)
    fam_ip, fam_orig, unmapped = defaultdict(Counter), Counter(), Counter()
    benign_ips = set()
    for cap in caps:
        hashes, pairs, n, fams, ips = [], [], 0, Counter(), set()
        tmin, tmax, att_ips = np.inf, -np.inf, set()
        for part in sorted(cap.glob("part-*.parquet")):
            d = pd.read_parquet(part, columns=["ts", "src_ip", "label", "family", "family_orig"] + BEHAV)
            h = pd.util.hash_pandas_object(d[BEHAV], index=False).values
            fcode = d["family"].astype(str).values
            hashes.append(h)
            pairs.append(pd.DataFrame({"h": h, "f": fcode}).drop_duplicates())
            n += len(d)
            fams.update(d["family"].astype(str).value_counts().to_dict())
            fam_orig.update(d["family_orig"].astype(str).value_counts().to_dict())
            unmapped.update(d.loc[d["family"].astype(str) == "UNMAPPED", "family_orig"].astype(str).value_counts().to_dict())
            for (f, ip), c in d.groupby([d["family"].astype(str), d["src_ip"].astype(str)]).size().items():
                fam_ip[f][ip] += int(c)
            ips |= set(d["src_ip"].astype(str).unique())
            att_ips |= set(d.loc[d["label"] == 1, "src_ip"].astype(str).unique())
            benign_ips |= set(d.loc[d["label"] == 0, "src_ip"].astype(str).unique())
            ts = d["ts"].dropna()
            if len(ts):
                tmin, tmax = min(tmin, ts.min()), max(tmax, ts.max())
            del d
        hh = np.concatenate(hashes)
        dup = int(len(hh) - len(np.unique(hh)))
        pp = pd.concat(pairs).drop_duplicates()
        conflict = int(pp.groupby("h")["f"].nunique().gt(1).sum())
        for f, c in fams.items():
            fam_cap[f][cap.name] = c
        done = (cap / "_DONE").read_text(encoding="utf-8").strip()
        rows.append({"capture": cap.name, "flows": n, "capped": "capped" in done, "cap_note": done if "capped" in done else "",
                     "families": dict(fams), "attack_share": round(1 - fams.get("benign", 0) / n, 4),
                     "src_ips": len(ips), "attacker_src_ips": len(att_ips), "behaviour_duplicates": dup,
                     "duplicate_share": round(dup / n, 4), "conflicting_behaviour_groups": conflict,
                     "ts_min": str(pd.to_datetime(tmin, unit="s")), "ts_max": str(pd.to_datetime(tmax, unit="s")),
                     "hours": round((tmax - tmin) / 3600, 2)})
        print(f"{cap.name:32s} {n:>11,} flows  attack {rows[-1]['attack_share']:.3f}  dup {rows[-1]['duplicate_share']:.3f}  "
              f"conflicts {conflict:>6}  {rows[-1]['ts_min'][:10]} {rows[-1]['hours']:>8.1f} h  {dict(fams)}", flush=True)
        del hh, pp, hashes, pairs
    total = sum(r["flows"] for r in rows)
    ident = []
    for f, ipc in fam_ip.items():
        s = sum(ipc.values())
        ident.append({"family": f, "flows": s, "captures": len(fam_cap[f]), "src_ips": len(ipc),
                      "top_src_share": round(max(ipc.values()) / s, 4),
                      "src_ips_also_benign": len(set(ipc) & benign_ips) if f != "benign" else len(ipc)})
    ident = pd.DataFrame(ident).sort_values("flows", ascending=False)
    ip_major = defaultdict(int)
    for f, ipc in fam_ip.items():
        for ip, c in ipc.items():
            ip_major[ip] = max(ip_major[ip], c)
    res = {"rows": total, "captures": len(rows), "families": {f: int(sum(c.values())) for f, c in fam_cap.items()},
           "families_orig": dict(fam_orig.most_common()), "unmapped_labels": dict(unmapped),
           "behaviour_duplicates_within_captures": int(sum(r["behaviour_duplicates"] for r in rows)),
           "conflicting_behaviour_groups_within_captures": int(sum(r["conflicting_behaviour_groups"] for r in rows)),
           "ip_only_rule_accuracy": round(sum(ip_major.values()) / total, 4),
           "capped_captures": {r["capture"]: r["cap_note"] for r in rows if r["capped"]},
           "limitation": "duplicates and conflicts counted within captures only; capped captures keep their first N "
                         "flows in file order"}
    pd.DataFrame(rows).drop(columns="families").to_csv(out / "by_capture.csv", index=False)
    ident.to_csv(out / "identity_by_family.csv", index=False)
    pd.DataFrame(fam_cap).fillna(0).astype(int).T.to_csv(out / "family_by_capture.csv")
    p = out / "audit.json"
    if p.exists():
        p.unlink()
    runlog.save({"audit": res, "by_capture": rows, "identity_by_family": ident.to_dict("records")},
                {"stage": "S0", "dataset": "iot23"}, p)
    print(json.dumps(res, indent=1))
    print(ident.to_string(index=False))


if __name__ == "__main__":
    main()
