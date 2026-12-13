"""Convert IoT-23 conn.log.labeled files to compact parquet, one folder per capture (data/interim/iot23/<capture>/).

IoT-23 has ~325M flows in total, so it cannot be loaded at once. Each capture (one infected or benign device) is read
in chunks with a whitespace separator (Zeek fields contain no spaces; the last three labelled fields are separated
by spaces instead of tabs), mapped to the shared schema with the same rules as loaders.load_iot23, and written as
part-<k>.parquet. A capture already converted (marker _DONE) is skipped.

Usage: .venv/Scripts/python.exe -I scripts/01_iot23_convert.py [--chunk 5000000] [--only CTU-IoT-Malware-Capture-1-1]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ngids import config  # noqa: E402
from ngids.data.loaders import IOT23_RENAME, _finish  # noqa: E402

SRC = config.DATA / "raw" / "iot23" / "extracted"
DST = config.DATA / "interim" / "iot23"


def header(f: Path):
    with open(f, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#fields"):
                return line.split()[1:]
            if not line.startswith("#"):
                break
    raise ValueError(f"{f}: no #fields header")


def capture_name(f: Path) -> str:
    p = f.parent
    return p.parent.name if p.name == "bro" else p.name


def convert(f: Path, chunk: int, max_flows: int = 0):
    cap = capture_name(f)
    out = DST / cap
    if (out / "_DONE").exists():
        print(f"skip {cap} (done)", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("part-*.parquet"):
        old.unlink()
    names = header(f)
    t0, n, k = time.time(), 0, 0
    use = [c for c in names if c not in ("uid", "local_orig", "local_resp", "tunnel_parents")]
    reader = pd.read_csv(f, sep=r"\s+", comment="#", header=None, names=names, usecols=use, dtype=str, chunksize=chunk,
                         on_bad_lines="warn", engine="c")
    for d in reader:
        d = d.rename(columns=IOT23_RENAME)
        d["ts"] = pd.to_numeric(d["ts"], errors="coerce")
        d["label"] = (d["label"].str.lower() != "benign").astype(int)
        d["family_orig"] = d["detailed-label"].where(d["label"] == 1, "benign")
        d["capture"] = cap
        keep = ["ts", "src_ip", "src_port", "dst_ip", "dst_port", "proto", "service", "conn_state", "duration",
                "src_bytes", "dst_bytes", "missed_bytes", "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes",
                "label", "family_orig", "capture", "history"]
        d = _finish(d[[c for c in keep if c in d.columns]], "iot23")
        d["history"] = d["history"].astype("category")
        d["capture"] = d["capture"].astype("category")
        d.to_parquet(out / f"part-{k:04d}.parquet", index=False)
        n += len(d)
        k += 1
        if max_flows and n >= max_flows:
            break
    note = f" capped_first_{max_flows}" if max_flows and n >= max_flows else ""
    (out / "_DONE").write_text(f"{n}{note}\n", encoding="utf-8")
    print(f"{cap}: {n:,} flows in {k} parts, {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=1_000_000)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--max-flows", type=int, default=0, help="cap: keep only the first N flows (file order)")
    a = ap.parse_args()
    files = sorted(SRC.rglob("conn.log.labeled"), key=lambda f: f.stat().st_size)
    if a.only:
        files = [f for f in files if capture_name(f) in a.only]
    print(f"{len(files)} captures", flush=True)
    for f in files:
        convert(f, a.chunk, a.max_flows)


if __name__ == "__main__":
    main()
