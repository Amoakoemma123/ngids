"""Dataset loaders that return the shared schema (schema.CORE) plus dataset-specific extra columns.

Zeek writes '-' for an unset value; numeric fields are converted with '-' -> NaN, and the audit reports them.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from .schema import CATEGORICAL, NUMERIC, check_schema, harmonise_families

TON_RENAME = {}   # TON_IoT network columns already use the shared names (src_ip, src_bytes, ...)
IOT23_RENAME = {"id.orig_h": "src_ip", "id.orig_p": "src_port", "id.resp_h": "dst_ip", "id.resp_p": "dst_port",
                "orig_bytes": "src_bytes", "resp_bytes": "dst_bytes", "orig_pkts": "src_pkts",
                "orig_ip_bytes": "src_ip_bytes", "resp_pkts": "dst_pkts", "resp_ip_bytes": "dst_ip_bytes"}


def _finish(df: pd.DataFrame, loader: str) -> pd.DataFrame:
    """Shared schema in compact dtypes (float32 numerics, int32 ports, category strings) so the full TON_IoT
    (22M flows) and NF-BoT-IoT-v2 fit in memory."""
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c].replace("-", np.nan), errors="coerce").astype(np.float32)
    for c in ("src_port", "dst_port"):
        df[c] = pd.to_numeric(df[c].replace("-", np.nan), errors="coerce").fillna(-1).astype(np.int32)
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).str.strip().replace({"": "-", "nan": "-"})
    df = harmonise_families(df, loader)
    df["label"] = df["label"].astype(np.int8)
    for c in CATEGORICAL + ["src_ip", "dst_ip", "family", "family_orig"]:
        df[c] = df[c].astype(str).astype("category")
    check_schema(df)
    return df


def _concat(parts):
    """Concatenate frames whose string columns are categoricals with different categories (keeps them categorical)."""
    from pandas.api.types import union_categoricals
    cats = [c for c in parts[0].columns if isinstance(parts[0][c].dtype, pd.CategoricalDtype)]
    out = pd.concat([q.drop(columns=cats) for q in parts], ignore_index=True)
    for c in cats:
        out[c] = pd.Categorical(union_categoricals([q[c] for q in parts], ignore_order=True))
    return out


TON_COLS = ["ts", "src_ip", "src_port", "dst_ip", "dst_port", "proto", "service", "conn_state", "duration",
            "src_bytes", "dst_bytes", "missed_bytes", "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes", "label",
            "type"]


def _num_key(f: Path):
    tail = f.stem.rsplit("_", 1)[-1]
    return (int(tail) if tail.isdigit() else 10 ** 9, f.name)


def load_ton_iot(path: Path, has_ts: bool) -> pd.DataFrame:
    """One CSV (balanced sample) or a folder of Network_dataset_<n>.csv read in numeric order. Only the shared-schema
    columns are read, by name (Network_dataset_6.csv has an extra 'uid' column); the file number is kept as 'part'."""
    files = sorted(path.glob("*.csv"), key=_num_key) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"no CSV files in {path}")
    parts = []
    for f in files:
        d = pd.read_csv(f, low_memory=False, encoding="utf-8-sig", usecols=lambda c: c in TON_COLS, dtype=str)
        d["label"] = pd.to_numeric(d["label"], errors="coerce").astype(int)
        d["family_orig"] = d.pop("type").astype(str)
        d["ts"] = pd.to_numeric(d["ts"], errors="coerce") if (has_ts and "ts" in d.columns) else np.nan
        d["part"] = np.int16(_num_key(f)[0] if len(files) > 1 else 0)
        parts.append(_finish(d, "ton_iot"))
        print(f"  read {f.name}: {len(d):,} flows", flush=True)
    return _concat(parts) if len(parts) > 1 else parts[0]


def _read_zeek_labeled(f: Path) -> pd.DataFrame:
    """IoT-23 conn.log.labeled: a Zeek TSV whose last three fields (tunnel_parents, label, detailed-label) are
    separated by runs of spaces instead of tabs. Lines starting with '#' are headers."""
    fields = None
    rows = []
    with open(f, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#fields"):
                fields = line.rstrip("\n").split("\t")[1:]
                fields = fields[:-1] + ["tunnel_parents", "label", "detailed-label"] if fields[-1].startswith(
                    "tunnel_parents") else fields
                continue
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            tail = parts[-1].split()
            rows.append(parts[:-1] + tail)
    if fields is None:
        raise ValueError(f"{f}: no #fields header")
    rows = [r for r in rows if len(r) == len(fields)]
    return pd.DataFrame(rows, columns=fields)


def load_iot23(path: Path, has_ts: bool = True) -> pd.DataFrame:
    files = sorted(path.rglob("conn.log.labeled"))
    if not files:
        raise FileNotFoundError(f"no conn.log.labeled under {path}")
    parts = []
    for f in files:
        d = _read_zeek_labeled(f)
        d["capture"] = f.parent.parent.name if f.parent.name == "bro" else f.parent.name
        parts.append(d)
    df = pd.concat(parts, ignore_index=True).rename(columns=IOT23_RENAME)
    df["ts"] = pd.to_numeric(df["ts"], errors="coerce")
    df["label"] = (df["label"].str.lower() != "benign").astype(int)
    df["family_orig"] = df["detailed-label"].where(df["label"] == 1, "benign")
    return _finish(df, "iot23")


NF_RENAME = {"IPV4_SRC_ADDR": "src_ip", "L4_SRC_PORT": "src_port", "IPV4_DST_ADDR": "dst_ip", "L4_DST_PORT": "dst_port",
             "PROTOCOL": "proto", "L7_PROTO": "service", "TCP_FLAGS": "conn_state",
             "IN_BYTES": "src_bytes", "OUT_BYTES": "dst_bytes", "IN_PKTS": "src_pkts", "OUT_PKTS": "dst_pkts"}


def load_netflow(path: Path, has_ts: bool = False, mapping: str = "netflow_bot_iot",
                 chunksize: int = 4_000_000) -> pd.DataFrame:
    """UQ NetFlow datasets (NF-*, v1 and v2; nProbe features), mapped to the shared schema: IN_* = source->destination,
    OUT_* = destination->source (nProbe convention), PROTOCOL -> proto, L7_PROTO -> service, TCP_FLAGS -> conn_state,
    duration = FLOW_DURATION_MILLISECONDS / 1000. Zeek-only fields (missed_bytes, *_ip_bytes) are NaN. v1/v2 have no
    timestamps (ts = NaN; file order kept as 'row_order'); v2's extra features are not read (P3/P4 use the shared set)."""
    files = sorted(path.rglob("NF-*.csv")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"no NF-*.csv under {path}")
    use = list(NF_RENAME) + ["FLOW_DURATION_MILLISECONDS", "Label", "Attack"]
    parts, n0 = [], 0
    for f in files:
        for d in pd.read_csv(f, usecols=use, dtype=str, chunksize=chunksize):
            d = d.rename(columns=NF_RENAME)
            d["duration"] = pd.to_numeric(d.pop("FLOW_DURATION_MILLISECONDS"), errors="coerce") / 1000.0
            for c in ("missed_bytes", "src_ip_bytes", "dst_ip_bytes"):
                d[c] = np.nan
            d["label"] = pd.to_numeric(d.pop("Label"), errors="coerce").astype(int)
            d["family_orig"] = d.pop("Attack").astype(str)
            d["ts"] = np.nan
            d["row_order"] = np.arange(n0, n0 + len(d), dtype=np.int64)
            n0 += len(d)
            parts.append(_finish(d, mapping))
            print(f"  read {f.name}: {n0:,} flows so far", flush=True)
    return _concat(parts) if len(parts) > 1 else parts[0]


def load_prebuilt(path: Path, has_ts: bool = True) -> pd.DataFrame:
    """A reduced dataset already in the shared schema (e.g. iot23_p1 from scripts/p1_iot23_prep.py)."""
    return pd.read_parquet(path)


LOADERS = {"ton_iot": load_ton_iot, "iot23": load_iot23, "netflow": load_netflow, "prebuilt": load_prebuilt}


def load_dataset(name: str, cache: bool = True) -> pd.DataFrame:
    """Load a dataset in the shared schema. Each dataset is cached once as data/interim/<name>.parquet, rebuilt when
    any raw file is newer than the cache."""
    entry = config.load("datasets")[name]
    if entry["status"] != "present" or entry["loader"] is None:
        raise FileNotFoundError(f"dataset '{name}' is {entry['status']}: {entry['description']} "
                                f"Source: {entry.get('source', 'see configs/datasets.yaml')}")
    src = config.dataset_path(entry)
    cp = config.DATA / "interim" / f"{name}.parquet"
    raw = [f for f in (src.rglob("*") if src.is_dir() else [src]) if f.is_file()]
    raw_m = max((f.stat().st_mtime for f in raw), default=0)
    if cache and cp.exists() and cp.stat().st_mtime > raw_m:
        return pd.read_parquet(cp)
    kw = {"mapping": entry["mapping"]} if entry.get("mapping") else {}
    df = LOADERS[entry["loader"]](src, entry["has_ts"], **kw)
    if cache:
        cp.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cp, index=False)
    return df
