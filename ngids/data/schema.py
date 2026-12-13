"""Shared flow schema (PIPELINE.md, S1), based on Zeek conn.log fields common to TON_IoT and IoT-23."""
import pandas as pd

from .. import config

IDENT = ["src_ip", "src_port", "dst_ip", "dst_port"]
NUMERIC = ["duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes"]
CATEGORICAL = ["proto", "service", "conn_state"]
LABELS = ["label", "family", "family_orig"]
CORE = ["ts"] + IDENT + CATEGORICAL + NUMERIC + LABELS


def harmonise_families(df: pd.DataFrame, loader: str) -> pd.DataFrame:
    """Map dataset labels to harmonised families (configs/attack_mapping.yaml). Unmapped labels become 'UNMAPPED'
    and are reported by the audit rather than silently dropped."""
    mapping = config.load("attack_mapping")[loader]
    orig = df["family_orig"].astype(str).str.strip().str.lower()
    df["family"] = orig.map(mapping).fillna("UNMAPPED")
    df.loc[df["label"] == 0, "family"] = "benign"
    return df


def check_schema(df: pd.DataFrame) -> None:
    missing = [c for c in CORE if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns after loading: {missing}")
