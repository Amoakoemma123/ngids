"""S0 integrity audit: duplicates, missing values, labels, timestamps and the identity audit (PIPELINE.md, S0).

Row comparisons use 64-bit row hashes (pandas.util.hash_pandas_object) so the audit fits in memory on 20M+ flows; a
hash collision can only merge two different rows, i.e. at worst over-count duplicates by a negligible amount.
"""
import numpy as np
import pandas as pd

from .data.schema import CATEGORICAL, IDENT, NUMERIC


def _row_hash(df: pd.DataFrame, cols) -> pd.Series:
    return pd.util.hash_pandas_object(df[cols], index=False)


def identity_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Per family: number of distinct source/destination IPs and the share of flows from the top source IP.
    A family produced by one or two IPs can be separated by attacker identity alone."""
    g = df.groupby("family", observed=True)
    out = pd.DataFrame({
        "flows": g.size(),
        "src_ips": g["src_ip"].nunique(),
        "dst_ips": g["dst_ip"].nunique(),
        "top_src_share": g["src_ip"].agg(lambda s: s.value_counts(normalize=True).iloc[0]),
    })
    benign_src = set(df.loc[df["label"] == 0, "src_ip"].astype(str))
    out["src_ips_also_benign"] = g["src_ip"].agg(lambda s: len(set(s.astype(str)) & benign_src))
    if df["ts"].notna().any():
        out["first_ts"] = pd.to_datetime(g["ts"].min(), unit="s")
        out["last_ts"] = pd.to_datetime(g["ts"].max(), unit="s")
    return out.sort_values("flows", ascending=False)


def ip_only_rule_accuracy(df: pd.DataFrame) -> float:
    """Share of flows whose family equals the majority family of their source IP (in-sample, an upper bound of what
    source identity alone explains)."""
    ct = df.groupby(["src_ip", "family"], observed=True).size()
    return float(ct.groupby(level=0, observed=True).max().sum() / len(df))


def temporal_split_families(df: pd.DataFrame, fractions=(0.60, 0.15, 0.25)) -> dict:
    """Flows per family in each chronological part (protocol T). A family absent from train is unknown by construction
    under T; one absent from test cannot be evaluated."""
    t = df["ts"].values
    order = np.argsort(t, kind="stable")
    n = len(df)
    c1, c2 = int(fractions[0] * n), int((fractions[0] + fractions[1]) * n)
    part = np.empty(n, dtype=object)
    part[order[:c1]], part[order[c1:c2]], part[order[c2:]] = "train", "val", "test"
    tab = pd.crosstab(df["family"].astype(str).values, part)
    cuts = {"train_end": str(pd.to_datetime(t[order[c1 - 1]], unit="s")),
            "val_end": str(pd.to_datetime(t[order[c2 - 1]], unit="s"))}
    tab = tab.reindex(columns=["train", "val", "test"], fill_value=0)
    return {"cuts": cuts, "flows_by_family_and_part": {k: {c: int(v) for c, v in r.items()} for k, r in tab.iterrows()}}


def audit(df: pd.DataFrame) -> dict:
    feats = [c for c in IDENT + CATEGORICAL + NUMERIC if c in df.columns]
    behav = [c for c in CATEGORICAL + NUMERIC if c in df.columns]
    dup_all = int(_row_hash(df, feats + ["family"]).duplicated().sum())
    h_beh = _row_hash(df, behav)
    dup_behav = int(h_beh.duplicated().sum())
    fam_code = pd.factorize(df["family"])[0]
    conflict = int(pd.DataFrame({"h": h_beh.values, "f": fam_code}).groupby("h")["f"].nunique().gt(1).sum())
    del h_beh
    ts = df["ts"]
    res = {
        "rows": int(len(df)),
        "families": {str(k): int(v) for k, v in df["family"].value_counts().items() if v > 0},
        "families_orig": {str(k): int(v) for k, v in df["family_orig"].value_counts().items() if v > 0},
        "unmapped_labels": sorted(map(str, df.loc[df["family"] == "UNMAPPED", "family_orig"].unique().tolist())),
        "duplicates_with_identifiers": dup_all,
        "duplicates_behaviour_only": dup_behav,
        "behaviour_groups_with_conflicting_family": conflict,
        "missing_share": {c: round(float(df[c].isna().mean()), 4) for c in NUMERIC if df[c].isna().any()},
        "has_timestamps": bool(ts.notna().any()),
        "src_ips": int(df["src_ip"].nunique()),
        "dst_ips": int(df["dst_ip"].nunique()),
        "ip_only_rule_accuracy": round(ip_only_rule_accuracy(df), 4),
    }
    if res["has_timestamps"]:
        t = ts.dropna()
        res.update(ts_min=str(pd.to_datetime(t.min(), unit="s")), ts_max=str(pd.to_datetime(t.max(), unit="s")),
                   ts_span_hours=round(float(t.max() - t.min()) / 3600, 2),
                   ts_monotone_share=round(float((np.diff(t.values) >= 0).mean()), 4),
                   protocol_T=temporal_split_families(df))
    return res
