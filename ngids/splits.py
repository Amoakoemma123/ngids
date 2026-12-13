"""Split protocols R, T, H, L (PIPELINE.md, S2). Every function returns a dict of index arrays and enforces the rules
in code: deduplication before splitting, no overlap between parts, chronological order for T, unseen attacker IPs for
H, and the held-out family absent from train AND validation for L."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .data.schema import CATEGORICAL, NUMERIC


def dedup(df: pd.DataFrame) -> pd.DataFrame:
    """Drop flows that repeat another flow's behaviour features and family (identifiers excluded), keeping the first
    occurrence, so that the same flow cannot appear on both sides of a split."""
    return df.drop_duplicates(subset=CATEGORICAL + NUMERIC + ["family"], keep="first")


def _check(parts: dict, n: int) -> dict:
    seen = np.zeros(n, dtype=bool)  # boolean mask, not a Python set: 22M indices would take ~2 GB as a set
    for k, v in parts.items():
        v = np.asarray(v)
        assert len(v) == 0 or (v.min() >= 0 and v.max() < n), f"split part '{k}' has an index out of range"
        assert len(np.unique(v)) == len(v), f"split part '{k}' repeats an index"
        assert not seen[v].any(), f"split part '{k}' overlaps another part"
        seen[v] = True
    return {k: np.sort(np.asarray(v)) for k, v in parts.items()}


def split_random(df, train=0.70, val=0.15, test=0.15, seed=0):
    idx = np.arange(len(df))
    tr, rest = train_test_split(idx, train_size=train, stratify=df["family"], random_state=seed)
    va, te = train_test_split(rest, train_size=val / (val + test), stratify=df["family"].iloc[rest],
                              random_state=seed)
    return _check({"train": tr, "val": va, "test": te}, len(df))


def split_temporal(df, train=0.60, val=0.15, test=0.25, **_):
    if df["ts"].isna().all():
        raise ValueError("protocol T needs timestamps; this dataset has none (use the full TON_IoT data)")
    order = np.argsort(df["ts"].values, kind="stable")
    a, b = int(train * len(df)), int((train + val) * len(df))
    parts = {"train": order[:a], "val": order[a:b], "test": order[b:]}
    t = df["ts"].values
    assert t[parts["train"]].max() <= t[parts["val"]].min() <= t[parts["test"]].min()
    return _check(parts, len(df))


def split_temporal_family(df, train=0.60, val=0.15, test=0.25, **_):
    """Protocol T-family (decision D5): chronological cut INSIDE each family. Needed on TON_IoT, whose families were
    recorded in separate time blocks, so a global time cut leaves several families test-only (a LOAFO in disguise).
    Each family's flows up to its `train` time quantile go to train, the next `val` share to val, the rest to test;
    within a family, train precedes val precedes test."""
    if df["ts"].isna().all():
        raise ValueError("protocol T-family needs timestamps")
    t = df["ts"].values
    part = np.full(len(df), -1, dtype=np.int8)
    for _, g in df.groupby("family", observed=True).indices.items():
        q1, q2 = np.quantile(t[g], [train, train + val])
        part[g] = np.where(t[g] <= q1, 0, np.where(t[g] <= q2, 1, 2))
    parts = {k: np.where(part == i)[0] for i, k in enumerate(("train", "val", "test"))}
    fam = df["family"].values
    for f in np.unique(fam):
        m = fam == f
        tt = {k: t[v[m[v]]] for k, v in parts.items() if m[v].any()}
        if "train" in tt and "test" in tt:
            assert tt["train"].max() <= tt["test"].min()
    return _check(parts, len(df))


def split_host_disjoint(df, test_attacker_share=0.30, seed=0, val=0.15):
    """Attack source IPs are partitioned so that test attacks come from IPs never seen as attack sources in train/val.
    Benign flows are split at random. Families with a single attacker IP cannot appear on both sides; they are
    reported (see 'families_test_only' / 'families_train_only') rather than silently dropped."""
    rng = np.random.default_rng(seed)
    att = df[df["label"] == 1]
    ips = att["src_ip"].unique()
    rng.shuffle(ips)
    n_test = max(1, int(round(test_attacker_share * len(ips))))
    test_ips = set(ips[:n_test])
    is_att = (df["label"] == 1).values
    in_test_ip = df["src_ip"].isin(test_ips).values
    att_test = np.where(is_att & in_test_ip)[0]
    att_rest = np.where(is_att & ~in_test_ip)[0]
    ben = np.where(~is_att)[0]
    rng.shuffle(ben)
    n_bt = int(len(ben) * len(att_test) / max(1, is_att.sum()))
    ben_test, ben_rest = ben[:n_bt], ben[n_bt:]
    rest = np.concatenate([att_rest, ben_rest])
    rng.shuffle(rest)
    n_val = int(val * len(rest))
    parts = _check({"train": rest[n_val:], "val": rest[:n_val], "test": np.concatenate([att_test, ben_test])}, len(df))
    fam_te = set(df["family"].values[att_test])
    fam_tr = set(df["family"].values[att_rest])
    parts["families_test_only"] = sorted(fam_te - fam_tr)
    parts["families_train_only"] = sorted(fam_tr - fam_te)
    return parts


def split_loafo(df, holdout, base="T", seed=0, **kw):
    """Leave-one-attack-family-out. `holdout` is a family name or a list of families. The base split decides the
    known part; held-out flows are removed from train and validation (discarded, not moved), and those that fall in
    the test part stay in test as unknowns."""
    hold = [holdout] if isinstance(holdout, str) else list(holdout)
    base_fn = {"T": split_temporal, "R": split_random}[base]
    parts = base_fn(df, seed=seed, **kw)
    is_unknown = df["family"].isin(hold).values
    out = {k: v[~is_unknown[v]] for k, v in parts.items()}
    out["test"] = np.sort(np.concatenate([out["test"], parts["test"][is_unknown[parts["test"]]]]))
    out["unknown_families"] = hold
    assert not is_unknown[out["train"]].any() and not is_unknown[out["val"]].any()
    return out


PROTOCOLS = {"R": split_random, "T": split_temporal, "TF": split_temporal_family, "H": split_host_disjoint}


def split_temporal_capture_family(df, train=0.60, val=0.15, test=0.25, **_):
    """Protocol TFC (IoT-23 analogue of T-family): chronological cut inside each (capture, family) group, so every
    infected device contributes to train, val and test (same hosts on both sides)."""
    t = df["ts"].values
    part = np.full(len(df), -1, dtype=np.int8)
    for _, g in df.groupby(["capture", "family"], observed=True).indices.items():
        q1, q2 = np.quantile(t[g], [train, train + val])
        part[g] = np.where(t[g] <= q1, 0, np.where(t[g] <= q2, 1, 2))
    return _check({k: np.where(part == i)[0] for i, k in enumerate(("train", "val", "test"))}, len(df))


def split_capture_disjoint(df, test_share=0.30, seed=0, val=0.15, need_both=("scanning", "botnet_c2", "ddos"),
                           tries=5000):
    """Protocol CD (IoT-23 analogue of H): whole captures (= infected devices) go to test, so test attackers and test
    benign hosts are never seen in training. Captures are drawn with the seed until every family in need_both has
    at least one capture on each side. Train/val = random split of the remaining captures' flows."""
    rng = np.random.default_rng(seed)
    cap = df["capture"].astype(str).values
    fam = df["family"].astype(str).values
    caps = np.unique(cap)
    has = {c: set(np.unique(fam[cap == c])) for c in caps}
    n_test = max(1, int(round(test_share * len(caps))))
    for _ in range(tries):
        test_caps = set(rng.choice(caps, n_test, replace=False))
        te_f = set().union(*(has[c] for c in test_caps))
        tr_f = set().union(*(has[c] for c in caps if c not in test_caps))
        if all(f in te_f and f in tr_f for f in need_both):
            break
    else:
        raise RuntimeError("no capture partition keeps every family on both sides")
    is_te = np.isin(cap, list(test_caps))
    rest = np.where(~is_te)[0]
    rng.shuffle(rest)
    n_val = int(val * len(rest))
    parts = _check({"train": rest[n_val:], "val": rest[:n_val], "test": np.where(is_te)[0]}, len(df))
    parts["families_test_only"] = sorted(te_f - tr_f)
    parts["families_train_only"] = sorted(tr_f - te_f)
    parts["test_captures"] = sorted(test_caps)
    return parts
