"""Paper 2 streaming harness: thinned causal stream, per-host history state with test-time swaps, episode metrics.

Stream (TON_IoT full, global 60/15/25 cut by flow count, as gate G2a): all benign flows plus the first K attack flows
(by time) per (src, dst, family, minute); thinning is exact (first K per row group, then first K overall). Episode
boundaries and statuses come from the FULL data (results/P2/G2a, gap 300 s); every kept attack flow is linked to its
episode through the attacker-side orientation of G2a.

Host state (model M1 features and the intervention): per node, decayed flow counts (tau 60 s, 3600 s), decayed count of
first contacts made as source (tau 60 s), log total flows, log age, log time since last flow, and the set of peers
contacted. Features of an event are read from the state BEFORE the event (causal), then the state is updated. Labels
are never used.

Intervention (PIPELINE.md P2 protocol, D6): at the first test event the stream is re-keyed (rekey), which exchanges the state of each paired host
(an involution perm: node h continues with the state of perm[h]); kinds in make_swaps(). Partners are real internal
end hosts only (v1 paired attackers with broadcast/multicast addresses and DNS servers, and drew placebo hosts with no
training traffic - both invalid). Ground-truth attacker identities are used only to choose the pairs.
"""
from __future__ import annotations

import ipaddress
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import config
from .data.schema import CATEGORICAL, NUMERIC

G2A = config.RESULTS / "P2" / "G2a"
HIST_NAMES = ["c60", "c3600", "new60", "log_total", "log_age", "log_since_last"]


# ---------------------------------------------------------------- stream
def build_ton_stream(k: int = 3, gap: int = 300, cache: bool = True) -> pd.DataFrame:
    path = config.DATA / "interim" / f"p2_ton_stream_k{k}_g{gap}.parquet"
    if cache and path.exists():
        return pd.read_parquet(path)
    cols = ["ts", "src_ip", "dst_ip", "label", "family"] + NUMERIC + CATEGORICAL
    f = pq.ParquetFile(config.DATA / "interim" / "ton_iot_full.parquet")
    parts = []
    for i in range(f.metadata.num_row_groups):
        d = f.read_row_group(i, columns=cols).to_pandas()
        for c in ("src_ip", "dst_ip", "family", *CATEGORICAL):
            d[c] = d[c].astype(str)
        parts.append(_first_k(d, k))
    d = _first_k(pd.concat(parts, ignore_index=True), k)
    d = d.sort_values("ts", kind="mergesort").reset_index(drop=True)
    cuts = json.loads(next((G2A / "ton_iot_full").glob("summary_*.json")).read_text())["result"]["cuts_flow_60_75"]
    d["period"] = np.where(d["ts"] < cuts[0], "train", np.where(d["ts"] < cuts[1], "val", "test"))
    d = link_episodes(d, pd.read_csv(G2A / "ton_iot_full" / f"episodes_g{gap}.csv"))
    if cache:
        d.to_parquet(path, index=False)
    return d


def _first_k(d: pd.DataFrame, k: int) -> pd.DataFrame:
    """All benign rows + the first k attack rows (by ts, stable) per (src, dst, family, minute)."""
    b = d[d["label"] == 0]
    a = d[d["label"] == 1].sort_values("ts", kind="mergesort")
    rank = a.groupby([a["src_ip"], a["dst_ip"], a["family"], a["ts"] // 60], sort=False).cumcount()
    return pd.concat([b, a[rank.to_numpy() < k]], ignore_index=True)


def link_episodes(d: pd.DataFrame, ep: pd.DataFrame) -> pd.DataFrame:
    """Attacker side (G2a orientation: the endpoint that is an episode attacker of that family) and episode id."""
    att_set = set(zip(ep["family"], ep["src"]))
    is_a = d["label"].to_numpy() == 1
    fam, src, dst = d["family"].to_numpy(), d["src_ip"].to_numpy(), d["dst_ip"].to_numpy()
    s_in = pd.MultiIndex.from_arrays([fam, src]).isin(list(att_set))
    d_in = pd.MultiIndex.from_arrays([fam, dst]).isin(list(att_set))
    att = np.where(is_a, np.where(~s_in & d_in, dst, src), "")
    d["attacker"] = att
    d["episode"] = -1
    e = ep.reset_index().rename(columns={"index": "eid"})[["eid", "src", "family", "t0", "t1"]]
    a = d.loc[is_a, ["attacker", "family", "ts"]].copy()
    a["t"] = np.floor(a["ts"]).astype("int64")
    a["row"] = a.index
    a = a.sort_values("t")
    e = e.rename(columns={"src": "attacker"}).sort_values("t0")
    m = pd.merge_asof(a, e, left_on="t", right_on="t0", by=["attacker", "family"], direction="backward")
    ok = m["eid"].notna() & (m["t"] <= m["t1"])
    d.loc[m.loc[ok, "row"].to_numpy(), "episode"] = m.loc[ok, "eid"].astype(int).to_numpy()
    return d


# ---------------------------------------------------------------- host state + swaps
def node_ids(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.Index]:
    hosts = pd.Index(pd.unique(np.concatenate([d["src_ip"].to_numpy(), d["dst_ip"].to_numpy()])))
    return hosts.get_indexer(d["src_ip"]), hosts.get_indexer(d["dst_ip"]), hosts


def rekey(s: np.ndarray, r: np.ndarray, swap_at: int, perm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Test-time memory re-keying (the P2 intervention): from event `swap_at` on, every flow of node h is written
    under key perm[h] (perm an involution). For any per-node state model this equals exchanging the stored states of
    each pair at `swap_at`, with peer and neighbour lists re-keyed too; the model itself is not touched."""
    s, r = s.copy(), r.copy()
    s[swap_at:], r[swap_at:] = perm[s[swap_at:]], perm[r[swap_at:]]
    return s, r


def history_features(t: np.ndarray, s: np.ndarray, r: np.ndarray, n_nodes: int,
                     swap_at: int | None = None, perm: np.ndarray | None = None) -> np.ndarray:
    """Causal per-endpoint state features, shape (n, 12): HIST_NAMES for src then dst. Optional swap at event index
    `swap_at` with involution `perm`, applied as a re-keying of the stream (rekey): node h continues with the state of
    perm[h], peer sets included, consistently for every model."""
    if swap_at is not None:
        s, r = rekey(s, r, swap_at, perm)
    n = len(t)
    c60 = np.zeros(n_nodes); c36 = np.zeros(n_nodes); new60 = np.zeros(n_nodes)
    tot = np.zeros(n_nodes); first = np.full(n_nodes, np.nan); last = np.full(n_nodes, np.nan)
    peers = [set() for _ in range(n_nodes)]
    out = np.zeros((n, 12), dtype=np.float32)
    e60, e36 = np.exp(-1 / 60.0), np.exp(-1 / 3600.0)
    for i in range(n):
        ti = t[i]
        for col, h in ((0, s[i]), (6, r[i])):
            if np.isnan(last[h]):
                out[i, col:col + 6] = (0, 0, 0, 0, 0, np.log1p(1e6))
                continue
            dt = max(ti - last[h], 0.0)
            out[i, col] = c60[h] * e60 ** dt
            out[i, col + 1] = c36[h] * e36 ** dt
            out[i, col + 2] = new60[h] * e60 ** dt
            out[i, col + 3] = np.log1p(tot[h])
            out[i, col + 4] = np.log1p(ti - first[h])
            out[i, col + 5] = np.log1p(dt)
        new = r[i] not in peers[s[i]]
        for h in (s[i], r[i]):
            dt = 0.0 if np.isnan(last[h]) else max(ti - last[h], 0.0)
            c60[h] = c60[h] * e60 ** dt + 1
            c36[h] = c36[h] * e36 ** dt + 1
            new60[h] = new60[h] * e60 ** dt + (1 if (h == s[i] and new) else 0)
            tot[h] += 1
            if np.isnan(first[h]):
                first[h] = ti
            last[h] = ti
        if new:
            peers[s[i]].add(r[i])
            peers[r[i]].add(s[i])
    return out


def real_host(ip: str) -> bool:
    """Private unicast IPv4 end host (not multicast, network .0 or broadcast .255; IPv6 excluded)."""
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return a.version == 4 and a.is_private and not a.is_multicast and ip.split(".")[-1] not in ("0", "255")


SWAP_KINDS = ("attack", "placebo", "attacker_shuffle")


def make_swaps(d: pd.DataFrame, hosts: pd.Index, kind: str, seed: int) -> tuple[np.ndarray, list]:
    """Involution over node ids, applied at the first test event. Band = floor(log2(1 + training flows as either
    endpoint)). Eligible benign partners = real_host(), sent >= 1 flow in training, active in test, never an attacker.
      attack           - each test attacker host <-> an eligible benign host, nearest band, without replacement
      placebo          - eligible benign hosts paired among themselves, nearest band (floor(n/2) pairs)
      attacker_shuffle - test attacker hosts paired among themselves, nearest band (state stays attacker-like,
                         identity changes)
    Pairs are formed greedily in random order (seed); band gaps are returned with the pairs."""
    rng = np.random.default_rng(seed)
    per = d["period"].to_numpy()
    tr, te = per == "train", per == "test"
    cnt = pd.concat([d.loc[tr, "src_ip"], d.loc[tr, "dst_ip"]]).value_counts()
    band = np.floor(np.log2(1 + cnt.reindex(hosts).fillna(0).to_numpy())).astype(int)
    active = set(pd.unique(np.concatenate([d.loc[te, "src_ip"], d.loc[te, "dst_ip"]])))
    ever_att = set(pd.unique(d.loc[d["attacker"] != "", "attacker"]))
    tr_src = set(pd.unique(d.loc[tr, "src_ip"]))
    test_att = sorted(set(pd.unique(d.loc[te & (d["attacker"] != ""), "attacker"])))
    benign = sorted(h for h in active if h not in ever_att and h in tr_src and real_host(h))
    test_att = list(hosts.get_indexer(test_att))
    benign = list(hosts.get_indexer(benign))
    if kind == "attack":
        firsts, pool = list(rng.permutation(test_att)), list(rng.permutation(benign))
    elif kind == "placebo":
        firsts, pool = None, list(rng.permutation(benign))
    elif kind == "attacker_shuffle":
        firsts, pool = None, list(rng.permutation(test_att))
    else:
        raise ValueError(kind)
    perm = np.arange(len(hosts))
    pairs = []

    def take(a):
        gaps = np.abs(band[pool] - band[a])
        b = pool.pop(int(np.flatnonzero(gaps == gaps.min())[0]))
        perm[a], perm[b] = b, a
        pairs.append((hosts[a], hosts[b], int(band[a]), int(band[b])))

    if firsts is not None:
        for a in firsts:
            if pool:
                take(a)
    else:
        while len(pool) >= 2:
            take(pool.pop(0))
    return perm, pairs


# ---------------------------------------------------------------- metrics
def np_threshold(benign_scores: np.ndarray, alpha: float) -> tuple[float, float]:
    """Randomised Neyman-Pearson operating point: flag score > thr, and score == thr with probability q, so that the
    expected benign FPR equals alpha even when tied scores make alpha unreachable by a plain threshold."""
    b = np.asarray(benign_scores)
    thr = float(np.quantile(b, 1 - alpha, method="higher"))
    gt, eq = float((b > thr).mean()), float((b == thr).mean())
    q = float(np.clip((alpha - gt) / eq, 0.0, 1.0)) if eq > 0 else 0.0
    return thr, q


def episode_metrics(d_test: pd.DataFrame, score: np.ndarray, thr: float, ep: pd.DataFrame,
                    n_boot: int = 2000, seed: int = 0, q: float = 0.0, u: np.ndarray | None = None) -> dict:
    """Episode detected iff one of its kept flows is flagged (score > thr, or score == thr with probability q using the
    fixed uniforms u, shared across conditions); delay = first alert ts - episode t0 (full data).
    CIs: bootstrap over attacker hosts (clustered). Realised benign FPR on test benign flows."""
    flag = score > thr
    if q > 0:
        flag = flag | ((score == thr) & (u < q))
    benign = d_test["label"].to_numpy() == 0
    x = pd.DataFrame({"eid": d_test["episode"].to_numpy(), "ts": d_test["ts"].to_numpy(), "flag": flag})
    x = x[x["eid"] >= 0]
    pos = x.groupby("eid").cumcount()
    x["pos"] = pos
    first = x[x["flag"]].groupby("eid").agg(t_alert=("ts", "min"), k_alert=("pos", "min"))
    e = ep.loc[ep.index.isin(x["eid"].unique())].copy()
    e = e.join(first)
    e["detected"] = e["t_alert"].notna()
    e["delay_s"] = e["t_alert"] - e["t0"]
    rng = np.random.default_rng(seed)
    hosts = e["src"].unique()
    per = e.groupby("src")["detected"].agg(["sum", "size"]).reindex(hosts)
    boots = []
    for _ in range(n_boot):
        h = rng.choice(len(hosts), len(hosts), replace=True)
        boots.append(per["sum"].to_numpy()[h].sum() / per["size"].to_numpy()[h].sum())
    out = {"threshold": float(thr), "tie_q": float(q), "test_benign_fpr": float(flag[benign].mean()),
           "episodes": int(len(e)), "detection": float(e["detected"].mean()),
           "detection_ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
           "median_delay_s": float(e.loc[e["detected"], "delay_s"].median()) if e["detected"].any() else None,
           "median_flows_to_alert": float(e.loc[e["detected"], "k_alert"].median() + 1) if e["detected"].any() else None,
           "by_status": {k: {"episodes": int(len(g)), "detected": int(g["detected"].sum())}
                         for k, g in e.groupby("status")},
           "by_family": {k: {"episodes": int(len(g)), "detected": int(g["detected"].sum())}
                         for k, g in e.groupby("family")}}
    return out, e[["src", "family", "status", "detected", "delay_s", "k_alert"]]


# ---------------------------------------------------------------- IoT-23 stream (capture-disjoint arm, D6)
def build_iot23_stream(k: int = 3, cap: int = 20, gap: int = 300, cache: bool = True) -> pd.DataFrame:
    """All captures, thinned per capture: first k flows per (src, dst, family, minute), then first `cap` per
    (src, family, minute) (scanning hits a new destination per flow, so the first rule alone does not thin it).
    Columns src_ip/dst_ip are capture-namespaced ('<capture>|<ip>', the G2a host key, used for episode linking and the
    'reset' keying); src_raw/dst_raw keep the plain IP (the 'carried' keying). Episodes: results/P2/G2a/iot23."""
    path = config.DATA / "interim" / f"p2_iot23_stream_k{k}_c{cap}_g{gap}.parquet"
    if cache and path.exists():
        return pd.read_parquet(path)
    from .data.schema import harmonise_families
    cols = ["ts", "src_ip", "dst_ip", "label", "family_orig", "capture"] + NUMERIC + CATEGORICAL
    src = config.DATA / "interim" / "iot23"
    out = []
    for c in sorted(x for x in src.iterdir() if x.is_dir() and (x / "_DONE").exists()):
        parts = []
        for f in sorted(c.glob("part-*.parquet")):
            d = pd.read_parquet(f, columns=cols)
            for col in ("src_ip", "dst_ip", "family_orig", "capture", *CATEGORICAL):
                d[col] = d[col].astype(str)
            d = harmonise_families(d, "iot23")
            parts.append(_thin(d, k, cap))
        d = _thin(pd.concat(parts, ignore_index=True), k, cap)
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    d["src_raw"], d["dst_raw"] = d["src_ip"], d["dst_ip"]
    d["src_ip"] = d["capture"] + "|" + d["src_raw"]
    d["dst_ip"] = d["capture"] + "|" + d["dst_raw"]
    d = d.sort_values(["capture", "ts"], kind="mergesort").reset_index(drop=True)
    ep = pd.read_csv(G2A / "iot23" / f"episodes_g{gap}.csv")
    d = link_episodes(d, ep.assign(src=ep["host"]))
    if cache:
        d.to_parquet(path, index=False)
    return d


def _thin(d: pd.DataFrame, k: int, cap: int) -> pd.DataFrame:
    d = d.sort_values("ts", kind="mergesort")
    m = d["ts"] // 60
    r1 = d.groupby([d["src_ip"], d["dst_ip"], d["family"], m], sort=False).cumcount().to_numpy()
    d = d[r1 < k]
    m = d["ts"] // 60
    r2 = d.groupby([d["src_ip"], d["family"], m], sort=False).cumcount().to_numpy()
    return d[r2 < cap].reset_index(drop=True)


def capture_sequence(d: pd.DataFrame, seed: int, test_share: float = 0.30):
    """Capture-disjoint split (splits.split_capture_disjoint test-capture rule: scanning, botnet_c2, ddos on both
    sides; no validation part, thresholds come from test benign scores as on TON) and a stream order: training
    captures, then test captures, each a contiguous block in its own time order, times shifted so the stream is
    non-decreasing (one network after another, 1 h apart). Returns (order, period, t, {part: captures})."""
    from .splits import split_capture_disjoint
    cap_fam = d[["capture", "family"]].drop_duplicates().reset_index(drop=True)
    test_caps = set(split_capture_disjoint(cap_fam, test_share=test_share, seed=seed)["test_captures"])
    rng = np.random.default_rng(seed)
    allc = sorted(set(d["capture"]))
    parts = {"train": sorted(c for c in allc if c not in test_caps), "test": sorted(test_caps)}
    seq = [("train", c) for c in rng.permutation(parts["train"])] + [("test", c) for c in rng.permutation(parts["test"])]
    order, period, tnew, t_end = [], [], [], 0.0
    cap_arr, ts = d["capture"].to_numpy(), d["ts"].to_numpy(dtype="float64")
    for name, c in seq:
        idx = np.flatnonzero(cap_arr == c)
        idx = idx[np.argsort(ts[idx], kind="mergesort")]
        tt = ts[idx] - ts[idx[0]] + t_end + 3600.0
        t_end = float(tt[-1])
        order.append(idx); period += [name] * len(idx); tnew.append(tt)
    return np.concatenate(order), np.array(period), np.concatenate(tnew), parts
