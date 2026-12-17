"""S3 graph construction (PIPELINE.md). Flows are edges; nodes are IPs (G-IP) or IP:port endpoints (G-EP).

Identity controls built in:
* graphs are built per window from the flows of that window only (causal at window granularity: a flow's graph
  context is the traffic observed up to the end of its window, and labels are never used);
* node IDs are re-mapped to random integers in every window (remap=True), so no model can memorise an address;
* node features are traffic aggregates computed inside the window, never one-hot IPs.

`neighbourhood_features` returns the same aggregates per flow, which the matched-information baselines receive
(PIPELINE.md, S4): a feature-vector model then has access to the information a 1-hop GNN aggregates.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

NODE_KEYS = {"ip": (["src_ip"], ["dst_ip"]), "endpoint": (["src_ip", "src_port"], ["dst_ip", "dst_port"])}


def assign_windows(df: pd.DataFrame, minutes: float | None = None, chunk: int | None = None, seed: int = 0):
    """Window index per flow. With timestamps: fixed windows of `minutes`. Without timestamps (e.g. the balanced
    TON_IoT sample) only `chunk`-sized random batches are possible; these are NOT temporal and are for pilots only."""
    if minutes is not None:
        if df["ts"].isna().all():
            raise ValueError("time windows need timestamps")
        t = df["ts"].values
        return ((t - np.nanmin(t)) // (60 * minutes)).astype(np.int64)
    if chunk is None:
        raise ValueError("give minutes (timestamps) or chunk (pilot without timestamps)")
    perm = np.random.default_rng(seed).permutation(len(df))
    w = np.empty(len(df), dtype=np.int64)
    w[perm] = np.arange(len(df)) // chunk
    return w


def _node_codes(df: pd.DataFrame, s_cols: list[str], d_cols: list[str]):
    """Integer node ids for source and destination, numbered in the sorted order of the string ids, so that np.unique
    on them gives the same node order as on the strings. Avoids one Python string per row (hundreds of MB on frames of
    millions of flows). Falls back to strings for endpoint keys or missing values."""
    if len(s_cols) == 1 and all(isinstance(df[c].dtype, pd.CategoricalDtype) for c in (s_cols[0], d_cols[0])):
        cs, cd = df[s_cols[0]].cat, df[d_cols[0]].cat
        if (cs.codes.values >= 0).all() and (cd.codes.values >= 0).all():
            s_names, d_names = cs.categories.astype(str).values, cd.categories.astype(str).values
            names = np.unique(np.concatenate([s_names, d_names]))
            return (np.searchsorted(names, s_names)[cs.codes.values], np.searchsorted(names, d_names)[cd.codes.values])
    return _node_ids(df, s_cols), _node_ids(df, d_cols)


def _node_ids(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    if len(cols) == 1:
        return df[cols[0]].astype(str).values
    return (df[cols[0]].astype(str) + ":" + df[cols[1]].astype(str)).values


@dataclass
class WindowGraph:
    window: int
    flow_idx: np.ndarray      # row positions (in the given frame) of the flows that are the edges
    edge_index: np.ndarray    # (2, E) source/destination node ids, re-mapped per window
    n_nodes: int


def build_window_graphs(df: pd.DataFrame, windows: np.ndarray, node: str = "ip", remap: bool = True,
                        seed: int = 0) -> list[WindowGraph]:
    s_cols, d_cols = NODE_KEYS[node]
    src, dst = _node_codes(df, s_cols, d_cols)
    rng = np.random.default_rng(seed)
    out = []
    order = np.argsort(windows, kind="stable")          # one pass over the rows (np.where per window is O(n x windows))
    ws, starts = np.unique(windows[order], return_index=True)
    bounds = np.append(starts, len(order))
    for i, w in enumerate(ws):
        rows = order[bounds[i]:bounds[i + 1]]
        names, inv = np.unique(np.concatenate([src[rows], dst[rows]]), return_inverse=True)
        ids = rng.permutation(len(names)) if remap else np.arange(len(names))
        inv = ids[inv]
        out.append(WindowGraph(int(w), rows, np.vstack([inv[:len(rows)], inv[len(rows):]]).astype(np.int64),
                               len(names)))
    return out


AGG_COLS = ["src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "duration"]


def _nunique_per_group(g: np.ndarray, v: np.ndarray, n_groups: int) -> np.ndarray:
    """Number of distinct values v inside each group g (both integer codes)."""
    pair = np.unique(g.astype(np.int64) * (int(v.max()) + 1) + v.astype(np.int64))
    return np.bincount(pair // (int(v.max()) + 1), minlength=n_groups)


def neighbourhood_features(df: pd.DataFrame, windows: np.ndarray, node: str = "ip") -> pd.DataFrame:
    """Per flow, aggregates of its source and destination node inside its window: number of flows, distinct peers,
    distinct destination ports, and sums of bytes/packets. Labels are not used.
    Integer-coded (no per-row strings, float32 output) so it runs on 7M-flow frames; same values as a pandas groupby."""
    s_cols, d_cols = NODE_KEYS[node]
    src, dst = _node_ids(df, s_cols), _node_ids(df, d_cols)
    codes, _ = pd.factorize(np.concatenate([src, dst]))
    sc, dc = codes[:len(df)], codes[len(df):]
    del src, dst, codes
    w = pd.factorize(windows)[0].astype(np.int64)
    n_nodes = int(max(sc.max(), dc.max())) + 1
    dport = pd.factorize(df["dst_port"].values)[0]
    vals = {c: pd.to_numeric(df[c], errors="coerce").fillna(0).values.astype(np.float64) for c in AGG_COLS}
    feats = {}
    for role, key, peer in (("src", sc, dc), ("dst", dc, sc)):
        g, _ = pd.factorize(w * n_nodes + key)
        ng = int(g.max()) + 1
        feats[f"{role}_flows"] = np.bincount(g, minlength=ng)[g].astype(np.float32)
        feats[f"{role}_peers"] = _nunique_per_group(g, peer, ng)[g].astype(np.float32)
        feats[f"{role}_dports"] = _nunique_per_group(g, dport, ng)[g].astype(np.float32)
        for c in AGG_COLS:
            feats[f"{role}_sum_{c}"] = np.bincount(g, weights=vals[c], minlength=ng)[g].astype(np.float32)
        del g
    return pd.DataFrame(feats, index=df.index)


def neighbourhood_features_other_role(df: pd.DataFrame, windows: np.ndarray, node: str = "ip") -> pd.DataFrame:
    """The complement of neighbourhood_features: per flow, aggregates of its SOURCE node over the flows it RECEIVES
    and of its DESTINATION node over the flows it SENDS in the window. Together with neighbourhood_features this gives
    each endpoint both directions, i.e. the node aggregates a one-hop GNN sees (P1 'matched, full')."""
    s_cols, d_cols = NODE_KEYS[node]
    src, dst = _node_ids(df, s_cols), _node_ids(df, d_cols)
    codes, _ = pd.factorize(np.concatenate([src, dst]))
    sc, dc = codes[:len(df)], codes[len(df):]
    del src, dst, codes
    w = pd.factorize(windows)[0].astype(np.int64)
    n_nodes = int(max(sc.max(), dc.max())) + 1
    dport = pd.factorize(df["dst_port"].values)[0]
    vals = {c: pd.to_numeric(df[c], errors="coerce").fillna(0).values.astype(np.float64) for c in AGG_COLS}
    k_out, k_in = w * n_nodes + sc, w * n_nodes + dc            # (window, node) keys of a flow's sender / receiver
    feats = {}
    # aggregate as receiver (grouped by k_in), looked up at the flow's source; as sender (k_out), at its destination
    for name, gkey, peer, lookup in (("srcnode_in", k_in, sc, k_out), ("dstnode_out", k_out, dc, k_in)):
        allk, inv = np.unique(np.concatenate([gkey, lookup]), return_inverse=True)
        g, l = inv[:len(df)], inv[len(df):]
        ng = len(allk)
        feats[f"{name}_flows"] = np.bincount(g, minlength=ng)[l].astype(np.float32)
        feats[f"{name}_peers"] = _nunique_per_group(g, peer, ng)[l].astype(np.float32)
        feats[f"{name}_dports"] = _nunique_per_group(g, dport, ng)[l].astype(np.float32)
        for c in AGG_COLS:
            feats[f"{name}_sum_{c}"] = np.bincount(g, weights=vals[c], minlength=ng)[l].astype(np.float32)
        del g, l, inv, allk
    return pd.DataFrame(feats, index=df.index)
