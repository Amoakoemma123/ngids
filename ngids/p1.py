"""Paper 1 machinery (NOVELTY.md, Paper 1): identity vs behaviour.

Three model families on exactly the same split and windows:
* flow-only feature-vector models (L1 trees / LR),
* matched-information models: flow features + the neighbourhood aggregates a 1-hop GNN can see (graph.neighbourhood_features),
* GNN edge classifiers on per-window graphs (node features = window aggregates, edge features = flow features),
plus an identity-only probe (src/dst IP one-hot, nothing else) that measures what host identity alone explains.

Graphs are built separately inside each split part, so no edge links a training flow to a test flow, and node IDs are
re-mapped at random in every window (graph.build_window_graphs).
"""
import copy
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from . import graph
from .features import FlowFeatures

NODE_AGG = ["flows_out", "flows_in", "peers_out", "peers_in", "dports_out", "bytes_out", "bytes_in", "pkts_out", "pkts_in"]


def windows_per_part(df, parts, minutes=None, chunk=2000, seed=0):
    """Window ids per flow, assigned inside each split part separately (offset so parts never share a window)."""
    w = np.full(len(df), -1, dtype=np.int64)
    offset = 0
    for k in ("train", "val", "test"):
        idx = parts[k]
        sub = df.iloc[idx]
        ww = graph.assign_windows(sub, minutes=minutes, chunk=None if minutes else chunk, seed=seed)
        w[idx] = ww + offset
        offset = w[idx].max() + 1
    used = np.concatenate([parts[k] for k in ("train", "val", "test")])
    assert (w[used] >= 0).all()          # flows outside every part (e.g. discarded held-out flows) keep -1
    return w


def node_table(df, wg):
    """Aggregates per node of one window graph (from its own flows only)."""
    rows = wg.flow_idx
    s, d = wg.edge_index
    sb = pd.to_numeric(df["src_bytes"].values[rows], errors="coerce")
    db = pd.to_numeric(df["dst_bytes"].values[rows], errors="coerce")
    sp = pd.to_numeric(df["src_pkts"].values[rows], errors="coerce")
    dp = pd.to_numeric(df["dst_pkts"].values[rows], errors="coerce")
    port = df["dst_port"].values[rows]
    e = pd.DataFrame({"s": s, "d": d, "sb": np.nan_to_num(sb), "db": np.nan_to_num(db), "sp": np.nan_to_num(sp),
                      "dp": np.nan_to_num(dp), "port": port})
    n = wg.n_nodes
    X = np.zeros((n, len(NODE_AGG)), dtype=np.float64)
    go, gi = e.groupby("s"), e.groupby("d")
    X[go.size().index, 0] = go.size().values
    X[gi.size().index, 1] = gi.size().values
    X[go["d"].nunique().index, 2] = go["d"].nunique().values
    X[gi["s"].nunique().index, 3] = gi["s"].nunique().values
    X[go["port"].nunique().index, 4] = go["port"].nunique().values
    X[go["sb"].sum().index, 5] = go["sb"].sum().values
    X[gi["db"].sum().index, 6] = gi["db"].sum().values
    X[go["sp"].sum().index, 7] = go["sp"].sum().values
    X[gi["dp"].sum().index, 8] = gi["dp"].sum().values
    return np.log1p(X)


class GraphSet:
    """Window graphs of one split part as tensors, with node features standardised by training statistics."""

    def __init__(self, df, idx, windows, flow_X, y, node="ip", seed=0):
        sub_w = windows[idx]
        cols = [c for c in graph.NODE_KEYS[node][0] + graph.NODE_KEYS[node][1] +
                ["src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "dst_port"] if c in df.columns]
        local = df[list(dict.fromkeys(cols))].iloc[idx].reset_index(drop=True)   # only the columns used below
        self.graphs = graph.build_window_graphs(local, sub_w, node=node, remap=True, seed=seed)
        self.items = []
        for g in self.graphs:
            self.items.append({"x": node_table(local, g), "ei": g.edge_index, "ea": flow_X[g.flow_idx],
                               "y": y[g.flow_idx], "rows": idx[g.flow_idx]})

    def node_stats(self):
        X = np.vstack([it["x"] for it in self.items])
        return X.mean(0), X.std(0) + 1e-8


def _batches(items, mu, sd, batch_windows, device, shuffle, rng):
    import torch
    order = rng.permutation(len(items)) if shuffle else np.arange(len(items))
    for b in range(0, len(order), batch_windows):
        chunk = [items[i] for i in order[b:b + batch_windows]]
        xs, eis, eas, ys, rows, off = [], [], [], [], [], 0
        for it in chunk:
            xs.append((it["x"] - mu) / sd)
            eis.append(it["ei"] + off)
            off += len(it["x"])
            eas.append(it["ea"]); ys.append(it["y"]); rows.append(it["rows"])
        yield (torch.tensor(np.vstack(xs), dtype=torch.float32, device=device),
               torch.tensor(np.hstack(eis), dtype=torch.long, device=device),
               torch.tensor(np.vstack(eas), dtype=torch.float32, device=device),
               torch.tensor(np.concatenate(ys), dtype=torch.long, device=device), np.concatenate(rows))


def train_gnn(kind, tr: GraphSet, va: GraphSet, n_classes, seed=0, hidden=64, layers=2, lr=2e-3, epochs=200,
              patience=25, batch_windows=8, class_weight=None, device=None):
    """Train with early stopping on validation macro-F1; the best weights are restored in this code (not by a framework
    default) and the restored epoch is returned."""
    import torch
    from .models.gnn import EdgeClassifier, count_parameters
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    mu, sd = tr.node_stats()
    d_node, d_edge = tr.items[0]["x"].shape[1], tr.items[0]["ea"].shape[1]
    model = EdgeClassifier(kind, d_node, d_edge, n_classes, hidden=hidden, layers=layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    w = None if class_weight is None else torch.tensor(class_weight, dtype=torch.float32, device=device)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    rng = np.random.default_rng(seed)
    best, best_state, best_ep, bad, hist = -1.0, None, -1, 0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for x, ei, ea, y, _ in _batches(tr.items, mu, sd, batch_windows, device, True, rng):
            if not (y >= 0).any():          # context-only batch (y = -100 marks context edges, ignored by the loss)
                continue
            opt.zero_grad()
            loss = lossf(model(x, ei, ea), y)
            loss.backward()
            opt.step()
        yv, pv, _, _ = predict_gnn(model, va, mu, sd, device)
        f1 = f1_score(yv, pv, average="macro", zero_division=0)
        hist.append(round(float(f1), 5))
        if f1 > best:
            best, best_state, best_ep, bad = f1, copy.deepcopy(model.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, {"best_val_macro_f1": float(best), "restored_epoch": best_ep, "epochs_run": ep + 1,
                   "hit_epoch_cap": ep + 1 == epochs and bad < patience, "val_history": hist,
                   "train_s": round(time.time() - t0, 1), "params": count_parameters(model), "mu": mu, "sd": sd}


def predict_gnn(model, gs: GraphSet, mu, sd, device, embed=False):
    import torch
    model.eval()
    ys, ps, ls, rows, zs = [], [], [], [], []
    with torch.no_grad():
        for x, ei, ea, y, r in _batches(gs.items, mu, sd, 16, device, False, None):
            z = model.embed_edges(x, ei, ea)
            lg = model.out(z)
            ys.append(y.cpu().numpy()); ls.append(lg.cpu().numpy()); rows.append(r)
            if embed:
                zs.append(z.cpu().numpy())
    logits, yy, rr = np.vstack(ls), np.concatenate(ys), np.concatenate(rows)
    keep = yy >= 0                          # drop context edges (label -100): they are graph context, not targets
    out = (yy[keep], logits[keep].argmax(1), logits[keep], rr[keep])
    return out + (np.vstack(zs)[keep],) if embed else out


def identity_matrix(df, train_idx, max_ips=200, sparse=False):
    """One-hot of source and destination IP (training vocabulary; unseen IPs -> all zeros). The identity-only probe.
    sparse=True returns a CSR matrix (the full-data runs: a dense 400-column one-hot does not fit in memory)."""
    import scipy.sparse as sp
    blocks = []
    for c in ("src_ip", "dst_ip"):
        vocab = [str(v) for v in df[c].iloc[train_idx].astype(str).value_counts().index[:max_ips]]
        pos = {v: i for i, v in enumerate(vocab)}
        col = np.fromiter((pos.get(v, -1) for v in df[c].astype(str).values), dtype=np.int64, count=len(df))
        r = np.flatnonzero(col >= 0)
        blocks.append(sp.csr_matrix((np.ones(len(r), np.float32), (r, col[r])), shape=(len(df), len(vocab))))
    M = sp.hstack(blocks, format="csr")
    return M if sparse else M.toarray()


def flow_matrices(df, parts, windows, node="ip", matched=True):
    """Flow-only and matched-information feature matrices, both fitted on the training part only."""
    ff = FlowFeatures().fit(df.iloc[parts["train"]])
    Xf = ff.transform(df)
    if not matched:
        return Xf, None, ff
    nb = graph.neighbourhood_features(df, windows, node=node)
    L = np.log1p(nb.clip(lower=0).values)
    mu, sd = L[parts["train"]].mean(0), L[parts["train"]].std(0) + 1e-8
    return Xf, np.hstack([Xf, ((L - mu) / sd).astype(np.float32)]), ff
