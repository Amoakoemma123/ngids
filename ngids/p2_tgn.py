"""P2 model M3: TGN (Rossi et al. 2020) flow classifier on the causal stream, via PyTorch Geometric's TGNMemory.

Architecture = the PyG TGN reference (IdentityMessage, LastAggregator, LastNeighborLoader with 10 neighbours, one
TransformerConv graph-attention layer over memory), with a link-classification head on [z_src, z_dst, flow features]
instead of link prediction. Raw messages are the flow features only; labels never enter memory or messages.

Causality: each batch is scored from the memory/neighbourhood BEFORE the batch, then the batch updates memory (the PyG
protocol). Training runs over the train period for a fixed number of epochs (memory and neighbour loader reset each
epoch). Evaluation continues from the train-end state through val and test, with no label feedback. The swap
intervention is applied to the input as a re-keying of the stream (p2_stream.rekey), so the TGN itself is untouched;
each condition restarts from a deep copy of the same train-end state.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import TGNMemory, TransformerConv
from torch_geometric.nn.models.tgn import IdentityMessage, LastAggregator, LastNeighborLoader

DEFAULTS = {"memory_dim": 100, "time_dim": 100, "embedding_dim": 100, "neighbours": 10, "batch": 200,
            "epochs": 5, "lr": 1e-3}


class GraphAttentionEmbedding(nn.Module):
    """As in the PyG TGN example: attention over recent neighbours with [time encoding, message] edge features."""

    def __init__(self, in_ch, out_ch, msg_dim, time_enc):
        super().__init__()
        self.time_enc = time_enc
        self.conv = TransformerConv(in_ch, out_ch // 2, heads=2, dropout=0.1,
                                    edge_dim=msg_dim + time_enc.out_channels)

    def forward(self, x, last_update, edge_index, t, msg):
        rel_t = (last_update[edge_index[0]] - t).to(x.dtype)
        return self.conv(x, edge_index, torch.cat([self.time_enc(rel_t), msg], dim=-1))


class TGNClassifier(nn.Module):
    def __init__(self, n_nodes: int, msg_dim: int, hp: dict):
        super().__init__()
        m, td, e = hp["memory_dim"], hp["time_dim"], hp["embedding_dim"]
        self.memory = TGNMemory(n_nodes, msg_dim, m, td, message_module=IdentityMessage(msg_dim, m, td),
                                aggregator_module=LastAggregator())
        self.gnn = GraphAttentionEmbedding(m, e, msg_dim, self.memory.time_enc)
        self.head = nn.Sequential(nn.Linear(2 * e + msg_dim, e), nn.ReLU(), nn.Linear(e, 1))


class Runner:
    """Holds model + neighbour loader; `process` streams events [lo, hi) in batches, optionally training."""

    def __init__(self, n_nodes, X: np.ndarray, t: np.ndarray, hp: dict | None = None, device=None, seed=0):
        self.hp = {**DEFAULTS, **(hp or {})}
        torch.manual_seed(seed)
        self.dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.X = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))          # CPU; batches move to GPU
        self.T = torch.from_numpy(np.asarray(t, dtype=np.int64))
        self.model = TGNClassifier(n_nodes, X.shape[1], self.hp).to(self.dev)
        self.nl = LastNeighborLoader(n_nodes, size=self.hp["neighbours"], device=self.dev)
        self.assoc = torch.empty(n_nodes, dtype=torch.long, device=self.dev)
        self.n_nodes = n_nodes

    def reset(self):
        self.model.memory.reset_state()
        self.nl.reset_state()

    def process(self, s, r, lo, hi, y=None, opt=None) -> np.ndarray:
        """Events must be fed contiguously from index 0 after a reset (neighbour-loader edge ids = global indices)."""
        assert self.nl.cur_e_id == lo, (self.nl.cur_e_id, lo)
        train = opt is not None
        self.model.train(train)
        out = np.empty(hi - lo, dtype=np.float32)
        S, R = torch.from_numpy(np.asarray(s, dtype=np.int64)), torch.from_numpy(np.asarray(r, dtype=np.int64))
        Y = None if y is None else torch.from_numpy(np.asarray(y, dtype=np.float32))
        lossf = nn.BCEWithLogitsLoss()
        with torch.set_grad_enabled(train):
            for a in range(lo, hi, self.hp["batch"]):
                b = min(a + self.hp["batch"], hi)
                src, dst = S[a:b].to(self.dev), R[a:b].to(self.dev)
                t, msg = self.T[a:b].to(self.dev), self.X[a:b].to(self.dev)
                n_id, edge_index, e_id = self.nl(torch.cat([src, dst]).unique())
                self.assoc[n_id] = torch.arange(n_id.numel(), device=self.dev)
                z, last_update = self.model.memory(n_id)
                eid = e_id.cpu()
                z = self.model.gnn(z, last_update, edge_index, self.T[eid].to(self.dev), self.X[eid].to(self.dev))
                logit = self.model.head(torch.cat([z[self.assoc[src]], z[self.assoc[dst]], msg], -1)).squeeze(-1)
                out[a - lo:b - lo] = torch.sigmoid(logit).detach().cpu().numpy()
                if train:
                    loss = lossf(logit, Y[a:b].to(self.dev))
                self.model.memory.update_state(src, dst, t, msg)
                self.nl.insert(src, dst)
                if train:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    self.model.memory.detach()
        return out

    def fit(self, s, r, y, n_train, log=None):
        opt = torch.optim.Adam(self.model.parameters(), lr=self.hp["lr"])
        for ep in range(self.hp["epochs"]):
            self.reset()
            p = self.process(s, r, 0, n_train, y=y, opt=opt)
            if log:
                yt = np.asarray(y[:n_train])
                log(f"epoch {ep}: mean score attack {p[yt == 1].mean():.3f} benign {p[yt == 0].mean():.3f}")
        self.model.eval()                       # flushes pending messages into memory (TGNMemory.train(False))
        return self

    def snapshot(self):
        return copy.deepcopy(self.model.state_dict()), copy.deepcopy(self.model.memory.__dict__.get("msg_s_store")), \
            copy.deepcopy(self.model.memory.__dict__.get("msg_d_store")), copy.deepcopy(self.nl)

    def restore(self, snap):
        sd, ms, md, nl = snap
        self.model.load_state_dict(sd)
        self.model.memory.msg_s_store, self.model.memory.msg_d_store = copy.deepcopy(ms), copy.deepcopy(md)
        self.nl = copy.deepcopy(nl)
