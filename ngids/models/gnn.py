"""L3 static GNN edge classifiers (PIPELINE.md, S4). Requires PyTorch Geometric (Decision D4).

A window graph has node features x (traffic aggregates of each node inside the window, never IP identity) and
edge features e (the flow's own features). Message passing produces node embeddings h; each flow (edge u->v) is
classified from [h_u, h_v, e_uv]. GAT uses edge features inside attention (edge_dim); GCN and GraphSAGE use them
only in the edge head, which is stated in the papers.

`embed_edges` returns the penultimate edge representation, the input to the open-set heads (S5).
"""
import torch
import torch.nn as nn


def _conv(kind, d_in, d_out, edge_dim):
    import torch_geometric.nn as gnn
    if kind == "gcn":
        return gnn.GCNConv(d_in, d_out)
    if kind == "sage":
        return gnn.SAGEConv(d_in, d_out)
    if kind == "gat":
        return gnn.GATv2Conv(d_in, d_out // 4, heads=4, edge_dim=edge_dim)
    raise KeyError(kind)


class EdgeClassifier(nn.Module):
    def __init__(self, kind, d_node, d_edge, n_classes, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.kind = kind
        dims = [d_node] + [hidden] * layers
        self.convs = nn.ModuleList(_conv(kind, a, b, d_edge) for a, b in zip(dims[:-1], dims[1:]))
        self.drop = nn.Dropout(dropout)
        self.edge_mlp = nn.Sequential(nn.Linear(2 * hidden + d_edge, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.out = nn.Linear(hidden, n_classes)

    def node_embed(self, x, edge_index, edge_attr):
        h = x
        for conv in self.convs:
            h = conv(h, edge_index, edge_attr=edge_attr) if self.kind == "gat" else conv(h, edge_index)
            h = self.drop(torch.relu(h))
        return h

    def embed_edges(self, x, edge_index, edge_attr):
        h = self.node_embed(x, edge_index, edge_attr)
        return self.edge_mlp(torch.cat([h[edge_index[0]], h[edge_index[1]], edge_attr], dim=1))

    def forward(self, x, edge_index, edge_attr):
        return self.out(self.embed_edges(x, edge_index, edge_attr))


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
