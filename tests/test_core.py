"""Tests of the protocol rules on synthetic flows. Run: python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ngids import graph, metrics, open_set, splits, stats  # noqa: E402
from ngids.features import FlowFeatures  # noqa: E402


def synth(n=3000, seed=0, ts=True):
    r = np.random.default_rng(seed)
    fam = r.choice(["benign", "dos", "ddos", "scanning", "mitm"], n, p=[.5, .15, .15, .15, .05])
    df = pd.DataFrame({
        "ts": np.sort(r.uniform(0, 7200, n)) if ts else np.nan,
        "src_ip": np.where(fam == "benign", r.choice([f"10.0.0.{i}" for i in range(30)], n),
                           r.choice(["6.6.6.1", "6.6.6.2", "6.6.6.3", "6.6.6.4"], n)),
        "src_port": r.integers(1024, 65535, n), "dst_ip": r.choice([f"10.0.1.{i}" for i in range(40)], n),
        "dst_port": r.choice([22, 80, 443, 1883], n), "proto": r.choice(["tcp", "udp"], n),
        "service": r.choice(["-", "http", "dns"], n), "conn_state": r.choice(["SF", "S0", "REJ"], n),
        "duration": r.exponential(1, n), "src_bytes": r.pareto(1.5, n) * 100, "dst_bytes": r.pareto(1.5, n) * 100,
        "missed_bytes": 0, "src_pkts": r.integers(1, 50, n), "src_ip_bytes": r.integers(40, 5000, n),
        "dst_pkts": r.integers(0, 50, n), "dst_ip_bytes": r.integers(0, 5000, n),
        "family": fam, "family_orig": fam})
    df["label"] = (df["family"] != "benign").astype(int)
    return df


def test_temporal_split_is_chronological_and_disjoint():
    df = synth()
    p = splits.split_temporal(df)
    t = df["ts"].values
    assert t[p["train"]].max() <= t[p["val"]].min() <= t[p["test"]].min()
    assert sum(len(v) for v in p.values()) == len(df)


def test_temporal_split_refuses_without_timestamps():
    with pytest.raises(ValueError):
        splits.split_temporal(synth(ts=False))


def test_loafo_removes_family_from_train_and_val():
    df = synth()
    p = splits.split_loafo(df, "mitm")
    fam = df["family"].values
    assert "mitm" not in set(fam[p["train"]]) | set(fam[p["val"]])
    assert "mitm" in set(fam[p["test"]])


def test_host_disjoint_attack_sources():
    df = synth()
    p = splits.split_host_disjoint(df, seed=1)
    att = df["label"].values == 1
    tr = set(df["src_ip"].values[np.intersect1d(p["train"], np.where(att)[0])])
    te = set(df["src_ip"].values[np.intersect1d(p["test"], np.where(att)[0])])
    assert te and not (tr & te)


def test_graph_remap_and_window_locality():
    df = synth()
    w = graph.assign_windows(df, minutes=5)
    gs = graph.build_window_graphs(df, w, node="ip", remap=True, seed=0)
    assert sum(len(g.flow_idx) for g in gs) == len(df)
    for g in gs:
        assert g.edge_index.max() < g.n_nodes and np.all(w[g.flow_idx] == g.window)


def test_neighbourhood_features_use_no_labels():
    df = synth()
    w = graph.assign_windows(df, minutes=5)
    a = graph.neighbourhood_features(df, w)
    df2 = df.copy()
    df2["family"], df2["label"] = "benign", 0
    b = graph.neighbourhood_features(df2, w)
    pd.testing.assert_frame_equal(a, b)


def test_features_fit_on_train_only():
    df = synth()
    p = splits.split_temporal(df)
    f = FlowFeatures().fit(df.iloc[p["train"]])
    X = f.transform(df.iloc[p["test"]])
    assert X.shape[1] == len(f.names()) and np.isfinite(X).all()


def test_oscr_perfect_and_random():
    unk = np.r_[np.zeros(500, bool), np.ones(500, bool)]
    correct = ~unk
    assert metrics.oscr(np.r_[np.zeros(500), np.ones(500)], unk, correct) == pytest.approx(1.0)
    r = np.random.default_rng(0).random(1000)
    assert 0.35 < metrics.oscr(r, unk, correct) < 0.65


def test_fpr_at_tpr():
    nov = np.r_[np.linspace(0, 1, 100), np.linspace(2, 3, 100)]
    unk = np.r_[np.zeros(100, bool), np.ones(100, bool)]
    assert metrics.fpr_at_tpr(nov, unk) == 0.0


def test_energy_and_msp_rank_flat_logits_as_unknown():
    logits = np.array([[10.0, 0, 0], [0.1, 0.0, 0.05]])
    assert open_set.msp(logits)[1] > open_set.msp(logits)[0]
    assert open_set.energy(logits)[1] > open_set.energy(logits)[0]


def test_prototypes():
    r = np.random.default_rng(0)
    Z = np.r_[r.normal(0, 1, (200, 4)), r.normal(8, 1, (200, 4))]
    y = np.r_[np.zeros(200), np.ones(200)]
    p = open_set.Prototypes().fit(Z, y)
    assert (p.predict(Z) == y).mean() > 0.99
    assert p.score(np.full((1, 4), 30.0))[0] > np.quantile(p.score(Z), 0.99)


def test_holm():
    assert np.allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
