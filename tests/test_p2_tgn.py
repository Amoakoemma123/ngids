"""P2 M3 (TGN): causal scoring, snapshot/restore reproducibility, identity re-keying is a no-op, re-keying acts."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ngids import p2_stream as ps, p2_tgn  # noqa: E402

HP = {"memory_dim": 16, "time_dim": 8, "embedding_dim": 16, "batch": 10, "epochs": 2}


def stream(n=200, nodes=12, seed=0):
    g = np.random.default_rng(seed)
    s, r = g.integers(0, nodes, n), g.integers(0, nodes, n)
    r = np.where(r == s, (r + 1) % nodes, r)
    y = (s < 3).astype(float)                       # nodes 0-2 are "attackers"
    X = g.normal(size=(n, 5)).astype(np.float32)
    t = np.arange(n) * 3
    return s, r, y, X, t, nodes


def fitted(cpu=True):
    s, r, y, X, t, nodes = stream()
    run = p2_tgn.Runner(nodes, X, t, HP, device=torch.device("cpu"), seed=0).fit(s, r, y, 120)
    return run, s, r


def test_causal_and_restore_reproducible():
    run, s, r = fitted()
    snap = run.snapshot()
    full = run.process(s, r, 120, 200)
    run.restore(snap)
    part = run.process(s, r, 120, 160)               # later events cannot change earlier scores
    np.testing.assert_allclose(full[:40], part, rtol=1e-5, atol=1e-6)
    run.restore(snap)
    np.testing.assert_allclose(run.process(s, r, 120, 200), full, rtol=1e-5, atol=1e-6)


def test_identity_rekey_noop_and_swap_changes_scores():
    run, s, r = fitted()
    snap = run.snapshot()
    base = run.process(s, r, 120, 200)
    s1, r1 = ps.rekey(s, r, 120, np.arange(12))
    run.restore(snap)
    np.testing.assert_allclose(run.process(s1, r1, 120, 200), base, rtol=1e-5, atol=1e-6)
    perm = np.arange(12)
    perm[[0, 11]] = [11, 0]
    s2, r2 = ps.rekey(s, r, 120, perm)
    run.restore(snap)
    sw = run.process(s2, r2, 120, 200)
    hit = (s[120:] == 0) | (r[120:] == 0) | (s[120:] == 11) | (r[120:] == 11)
    assert np.abs(sw - base)[hit].max() > 1e-4


def test_rekey_equals_state_exchange_for_history():
    t, s, r = np.arange(8.) * 10, np.array([0, 0, 1, 0, 2, 0, 2, 1]), np.array([1, 2, 2, 1, 1, 3, 3, 0])
    perm = np.array([3, 1, 2, 0])
    s2, r2 = ps.rekey(s, r, 4, perm)
    assert (s2[:4] == s[:4]).all() and s2[5] == 3 and r2[5] == 0
    np.testing.assert_array_equal(ps.history_features(t, s, r, 4, swap_at=4, perm=perm),
                                  ps.history_features(t, s2, r2, 4))
