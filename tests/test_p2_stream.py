"""P2 streaming harness: causality of host state, swap semantics, episode metrics."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ngids import p2_stream as ps  # noqa: E402


def events():
    t = np.array([0., 10, 20, 30, 40, 50, 60, 70])
    s = np.array([0, 0, 1, 0, 2, 0, 2, 1])
    r = np.array([1, 2, 2, 1, 1, 3, 3, 0])
    return t, s, r


def test_history_is_causal():
    t, s, r = events()
    h = ps.history_features(t, s, r, 4)
    assert (h[0, [0, 1, 3]] == 0).all()               # first event: src 0 never seen
    h2 = ps.history_features(t[:5], s[:5], r[:5], 4)
    np.testing.assert_array_equal(h[:5], h2)           # later events do not change earlier features
    assert np.isclose(h[1, 3], np.log1p(1))                     # src 0 seen once before event 1


def test_identity_swap_is_noop_and_swap_exchanges_state():
    t, s, r = events()
    base = ps.history_features(t, s, r, 4)
    same = ps.history_features(t, s, r, 4, swap_at=4, perm=np.arange(4))
    np.testing.assert_array_equal(base, same)
    perm = np.array([3, 1, 2, 0])                      # node 0 <-> node 3 at event 4
    sw = ps.history_features(t, s, r, 4, swap_at=4, perm=perm)
    np.testing.assert_array_equal(base[:4], sw[:4])
    # event 5 has src 0: after the swap node 0 carries node 3's (empty) state
    assert sw[5, 3] == 0 and base[5, 3] > 0


def test_episode_metrics_delay_and_detection():
    d = pd.DataFrame({"episode": [0, 0, 0, -1, 1], "ts": [100., 105, 110, 120, 200], "label": [1, 1, 1, 0, 1]})
    ep = pd.DataFrame({"src": ["A", "B"], "family": ["dos", "dos"], "status": ["unseen", "prior_attack"],
                       "t0": [98, 200], "t1": [110, 200]})
    score = np.array([0.1, 0.9, 0.9, 0.2, 0.1])
    m, e = ps.episode_metrics(d, score, 0.5, ep, n_boot=50)
    assert m["episodes"] == 2 and m["detection"] == 0.5 and m["test_benign_fpr"] == 0.0
    assert e.loc[0, "delay_s"] == 7 and e.loc[0, "k_alert"] == 1 and not e.loc[1, "detected"]


def test_make_swaps_real_hosts_and_involution():
    rows = []
    for i, h in enumerate(["10.0.0.2", "10.0.0.3", "10.0.0.4", "10.0.0.255", "224.0.0.251", "8.8.8.8"]):
        rows += [(float(i), h, "10.0.0.9", 0, "benign", "train", ""), (1000. + i, h, "10.0.0.9", 0, "benign", "test", "")]
    rows += [(10., "10.0.0.66", "10.0.0.9", 1, "dos", "train", "10.0.0.66"),
             (1010., "10.0.0.66", "10.0.0.9", 1, "dos", "test", "10.0.0.66")]
    d = pd.DataFrame(rows, columns=["ts", "src_ip", "dst_ip", "label", "family", "period", "attacker"])
    s, r, hosts = ps.node_ids(d)
    for kind in ps.SWAP_KINDS:
        perm, pairs = ps.make_swaps(d, hosts, kind, seed=0)
        np.testing.assert_array_equal(perm[perm], np.arange(len(hosts)))      # involution
        used = {h for p in pairs for h in p[:2]}
        assert not used & {"10.0.0.255", "224.0.0.251", "8.8.8.8", "10.0.0.9"}  # only real hosts that sent traffic
    perm, pairs = ps.make_swaps(d, hosts, "attack", seed=0)
    assert len(pairs) == 1 and pairs[0][0] == "10.0.0.66"
    assert len(ps.make_swaps(d, hosts, "placebo", seed=0)[1]) == 1              # 3 benign real hosts -> 1 pair
    assert ps.make_swaps(d, hosts, "attacker_shuffle", seed=0)[1] == []          # one attacker: nothing to shuffle
