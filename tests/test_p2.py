"""P2 episode / first-contact rules on a hand-made stream. Run: python -m pytest -q tests"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ngids import p2  # noqa: E402


def stream():
    rows = [  # ts, src, dst, label, family
        (0, "B", "V1", 0, "benign"),        # B benign source
        (5, "C", "P", 0, "benign"),         # P appears as destination only
        (100, "A", "V1", 1, "dos"),         # A unseen -> episode 1 (unseen), new pair A-V1
        (101.7, "A", "V1", 1, "dos"),
        (150, "A", "V2", 1, "dos"),         # same episode (gap 49 <= 60), new pair A-V2
        (1000, "A", "V1", 1, "dos"),        # gap > 60 -> episode 2, prior_attack, same family, no new pair
        (1200, "A", "V3", 1, "scanning"),   # episode 3, prior_attack, other family, new pair
        (300, "B", "V9", 1, "ddos"),        # B benign before -> benign_only
        (400, "P", "V1", 1, "ddos"),        # P seen only as destination -> passive_only
        (400.5, "P", "V1", 1, "ddos"),
    ]
    return pd.DataFrame(rows, columns=["ts", "src_ip", "dst_ip", "label", "family"])


def _eps(chunks, gap=60, attackers=None):
    agg = p2.StreamAggregator(attackers)
    for c in chunks:
        agg.add(c)
    return p2.episodes(agg.result(), gap=gap).set_index(["src", "family", "t0"])


def test_episode_status_and_pairs():
    e = _eps([stream()])
    assert len(e) == 5
    r = e.loc[("A", "dos", 100)]
    assert r.status == "unseen" and r.n_flows == 3 and r.n_seconds == 3 and r.new_pairs == 2 and not r.prior_same_family
    r = e.loc[("A", "dos", 1000)]
    assert r.status == "prior_attack" and r.prior_same_family and r.new_pairs == 0
    r = e.loc[("A", "scanning", 1200)]
    assert r.status == "prior_attack" and not r.prior_same_family and r.new_pairs == 1
    assert e.loc[("B", "ddos", 300)].status == "active_no_attack"
    assert e.loc[("P", "ddos", 400)].status == "passive_only"


def test_chunked_and_shuffled_equals_whole():
    s = stream()
    whole = _eps([s]).sort_index()
    sh = s.sample(frac=1, random_state=1)
    parts = _eps([sh.iloc[:3], sh.iloc[3:6], sh.iloc[6:]]).sort_index()
    pd.testing.assert_frame_equal(whole, parts)


def test_reverse_connections_are_oriented_to_the_attacker():
    rows = [(10, "X", "V1", 1, "backdoor"), (11, "X", "V2", 1, "backdoor"), (12, "X", "V1", 1, "backdoor"),
            (13, "V1", "X", 1, "backdoor"),   # victim-initiated reverse connection
            (5, "V1", "S", 0, "benign")]
    df = pd.DataFrame(rows, columns=["ts", "src_ip", "dst_ip", "label", "family"])
    naive = _eps([df])
    assert ("V1", "backdoor", 13) in naive.index            # victim wrongly becomes an attacker host
    rc = p2.RoleCounter()
    rc.add(df.iloc[:2]); rc.add(df.iloc[2:])
    assert rc.attacker_set() == {("backdoor", int(p2._ip_hash(pd.Series(["X"]))[0][0]))}
    agg = p2.StreamAggregator(rc.attacker_set())
    agg.add(df)
    e = p2.episodes(agg.result(), gap=60)
    assert list(e["src"]) == ["X"] and e.loc[0, "n_flows"] == 4 and e.loc[0, "status"] == "unseen"
    assert e.loc[0, "new_pairs"] == 2 and agg.flipped == 1 and agg.ambiguous == 0


def test_pair_tracking_off_keeps_episodes():
    on = _eps([stream()])
    agg = p2.StreamAggregator(track_pairs=False)
    agg.add(stream())
    off = p2.episodes(agg.result(), gap=60).set_index(["src", "family", "t0"])
    assert (off["new_pairs"] == -1).all()
    pd.testing.assert_frame_equal(on.drop(columns="new_pairs"), off.drop(columns="new_pairs"))


def test_candidate_filter_gives_same_attacker_set():
    s = stream()
    full = p2.RoleCounter()
    full.add(s)
    cand = p2.RoleCounter(p2.attack_sources([s.iloc[:4], s.iloc[4:]]))
    cand.add(s)
    assert full.attacker_set() == cand.attacker_set()


def test_candidate_filtered_aggregator_is_exact():
    s = stream()
    rc = p2.RoleCounter()
    rc.add(s)
    att = rc.attacker_set()
    full = p2.StreamAggregator(att)
    full.add(s)
    filt = p2.StreamAggregator(att, candidates=p2.attack_sources([s]))
    filt.add(s)
    pd.testing.assert_frame_equal(p2.episodes(full.result(), 60), p2.episodes(filt.result(), 60))
