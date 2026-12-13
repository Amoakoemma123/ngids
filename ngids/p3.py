"""Paper 3 machinery (NOVELTY.md, P3): new behaviour or new host?

Split (`split_loafo_hosts`): leave-one-attack-family-out on a base split, plus a held-out share of ATTACKER source IPs
whose flows (every family) go to test only. The test set therefore contains, for both known and unknown families,
flows from hosts seen in training and from hosts never seen. Every test flow carries `host_seen`.

Metric (`host_stratified_auroc`): AUROC of the novelty score for unknown vs known, computed
* overall (what published LOAFO numbers measure),
* host-matched: unknown vs known both from SEEN hosts, and both from UNSEEN hosts (behaviour novelty only),
* confounded: unknown from unseen hosts vs known from seen hosts (behaviour + host novelty).
A large gap between confounded and host-matched AUROC means the detector flags new hosts, not new behaviour.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import splits


def split_loafo_hosts(df, holdout, attacker_share=0.3, base="R", seed=0, **kw):
    hold = [holdout] if isinstance(holdout, str) else list(holdout)
    base_parts = splits.split_random(df, seed=seed) if base == "R" else splits.split_temporal(df, **kw)
    rng = np.random.default_rng(seed)
    att_ips = np.array(sorted(df.loc[df["label"] == 1, "src_ip"].unique()))
    # about half of the unknown family's own source IPs are held out (at least one, and at least one kept when it has
    # two or more), so the test set has unknown flows from both seen and unseen hosts; then a share of the others
    unk_ips = np.array(sorted(df.loc[df["family"].isin(hold), "src_ip"].unique()))
    rng.shuffle(unk_ips)
    n_unk = 1 if len(unk_ips) < 2 else max(1, min(len(unk_ips) - 1, int(round(len(unk_ips) / 2))))
    held_ips = set(unk_ips[:n_unk])
    others = np.array([ip for ip in att_ips if ip not in set(unk_ips)])
    rng.shuffle(others)
    held_ips |= set(others[:int(round(attacker_share * len(others)))])
    from_held = df["src_ip"].isin(held_ips).values & (df["label"] == 1).values
    unknown = df["family"].isin(hold).values
    keep = lambda v: v[~from_held[v] & ~unknown[v]]  # noqa: E731
    tr, va = keep(base_parts["train"]), keep(base_parts["val"])
    te_base = base_parts["test"]
    # test: the base test part, plus every flow from held-out attacker IPs (they never reach train/val)
    moved = np.concatenate([base_parts["train"][from_held[base_parts["train"]]], base_parts["val"][from_held[base_parts["val"]]]])
    te = np.unique(np.concatenate([te_base, moved]))
    train_src = set(df["src_ip"].values[tr])
    host_seen = np.array([ip in train_src for ip in df["src_ip"].values[te]])
    out = {"train": tr, "val": va, "test": te, "test_host_seen": host_seen, "unknown_families": hold,
           "held_attacker_ips": len(held_ips), "attacker_ips": len(att_ips)}
    fam = df["family"].values
    assert not unknown[tr].any() and not unknown[va].any()
    assert not (from_held[tr].any() or from_held[va].any())
    out["coverage"] = {
        "unknown_seen_host": int((unknown[te] & host_seen).sum()), "unknown_unseen_host": int((unknown[te] & ~host_seen).sum()),
        "known_attack_seen_host": int((~unknown[te] & (df["label"].values[te] == 1) & host_seen).sum()),
        "known_attack_unseen_host": int((~unknown[te] & (df["label"].values[te] == 1) & ~host_seen).sum()),
        "known_benign": int((fam[te] == "benign").sum())}
    return out


def _auc(score, pos, neg):
    if pos.sum() < 20 or neg.sum() < 20:
        return float("nan")
    return float(roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[score[pos], score[neg]]))


def host_stratified_auroc(novelty, is_unknown, host_seen, is_attack):
    """AUROC unknown-vs-known overall and by host novelty. Known side: all known flows (benign + known attacks) and,
    separately, known ATTACKS only (the harder, behaviour-level contrast)."""
    s, u, h, a = map(np.asarray, (novelty, is_unknown, host_seen, is_attack))
    u, h, a = u.astype(bool), h.astype(bool), a.astype(bool)
    k, ka = ~u, ~u & a
    return {
        "overall": _auc(s, u, k),
        "overall_vs_known_attacks": _auc(s, u, ka),
        "matched_seen": _auc(s, u & h, ka & h),
        "matched_unseen": _auc(s, u & ~h, ka & ~h),
        "confounded_unseen_vs_seen": _auc(s, u & ~h, ka & h),
        "reverse_seen_vs_unseen": _auc(s, u & h, ka & ~h),
    }
