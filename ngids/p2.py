"""Paper 2: attack episodes and first-contact status in a time-ordered flow stream (gate G2a and later the P2 protocol).

Definitions (all on one stream; TON_IoT is one stream, every IoT-23 capture is its own stream, host = (stream, IP)):
* time is floored to whole seconds; "before t" means strictly earlier second.
* attacker side: the flow source is NOT always the attacker (TON_IoT backdoor/malware are mostly victim -> attacker
  reverse connections). Pass 1 (RoleCounter) counts, per (family, IP), attack flows as source (s) and as destination
  (r); the family's attacker set is {IP: s >= r and s > 0}. Pass 2 orients every attack flow to the endpoint in that
  set (source if both or neither are; those flows are counted as ambiguous).
* attack episode = attack flows with the same attacker host and harmonised family, split wherever two consecutive
  (distinct) attack seconds are more than `gap` seconds apart.
* status of an episode at its start t0, from all traffic of the stream before t0:
    unseen        - host never appeared (neither as source nor as destination)           -> strict first contact
    passive_only  - host appeared only as a destination
    active_no_attack - host sent flows before (benign, or as the victim side of an attack flow) but was never the
                       attacker
    prior_attack  - host was the attacker side of an earlier attack flow (any family); `prior_same_family` says if one
                    was this family
* new_pairs = host pairs (unordered) whose first flow in the stream, in either direction, falls inside the episode and
  is an attack flow of this attacker/family (victims contacted for the first time by this episode).

Everything is computed from per-chunk aggregates (min times, distinct attack seconds), so a stream of any length is
processed one part file at a time with flat memory. Episode boundaries depend only on the distinct attack seconds of a
(host, family), so they are exact under this reduction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STATUSES = ["unseen", "passive_only", "active_no_attack", "prior_attack"]


def _ip_hash(series: pd.Series) -> tuple[np.ndarray, pd.Series]:
    """IP -> int64 (64-bit hash of the string; collisions negligible at these sizes) and a hash -> string lookup."""
    c = series if isinstance(series.dtype, pd.CategoricalDtype) else series.astype("category")
    cats = c.cat.categories.astype(str).to_numpy(dtype=object)
    h = pd.util.hash_array(cats, categorize=False).view("int64")
    return h[c.cat.codes.to_numpy()], pd.Series(cats, index=h)


def _frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Compact frame: t (int64 s), src/dst (int64 IP hashes), atk (bool), fam (str); plus hash -> IP lookup.
    Rows with non-finite ts are dropped."""
    t = df["ts"].to_numpy(dtype="float64")
    ok = np.isfinite(t)
    src, ls = _ip_hash(df["src_ip"])
    dst, ld = _ip_hash(df["dst_ip"])
    look = pd.concat([ls, ld])
    look = look[~look.index.duplicated()]
    fam = df["family"]
    fam = (fam if isinstance(fam.dtype, pd.CategoricalDtype) else fam.astype("category"))
    fam = fam.cat.rename_categories(fam.cat.categories.astype(str))
    return pd.DataFrame({"t": np.floor(t[ok]).astype("int64"), "src": src[ok], "dst": dst[ok],
                         "atk": df["label"].to_numpy()[ok] == 1,
                         "fam": fam.astype(str).to_numpy(dtype=object)[ok]}), look


def attack_sources(chunks) -> np.ndarray:
    """Pass 0: int64 hashes of all source IPs of attack flows (chunks need columns src_ip and label)."""
    out = set()
    for df in chunks:
        a = df[df["label"].to_numpy() == 1]
        if len(a):
            out.update(np.unique(_ip_hash(a["src_ip"])[0]).tolist())
    return np.fromiter(out, dtype="int64", count=len(out))


class RoleCounter:
    """Pass 1: attack flows per (family, IP) as source and as destination -> attacker set per family."""

    def __init__(self, candidates: np.ndarray | None = None):
        """candidates: int64 hashes of every IP that is the source of some attack flow in the stream
        (attack_sources()). Destination counts are kept only for them - exact, because the rule needs r only where
        s > 0 - and keeps memory flat when scans hit millions of distinct destinations."""
        self.candidates = candidates
        self._parts = []

    def add(self, df: pd.DataFrame) -> None:
        a, _ = _frame(df)
        a = a[a["atk"]]
        s = a.groupby(["fam", "src"], sort=False).size().rename("s").rename_axis(["fam", "ip"])
        ad = a if self.candidates is None else a[np.isin(a["dst"].to_numpy(), self.candidates)]
        r = ad.groupby(["fam", "dst"], sort=False).size().rename("r").rename_axis(["fam", "ip"])
        self._parts.append(pd.concat([s, r], axis=1).fillna(0))
        if len(self._parts) >= 8:
            self._parts = [self.counts()]

    def counts(self) -> pd.DataFrame:
        if not self._parts:
            return pd.DataFrame(columns=["s", "r"])
        c = pd.concat(self._parts)
        return c.groupby(level=[0, 1], sort=False).sum()

    def attacker_set(self) -> set:
        """{(family, ip_hash)}"""
        c = self.counts()
        return set(c.index[(c["s"] >= c["r"]) & (c["s"] > 0)])


class StreamAggregator:
    """Accumulates the aggregates of one stream chunk by chunk. Chunks need not be in time order."""

    def __init__(self, attackers: set | None = None, track_pairs: bool = True, candidates: np.ndarray | None = None):
        """attackers: {(family, ip_hash)} from RoleCounter.attacker_set(); None = the source is always the attacker."""
        self.attackers = attackers
        self.track_pairs = track_pairs     # False: skip pair novelty (new_pairs = -1); for scan-heavy streams
        # first-seen tables are only looked up for attacker hosts, which are all attack sources -> keep only those
        self.candidates = candidates
        self.flipped, self.ambiguous, self.n_attack = 0, 0, 0
        self.names: dict[int, str] = {}      # ip hash -> IP, kept for attacker-side hosts only
        self.fams: dict[str, int] = {}       # family -> int8 code
        self._src, self._dst, self._pair, self._apair, self._asec = [], [], [], [], []

    def add(self, df: pd.DataFrame) -> None:
        """df: columns ts (seconds, any numeric; non-finite rows dropped), src_ip, dst_ip, label (0/1), family (str)."""
        d, look = _frame(df)
        if not len(d):
            return
        ds, dd = d, d
        if self.candidates is not None:
            ds = d[np.isin(d["src"].to_numpy(), self.candidates)]
            dd = d[np.isin(d["dst"].to_numpy(), self.candidates)]
        self._src.append(ds.groupby("src", sort=False)["t"].min())
        self._dst.append(dd.groupby("dst", sort=False)["t"].min())
        if self.track_pairs:
            lo = np.minimum(d["src"].to_numpy(), d["dst"].to_numpy())
            hi = np.maximum(d["src"].to_numpy(), d["dst"].to_numpy())
            self._pair.append(pd.DataFrame({"a": lo, "b": hi, "t": d["t"].to_numpy()})
                              .groupby(["a", "b"], sort=False)["t"].min())
        a = d[d["atk"]]
        att, vic = a["src"].to_numpy(), a["dst"].to_numpy()
        self.n_attack += len(a)
        if self.attackers is not None and len(a):
            fam = a["fam"].to_numpy()
            keys = list(self.attackers)
            s_in = pd.MultiIndex.from_arrays([fam, att]).isin(keys) if keys else np.zeros(len(a), bool)
            d_in = pd.MultiIndex.from_arrays([fam, vic]).isin(keys) if keys else np.zeros(len(a), bool)
            flip = d_in & ~s_in
            self.flipped += int(flip.sum())
            self.ambiguous += int((s_in == d_in).sum())
            att, vic = np.where(flip, vic, att), np.where(flip, att, vic)
        for f in pd.unique(a["fam"]):
            self.fams.setdefault(f, len(self.fams))
        fcode = a["fam"].map(self.fams).to_numpy(dtype="int8")
        u = pd.unique(att)
        self.names.update(look.reindex(u).to_dict())
        a = pd.DataFrame({"att": att, "vic": vic, "fam": fcode, "t": a["t"].to_numpy()})
        if self.track_pairs:
            self._apair.append(a.groupby(["att", "vic", "fam"], sort=False)["t"].min())
        self._asec.append(a.groupby(["att", "fam", "t"], sort=False).size().rename("n").rename_axis(["src", "fam", "t"]))
        self._compact()

    def _compact(self, every: int = 8) -> None:
        if len(self._src) < every:
            return
        for name in ("_src", "_dst", "_pair", "_apair"):
            if getattr(self, name):
                setattr(self, name, [_min_concat(getattr(self, name))])
        s = pd.concat(self._asec)
        self._asec = [s.groupby(level=[0, 1, 2], sort=False).sum()]

    def result(self) -> dict:
        self._compact(every=1)
        out = {k: (getattr(self, "_" + k)[0] if getattr(self, "_" + k) else None)
               for k in ("src", "dst", "pair", "apair", "asec")}
        out["names"] = dict(self.names)
        out["fams"] = {c: f for f, c in self.fams.items()}
        return out


def _min_concat(parts):
    s = pd.concat(parts)
    return s.groupby(level=list(range(s.index.nlevels)), sort=False).min()


def episodes(agg: dict, gap: int = 300) -> pd.DataFrame:
    """Episode table from StreamAggregator.result(). One row per episode with its first-contact status."""
    asec = agg["asec"]
    if asec is None or not len(asec):
        return pd.DataFrame(columns=["src", "family", "t0", "t1", "n_flows", "n_seconds", "status",
                                     "prior_same_family", "new_pairs"])
    a = asec.reset_index().rename(columns={"fam": "family"}).sort_values(["src", "family", "t"], kind="mergesort")
    newgrp = (a["src"].ne(a["src"].shift()) | a["family"].ne(a["family"].shift())
              | (a["t"] - a["t"].shift() > gap))
    a["ep"] = newgrp.cumsum() - 1
    ep = a.groupby("ep", sort=True).agg(src=("src", "first"), family=("family", "first"), t0=("t", "min"),
                                         t1=("t", "max"), n_flows=("n", "sum"), n_seconds=("t", "size"))
    first_src = agg["src"].reindex(ep["src"]).to_numpy(dtype="float64")
    first_dst = (agg["dst"].reindex(ep["src"]).to_numpy(dtype="float64") if agg["dst"] is not None
                 else np.full(len(ep), np.nan))
    t0 = ep["t0"].to_numpy(dtype="float64")
    # first attack second of the host (any family) and of the host in this family
    first_atk_host = a.groupby("src")["t"].min().reindex(ep["src"]).to_numpy(dtype="float64")
    prev_same = ep.groupby(["src", "family"]).cumcount().to_numpy() > 0
    seen_src = first_src < t0          # NaN compares False
    seen_dst = first_dst < t0
    seen_attack = first_atk_host < t0
    ep["status"] = np.where(seen_attack, "prior_attack",
                            np.where(seen_src, "active_no_attack", np.where(seen_dst, "passive_only", "unseen")))
    ep["prior_same_family"] = prev_same
    ep["new_pairs"] = _new_pairs(agg, ep)
    ep = ep.reset_index(drop=True)
    ep["src"] = ep["src"].map(agg["names"])
    ep["family"] = ep["family"].map(agg["fams"])
    return ep


def _new_pairs(agg: dict, ep: pd.DataFrame) -> np.ndarray:
    """Number of (src, dst) pairs first seen inside the episode, where that first flow is an attack of this family."""
    if agg["pair"] is None:                       # pair tracking switched off
        return np.full(len(ep), -1, dtype=int)
    if agg["apair"] is None or not len(agg["apair"]):
        return np.zeros(len(ep), dtype=int)
    ap = agg["apair"].rename("ta").reset_index().rename(columns={"fam": "family", "att": "src"})
    ap["a"] = np.minimum(ap["src"].to_numpy(), ap["vic"].to_numpy())
    ap["b"] = np.maximum(ap["src"].to_numpy(), ap["vic"].to_numpy())
    ap = ap.join(agg["pair"].rename("tp"), on=["a", "b"])
    ap = ap[ap["ta"] == ap["tp"]]        # the pair's first flow is an attack flow of this family
    e = ep.reset_index(drop=True).reset_index().rename(columns={"index": "eid"})[["eid", "src", "family", "t0", "t1"]]
    m = ap.merge(e, on=["src", "family"])
    m = m[(m["ta"] >= m["t0"]) & (m["ta"] <= m["t1"])]
    return m.groupby("eid").size().reindex(range(len(ep)), fill_value=0).to_numpy()


def period_of(t: np.ndarray, cuts: tuple[float, float]) -> np.ndarray:
    """train / val / test by global time cuts (t < c1, c1 <= t < c2, t >= c2)."""
    return np.where(t < cuts[0], "train", np.where(t < cuts[1], "val", "test"))


def time_cuts(t_min: float, t_max: float, fracs=(0.60, 0.15)) -> tuple[float, float]:
    """Global time cuts at 60% / 75% of the stream's TIME span (not of its flows)."""
    span = t_max - t_min
    return (t_min + fracs[0] * span, t_min + (fracs[0] + fracs[1]) * span)
