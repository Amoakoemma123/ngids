"""Identity-swap counterfactuals for P1 (NOVELTY.md P1 v4/v5).

Inside each test window, source nodes exchange ALL their outgoing flows in pairs. No flow feature changes; each node's
out-degree moves with its flows, so the window's degree multiset is preserved exactly.
* attack swap: every attacker source node (sends >= 1 attack target in the window) is paired with a benign-only source
  node (all its flows in the window are benign) of the same out-degree band floor(log2(out-degree)); if none is free,
  a node one band away; else the nearest band with a free benign node (gap reported); else unmatched (coverage reported).
* placebo: benign-only source nodes are paired with each other inside the same band (noise floor of the intervention).
Returns new source-IP category codes for the whole frame (only test rows change) and the swapped-target masks.
"""
import numpy as np
import pandas as pd


def _bands(deg):
    return np.floor(np.log2(np.maximum(deg, 1))).astype(np.int64)


def make_swap(frame, test_rows, windows, y, is_target, benign, kind, seed=0):
    rng = np.random.default_rng(seed + (0 if kind == "attack" else 1000))
    codes = frame["src_ip"].cat.codes.values.astype(np.int64)
    new = codes.copy()
    rows = np.asarray(test_rows)
    d = pd.DataFrame({"r": rows, "w": windows[rows], "s": codes[rows],
                      "att": (y[rows] != benign) & (y[rows] >= 0), "att_t": is_target[rows] & (y[rows] != benign) & (y[rows] >= 0)})
    # y < 0 (untrainable family) counts as attack traffic for node typing, not as a scored target
    d["att"] = d["att"] | (y[rows] < 0)
    g = d.groupby(["w", "s"], sort=False).agg(deg=("r", "size"), att=("att", "any"), att_t=("att_t", "any")).reset_index()
    g["band"] = _bands(g["deg"].values)
    stats = {"windows": 0, "attacker_nodes": 0, "matched_exact": 0, "matched_adjacent": 0, "matched_far": 0, "unmatched": 0,
             "pairs": 0, "band_gap": []}
    mapping = {}                                         # (w, s) -> partner s
    for w, gw in g.groupby("w", sort=False):
        ben = gw[~gw["att"]]
        if kind == "attack":
            atk = gw[gw["att_t"]]
            if not len(atk):
                continue
            stats["windows"] += 1
            free = {b: list(rng.permutation(ben.loc[ben["band"] == b, "s"].values)) for b in np.unique(ben["band"].values)}
            for s, b in zip(atk["s"].values, atk["band"].values):
                stats["attacker_nodes"] += 1
                partner, how = None, None
                if free.get(b):
                    partner, how = free[b].pop(), "matched_exact"
                else:
                    for bb in (b - 1, b + 1):
                        if free.get(bb):
                            partner, how = free[bb].pop(), "matched_adjacent"
                            break
                if partner is None and any(free.values()):           # nearest band with a free benign node
                    avail = [bb for bb, v in free.items() if v]
                    bb = min(avail, key=lambda x: (abs(x - b), x))
                    partner, how = free[bb].pop(), "matched_far"
                    stats["band_gap"].append(int(abs(bb - b)))
                if partner is None:
                    stats["unmatched"] += 1
                    continue
                stats[how] += 1; stats["pairs"] += 1
                mapping[(w, s)] = partner; mapping[(w, partner)] = s
        else:
            if len(ben) < 2:
                continue
            stats["windows"] += 1
            for b in np.unique(ben["band"].values):
                ss = rng.permutation(ben.loc[ben["band"] == b, "s"].values)
                for i in range(0, len(ss) - 1, 2):
                    mapping[(w, ss[i])] = ss[i + 1]; mapping[(w, ss[i + 1])] = ss[i]
                    stats["pairs"] += 1
    if mapping:
        key = pd.MultiIndex.from_arrays([d["w"].values, d["s"].values])
        m = pd.Series(list(mapping.values()), index=pd.MultiIndex.from_tuples(list(mapping.keys())))
        part = m.reindex(key).values
        ok = ~pd.isna(part)
        new[rows[ok]] = part[ok].astype(np.int64)
    moved = np.zeros(len(frame), dtype=bool)
    moved[rows] = new[rows] != codes[rows]
    stats["moved_flows"] = int(moved.sum())
    bg = stats.pop("band_gap")
    stats["far_band_gap_median"] = float(np.median(bg)) if bg else None
    return new, moved, stats


def swapped_frame(frame, new_codes):
    f = frame.copy(deep=False)
    f["src_ip"] = pd.Categorical.from_codes(new_codes, categories=frame["src_ip"].cat.categories)
    return f


def swap_effect(y, pred0, pred1, moved, benign):
    """Effect of the swap on the moved test targets (all arrays aligned to the test targets)."""
    out = {}
    a = moved & (y != benign)
    b = moved & (y == benign)
    for name, msk in (("attack", a), ("benign", b)):
        n = int(msk.sum())
        out[f"{name}_n"] = n
        if n:
            out[f"{name}_flip"] = float((pred0[msk] != pred1[msk]).mean())
            out[f"{name}_alarm_before"] = float((pred0[msk] != benign).mean())
            out[f"{name}_alarm_after"] = float((pred1[msk] != benign).mean())
            out[f"{name}_correct_before"] = float((pred0[msk] == y[msk]).mean())
            out[f"{name}_correct_after"] = float((pred1[msk] == y[msk]).mean())
    return out
