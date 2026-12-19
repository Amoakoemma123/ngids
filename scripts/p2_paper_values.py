"""Every number in the P2 manuscript, computed from the result files (no hand-typed values).
Inputs:
  results/P2/swap/ton_np_a27010a.json        TON_IoT M0, M1, M4 under normal / attack swap / placebo / attacker shuffle,
                                             randomised Neyman-Pearson thresholds on normal-condition test benign scores
  results/P2/swap/ton_tgn_526c10c.json       TON_IoT M3 TGN, same conditions, plain threshold on normal test benign scores
  results/P2/iot23/carry_f41b7cc.json        IoT-23 M0, M1, M4, memory carried vs reset (CPU run)
  results/P2/iot23/carry_tgn_rebuilt_f41b7cc.json   IoT-23 M3 TGN (summary rebuilt from the run's per-episode CSVs)
  results/P2/G2a/{ton_iot_full,iot23}/episodes_g300.csv   episode tables (gate G2a)
  results/P2/swap/episodes_ton_*_526c10c.csv / _a27010a.csv   per-episode outcomes (family breakdown)
Outputs (directory created if missing): papers/P2/values.json, papers/P2/macros.tex, papers/P2/tables/*.tex
Optional input: data/interim/p2_ton_stream_k3_g300.parquet (built by scripts/p2_m01_swap.py) for the share of test
benign flows that involve swap partners; skipped with a note if absent.
Usage: .venv/Scripts/python.exe -I scripts/p2_paper_values.py
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "papers" / "P2"
HERE.mkdir(parents=True, exist_ok=True)
R = ROOT / "results" / "P2"
TON_NP = R / "swap" / "ton_np_a27010a.json"
TON_TGN = R / "swap" / "ton_tgn_526c10c.json"
IOT_CPU = R / "iot23" / "carry_f41b7cc.json"
IOT_TGN = R / "iot23" / "carry_tgn_rebuilt_f41b7cc.json"
SEEDS = ["0", "1", "2", "3", "4"]
CONDS = ["normal", "attack", "placebo", "attacker_shuffle"]
MODELS = ["M0_flow", "M1_flow+history", "M4_memory", "M3_tgn"]
LAB = {"M0_flow": "M0 flow RF", "M1_flow+history": "M1 flow + host history RF", "M4_memory": "M4 memorisation",
       "M3_tgn": "M3 TGN"}
MAC = {"M0_flow": "Mzero", "M1_flow+history": "Mone", "M4_memory": "Mfour", "M3_tgn": "Mthree"}

V = {}      # macro name -> string
J = {}      # values.json


def load(p):
    return json.loads(Path(p).read_text())["result"]


def put(name, value, fmt="{:.3f}"):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    s = fmt.format(value) if not isinstance(value, str) else value
    V[name] = s
    J[name] = value if not isinstance(value, (np.floating, np.integer)) else value.item()


def pfmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def ttest(x):
    x = np.asarray(x, float)
    if np.allclose(x, x[0]):
        return float("nan")
    return float(stats.ttest_1samp(x, 0.0).pvalue)


# ------------------------------------------------------------------ TON_IoT arm
ton = load(TON_NP)
tgn = load(TON_TGN)
put("TonFlows", ton["stream"]["flows"], "{:,}")
put("TonAttackFlows", ton["stream"]["attack"], "{:,}")
put("TonNodes", tgn["nodes"], "{:,}")


def ton_key(m, a):
    if m == "M4_memory":
        return "flag"
    return ("test" if m == "M3_tgn" else "np") + str(a)


def ton_cell(m, seed, cond, a):
    src = tgn if m == "M3_tgn" else ton
    return src["seeds"][seed][m][cond][ton_key(m, a)]


TON = {}    # (m, cond, a) -> list over seeds of dicts
for m in MODELS:
    for c in CONDS:
        for a in (0.01, 0.001):
            if m == "M4_memory" and a == 0.001:
                continue
            TON[(m, c, a)] = [ton_cell(m, s, c, a) for s in SEEDS]

ep_ton = TON[("M0_flow", "normal", 0.01)][0]["episodes"]
assert all(x["episodes"] == ep_ton for v in TON.values() for x in v)
put("TonEpisodes", ep_ton, "{:d}")
eps = pd.read_csv(R / "G2a" / "ton_iot_full" / "episodes_g300.csv")
te = eps[eps["period"] == "test"]
put("TonEpisodesAll", len(eps), "{:d}")
put("TonHostsAll", eps["src"].nunique(), "{:d}")
# per-episode file defines the evaluated episodes (those with kept flows in the stream)
e0 = pd.read_csv(R / "swap" / "episodes_ton_M3_tgn_normal_test0.01_s0_526c10c.csv", index_col=0)
put("TonTestHosts", e0["src"].nunique(), "{:d}")
top2 = e0["src"].value_counts().head(2)
put("TonTopTwo", int(top2.sum()), "{:d}")
put("TonPriorAttack", int((e0["status"] == "prior_attack").sum()), "{:d}")
put("TonUnseen", int((e0["status"] == "unseen").sum()), "{:d}")
fam = e0["family"].value_counts()
for f, nm in (("backdoor", "Backdoor"), ("mitm", "Mitm"), ("bruteforce", "Bruteforce"), ("malware", "Malware"),
              ("ddos", "Ddos"), ("injection_web", "Injection")):
    put("TonFam" + nm, int(fam.get(f, 0)), "{:d}")
train_fams = set(eps.loc[eps["period"] == "train", "family"])
unseen_fams = sorted(set(e0["family"]) - train_fams)
put("TonUnseenFamEpisodes", int(e0["family"].isin(unseen_fams).sum()), "{:d}")
put("TonUnseenFamShare", 100 * e0["family"].isin(unseen_fams).mean(), "{:.0f}")
J["ton_test_families_unseen_in_training"] = unseen_fams


def mean_det(m, c, a):
    return float(np.mean([x["detection"] for x in TON[(m, c, a)]]))


def seeds_det(m, c, a):
    return np.array([x["detection"] for x in TON[(m, c, a)]])


def mean_fpr(m, c, a):
    return 100 * float(np.mean([x["test_benign_fpr"] for x in TON[(m, c, a)]]))


rows = []
for m in MODELS:
    mm = MAC[m]
    for a, suf in ((0.01, ""), (0.001, "Low")):
        if (m, "normal", a) not in TON:
            continue
        for c, cm in zip(CONDS, ("Norm", "Swap", "Plac", "Shuf")):
            put(f"Ton{mm}{cm}{suf}", mean_det(m, c, a))
            put(f"Ton{mm}{cm}Fpr{suf}", mean_fpr(m, c, a), "{:.1f}")
        rel = seeds_det(m, "placebo", a) - seeds_det(m, "attack", a)
        spe = seeds_det(m, "normal", a) - seeds_det(m, "attacker_shuffle", a)
        put(f"Ton{mm}R{suf}", rel.mean(), "{:+.3f}")
        put(f"Ton{mm}Rmin{suf}", rel.min(), "{:+.3f}")
        put(f"Ton{mm}Rmax{suf}", rel.max(), "{:+.3f}")
        put(f"Ton{mm}Rpos{suf}", int((rel > 0).sum()), "{:d}")
        p = ttest(rel)
        put(f"Ton{mm}Rp{suf}", "n.a." if np.isnan(p) else pfmt(p))
        J[f"ton_{m}_R_seeds_{a}"] = rel.tolist()
        put(f"Ton{mm}S{suf}", spe.mean(), "{:+.3f}")
        put(f"Ton{mm}Smin{suf}", spe.min(), "{:+.3f}")
        put(f"Ton{mm}Smax{suf}", spe.max(), "{:+.3f}")
        ci = [x["detection_ci95"] for x in TON[(m, "normal", a)]]
        put(f"Ton{mm}CiLo{suf}", min(c_[0] for c_ in ci))
        put(f"Ton{mm}CiHi{suf}", max(c_[1] for c_ in ci))
        put(f"Ton{mm}Min{suf}", seeds_det(m, "normal", a).min())
        put(f"Ton{mm}Max{suf}", seeds_det(m, "normal", a).max())
        if suf == "":
            sw_fpr = [100 * x["test_benign_fpr"] for x in TON[(m, "attack", a)]]
            put(f"Ton{mm}SwapFprMin", min(sw_fpr), "{:.0f}")
            put(f"Ton{mm}SwapFprMax", max(sw_fpr), "{:.0f}")
            rows.append((m, a, rel, spe))

# share of M3's detections removed by the swap, per seed (relative to placebo)
plac, sw = seeds_det("M3_tgn", "placebo", 0.01), seeds_det("M3_tgn", "attack", 0.01)
share = (plac - sw) / plac
put("TonMthreeRShareMin", 100 * share.min(), "{:.0f}")
put("TonMthreeRShareMax", 100 * share.max(), "{:.0f}")
put("TonMthreeRShare", 100 * share.mean(), "{:.0f}")

# paired comparisons across seeds (normal condition, 1%)
d30 = seeds_det("M3_tgn", "normal", 0.01) - seeds_det("M0_flow", "normal", 0.01)
d34 = seeds_det("M3_tgn", "normal", 0.01) - seeds_det("M4_memory", "normal", 0.01)
d30s = seeds_det("M3_tgn", "attack", 0.01) - seeds_det("M0_flow", "attack", 0.01)
d31 = seeds_det("M3_tgn", "normal", 0.01) - seeds_det("M1_flow+history", "normal", 0.01)
for nm, d in (("TonMthreeVsMzero", d30), ("TonMthreeVsMfour", d34), ("TonMthreeVsMzeroSwap", d30s),
              ("TonMthreeVsMone", d31)):
    put(nm, d.mean(), "{:+.3f}")
    put(nm + "P", pfmt(ttest(d)))

# deployable (validation-threshold) view for M3
val = [tgn["seeds"][s]["M3_tgn"]["normal"]["val0.01"] for s in SEEDS]
put("TonMthreeValFpr", 100 * np.mean([x["test_benign_fpr"] for x in val]), "{:.1f}")
put("TonMthreeValFprMin", 100 * min(x["test_benign_fpr"] for x in val), "{:.1f}")
put("TonMthreeValFprMax", 100 * max(x["test_benign_fpr"] for x in val), "{:.1f}")
put("TonMthreeValDet", np.mean([x["detection"] for x in val]))

# family breakdown pooled over seeds (normal and attack swap, 1%)
def fam_rate(m, cond, family):
    det = tot = 0
    for s in SEEDS:
        x = ton_cell(m, s, cond, 0.01)["by_family"].get(family, {"episodes": 0, "detected": 0})
        det += x["detected"]; tot += x["episodes"]
    return 100 * det / tot


for m in MODELS:
    put(f"Ton{MAC[m]}BackdoorNorm", fam_rate(m, "normal", "backdoor"), "{:.0f}")
    put(f"Ton{MAC[m]}BackdoorSwap", fam_rate(m, "attack", "backdoor"), "{:.0f}")

# earliness (operating characteristic): median flows to first alert and delay, normal 1%
for m in MODELS:
    fl = [x["median_flows_to_alert"] for x in TON[(m, "normal", 0.01)] if x["median_flows_to_alert"] is not None]
    dl = [x["median_delay_s"] for x in TON[(m, "normal", 0.01)] if x["median_delay_s"] is not None]
    put(f"Ton{MAC[m]}Flows", float(np.median(fl)), "{:.0f}")
    put(f"Ton{MAC[m]}Delay", float(np.median(dl)), "{:.0f}")

# where the swap removes TGN detections: placebo - swap detections per family, pooled over seeds
lost = {}
for s in SEEDS:
    for c, sg in (("placebo", 1), ("attack", -1)):
        for f, v in tgn["seeds"][s]["M3_tgn"][c]["test0.01"]["by_family"].items():
            lost[f] = lost.get(f, 0) + sg * v["detected"]
J["ton_M3_lost_by_family"] = lost
tot = sum(lost.values())
put("TonLostTotal", tot, "{:d}")
put("TonLostBackdoor", lost.get("backdoor", 0), "{:d}")
put("TonLostMitm", lost.get("mitm", 0), "{:d}")
put("TonLostBackdoorShare", 100 * lost.get("backdoor", 0) / tot, "{:.0f}")

# swap partners: same benign set in every seed? share of test benign flows that involve them
psets = [frozenset(p[1] for p in ton["seeds"][s]["pairs"]["attack"]) for s in SEEDS]
put("TonPartnerSetsDistinct", len(set(psets)), "{:d}")
put("TonPartners", len(psets[0]), "{:d}")
stream = ROOT / "data" / "interim" / "p2_ton_stream_k3_g300.parquet"
if stream.exists():
    st = pd.read_parquet(stream, columns=["src_ip", "dst_ip", "label", "period"])
    tb = st[(st["period"] == "test") & (st["label"] == 0)]
    sh = [100 * (tb["src_ip"].isin(ps_) | tb["dst_ip"].isin(ps_)).mean() for ps_ in psets]
    put("TonPartnerBenignShare", float(np.mean(sh)), "{:.0f}")
else:
    print("note: stream parquet absent; TonPartnerBenignShare not computed")

# swap validity: degree-band gap of the attack pairs
gaps = [abs(p[2] - p[3]) for s in SEEDS for p in ton["seeds"][s]["pairs"]["attack"]]
npairs = [len(ton["seeds"][s]["pairs"]["attack"]) for s in SEEDS]
nplac = [len(ton["seeds"][s]["pairs"]["placebo"]) for s in SEEDS]
put("TonSwapPairs", int(np.median(npairs)), "{:d}")
put("TonPlaceboPairs", int(np.median(nplac)), "{:d}")
put("TonSwapBandSame", 100 * np.mean(np.array(gaps) == 0), "{:.0f}")
put("TonSwapBandMax", int(max(gaps)), "{:d}")

# ------------------------------------------------------------------ IoT-23 arm
cpu = load(IOT_CPU)
iot_tgn = load(IOT_TGN)
put("IotFlows", cpu["stream"]["flows"], "{:,}")
put("IotAttackFlows", cpu["stream"]["attack"], "{:,}")
ntest = [cpu["seeds"][s]["test_episodes"] for s in SEEDS]
put("IotEpisodesPooled", int(sum(ntest)), "{:d}")
put("IotEpisodesMin", int(min(ntest)), "{:d}")
put("IotEpisodesMax", int(max(ntest)), "{:d}")
put("IotTrainCaps", len(cpu["seeds"]["0"]["captures"]["train"]), "{:d}")
put("IotTestCaps", len(cpu["seeds"]["0"]["captures"]["test"]), "{:d}")
put("IotCaps", len(cpu["seeds"]["0"]["captures"]["train"]) + len(cpu["seeds"]["0"]["captures"]["test"]), "{:d}")
reused = [len(cpu["seeds"][s]["test_attacker_ips_seen_attacking_in_train"]) for s in SEEDS]
put("IotReusedMin", min(reused), "{:d}")
put("IotReusedMax", max(reused), "{:d}")
eiot = pd.read_csv(R / "G2a" / "iot23" / "episodes_g300.csv")
put("IotEpisodesAll", len(eiot), "{:d}")
put("IotHostsAll", eiot["host"].nunique() if "host" in eiot else eiot["src"].nunique(), "{:d}")


def iot_cell(m, s, cond, a):
    src = iot_tgn if m == "M3_tgn" else cpu
    k = "flag" if m == "M4_memory" else f"np{a}"
    return src["seeds"][s]["models"][m][cond][k]


# check: the rebuilt file reproduces the CPU run for M0, M1, M4
for m in ("M0_flow", "M1_flow+history", "M4_memory"):
    for s in SEEDS:
        for c in ("carried", "reset"):
            k = "flag" if m == "M4_memory" else "np0.01"
            a_, b_ = cpu["seeds"][s]["models"][m][c][k], iot_tgn["seeds"][s]["models"][m][c][k]
            assert abs(a_["detection"] - b_["detection"]) < 1e-12, (m, s, c)

IOT = {}
for m in MODELS:
    for a in (0.01, 0.001):
        if m == "M4_memory" and a == 0.001:
            continue
        for c in ("carried", "reset"):
            IOT[(m, c, a)] = [iot_cell(m, s, c, a) for s in SEEDS]


def idet(m, c, a):
    return np.array([x["detection"] for x in IOT[(m, c, a)]])


for m in MODELS:
    mm = MAC[m]
    for a, suf in ((0.01, ""), (0.001, "Low")):
        if (m, "carried", a) not in IOT:
            continue
        car, res = idet(m, "carried", a), idet(m, "reset", a)
        put(f"Iot{mm}Car{suf}", car.mean())
        put(f"Iot{mm}Res{suf}", res.mean())
        put(f"Iot{mm}CarMin{suf}", car.min())
        put(f"Iot{mm}CarMax{suf}", car.max())
        put(f"Iot{mm}ResMin{suf}", res.min())
        put(f"Iot{mm}ResMax{suf}", res.max())
        ce = car - res
        put(f"Iot{mm}C{suf}", ce.mean(), "{:+.3f}")
        put(f"Iot{mm}Cmin{suf}", ce.min(), "{:+.3f}")
        put(f"Iot{mm}Cmax{suf}", ce.max(), "{:+.3f}")
        put(f"Iot{mm}Cpos{suf}", int((ce > 0).sum()), "{:d}")
        put(f"Iot{mm}Cneg{suf}", int((ce < 0).sum()), "{:d}")
        p = ttest(ce)
        put(f"Iot{mm}Cp{suf}", "n.a." if np.isnan(p) else pfmt(p))
        J[f"iot_{m}_carry_seeds_{a}"] = ce.tolist()
        for c, cm in (("carried", "Car"), ("reset", "Res")):
            f = [x["test_benign_fpr"] for x in IOT[(m, c, a)] if x["test_benign_fpr"] is not None]
            put(f"Iot{mm}{cm}Fpr{suf}", (100 * np.mean(f)) if len(f) == 5 else "n.a.",
                "{:.1f}" if len(f) == 5 else "{}")
            if len(f) == 5 and suf == "":
                put(f"Iot{mm}{cm}FprMin", 100 * min(f), "{:.0f}")
                put(f"Iot{mm}{cm}FprMax", 100 * max(f), "{:.0f}")

# M3 per-seed CIs (carried, 1%)
ci = [x["detection_ci95"] for x in IOT[("M3_tgn", "carried", 0.01)]]
put("IotMthreeCiLo", min(c_[0] for c_ in ci))
put("IotMthreeCiHi", max(c_[1] for c_ in ci))

# paired comparisons
dres = idet("M3_tgn", "reset", 0.01) - idet("M0_flow", "reset", 0.01)
dcar4 = idet("M3_tgn", "carried", 0.01) - idet("M4_memory", "carried", 0.01)
for nm, d in (("IotMthreeVsMzeroReset", dres), ("IotMthreeVsMfourCarried", dcar4)):
    put(nm, d.mean(), "{:+.3f}")
    put(nm + "Min", d.min(), "{:+.3f}")
    put(nm + "Max", d.max(), "{:+.3f}")
    put(nm + "P", pfmt(ttest(d)))

# status breakdown of M3 (1%), pooled over seeds
for c, cm in (("carried", "Car"), ("reset", "Res")):
    agg = {}
    for x in IOT[("M3_tgn", c, 0.01)]:
        for st, v in x["by_status"].items():
            a_ = agg.setdefault(st, [0, 0])
            a_[0] += v["detected"]; a_[1] += v["episodes"]
    for st, nm in (("active_no_attack", "Active"), ("prior_attack", "Prior"), ("passive_only", "Passive"),
                   ("unseen", "Unseen")):
        put(f"IotMthree{cm}{nm}Det", agg.get(st, [0, 0])[0], "{:d}")
        put(f"Iot{nm}Eps", agg.get(st, [0, 0])[1], "{:d}")

# ------------------------------------------------------------------ Holm over the planned tests
planned = {
    "TON M3 - M1, normal (1%), pre-specified": d31.tolist(),
    "TON reliance R, M3 (1%)": J["ton_M3_tgn_R_seeds_0.01"],
    "TON reliance R, M1 (1%)": J["ton_M1_flow+history_R_seeds_0.01"],
    "IoT-23 carry effect, M3 (1%)": J["iot_M3_tgn_carry_seeds_0.01"],
    "IoT-23 carry effect, M1 (1%)": J["iot_M1_flow+history_carry_seeds_0.01"],
    "TON M3 - M0, normal (1%)": d30.tolist(),
    "IoT-23 M3 - M0, reset (1%)": dres.tolist(),
}
names = list(planned)
ps_ = np.array([ttest(planned[n]) for n in names])
order = np.argsort(ps_)
adj = np.empty_like(ps_)
run = 0.0
for i, j in enumerate(order):
    run = max(run, min(1.0, (len(ps_) - i) * ps_[j]))
    adj[j] = run
J["holm"] = {n: {"p": float(p), "p_holm": float(q), "mean": float(np.mean(planned[n]))}
             for n, p, q in zip(names, ps_, adj)}
for n, nm in zip(names, ("HolmTonMthreeVsMone", "HolmTonMthreeR", "HolmTonMoneR", "HolmIotMthreeC", "HolmIotMoneC", "HolmTonMthreeVsMzero",
                         "HolmIotMthreeVsMzero")):
    put(nm, pfmt(J["holm"][n]["p_holm"]))
put("HolmFamily", len(names), "{:d}")

# ------------------------------------------------------------------ tables
T = HERE / "tables"
T.mkdir(exist_ok=True)
lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
         r"Model & Normal & Attack swap & Placebo & Attacker shuffle & $R$ (seeds $>0$) \\", r"\midrule"]
for m in MODELS:
    mm = MAC[m]
    lines.append(f"{LAB[m]} & {V[f'Ton{mm}Norm']} & {V[f'Ton{mm}Swap']} & {V[f'Ton{mm}Plac']} & "
                 f"{V[f'Ton{mm}Shuf']} & {V[f'Ton{mm}R']} ({V[f'Ton{mm}Rpos']}/5) \\\\")
    lines.append(f"\\quad benign FPR (\\%) & {V[f'Ton{mm}NormFpr']} & {V[f'Ton{mm}SwapFpr']} & "
                 f"{V[f'Ton{mm}PlacFpr']} & {V[f'Ton{mm}ShufFpr']} & \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(T / "ton_swap.tex").write_text("\n".join(lines) + "\n")

lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"Model & Carried & Reset & Carry ($+$/$-$) & FPR \\% (c./r.) \\", r"\midrule"]
for m in MODELS:
    mm = MAC[m]
    lines.append(f"{LAB[m]} & {V[f'Iot{mm}Car']} & {V[f'Iot{mm}Res']} & {V[f'Iot{mm}C']} "
                 f"({V[f'Iot{mm}Cpos']}/{V[f'Iot{mm}Cneg']}) & {V[f'Iot{mm}CarFpr']} / {V[f'Iot{mm}ResFpr']} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(T / "iot_carry.tex").write_text("\n".join(lines) + "\n")

lines = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule", r"Comparison (5 seeds, one-sample $t$) & Mean & Holm $p$ \\",
         r"\midrule"]
for n in names:
    lines.append(f"{n.replace('%', chr(92) + '%').replace(' - ', ' vs ')} & {J['holm'][n]['mean']:+.3f} & {pfmt(J['holm'][n]['p_holm'])} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(T / "holm.tex").write_text("\n".join(lines) + "\n")

# ------------------------------------------------------------------ swap sensitivity: activity-band gap
# Episode-level decision changes between placebo and attack swap, split by the activity-band gap of the attacker's
# swap partner (pairs as recorded in each run). Lost = detected under placebo, missed under swap; gained = reverse.
SW = R / "swap"
GAPS = [("All pairs", lambda g: g >= 0, "All"), ("Gap $\\le 1$ band", lambda g: g <= 1, "Le"),
        ("Same band", lambda g: g == 0, "Zero")]
band_rows = []
plac_chg = {}
for m, tag, jf, sha in [("M3_tgn", "test0.01", TON_TGN, "526c10c"), ("M1_flow+history", "np0.01", TON_NP, "a27010a")]:
    res = load(jf)["seeds"]
    parts = []
    for sd in SEEDS:
        gap = {a: abs(ba - bb) for a, b, ba, bb in res[sd]["pairs"]["attack"]}
        A = pd.read_csv(SW / f"episodes_ton_{m}_attack_{tag}_s{sd}_{sha}.csv")
        P = pd.read_csv(SW / f"episodes_ton_{m}_placebo_{tag}_s{sd}_{sha}.csv")
        assert (A["src"].to_numpy() == P["src"].to_numpy()).all()
        Nn = pd.read_csv(SW / f"episodes_ton_{m}_normal_{tag}_s{sd}_{sha}.csv")
        assert (Nn["src"].to_numpy() == P["src"].to_numpy()).all()
        plac_chg[m] = plac_chg.get(m, 0) + int((Nn["detected"].astype(bool) != P["detected"].astype(bool)).sum())
        parts.append(pd.DataFrame({"seed": sd, "src": A["src"], "gap": A["src"].map(gap),
                                   "P": P["detected"].astype(bool), "A": A["detected"].astype(bool)}))
    t = pd.concat(parts, ignore_index=True)
    assert t["gap"].notna().all()
    mm = MAC[m]
    put(f"Plac{mm}ChgN", plac_chg[m], "{:d}"); put(f"Plac{mm}Chg", 100 * plac_chg[m] / len(t), "{:.0f}")
    for lab, f, suf in GAPS:
        x = t[f(t["gap"])]
        lost = int((x["P"] & ~x["A"]).sum()); gain = int((~x["P"] & x["A"]).sum())
        put(f"Band{mm}{suf}N", len(x), "{:d}"); put(f"Band{mm}{suf}Lost", lost, "{:d}")
        put(f"Band{mm}{suf}Gain", gain, "{:d}"); put(f"Band{mm}{suf}Chg", 100 * (lost + gain) / len(x), "{:.0f}")
        rseed = [x[x["seed"] == sd]["P"].mean() - x[x["seed"] == sd]["A"].mean() for sd in SEEDS]
        put(f"Band{mm}{suf}R", float(np.mean(rseed)), "{:+.3f}")
        put(f"Band{mm}{suf}Rpos", int(sum(r > 0 for r in rseed)), "{:d}")
        band_rows.append(({"M3_tgn": "M3 TGN", "M1_flow+history": "M1 hist.\\ RF"}[m], lab, len(x), x["src"].nunique(), lost, gain, 100 * (lost + gain) / len(x), np.mean(rseed)))
    if m == "M3_tgn":
        # host 192.168.1.37 (band 0: almost no training traffic): seeds in which the swap makes it fully detected
        h = t[t["src"] == "192.168.1.37"].groupby("seed").agg(P=("P", "mean"), A=("A", "mean"), gap=("gap", "first"))
        put("BandHostThreeSevenSeedsFull", int((h["A"] >= 0.999).sum()), "{:d}")
        put("BandHostThreeSevenPmin", float(h["P"].min()), "{:.2f}")
        put("BandHostThreeSevenPmax", float(h["P"].max()), "{:.2f}")
        # host .33 (56 episodes): placebo vs swap detection per seed, and its partner gap
        h33 = t[t["src"] == "192.168.1.33"].groupby("seed").agg(P=("P", "mean"), A=("A", "mean"), gap=("gap", "first"))
        put("BandHostThreeThreeN", int((t["src"] == "192.168.1.33").sum() // len(SEEDS)), "{:d}")
        put("BandHostThreeThreeAmax", float(h33["A"].max()), "{:.2f}")
        put("BandHostThreeThreePmin", float(h33["P"].min()), "{:.2f}")
        put("BandHostThreeThreeLeSeeds", int((h33["gap"] <= 1).sum()), "{:d}")
        put("BandHostThreeSevenN", int((t["src"] == "192.168.1.37").sum() // len(SEEDS)), "{:d}")
lines = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
         r"Model & Partner gap & Ep. & Hosts & Lost & Gain & Chg.\,\% & $R$ \\", r"\midrule"]
for row in band_rows:
    lines.append(f"{row[0]} & {row[1]} & {row[2]} & {row[3]} & {row[4]} & {row[5]} & {row[6]:.0f} & {row[7]:+.3f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(T / "band_sens.tex").write_text("\n".join(lines) + "\n")

# ------------------------------------------------------------------ episode status (first contact)
STAT = [("unseen", "Unseen (first contact)"), ("passive_only", "Passive only"),
        ("active_no_attack", "Active, no attack"), ("prior_attack", "Prior attack")]
et = pd.read_csv(SW / "episodes_ton_M3_tgn_normal_test0.01_s0_526c10c.csv")
ti = pd.concat([pd.read_csv(R / "iot23" / f"episodes_iot23_M3_tgn_reset_np0.01_s{sd}_f41b7cc.csv") for sd in SEEDS])
ton_det = pd.concat([pd.read_csv(SW / f"episodes_ton_M3_tgn_normal_test0.01_s{sd}_526c10c.csv") for sd in SEEDS])
lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{\TON{}} & \multicolumn{2}{c}{IoT-23 (5 seeds)} \\",
         r"\cmidrule(lr){2-3}\cmidrule(l){4-5}", r"Status & Ep. & TGN det. & Ep. & TGN det. (reset) \\", r"\midrule"]
for st, lab in STAT:
    n_t = int((et["status"] == st).sum()); n_i = int((ti["status"] == st).sum())
    d_t = ton_det[ton_det["status"] == st]["detected"].mean() if n_t else float("nan")
    d_i = ti[ti["status"] == st]["detected"].mean() if n_i else float("nan")
    f = lambda v: "--" if np.isnan(v) else f"{v:.2f}"
    lines.append(f"{lab} & {n_t} & {f(d_t)} & {n_i} & {f(d_i)} \\\\")
    key = {"unseen": "Unseen", "passive_only": "Passive", "active_no_attack": "Active", "prior_attack": "Prior"}[st]
    put(f"StatTon{key}", n_t, "{:d}"); put(f"StatIot{key}", n_i, "{:d}")
    if n_i:
        put(f"StatIot{key}Det", float(d_i), "{:.2f}")
lines += [r"\bottomrule", r"\end{tabular}"]
(T / "status.tex").write_text("\n".join(lines) + "\n")
put("StatIotTotal", len(ti), "{:d}")
put("StatIotFirstShare", 100 * (ti["status"] == "unseen").mean(), "{:.0f}")

# ------------------------------------------------------------------ write
(HERE / "values.json").write_text(json.dumps(J, indent=1, default=float))
mac = ["% generated by compute_values.py; do not edit"]
for k, v in sorted(V.items()):
    mac.append(f"\\newcommand{{\\v{k}}}{{{v}}}")
(HERE / "macros.tex").write_text("\n".join(mac) + "\n")
print(f"{len(V)} macros; Holm:")
for n in names:
    print(f"  {n}: mean {J['holm'][n]['mean']:+.3f} p {J['holm'][n]['p']:.4f} holm {J['holm'][n]['p_holm']:.4f}")
