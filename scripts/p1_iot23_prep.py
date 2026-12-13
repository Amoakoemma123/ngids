"""Build the reduced IoT-23 dataset for P1 (configs/datasets.yaml: iot23_p1).

Per capture (two streaming passes over data/interim/iot23/<capture>/part-*.parquet, one capture in memory at a time):
  pass 1: behaviour hash per flow (shared categorical + numeric fields + family, as in p1_run first occurrences),
          5-minute window per flow; first occurrence of each hash (file order), counts per family and per window.
  pass 2: keep a first occurrence with probability min(1, CAP_FIRST / first occurrences of its family in the capture)
          and ANY flow with probability min(1, CAP_CTX / flows in its window) (context for graphs and aggregates).
Host identity is namespaced: src_ip/dst_ip -> '<capture>|<ip>' (IoT-23 reuses attacker IPs across captures).
Families are re-harmonised from family_orig (35 flows were UNMAPPED in the parquet).
Sampling uses a fixed seed (0): the reduced dataset is built once; experiment seeds vary splits and models.
Output: data/interim/p1/iot23_p1.parquet + iot23_p1_manifest.json.
Usage: .venv/Scripts/python.exe -I scripts/p1_iot23_prep.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ngids import config, runlog  # noqa: E402
from ngids.data.schema import CATEGORICAL, CORE, NUMERIC, harmonise_families  # noqa: E402

CAP_FIRST, CAP_CTX, WIN_S, SEED = 150_000, 2_000, 300, 0
SRC = config.DATA / "interim" / "iot23"
OUT = config.DATA / "interim" / "p1"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def chunks(cap):
    for p in sorted(cap.glob("part-*.parquet")):
        d = pd.read_parquet(p, columns=[c for c in CORE if c != "family"] + ["capture"])
        for c in d.columns:
            if isinstance(d[c].dtype, pd.CategoricalDtype):
                d[c] = d[c].astype(str)
        yield harmonise_families(d, "iot23")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    caps = sorted(c for c in SRC.iterdir() if c.is_dir() and (c / "_DONE").exists())
    only = sys.argv[1:]                                         # test mode: named captures only
    if only:
        caps = [c for c in caps if c.name in only]
    name = "iot23_p1_test" if only else "iot23_p1"
    kept, man = [], {"cap_first": CAP_FIRST, "cap_ctx": CAP_CTX, "window_s": WIN_S, "seed": SEED, "captures": {}}
    for cap in caps:
        t0 = time.time()
        hs, ws, fs, fam_code = [], [], [], {}                   # families as int8 codes (memory: 54M-flow captures)
        for d in chunks(cap):                                   # pass 1
            hs.append(pd.util.hash_pandas_object(d[CATEGORICAL + NUMERIC + ["family"]], index=False).values)
            ws.append((d["ts"].values // WIN_S).astype(np.int64))
            fam = d["family"].astype(str)
            for v in fam.unique():
                fam_code.setdefault(v, len(fam_code))
            fs.append(fam.map(fam_code).values.astype(np.int8))
        h, w, f = np.concatenate(hs), np.concatenate(ws), np.concatenate(fs)
        del hs, ws, fs
        first = np.zeros(len(h), dtype=bool)
        first[np.unique(h, return_index=True)[1]] = True
        del h
        cnt = np.bincount(f[first], minlength=len(fam_code))
        names = sorted(fam_code, key=fam_code.get)
        fam_first = pd.Series({names[i]: int(cnt[i]) for i in range(len(names)) if cnt[i]}).sort_values(ascending=False)
        p_first = np.where(first, np.minimum(1.0, CAP_FIRST / np.maximum(cnt, 1)[f]), 0.0).astype(np.float32)
        del f
        wv, wi, wc = np.unique(w, return_inverse=True, return_counts=True)
        del w, wv
        p_ctx = np.minimum(1.0, CAP_CTX / wc[wi]).astype(np.float32)
        del wi
        n = len(first)
        keep = (rng.random(n, dtype=np.float32) < p_first) | (rng.random(n, dtype=np.float32) < p_ctx)
        del p_first, p_ctx
        off, parts = 0, []
        for d in chunks(cap):                                   # pass 2
            k = keep[off:off + len(d)]
            off += len(d)
            if k.any():
                d = d[k].copy()
                for c in ("src_ip", "dst_ip"):
                    d[c] = cap.name + "|" + d[c].astype(str)
                parts.append(d)
        assert off == len(keep)
        sub = pd.concat(parts, ignore_index=True)
        man["captures"][cap.name] = {"flows": int(len(keep)), "first_occurrences": int(first.sum()),
                                     "kept": int(len(sub)), "first_by_family": fam_first.to_dict(),
                                     "kept_by_family": sub["family"].value_counts().to_dict()}
        kept.append(sub)
        log(f"{cap.name}: {len(keep):,} flows, {first.sum():,} first occurrences, kept {len(sub):,} "
            f"({time.time() - t0:.0f} s)")
        del keep, first, parts
    df = pd.concat(kept, ignore_index=True)
    for c in CATEGORICAL + ["src_ip", "dst_ip", "family", "family_orig", "capture"]:
        df[c] = df[c].astype("category")
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    df.to_parquet(OUT / f"{name}.parquet", index=False)
    man.update(rows=int(len(df)), families=df["family"].value_counts().to_dict(), commit=runlog.git_commit())
    (OUT / f"{name}_manifest.json").write_text(json.dumps(man, indent=1, default=int))
    log(f"saved {len(df):,} rows; families {man['families']}")


if __name__ == "__main__":
    main()
