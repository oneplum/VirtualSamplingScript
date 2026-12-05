#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_main.py - main-experiment analysis for the temporal-coherence thesis (blti.py output -> tables, figures, report.md)

Input : blti.py output (parquet/csv, one row per sequence x stride x window); optionally psnr_table.csv (step 4, currently not used).
Unit of inference = scene.  Windows and rotations only reduce within-scene noise; they are averaged first.

Pipeline (frozen design, Dec 2026)
  0 load + validity     (a) scene exclusion: a (scene, lighting) is excluded from the analysis when the median share of edge weight
                            on hard flat-colour boundaries (hardedge_wmass_mean, image-based, not residual-based) is >= --max-hardedge
                            (0.03).  Non-antialiased silhouettes dominate BLTI there (pilot: only ML2-unlit, 0.055-0.13 vs <= 0.009).
                        (b) windows are dropped for ALL configs of a (scene, lighting, motion, stride, start) if any config has
                            border_mass_max > --max-border or edge_mass_min < --min-edge (object leaves the frame / no edges).
                        (c) bands with median RMS(S) < --min-rmss are masked.  Nothing is excluded because "there is no effect".
  band groups           three endpoints instead of one (--band-groups, by peak wavelength):
                            fine   bands 1-2  (3.8-5.3 px)   pixel-scale flicker (hit/miss of thin structures, shading aliasing)
                            mid    bands 3-4  (7.5-10.7 px)
                            coarse bands 5-8  (15-43 px)     ray-step slicing crawl / moire
                        (pilot: hierarchical clustering of the band correlations, identical in unlit and lit).  Band 0 (2.7 px,
                        saturated at rate 1) is not used.  A group endpoint needs >= 2/3 of its bands valid.
                        Endpoint E_g = mean over windows and the group's bands of log(theta), then mean over the primary motions.
                        Verdicts use simultaneous CIs over the three groups (Bonferroni, 1 - 0.05/3); Holm-adjusted t-test p-values
                        across the groups are reported as well (p_t_holm_groups).
  ceiling               a band cell is at ceiling when theta >= --ceil-frac * sqrt(3) (0.9 -> 1.56); a configuration of a scene is
                        CENSORED in a group when >= --ceil-share (50 %) of its cells over the primary motions are at ceiling.
                        A contrast with a censored side is a lower bound; "equivalent" is not allowed then (-> inconclusive-censored);
                        non-inferiority is not claimed when the variant is censored where the baseline is not; both sides censored
                        everywhere -> "saturated".
  1 scenes              control contrast lin@1 / lin@15, scene agreement (descriptive).
  2 true methods        method@r vs lin@r for every r in --step2-rates; t-CI, win count, exact sign test (Holm over methods).
                        Verdict with margin --margin (10 %).  Retention for step 3: non-inferior to lin in ALL band groups at the
                        retention rate; run for every rate in --retention-rates (10 and 1): if the retained sets agree, rate 10 is used.
  2b rate effect        method@r vs method@lo-rate (same method, more samples), descriptive.
  3 virtual sampling    VS(method, vm, count) vs method@lo-rate (lower anchor) and vs method@hi-rate (= 15, upper anchor as in the
                        paper), gap closure only in scenes where the anchor gap exceeds the margin, VS-type ranking (exploratory).
  translation           non-primary motions, analysed per projection (orthographic: Head, Aneurism -> exploratory, the flicker is
                        sub-pixel phase aliasing; perspective: Tree, ML -> secondary).  Gate per motion x lighting x projection on
                        the coarse group.  With <= 4 scenes per projection all results are descriptive (no CI).
  sensitivity           margin (5/10/20 %), ceiling factor (0.8/0.9/1.0), motion, leave-one-scene-out, leave-one-volume-out,
                        volume level, per-band profile of all bands (exploratory), stride (only if several strides are present).
  4 PSNR                optional (--psnr), not part of the current plan.

    python analyze_main.py --blti main_blti --out results
    python analyze_main.py --selftest
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

METHOD_ORDER = ["lin", "quadB", "quadBf", "cubicB", "cubicBf", "cr"]
VM_ORDER = ["linvs", "crvs", "hermvs", "monhermvs"]
CFG = ["method", "rate", "vm", "cnt"]
KEY = ["scene", "lit", "motion", "stride"]
SQ3 = math.sqrt(3.0)
ORTHO_DEFAULT = ["Head1", "Head2", "Aneurism1", "Aneurism2"]

try:
    from scipy import stats as _st
except Exception:  # pragma: no cover
    _st = None
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
         11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}


def tcrit(df: int, q: float = 0.975) -> float:
    if _st is not None:
        return float(_st.t.ppf(q, df))
    base = _T975.get(df, 1.96 + 2.4 / max(df, 1))
    if abs(q - 0.975) < 1e-9:
        return base
    z = {0.975: 1.96, 0.99167: 2.394, 0.995: 2.576}.get(round(q, 5), 2.394)
    return base * z / 1.96  # rough fallback without scipy


def t_pvalue(m: float, se: float, df: int) -> float:
    if _st is None or not (se > 0):
        return np.nan
    return float(2 * _st.t.sf(abs(m / se), df))


# ----------------------------------------------------------------------------------------------------------------- stats
def sign_p(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    n = int(ok.sum())
    idx = np.argsort(np.where(ok, p, np.inf))
    run = 0.0
    for rank, i in enumerate(idx[:n]):
        run = max(run, min(1.0, (n - rank) * p[i]))
        out[i] = run
    return out


def paired_stats(d, delta: float, min_n: int, n_boot: int, rng, q: float = 0.975) -> dict:
    """d = per-scene differences of log theta (variant - baseline); negative = variant is more stable.
    q = upper quantile of the (simultaneous) CI."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    r = dict(n=n, pct=np.nan, ci_lo=np.nan, ci_hi=np.nan, boot_lo=np.nan, boot_hi=np.nan, wins=0, losses=0,
             sign_p=np.nan, p_t=np.nan, verdict=f"n<{min_n}", noninferior=False)
    if n == 0:
        r["verdict"] = "no data"
        return r
    m = float(d.mean())
    r.update(pct=100 * (math.exp(m) - 1), wins=int((d < 0).sum()), losses=int((d > 0).sum()))
    if n < min_n:
        return r
    se = float(d.std(ddof=1)) / math.sqrt(n)
    t = tcrit(n - 1, q)
    lo, hi = m - t * se, m + t * se
    r["ci_lo"], r["ci_hi"] = 100 * (math.exp(lo) - 1), 100 * (math.exp(hi) - 1)
    if n_boot > 0:
        bs = rng.choice(d, (n_boot, n)).mean(axis=1)
        r["boot_lo"], r["boot_hi"] = (100 * (math.exp(x) - 1) for x in np.percentile(bs, [100 * (1 - q), 100 * q]))
    r["sign_p"] = sign_p(r["wins"], r["losses"])
    r["p_t"] = t_pvalue(m, se, n - 1)
    up, dn = math.log(1 + delta), math.log(1 - delta)
    r["noninferior"] = bool(hi < up)
    if hi < dn:
        v = "better>margin"
    elif lo > up:
        v = "worse>margin"
    elif lo > dn and hi < up:
        v = "equivalent"
    elif hi < 0:
        v = "better"
    elif lo > 0:
        v = "worse"
    else:
        v = "inconclusive"
    r["verdict"] = v
    return r


def contrast(var, base, sc, C, cv, cb, args, rng) -> dict:
    """paired_stats of var - base over scenes sc, then the ceiling rule.  C = censor table of this lighting and band group
    (scene x CFG, bool), cv / cb = config tuples of variant / baseline."""
    d = (var - base).reindex(sc)
    st = paired_stats(d, args.margin, args.min_n, args.boot, rng, args.ci_q)
    used = d.dropna().index
    fv = getw(C, cv).reindex(used).fillna(False).astype(bool) if C is not None and getw(C, cv) is not None else pd.Series(False, index=used)
    fb = getw(C, cb).reindex(used).fillna(False).astype(bool) if C is not None and getw(C, cb) is not None else pd.Series(False, index=used)
    st.update(n_cens_var=int(fv.sum()), n_cens_base=int(fb.sum()), lower_bound=bool((fv | fb).any()),
              cens_scenes=";".join(used[(fv | fb).to_numpy()]))
    if len(used) and bool((fv & fb).all()):
        st["verdict"] = "saturated"
    elif st["lower_bound"] and st["verdict"] == "equivalent":
        st["verdict"] = "inconclusive-censored"
    if bool((fv & ~fb).any()):
        st["noninferior"] = False
    return st


def holm_over_groups(t: pd.DataFrame, keys, pcol="p_t", out="p_t_holm_groups"):
    """Holm across the band groups for every comparison (same keys, different band_group)."""
    if t.empty or pcol not in t.columns:
        return t
    t[out] = t.groupby(keys)[pcol].transform(lambda x: pd.Series(holm(x.to_numpy()), index=x.index))
    return t


# ----------------------------------------------------------------------------------------------------------------- loading
def read_tables(paths) -> pd.DataFrame:
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files += [f for f in sorted(p.rglob("*")) if f.suffix in (".parquet", ".csv")
                      and "per_frame" not in f.parts and not f.name.startswith("psnr")]
        else:
            files.append(p)
    if not files:
        raise SystemExit("no .parquet/.csv files found in --blti")
    dfs = [pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f) for f in files]
    print(f"read {len(files)} file(s), {sum(len(d) for d in dfs)} rows")
    return pd.concat(dfs, ignore_index=True)


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["scene"] = df["dataset_name"].astype(str)
    lit = df["lighting_enabled"]
    if lit.dtype == object:
        lit = lit.astype(str).str.lower().isin(["true", "l", "1", "lit", "yes"])
    df["lit"] = lit.astype(bool)
    vm = df["virtual_sampling_method"].astype(str).str.strip()
    df["vm"] = np.where(vm.str.lower().isin(["n", "none", "nan", "", "0"]), "none", vm)
    df["rate"] = df["true_samples"].astype(int)
    df["cnt"] = np.where(df["vm"] == "none", 0, df["virtual_samples"].astype(int))
    df["motion"] = df["trans_type"].astype(str) + "-" + df["trans_axis"].astype(str)
    df["method"] = df["method"].astype(str)
    df["stride"] = df["stride"].astype(int)
    return df


def band_wavelengths(sigma0: float, K: int) -> np.ndarray:
    """exact peak wavelength of band k (DoG of sigma_k, sigma_k+1 = sqrt2*sigma_k)."""
    s2 = (sigma0 * np.sqrt(2.0) ** np.arange(K + 1)) ** 2
    a, b = s2[:-1], s2[1:]
    return np.pi * np.sqrt(2 * (b - a) / np.log(b / a))


def parse_groups(spec, lam) -> dict:
    out = {}
    for s in spec:
        name, lo, hi = s.split(":")
        bands = [k for k in range(len(lam)) if float(lo) <= lam[k] <= float(hi)]
        if not bands:
            raise SystemExit(f"band group {s}: no band with peak wavelength in [{lo}, {hi}] px ({np.round(lam, 2).tolist()})")
        out[name] = bands
    return out


def cfg_label(m, r, vm, cnt) -> str:
    return f"{m}@{r}" if vm == "none" else f"{m}@{r}+{vm}x{cnt}"


def ftag(f: float) -> str:
    return f"{f:.2f}".replace(".", "p")


# ----------------------------------------------------------------------------------------------------------------- step 0
def build_tables(df: pd.DataFrame, args):
    cols_b = sorted([c for c in df.columns if re.fullmatch(r"blti_\d+", c)], key=lambda c: int(c.split("_")[1]))
    K = len(cols_b)
    cols_s = [c for c in (f"rmss_{k}" for k in range(K)) if c in df.columns]
    sig = sorted(df["sigma0"].unique()) if "sigma0" in df.columns else [None]
    if args.sigma0 is not None:
        df = df[np.isclose(df["sigma0"], args.sigma0)]
        sigma0 = args.sigma0
    elif len(sig) == 1:
        sigma0 = float(sig[0]) if sig[0] is not None else 0.5
    else:
        raise SystemExit(f"several sigma0 values in the input {sig}; choose one with --sigma0")
    if "level" in df.columns and args.level is not None:
        df = df[df["level"] == args.level]
    if df.empty:
        raise SystemExit("no rows left after sigma0/level filter")
    lam = band_wavelengths(sigma0, K)
    groups = parse_groups(args.band_groups, lam)
    used = sorted({k for b in groups.values() for k in b})
    print(f"sigma0={sigma0}  K={K}  band wavelengths {np.round(lam, 2).tolist()}")
    for g, b in groups.items():
        print(f"  band group {g}: bands {b} ({np.round(lam[b], 1).tolist()} px)")

    # (a) scene exclusion on the image-based hard-edge measure
    excl_tab = pd.DataFrame()
    if "hardedge_wmass_mean" in df.columns and df["hardedge_wmass_mean"].notna().any():
        hw = df.groupby(["scene", "lit"])["hardedge_wmass_mean"].median().rename("hardedge_wmass_median").reset_index()
        hw["excluded"] = hw["hardedge_wmass_median"] >= args.max_hardedge
        excl_tab = hw
        ex = set(map(tuple, hw.loc[hw.excluded, ["scene", "lit"]].to_numpy()))
        if ex:
            print("excluded (scene, lighting) by hard-edge rule:", sorted((s, lname(l)) for s, l in ex))
            df = df[[(s, l) not in ex for s, l in zip(df["scene"], df["lit"])]]
    else:
        print("[warn] no hardedge_wmass_mean column: scene exclusion rule skipped")

    df = df.reset_index(drop=True)
    wkey = KEY + ["start_frame"]
    bad = (df["border_mass_max"] > args.max_border) | (df["edge_mass_min"] < args.min_edge)
    df["win_bad"] = bad.groupby([df[c] for c in wkey]).transform("any")

    g = df.groupby(KEY)
    val = pd.DataFrame({"n_windows": g["start_frame"].nunique(),
                        "max_border_mass": g["border_mass_max"].max(),
                        "min_edge_mass": g["edge_mass_min"].min()})
    val["n_windows_dropped"] = df[df["win_bad"]].groupby(KEY)["start_frame"].nunique().reindex(val.index).fillna(0).astype(int)

    d = df[~df["win_bad"]].copy()
    theta = d[cols_b].to_numpy(float)
    L = np.log(np.where(theta > 0, theta, np.nan))
    if cols_s:
        med = d.groupby(KEY)[cols_s].transform("median").to_numpy(float)
        L[med < args.min_rmss] = np.nan
        mk = d[KEY].reset_index(drop=True)
        for k in used:
            mk[f"v{k}"] = med[:, k] >= args.min_rmss
        first = mk.groupby(KEY).first()
    for gname, b in groups.items():
        need = max(1, math.ceil(2 * len(b) / 3))
        nv = first[[f"v{k}" for k in b]].sum(axis=1).reindex(val.index) if cols_s else len(b)
        val[f"n_valid_{gname}"] = nv
        val[f"endpoint_ok_{gname}"] = (val[f"n_valid_{gname}"] >= need) & (val["n_windows"] - val["n_windows_dropped"] >= 1)

    Lc = [f"L{k}" for k in range(K)]
    X = pd.concat([d[KEY + CFG].reset_index(drop=True), pd.DataFrame(L, columns=Lc)], axis=1)
    fracs = sorted(set([args.ceil_frac] + list(args.ceil_sens)))
    cnt_cols = []
    for gname, b in groups.items():
        Lg = L[:, b]
        X[f"cells_{gname}"] = np.isfinite(Lg).sum(axis=1)
        cnt_cols.append(f"cells_{gname}")
        for f in fracs:
            c = f"cn_{gname}_{ftag(f)}"
            X[c] = (Lg >= math.log(f * SQ3)).sum(axis=1)
            cnt_cols.append(c)
    gg = X.groupby(KEY + CFG)
    P = gg[Lc].mean()
    P["nwin"] = gg.size()
    P[cnt_cols] = gg[cnt_cols].sum()
    info = dict(K=K, sigma0=sigma0, lam=lam, groups=groups, Lc=Lc, fracs=fracs)
    return P, val.reset_index(), info, excl_tab


def censor_tables(P: pd.DataFrame, stride: int, motions, gname: str, frac: float, share: float):
    """share of cells at ceiling per (scene, lit, config) over the given motions in one band group; censored = share >= share."""
    e = P.reset_index()
    e = e[(e["stride"] == stride) & e["motion"].isin(motions)]
    cn, cl = f"cn_{gname}_{ftag(frac)}", f"cells_{gname}"
    g = e.groupby(["scene", "lit"] + CFG).agg(ceil_n=(cn, "sum"), cells=(cl, "sum")).reset_index()
    g["share_at_ceiling"] = g["ceil_n"] / g["cells"].where(g["cells"] > 0)
    g["censored"] = g["share_at_ceiling"] >= share
    g["_c"] = g["censored"].astype(float)
    C = {lit: gl.pivot_table(index="scene", columns=CFG, values="_c", aggfunc="max") > 0.5 for lit, gl in g.groupby("lit")}
    return g.drop(columns="_c"), C


def endpoint(P: pd.DataFrame, bands, Lc, min_valid) -> pd.Series:
    sub = P[[Lc[k] for k in bands]]
    E = sub.mean(axis=1)
    E[sub.notna().sum(axis=1) < min_valid] = np.nan
    return E.rename("E")


def group_endpoint(P, info, gname):
    b = info["groups"][gname]
    return endpoint(P, b, info["Lc"], max(1, math.ceil(2 * len(b) / 3)))


def long_values(E: pd.Series, stride: int, motions) -> pd.DataFrame:
    """scene-level endpoint per (scene, lit, config): mean over the given motions, all motions required."""
    e = E.reset_index()
    e = e[(e["stride"] == stride) & e["motion"].isin(motions)]
    g = e.groupby(["scene", "lit"] + CFG).agg(E=("E", "mean"), k=("E", "count")).reset_index()
    return g[g["k"] == len(motions)].drop(columns="k")


def wide(E: pd.Series, stride: int, motions) -> dict:
    g = long_values(E, stride, motions)
    return {lit: gl.pivot_table(index="scene", columns=CFG, values="E") for lit, gl in g.groupby("lit")}


def getw(Wl: pd.DataFrame, cfg):
    return Wl[cfg] if Wl is not None and cfg in Wl.columns else None


def lname(lit: bool) -> str:
    return "lit" if lit else "unlit"


# ----------------------------------------------------------------------------------------------------------------- steps
def step1(W, args, gname):
    rows, agree = [], []
    for lit, Wl in W.items():
        a, b = getw(Wl, ("lin", args.lo_rate, "none", 0)), getw(Wl, ("lin", args.hi_rate, "none", 0))
        if a is not None and b is not None:
            for s in Wl.index:
                rows.append(dict(band_group=gname, lighting=lname(lit), scene=s, lin_lo=math.exp(a[s]), lin_hi=math.exp(b[s]),
                                 control_ratio=math.exp(a[s] - b[s]) if np.isfinite(a[s] - b[s]) else np.nan))
        vec = {}
        for m in METHOD_ORDER[1:]:
            for r in args.step2_rates:
                s_, b_ = getw(Wl, (m, r, "none", 0)), getw(Wl, ("lin", r, "none", 0))
                if s_ is not None and b_ is not None:
                    vec[f"{m}@{r}"] = s_ - b_
        if len(vec) >= 3:
            Cm = pd.DataFrame(vec).T.corr()
            Cm.index.name = "scene"
            Cm.insert(0, "lighting", lname(lit))
            Cm.insert(0, "band_group", gname)
            agree.append(Cm.reset_index())
    return pd.DataFrame(rows), (pd.concat(agree) if agree else pd.DataFrame())


def step2(W, scenes, args, rng, C=None, gname=""):
    C = C or {}
    rows = []
    for lit, Wl in W.items():
        for r in args.step2_rates:
            base = getw(Wl, ("lin", r, "none", 0))
            if base is None:
                continue
            for m in METHOD_ORDER[1:]:
                s = getw(Wl, (m, r, "none", 0))
                if s is None:
                    continue
                st = contrast(s, base, scenes, C.get(lit), (m, r, "none", 0), ("lin", r, "none", 0), args, rng)
                rows.append(dict(band_group=gname, lighting=lname(lit), rate=r, method=m,
                                 confirmatory=bool(r == args.lo_rate and m in args.confirm_methods), **st))
    t = pd.DataFrame(rows)
    if not t.empty:
        t["holm_p"] = t.groupby(["band_group", "lighting", "rate"])["sign_p"].transform(lambda x: pd.Series(holm(x.to_numpy()), index=x.index))
    return t


def step2b(W, scenes, args, rng, C=None, gname=""):
    """same method, more true samples: m@r vs m@lo-rate."""
    C = C or {}
    rows = []
    for lit, Wl in W.items():
        for m in METHOD_ORDER:
            base = getw(Wl, (m, args.lo_rate, "none", 0))
            if base is None:
                continue
            for r in args.step2_rates:
                if r == args.lo_rate:
                    continue
                s = getw(Wl, (m, r, "none", 0))
                if s is None:
                    continue
                st = contrast(s, base, scenes, C.get(lit), (m, r, "none", 0), (m, args.lo_rate, "none", 0), args, rng)
                rows.append(dict(band_group=gname, lighting=lname(lit), method=m, rate=r, vs_rate=args.lo_rate, **st))
    return pd.DataFrame(rows)


def retained(t2, rate, args):
    """retained = lin + methods non-inferior to lin in ALL band groups at the given rate."""
    out, rows = {}, []
    if t2.empty:
        return out, pd.DataFrame()
    for lit in ("unlit", "lit"):
        s = t2[(t2.lighting == lit) & (t2.rate == rate)]
        if s.empty:
            continue
        keep = ["lin"]
        for m in METHOD_ORDER[1:]:
            q = s[s.method == m]
            if q.empty:
                continue
            few = q["verdict"].str.startswith("n<").any()
            ok = bool(few or q["noninferior"].all())
            if few:
                print(f"[warn] {lit} {m}: too few scenes for the retention decision at rate {rate}, kept")
            if ok:
                keep.append(m)
            rows.append(dict(lighting=lit, retention_rate=rate, method=m, retained=ok,
                             **{f"noninferior_{g}": bool(q[q.band_group == g]["noninferior"].any()) for g in q.band_group.unique()}))
        out[lit] = keep
    return out, pd.DataFrame(rows)


def step3(W, scenes, methods_by_lit, args, rng, C=None, gname=""):
    C = C or {}
    rows, rank_rows = [], []
    ln_up = math.log(1 + args.margin)
    for lit, Wl in W.items():
        for m in methods_by_lit.get(lname(lit), METHOD_ORDER):
            v1, vhi = getw(Wl, (m, args.lo_rate, "none", 0)), getw(Wl, (m, args.hi_rate, "none", 0))
            if v1 is None:
                continue
            gap = (v1 - vhi) if vhi is not None else None
            gap_pct = 100 * (math.exp(gap.reindex(scenes).mean()) - 1) if gap is not None else np.nan
            for vm in VM_ORDER:
                for cnt in args.vs_counts:
                    vs = getw(Wl, (m, args.lo_rate, vm, cnt))
                    if vs is None:
                        continue
                    cvs, clo, chi = (m, args.lo_rate, vm, cnt), (m, args.lo_rate, "none", 0), (m, args.hi_rate, "none", 0)
                    s1 = contrast(vs, v1, scenes, C.get(lit), cvs, clo, args, rng)
                    row = dict(band_group=gname, lighting=lname(lit), method=m, vm=vm, cnt=cnt, n=s1["n"],
                               pct_vs_lo=s1["pct"], lo_ci_lo=s1["ci_lo"], lo_ci_hi=s1["ci_hi"], lo_wins=s1["wins"],
                               lo_losses=s1["losses"], lo_sign_p=s1["sign_p"], lo_p_t=s1["p_t"], lo_verdict=s1["verdict"],
                               lo_lower_bound=s1["lower_bound"], lo_cens_scenes=s1["cens_scenes"], anchor_gap_pct=gap_pct)
                    if vhi is not None:
                        sh = contrast(vs, vhi, scenes, C.get(lit), cvs, chi, args, rng)
                        row.update(pct_vs_hi=sh["pct"], hi_ci_lo=sh["ci_lo"], hi_ci_hi=sh["ci_hi"], hi_p_t=sh["p_t"],
                                   hi_verdict=sh["verdict"], noninferior_to_hi=sh["noninferior"],
                                   hi_lower_bound=sh["lower_bound"], hi_cens_scenes=sh["cens_scenes"])
                        g_ = gap.reindex(scenes)
                        gc = ((v1 - vs).reindex(scenes) / g_)[g_ > ln_up].dropna()
                        row.update(n_gap_scenes=int(len(gc)),
                                   gap_closure_median=float(gc.median()) if len(gc) else np.nan,
                                   gap_closure_mean=float(gc.mean()) if len(gc) else np.nan)
                    rows.append(row)
            for cnt in args.vs_counts:
                cols = {vm: getw(Wl, (m, args.lo_rate, vm, cnt)) for vm in VM_ORDER}
                cols = {k: v.reindex(scenes) for k, v in cols.items() if v is not None}
                if len(cols) < 2:
                    continue
                M = pd.DataFrame(cols).dropna()
                if len(M) < args.min_n:
                    continue
                rk = M.rank(axis=1).mean()
                best = M.mean().idxmin()
                for vm in M.columns:
                    rank_rows.append(dict(band_group=gname, lighting=lname(lit), method=m, cnt=cnt, vm=vm, n=len(M),
                                          mean_rank=float(rk[vm]), best_type=(vm == best),
                                          pct_vs_best=100 * (math.exp(M[vm].mean() - M[best].mean()) - 1)))
    return pd.DataFrame(rows), pd.DataFrame(rank_rows)


def projection_of(scene, args):
    return "ortho" if scene in args.ortho_scenes else "persp"


def translation(P, info, val, args, rng):
    """non-primary motions per projection: gate (coarse group) + descriptive method contrasts (all groups)."""
    motions = sorted(set(P.index.get_level_values("motion")) - set(args.motions))
    if not motions:
        return pd.DataFrame(), pd.DataFrame()
    gate_rows, rows = [], []
    for gname in info["groups"]:
        E = group_endpoint(P, info, gname)
        for mo in motions:
            W = wide(E, args.stride, [mo])
            for lit, Wl in W.items():
                for proj in ("ortho", "persp"):
                    sc = [s for s in Wl.index if projection_of(s, args) == proj]
                    if not sc:
                        continue
                    kind = "exploratory" if proj == "ortho" else "secondary"
                    if gname == args.gate_group:
                        a, b = getw(Wl, ("lin", args.lo_rate, "none", 0)), getw(Wl, ("lin", args.hi_rate, "none", 0))
                        if a is not None and b is not None:
                            ratio = np.exp(a - b).reindex(sc).dropna()
                            v = val[(val.motion == mo) & (val.lit == lit) & (val.stride == args.stride) & val.scene.isin(sc)]
                            n = len(ratio)
                            med = float(ratio.median()) if n else np.nan
                            share = float((ratio > args.gate_scene_ratio).mean()) if n else np.nan
                            gate_rows.append(dict(motion=mo, lighting=lname(lit), projection=proj, analysis=kind, n_scenes=n,
                                                  median_ratio=med, share_scenes_above=share,
                                                  windows_dropped_frac=float(v.n_windows_dropped.sum() / max(v.n_windows.sum(), 1)),
                                                  informative=bool(n >= args.gate_min_n and med >= args.gate_min_ratio
                                                                   and share >= args.gate_scene_share),
                                                  per_scene="; ".join(f"{s}:{r:.2f}" for s, r in ratio.items())))
                    t = step2({lit: Wl}, sc, args, rng, None, gname)
                    if not t.empty:
                        t.insert(0, "projection", proj)
                        t.insert(0, "motion", mo)
                        t.insert(0, "analysis", kind)
                        rows.append(t)
    return pd.DataFrame(gate_rows), (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame())


def verdict_sensitivity(Wg, Cg_by_frac, scenes, keep, args, label, values, rng):
    """re-run steps 2 and 3 for several margins or ceiling factors; returns (counts, changed comparisons)."""
    recs = []
    for val_ in values:
        a = argparse.Namespace(**{**vars(args), "boot": 0})
        if label == "margin":
            a.margin = val_
            Cg = Cg_by_frac[args.ceil_frac]
        else:
            Cg = Cg_by_frac[val_]
        for gname, W in Wg.items():
            t2 = step2(W, scenes, a, rng, Cg[gname], gname)
            t3, _ = step3(W, scenes, keep, a, rng, Cg[gname], gname)
            for _, r in t2.iterrows():
                recs.append(dict(step="2", band_group=gname, lighting=r.lighting, comparison=f"{r.method}@{r.rate} vs lin@{r.rate}",
                                 value=val_, verdict=r.verdict))
            for _, r in t3.iterrows():
                c = f"{r.method}+{r.vm}x{r.cnt}"
                recs.append(dict(step="3 lo", band_group=gname, lighting=r.lighting, comparison=f"{c} vs {r.method}@{args.lo_rate}",
                                 value=val_, verdict=r.lo_verdict))
                if "hi_verdict" in t3.columns and isinstance(r.get("hi_verdict"), str):
                    recs.append(dict(step="3 hi", band_group=gname, lighting=r.lighting, comparison=f"{c} vs {r.method}@{args.hi_rate}",
                                     value=val_, verdict=r.hi_verdict))
    R = pd.DataFrame(recs)
    if R.empty:
        return R, R
    counts = R.groupby(["step", "band_group", "lighting", "value", "verdict"]).size().rename("n").reset_index()
    piv = R.pivot_table(index=["step", "band_group", "lighting", "comparison"], columns="value", values="verdict", aggfunc="first")
    piv.columns = [f"{label}_{c}" for c in piv.columns]
    changed = piv[piv.nunique(axis=1) > 1].reset_index()
    return counts, changed


def sensitivity(P, Wg, info, scenes, args, rng):
    out = {}
    vol = lambda sc: re.sub(r"\d+$", "", sc)
    mot, loo, loo_v, vol_l = [], [], [], []
    for gname in info["groups"]:
        E = group_endpoint(P, info, gname)
        for mo in args.motions:
            a = step2(wide(E, args.stride, [mo]), scenes, argparse.Namespace(**{**vars(args), "step2_rates": [args.lo_rate]}), rng, None, gname)
            if not a.empty:
                a.insert(0, "motion", mo)
                mot.append(a)
        for lit, Wl in Wg[gname].items():
            base = getw(Wl, ("lin", args.lo_rate, "none", 0))
            if base is None:
                continue
            for m in METHOD_ORDER[1:]:
                s = getw(Wl, (m, args.lo_rate, "none", 0))
                if s is None:
                    continue
                d = (s - base).reindex(scenes).dropna()
                if len(d) < args.min_n + 1:
                    continue
                full = 100 * (math.exp(d.mean()) - 1)
                l1 = {sc: 100 * (math.exp(d.drop(sc).mean()) - 1) for sc in d.index}
                loo.append(dict(band_group=gname, lighting=lname(lit), method=m, pct_all=full, loo_min=min(l1.values()),
                                loo_max=max(l1.values()), sign_flips=bool(any(np.sign(v) != np.sign(full) for v in l1.values())),
                                most_influential=max(l1, key=lambda k: abs(l1[k] - full))))
                vols = sorted({vol(x) for x in d.index})
                if len(vols) >= 3:
                    lv = {v: 100 * (math.exp(d[[x for x in d.index if vol(x) != v]].mean()) - 1) for v in vols}
                    loo_v.append(dict(band_group=gname, lighting=lname(lit), method=m, n_volumes=len(vols), pct_all=full,
                                      loo_min=min(lv.values()), loo_max=max(lv.values()),
                                      sign_flips=bool(any(np.sign(x) != np.sign(full) for x in lv.values()))))
                    dv = d.groupby([vol(x) for x in d.index]).mean()
                    st = paired_stats(dv.to_numpy(), args.margin, 3, 0, rng)
                    vol_l.append(dict(band_group=gname, lighting=lname(lit), method=m, n_volumes=st["n"], pct=st["pct"],
                                      ci_lo=st["ci_lo"], ci_hi=st["ci_hi"], wins=st["wins"], losses=st["losses"], verdict=st["verdict"]))
    out["sens_motion"] = pd.concat(mot) if mot else pd.DataFrame()
    out["sens_leave_one_scene_out"] = pd.DataFrame(loo)
    out["sens_leave_one_volume_out"] = pd.DataFrame(loo_v)
    out["sens_volume_level"] = pd.DataFrame(vol_l)
    # per-band profile, all bands (descriptive)
    e = P.reset_index()
    e = e[(e.stride == args.stride) & e.motion.isin(args.motions)]
    VB = e.groupby(["scene", "lit"] + CFG)[info["Lc"]].mean()
    rows = []
    for lit in (False, True):
        for m in METHOD_ORDER[1:]:
            try:
                A = VB.xs((lit,) + (m, args.lo_rate, "none", 0), level=["lit"] + CFG)
                B = VB.xs((lit,) + ("lin", args.lo_rate, "none", 0), level=["lit"] + CFG)
            except KeyError:
                continue
            D = (A - B).reindex(scenes)
            for k, c in enumerate(info["Lc"]):
                st = paired_stats(D[c].to_numpy(), args.margin, args.min_n, 0, rng)
                grp = next((g for g, b in info["groups"].items() if k in b), "not used")
                rows.append(dict(lighting=lname(lit), method=m, band=k, wavelength_px=info["lam"][k], band_group=grp, n=st["n"],
                                 pct=st["pct"], ci_lo=st["ci_lo"], ci_hi=st["ci_hi"], wins=st["wins"], losses=st["losses"]))
    out["sens_band_profile"] = pd.DataFrame(rows)
    # stride (only if present)
    strides = sorted(set(P.index.get_level_values("stride")))
    rows = []
    if len(strides) > 1:
        for gname in info["groups"]:
            E = group_endpoint(P, info, gname)
            for s in strides:
                a = step2(wide(E, s, args.motions), scenes, argparse.Namespace(**{**vars(args), "step2_rates": [args.lo_rate]}), rng, None, gname)
                if not a.empty:
                    a.insert(0, "stride", s)
                    rows.append(a)
    out["sens_stride"] = pd.concat(rows) if rows else pd.DataFrame()
    return out


# ----------------------------------------------------------------------------------------------------------------- PSNR (optional)
def load_psnr(path, level):
    p = pd.read_csv(path)
    if "level" in p.columns and level is not None:
        p = p[p["level"] == level]
    p = normalize(p.assign(trans_type="x", trans_axis="x", stride=1))
    return p[["scene", "lit"] + CFG + ["psnr_db"]]


def step4(Elong, psnr, gname):
    J = Elong.merge(psnr, on=["scene", "lit"] + CFG, how="inner")
    if J.empty:
        return pd.DataFrame()
    rows = []
    for (lit, sc), g in J.groupby(["lit", "scene"]):
        if len(g) >= 6:
            rows.append(dict(band_group=gname, lighting=lname(lit), scene=sc, n_configs=len(g),
                             spearman_theta_vs_psnr=float(g["E"].rank().corr(g["psnr_db"].rank()))))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------- plots
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MCOL = {m: CAT[i] for i, m in enumerate(METHOD_ORDER)}
MMARK = dict(zip(METHOD_ORDER, "osD^vP"))
VCOL = {v: CAT[i] for i, v in enumerate(VM_ORDER)}
VMARK = dict(zip(VM_ORDER, "^sDv"))


def plots(ctx, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.facecolor": "white",
                         "axes.facecolor": "white", "savefig.dpi": 200, "lines.linewidth": 1.6})
    div = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#ec4647"])
    div.set_bad("#f7f7f7")
    args = ctx["args"]
    d = float(args.margin) * 100
    for gname, W in ctx["Wg"].items():
        lits = [l for l in (False, True) if l in W]
        # heat maps
        for r in args.heat_rates:
            fig, axes = plt.subplots(1, len(lits), figsize=(4.4 * len(lits) + 1.6, 4.4), squeeze=False, layout="constrained")
            any_ = False
            for ax, lit in zip(axes[0], lits):
                Wl = W[lit]
                base = getw(Wl, ("lin", r, "none", 0))
                ms = [m for m in METHOD_ORDER[1:] if getw(Wl, (m, r, "none", 0)) is not None]
                if base is None or not ms:
                    ax.set_visible(False)
                    continue
                M = pd.DataFrame({m: 100 * (np.exp(getw(Wl, (m, r, "none", 0)) - base) - 1) for m in ms})
                vlim = float(np.clip(np.nanmax(np.abs(M.to_numpy())), 20, 60))
                im = ax.imshow(np.ma.masked_invalid(M.to_numpy()), cmap=div, norm=TwoSlopeNorm(0, -vlim, vlim), aspect="auto")
                ax.set_xticks(range(len(ms)), ms, rotation=30, ha="right")
                ax.set_yticks(range(len(M)), M.index)
                ax.grid(False)
                for i in range(M.shape[0]):
                    for j in range(M.shape[1]):
                        v = M.iat[i, j]
                        if np.isfinite(v):
                            ax.text(j, i, "0" if round(v) == 0 else f"{v:+.0f}", ha="center", va="center", fontsize=8,
                                    color="white" if abs(v) > 0.6 * vlim else INK)
                ax.set_title(lname(lit), loc="left", fontsize=10)
                any_ = True
            if any_:
                fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="theta vs lin (%), blue = more stable")
                fig.suptitle(f"Method vs lin at true-sample rate {r} - {gname} bands", x=0.02, ha="left", fontsize=11)
                fig.savefig(out / f"fig_heatmap_vs_lin_rate{r}_{gname}.png", bbox_inches="tight")
            plt.close(fig)
        # forest step 2
        t2 = ctx["t2"]
        t2 = t2[(t2.band_group == gname) & t2.ci_lo.notna()] if not t2.empty else t2
        if not t2.empty:
            fig, axes = plt.subplots(1, len(lits), figsize=(4.6 * len(lits), 0.33 * len(t2) / max(len(lits), 1) + 1.8), sharex=True, squeeze=False)
            for ax, lit in zip(axes[0], lits):
                s = t2[t2.lighting == lname(lit)].sort_values(["rate", "method"], key=lambda c: c.map({m: i for i, m in enumerate(METHOD_ORDER)}) if c.name == "method" else c)
                y = np.arange(len(s))[::-1]
                ax.axvspan(-d, d, color="#efefef", zorder=0)
                ax.axvline(0, color=INK2, lw=0.8)
                for yi, (_, rr) in zip(y, s.iterrows()):
                    ax.plot([rr.ci_lo, rr.ci_hi], [yi, yi], color=MCOL[rr.method], lw=1.6)
                    ax.plot(rr.pct, yi, MMARK[rr.method], color=MCOL[rr.method], ms=6, mec="white", mew=0.8)
                ax.set_yticks(y, [f"{rr.method} @{rr.rate}" for _, rr in s.iterrows()])
                ax.set_title(lname(lit), loc="left", fontsize=10)
                ax.set_xlabel(f"change of theta vs lin at same rate (%), {gname} bands, simultaneous CI")
            fig.savefig(out / f"fig_step2_forest_{gname}.png", bbox_inches="tight")
            plt.close(fig)
        # VS curves
        t3 = ctx["t3"]
        t3 = t3[t3.band_group == gname] if not t3.empty else t3
        if not t3.empty:
            methods = [m for m in METHOD_ORDER if m in set(t3.method)]
            fig, axes = plt.subplots(len(methods), len(lits), figsize=(4.4 * len(lits), 2.5 * len(methods)), squeeze=False, sharex=True)
            for i, m in enumerate(methods):
                for j, lit in enumerate(lits):
                    ax = axes[i][j]
                    s = t3[(t3.method == m) & (t3.lighting == lname(lit))]
                    if s.empty:
                        ax.set_visible(False)
                        continue
                    cnts = sorted(s.cnt.unique())
                    xs = {c: k for k, c in enumerate(cnts)}
                    ax.axhline(0, color=INK2, lw=0.8)
                    gap = s.anchor_gap_pct.dropna()
                    if len(gap):
                        yv = -100 * (1 - 1 / (1 + gap.iloc[0] / 100))
                        ax.axhline(yv, color=INK2, lw=0.8, ls="--")
                        ax.text(-0.1, yv, f"{m}@{args.hi_rate}", va="bottom", ha="left", fontsize=7, color=INK2)
                    for vm in VM_ORDER:
                        q = s[s.vm == vm].sort_values("cnt")
                        if q.empty:
                            continue
                        x = [xs[c] for c in q.cnt]
                        ax.plot(x, q.pct_vs_lo, VMARK[vm] + "-", color=VCOL[vm], ms=5, mec="white", mew=0.6, label=vm)
                        if q.lo_ci_lo.notna().all():
                            ax.fill_between(x, q.lo_ci_lo, q.lo_ci_hi, color=VCOL[vm], alpha=0.12, lw=0)
                    ax.set_xticks(range(len(cnts)), cnts)
                    ax.set_title(f"{m} - {lname(lit)} - {gname}", loc="left", fontsize=9)
                    if i == len(methods) - 1:
                        ax.set_xlabel("virtual samples")
                    if j == 0:
                        ax.set_ylabel(f"theta vs {m}@{args.lo_rate} (%)")
            h, l = axes[0][0].get_legend_handles_labels()
            fig.legend(h, l, loc="upper right", ncol=4, frameon=False, bbox_to_anchor=(1, 1.0))
            fig.savefig(out / f"fig_step3_vs_curves_{gname}.png", bbox_inches="tight")
            plt.close(fig)
    # band profile (all bands)
    prof = ctx["sens"].get("sens_band_profile", pd.DataFrame())
    if not prof.empty:
        lits = sorted(prof.lighting.unique(), reverse=True)
        fig, axes = plt.subplots(1, len(lits), figsize=(4.6 * len(lits), 3.4), sharey=True, squeeze=False)
        for ax, lit in zip(axes[0], lits):
            ax.axhline(0, color=INK2, lw=0.8)
            for gname, b in ctx["info"]["groups"].items():
                lam = ctx["info"]["lam"][b]
                ax.axvspan(lam.min() * 0.92, lam.max() * 1.08, color="#efefef", zorder=0)
            for m in METHOD_ORDER[1:]:
                q = prof[(prof.method == m) & (prof.lighting == lit)]
                if q.empty:
                    continue
                ax.plot(q.wavelength_px, q.pct, MMARK[m] + "-", color=MCOL[m], ms=4.5, mec="white", mew=0.5, label=m)
            ax.set_xscale("log")
            ax.set_xlabel("band peak wavelength (px); shaded = fine / mid / coarse")
            ax.set_title(lit, loc="left", fontsize=10)
        axes[0][0].set_ylabel(f"theta vs lin@{args.lo_rate} (%)")
        axes[0][-1].legend(frameon=False, fontsize=8, ncol=2)
        fig.savefig(out / "fig_band_profile.png", bbox_inches="tight")
        plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------- report
def md(df: pd.DataFrame, cols, fmt=None) -> str:
    if df is None or df.empty:
        return "_no data_\n"
    fmt = fmt or {}
    cols = [c for c in cols if c in df.columns]
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    body = ""
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else (fmt.get(c, "{:.1f}").format(v)))
            else:
                cells.append(str(v))
        body += "| " + " | ".join(cells) + " |\n"
    return head + body


def write_report(ctx, out):
    a, info = ctx["args"], ctx["info"]
    grp = "; ".join(f"{g}: bands {b} ({info['lam'][b].min():.1f}-{info['lam'][b].max():.1f} px)" for g, b in info["groups"].items())
    s = ["# BLTI main experiment - analysis report\n",
         f"Endpoints (one per band group): {grp}. Stride {a.stride}, primary motions {', '.join(a.motions)}; "
         f"inference unit = scene (unlit n = {len(ctx['scenes'].get(False, []))}, lit n = {len(ctx['scenes'].get(True, []))}). "
         f"Margin {100 * a.margin:.0f} %. CI = simultaneous t-interval over the {len(info['groups'])} band groups "
         f"({100 * (2 * a.ci_q - 1):.1f} %) on log ratios; sign test exact; Holm over methods (sign test) and over band groups (t-test).\n"]
    s.append("## 0 Exclusions and validity\n")
    ex = ctx["excl"]
    if not ex.empty:
        s.append(f"Scene exclusion (median hard-edge weight share >= {a.max_hardedge}):\n")
        s.append(md(ex.assign(lighting=ex.lit.map(lname)), ["scene", "lighting", "hardedge_wmass_median", "excluded"],
                    {"hardedge_wmass_median": "{:.3f}"}))
    v = ctx["val"]
    s.append(f"\n{len(v)} (scene, lighting, motion, stride) cells; {int((v.n_windows_dropped > 0).sum())} with dropped windows.\n")
    bad = v[v.n_windows_dropped > 0]
    if len(bad):
        s.append(md(bad.head(30), ["scene", "lit", "motion", "n_windows", "n_windows_dropped"]))
    s.append("\n## Ceiling\n")
    ce = ctx["ceil"]
    s.append(f"A configuration is censored in a band group when >= {100 * a.ceil_share:.0f} % of its cells have theta >= "
             f"{a.ceil_frac} x sqrt(3) = {a.ceil_frac * SQ3:.2f}.\n")
    s.append(md(ce.groupby(["band_group", "lighting"]).censored.agg(["sum", "count"]).reset_index(), ["band_group", "lighting", "sum", "count"]))
    s.append("\n## 1 Control contrast lin@1 / lin@15\n")
    ctl = ctx["ctl"]
    if not ctl.empty:
        s.append(md(ctl.groupby(["band_group", "lighting"]).control_ratio.agg(["median", "min", "max"]).reset_index(),
                    ["band_group", "lighting", "median", "min", "max"], {"median": "{:.2f}", "min": "{:.2f}", "max": "{:.2f}"}))
    s.append("\n## 2 True-sampling methods vs lin (same rate)\n")
    t2 = ctx["t2"]
    cols = ["band_group", "rate", "method", "n", "pct", "ci_lo", "ci_hi", "wins", "losses", "p_t_holm_groups", "verdict",
            "n_cens_var", "n_cens_base", "confirmatory"]
    for lit in ("unlit", "lit"):
        q = t2[t2.lighting == lit] if not t2.empty else t2
        if q.empty:
            continue
        s.append(f"### {lit}\n")
        s.append(md(q, cols, {"p_t_holm_groups": "{:.3f}"}))
    s.append("\n### Retention for step 3 (non-inferior to lin in all band groups)\n")
    rc = ctx["ret_cmp"]
    s.append(md(rc, ["lighting"] + [c for c in rc.columns if c.startswith("rate_")] + ["same"]) if not rc.empty else "_no data_\n")
    s.append(f"\nUsed for step 3: {ctx['ret_note']}\n")
    s.append("\n## 2b Rate effect (same method)\n")
    s.append(md(ctx["t2b"], ["band_group", "lighting", "method", "rate", "n", "pct", "ci_lo", "ci_hi", "wins", "losses", "verdict"]))
    s.append("\n## 3 Virtual sampling\n")
    t3 = ctx["t3"]
    for lit in ("unlit", "lit"):
        q = t3[t3.lighting == lit] if not t3.empty else t3
        if q.empty:
            continue
        s.append(f"### {lit}\n")
        s.append(md(q, ["band_group", "method", "vm", "cnt", "n", "pct_vs_lo", "lo_ci_lo", "lo_ci_hi", "lo_verdict", "lo_lower_bound",
                        "pct_vs_hi", "hi_verdict", "anchor_gap_pct", "gap_closure_median", "n_gap_scenes"], {"gap_closure_median": "{:.2f}"}))
    s.append("\n## Translation (per projection; orthographic = exploratory, perspective = secondary; descriptive with <= 4 scenes)\n")
    s.append(md(ctx["gate"], ["motion", "lighting", "projection", "analysis", "n_scenes", "median_ratio", "share_scenes_above", "informative"],
                {"median_ratio": "{:.2f}", "share_scenes_above": "{:.2f}"}))
    s.append("\n## Sensitivity: margin and ceiling factor (verdicts that change)\n")
    for k in ("margin", "ceiling"):
        ch = ctx["sens_verdict"][k][1]
        s.append(f"### {k}: {0 if ch is None or ch.empty else len(ch)} comparisons change\n")
        if ch is not None and not ch.empty:
            s.append(md(ch.head(40), list(ch.columns)))
    s.append("\n## Sensitivity: leave one scene out\n")
    s.append(md(ctx["sens"]["sens_leave_one_scene_out"], ["band_group", "lighting", "method", "pct_all", "loo_min", "loo_max", "sign_flips", "most_influential"]))
    (out / "report.md").write_text("\n".join(s), encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------------- main
def run(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    df = normalize(read_tables(args.blti))
    P, val, info, excl = build_tables(df, args)
    groups = info["groups"]
    args.ci_q = 1 - args.alpha / (2 * (len(groups) if not args.no_group_adjust else 1))
    val.to_csv(out / "step0_validity.csv", index=False)
    if not excl.empty:
        excl.assign(lighting=excl.lit.map(lname)).drop(columns="lit").to_csv(out / "step0_scene_exclusion.csv", index=False, float_format="%.4f")

    Wg = {g: wide(group_endpoint(P, info, g), args.stride, args.motions) for g in groups}
    if not any(Wg.values()):
        raise SystemExit("no complete (scene, config) data for the primary motions / stride; see step0_validity.csv")
    scenes_lit = {}
    for W in Wg.values():
        for lit, Wl in W.items():
            scenes_lit.setdefault(lit, set()).update(Wl.index)
    scenes = sorted(set().union(*scenes_lit.values()))

    # censoring per group and ceiling factor
    Cg_by_frac, ceil_tabs = {}, []
    for f in info["fracs"]:
        Cg_by_frac[f] = {}
        for g in groups:
            tab, C = censor_tables(P, args.stride, args.motions, g, f, args.ceil_share)
            Cg_by_frac[f][g] = C
            if f == args.ceil_frac:
                ceil_tabs.append(tab.assign(band_group=g))
    ceil = pd.concat(ceil_tabs, ignore_index=True)
    ceil["lighting"] = ceil["lit"].map(lname)
    ceil["config"] = [cfg_label(*x) for x in ceil[CFG].itertuples(index=False)]
    ceil.drop(columns="lit").to_csv(out / "ceiling_by_config.csv", index=False, float_format="%.4f")
    Cg = Cg_by_frac[args.ceil_frac]

    ctl, agr, t2, t2b = [], [], [], []
    for g, W in Wg.items():
        c, a_ = step1(W, args, g)
        ctl.append(c)
        agr.append(a_)
        t2.append(step2(W, scenes, args, rng, Cg[g], g))
        t2b.append(step2b(W, scenes, args, rng, Cg[g], g))
    ctl, agr = pd.concat(ctl, ignore_index=True), pd.concat(agr, ignore_index=True)
    t2, t2b = pd.concat(t2, ignore_index=True), pd.concat(t2b, ignore_index=True)
    t2 = holm_over_groups(t2, ["lighting", "rate", "method"])
    t2b = holm_over_groups(t2b, ["lighting", "method", "rate"])
    ctl.to_csv(out / "step1_control_contrast.csv", index=False, float_format="%.4f")
    if not agr.empty:
        agr.to_csv(out / "step1_scene_agreement.csv", index=False, float_format="%.3f")

    # retention at every rate in --retention-rates; the first one is used if all agree
    keeps, ret_rows = {}, []
    for r in args.retention_rates:
        k, tab = retained(t2, r, args)
        keeps[r] = k
        ret_rows.append(tab)
    ret_detail = pd.concat(ret_rows, ignore_index=True) if ret_rows else pd.DataFrame()
    rc = []
    for lit in ("unlit", "lit"):
        sets = {r: keeps[r].get(lit) for r in args.retention_rates}
        if all(v is None for v in sets.values()):
            continue
        row = dict(lighting=lit, **{f"rate_{r}": ",".join(v or []) for r, v in sets.items()})
        row["same"] = len({tuple(v or []) for v in sets.values()}) == 1
        rc.append(row)
    ret_cmp = pd.DataFrame(rc)
    primary_r = args.retention_rates[0]
    if ret_cmp.empty:
        keep = {lit: list(METHOD_ORDER) for lit in ("unlit", "lit")}
        ret_note = "no step-2 comparisons in the data: all methods kept for step 3"
    elif ret_cmp["same"].all():
        keep = keeps[primary_r]
        ret_note = f"retained sets agree for rates {args.retention_rates}: rate {primary_r} used"
    else:
        keep = {lit: [m for m in METHOD_ORDER if any(m in (keeps[r].get(lit) or []) for r in args.retention_rates)]
                for lit in ("unlit", "lit")}
        ret_note = (f"retained sets DIFFER between rates {args.retention_rates}: step 3 is run on the union, "
                    f"columns retained_r<rate> mark the methods; analyse the difference before choosing")
    print(ret_note)
    t3, rank = [], []
    for g, W in Wg.items():
        a_, b_ = step3(W, scenes, keep, args, rng, Cg[g], g)
        t3.append(a_)
        rank.append(b_)
    t3, rank = pd.concat(t3, ignore_index=True), pd.concat(rank, ignore_index=True)
    if not t3.empty:
        for r in args.retention_rates:
            t3[f"retained_r{r}"] = [m in (keeps[r].get(l) or []) for m, l in zip(t3.method, t3.lighting)]
        t3 = holm_over_groups(t3, ["lighting", "method", "vm", "cnt"], "lo_p_t", "lo_p_t_holm_groups")
        if "hi_p_t" in t3.columns:
            t3 = holm_over_groups(t3, ["lighting", "method", "vm", "cnt"], "hi_p_t", "hi_p_t_holm_groups")

    gate_t, trans_t = translation(P, info, val, args, rng)
    sens = sensitivity(P, Wg, info, scenes, args, rng)
    sv = {"margin": verdict_sensitivity(Wg, Cg_by_frac, scenes, keep, args, "margin", args.margin_sens, rng),
          "ceiling": verdict_sensitivity(Wg, Cg_by_frac, scenes, keep, args, "ceil_frac", args.ceil_sens, rng)}

    for name, t in (("step2_true_vs_lin", t2), ("step2b_rate_effect", t2b), ("step2_retention", ret_detail),
                    ("step2_retention_comparison", ret_cmp), ("step3_vs", t3), ("step3_vs_type_ranking", rank),
                    ("translation_gate", gate_t), ("translation_by_projection", trans_t),
                    ("sens_margin_counts", sv["margin"][0]), ("sens_margin_changes", sv["margin"][1]),
                    ("sens_ceiling_counts", sv["ceiling"][0]), ("sens_ceiling_changes", sv["ceiling"][1]), *sens.items()):
        if t is not None and not t.empty:
            t.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
    (out / "retained_methods.json").write_text(json.dumps(dict(used=keep, by_rate={str(r): k for r, k in keeps.items()}, note=ret_note), indent=1))
    (out / "run_config.json").write_text(json.dumps({**{k: (v if not isinstance(v, Path) else str(v)) for k, v in vars(args).items()},
                                                      "sigma0": info["sigma0"], "band_wavelength_px": info["lam"].round(3).tolist(),
                                                      "band_groups": info["groups"]}, indent=1, default=str))
    if args.psnr:
        ps = load_psnr(args.psnr, args.level)
        r4 = [step4(long_values(group_endpoint(P, info, g), args.stride, args.motions), ps, g) for g in groups]
        r4 = pd.concat(r4, ignore_index=True)
        if not r4.empty:
            r4.to_csv(out / "step4_metric_agreement.csv", index=False, float_format="%.3f")
    ctx = dict(args=args, info=info, Wg=Wg, scenes={l: sorted(s) for l, s in scenes_lit.items()}, val=val, excl=excl, ceil=ceil,
               ctl=ctl, t2=t2, t2b=t2b, t3=t3, ret_cmp=ret_cmp, ret_note=ret_note, gate=gate_t, sens=sens, sens_verdict=sv)
    if not args.no_plots:
        plots(ctx, out)
    write_report(ctx, out)
    print(f"\nscenes per lighting: { {lname(l): sorted(s) for l, s in scenes_lit.items()} }")
    if not t2.empty:
        q = t2[t2.rate == args.lo_rate]
        print(f"\nstep 2 at rate {args.lo_rate} (change of theta vs lin):")
        print(q[["band_group", "lighting", "method", "n", "pct", "ci_lo", "ci_hi", "wins", "losses", "verdict"]].round(2).to_string(index=False))
    print("\nretained for step 3:", keep)
    print(f"\nwrote tables, figures and report.md to {out}")
    return 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blti", nargs="+", help="blti.py output directory or files")
    ap.add_argument("--psnr", help="psnr table (optional, step 4)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--sigma0", type=float, default=None)
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--band-groups", nargs="+", default=["fine:3.5:6", "mid:7:11", "coarse:14:45"],
                    help="name:lo:hi peak-wavelength ranges in px (sigma0 0.5, K 9 -> bands 1-2 / 3-4 / 5-8)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--no-group-adjust", action="store_true", help="plain 95 %% CIs instead of simultaneous CIs over the band groups")
    ap.add_argument("--max-hardedge", type=float, default=0.03, help="exclude (scene, lighting) with median hardedge_wmass_mean >= this")
    ap.add_argument("--ceil-frac", type=float, default=0.9)
    ap.add_argument("--ceil-share", type=float, default=0.5)
    ap.add_argument("--ceil-sens", nargs="+", type=float, default=[0.8, 0.9, 1.0])
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--margin-sens", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    ap.add_argument("--motions", nargs="+", default=["rot-x", "rot-y", "rot-diag"], help="primary motions (averaged per scene)")
    ap.add_argument("--min-n", type=int, default=5, help="minimum scenes for CI / verdict")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-border", type=float, default=0.5)
    ap.add_argument("--min-edge", type=float, default=0.002)
    ap.add_argument("--min-rmss", type=float, default=1e-4)
    ap.add_argument("--step2-rates", nargs="+", type=int, default=[1, 5, 10, 15])
    ap.add_argument("--retention-rates", nargs="+", type=int, default=[10, 1],
                    help="rates at which retention is decided; the first is used when all give the same set")
    ap.add_argument("--confirm-methods", nargs="+", default=["cr", "quadBf", "cubicBf"])
    ap.add_argument("--lo-rate", type=int, default=1)
    ap.add_argument("--hi-rate", type=int, default=15, help="upper anchor (paper: references with 15x the true samples)")
    ap.add_argument("--vs-counts", nargs="+", type=int, default=[1, 3, 6, 12])
    ap.add_argument("--ortho-scenes", nargs="+", default=ORTHO_DEFAULT)
    ap.add_argument("--heat-rates", nargs="+", type=int, default=[1, 10])
    ap.add_argument("--gate-group", default="coarse")
    ap.add_argument("--gate-min-n", type=int, default=3)
    ap.add_argument("--gate-min-ratio", type=float, default=1.5)
    ap.add_argument("--gate-scene-ratio", type=float, default=1.3)
    ap.add_argument("--gate-scene-share", type=float, default=2 / 3)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------------------------------------------- selftest
def make_synthetic(root: Path, seed=7):
    rng = np.random.default_rng(seed)
    scenes = ["Head1", "Head2", "Tree1", "Tree2", "Aneurism1", "Aneurism2", "ML1", "ML2"]
    fm = dict(lin=1.0, cr=0.80, quadBf=0.92, cubicBf=0.85, quadB=1.18, cubicB=1.0)
    tf = dict(linvs=1.1, crvs=0.9, hermvs=1.0, monhermvs=0.95)
    mf = {"rot-x": 1.0, "rot-y": 1.05, "rot-diag": 0.95, "trans-x": 1.0, "trans-y": 1.0}
    K = 9
    base_b = 0.15 * 1.2 ** np.arange(K)          # all synthetic thetas stay below the ceiling (except the planted case)

    def gate_(rate, motion):
        if motion == "trans-y":
            return 1.0
        return (0.55 + 0.9 / rate ** 0.6) if motion != "trans-x" else (0.5 + 1.0 / rate ** 0.8)

    rows = []
    for scene in scenes:
        sc_eff = rng.normal(0, 0.05)
        for lit in (False, True):
            for motion in mf:
                for stride in (1,):
                    starts = list(range(0, 1000, 100))
                    cfgs = []
                    rates = (1, 5, 10, 15)
                    for m in (fm if motion.startswith("rot") else ["lin", "cr"]):
                        for r in rates:
                            cfgs.append((m, r, "n", 0, fm[m] * gate_(r, motion)))
                    if motion.startswith("rot"):
                        for m in ("lin", "cr", "quadBf", "cubicBf"):
                            g1, g15 = fm[m] * gate_(1, motion), fm[m] * gate_(15, motion)
                            for vm in tf:
                                for cnt in (1, 3, 6, 12):
                                    cfgs.append((m, 1, vm, cnt, g15 + (g1 - g15) / (1 + 1.0 * cnt) * tf[vm]))
                    for (m, r, vm, cnt, g) in cfgs:
                        for a in starts:
                            th = base_b * g * mf[motion] * math.exp(sc_eff + rng.normal(0, 0.03))
                            th = th * np.exp(rng.normal(0, 0.02, K))
                            if scene == "Aneurism1" and m == "lin" and r == 1:
                                th[1:3] = 1.75 * np.exp(rng.normal(0, 0.02, 2))    # fine bands decorrelated -> censored
                            rmss = np.full(K, 0.006)
                            if scene == "Aneurism2" and lit and motion == "rot-x":
                                rmss[3] = 1e-9
                            bm = 0.9 if (scene == "Head1" and motion == "trans-x" and a >= 500) else 0.1
                            hw = 0.08 if (scene == "ML2" and not lit) else 0.002
                            row = dict(dataset_name=scene, level=1, method=m, lighting_enabled=lit, true_samples=r,
                                       virtual_sampling_method=vm, virtual_samples=cnt, trans_type=motion.split("-")[0],
                                       trans_axis=motion.split("-")[1], sigma0=0.5, stride=stride, window_len=100,
                                       start_frame=a, n_centers=98, edge_mass_mean=0.2, edge_mass_min=0.15, border_mass_max=bm,
                                       hardedge_wmass_mean=hw)
                            for k in range(K):
                                row[f"blti_{k}"] = th[k]
                                row[f"rmsr_{k}"] = th[k] * rmss[k]
                                row[f"rmss_{k}"] = rmss[k]
                            rows.append(row)
    d = pd.DataFrame(rows)
    (root / "blti").mkdir(parents=True, exist_ok=True)
    d.to_parquet(root / "blti" / "part-00000.parquet")


def selftest() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        make_synthetic(root)
        a = parse_args(["--blti", str(root / "blti"), "--out", str(root / "res"), "--boot", "500"])
        run(a)
        res = root / "res"
        t2 = pd.read_csv(res / "step2_true_vs_lin.csv")
        t2b = pd.read_csv(res / "step2b_rate_effect.csv")
        t3 = pd.read_csv(res / "step3_vs.csv")
        val = pd.read_csv(res / "step0_validity.csv")
        ex = pd.read_csv(res / "step0_scene_exclusion.csv")
        rc = pd.read_csv(res / "step2_retention_comparison.csv")
        gt = pd.read_csv(res / "translation_gate.csv")
        ce = pd.read_csv(res / "ceiling_by_config.csv")
        keep = json.load(open(res / "retained_methods.json"))
        q = t2[t2.rate == 1].set_index(["band_group", "lighting", "method"])
        chk = []
        chk.append(("ML2-unlit excluded, ML2-lit kept", set(ex[ex.excluded].apply(lambda r: (r.scene, r.lighting), axis=1)) == {("ML2", "unlit")}))
        chk.append(("unlit n = 7, lit n = 8 (coarse)", int(q.loc[("coarse", "unlit", "cr"), "n"]) == 7 and int(q.loc[("coarse", "lit", "cr"), "n"]) == 8))
        chk.append(("three band groups in step 2", set(t2.band_group) == {"fine", "mid", "coarse"}))
        for lit in ("unlit", "lit"):
            chk.append(("cr@1 better>margin coarse " + lit, q.loc[("coarse", lit, "cr"), "verdict"] == "better>margin"))
            chk.append(("cr@1 pct ~ -20 coarse " + lit, abs(q.loc[("coarse", lit, "cr"), "pct"] + 20) < 3))
            chk.append(("quadB@1 worse>margin coarse " + lit, q.loc[("coarse", lit, "quadB"), "verdict"] == "worse>margin"))
            chk.append(("cubicB@1 equivalent coarse " + lit, q.loc[("coarse", lit, "cubicB"), "verdict"] == "equivalent"))
            chk.append(("retained contains cr, not quadB " + lit, "cr" in keep["used"][lit] and "quadB" not in keep["used"][lit]))
        chk.append(("Holm over groups present", "p_t_holm_groups" in t2.columns and t2.p_t_holm_groups.notna().any()))
        chk.append(("simultaneous CI wider than 95 %", json.load(open(res / "run_config.json"))["ci_q"] > 0.99))
        chk.append(("Aneurism1 lin@1 censored in fine, not in coarse",
                    bool(ce[(ce.scene == "Aneurism1") & (ce.config == "lin@1") & (ce.band_group == "fine")].censored.all())
                    and not ce[(ce.scene == "Aneurism1") & (ce.config == "lin@1") & (ce.band_group == "coarse")].censored.any()))
        fine_cr = t2[(t2.band_group == "fine") & (t2.rate == 1) & (t2.method == "cr")]
        chk.append(("fine cr@1 vs censored lin@1 flagged lower_bound", bool(fine_cr.lower_bound.all())))
        chk.append(("step 2b: lin@15 better than lin@1", t2b[(t2b.method == "lin") & (t2b.rate == 15) & (t2b.band_group == "coarse")].verdict.str.startswith("better").all()))
        chk.append(("retention comparison rate 10 vs 1 written", len(rc) == 2 and {"rate_10", "rate_1", "same"} <= set(rc.columns)))
        s3 = t3[(t3.band_group == "coarse") & (t3.method == "cr") & (t3.vm == "crvs") & (t3.cnt == 12) & (t3.lighting == "lit")].iloc[0]
        chk.append(("crvs x12 improves on cr@1", s3.pct_vs_lo < -30 and s3.lo_verdict == "better>margin"))
        chk.append(("crvs x12 non-inferior to cr@15", bool(s3.noninferior_to_hi)))
        chk.append(("gap closure in (0.7, 1.3)", 0.7 < s3.gap_closure_median < 1.3))
        chk.append(("translation gate split by projection", set(gt.projection) == {"ortho", "persp"} and set(gt.analysis) == {"exploratory", "secondary"}))
        chk.append(("Head1 trans-x windows dropped", int(val[(val.scene == "Head1") & (val.motion == "trans-x")].n_windows_dropped.sum()) > 0))
        chk.append(("mid band mask (Aneurism2 lit rot-x 1 valid band)", int(val[(val.scene == "Aneurism2") & val.lit & (val.motion == "rot-x")].n_valid_mid.iloc[0]) == 1))
        chk.append(("margin / ceiling sensitivity written", (res / "sens_margin_counts.csv").exists() and (res / "sens_ceiling_counts.csv").exists()))
        mc = pd.read_csv(res / "sens_margin_counts.csv")
        chk.append(("margin sensitivity has 3 margins", set(np.round(mc.value, 2)) == {0.05, 0.1, 0.2}))
        vl = pd.read_csv(res / "sens_volume_level.csv")
        chk.append(("volume level (4 volumes lit)", int(vl[vl.lighting == "lit"].n_volumes.max()) == 4))
        chk.append(("figures + report", all((res / f).exists() for f in ("fig_step2_forest_coarse.png", "fig_step3_vs_curves_fine.png",
                                                                         "fig_band_profile.png", "report.md"))))
        bad = [n for n, ok in chk if not ok]
        for n, ok in chk:
            print(("PASS " if ok else "FAIL ") + n)
        import shutil
        keepdir = Path("selftest_results")
        if keepdir.exists():
            shutil.rmtree(keepdir)
        shutil.copytree(res, keepdir)
        print("selftest results copied to", keepdir.resolve())
        return 1 if bad else 0


if __name__ == "__main__":
    a = parse_args()
    if a.selftest:
        sys.exit(selftest())
    if not a.blti:
        sys.exit("--blti is required (or --selftest)")
    sys.exit(run(a))
