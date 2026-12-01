#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_main.py - main-experiment analysis for the temporal-coherence thesis (BLTI v2 output -> tables, figures, report.md)

Input : blti2.py output (parquet/csv, one row per sequence x stride x window) and, optionally, psnr_table.csv (psnr_table.py).
Unit of inference = scene (n = 8 per lighting).  Windows / strides / motions only reduce within-scene noise; they are averaged first.

Pipeline
  0 load + validity     windows are dropped for ALL configs of a (scene, lighting, motion, stride) if any config has
                        border_mass_max > --max-border or edge_mass_min < --min-edge (object leaves the frame / no edges),
                        bands with median RMS(S) < --min-rmss are masked.  Nothing is excluded because "there is no effect".
  ceiling               a band cell (one primary band of one window) is at ceiling when theta >= --ceil-frac * sqrt(3) (0.9 -> 1.56);
                        a configuration of a scene is CENSORED when >= --ceil-share (50 %) of its primary cells over the primary motions
                        are at ceiling.  A contrast with a censored side is a lower bound (flag lower_bound); "equivalent" is not
                        allowed then (-> inconclusive-censored); non-inferiority is not claimed when the variant is censored in a scene
                        where the baseline is not; both sides censored in every scene -> "saturated".
  R2 silhouette         sensitivity analysis only: a window is flagged when mean(sil_k, primary bands) >= --sil-flag (0.5) for ANY
                        configuration of that (scene, lighting, motion, stride, start); steps 2 and 3 are repeated without flagged
                        windows.  final_verdict = verdict if both agree, otherwise "silhouette-dependent".
  endpoint              E = mean over windows and primary bands (--band-range, default 5-31 px peak wavelength) of log(theta),
                        then mean over the primary motions (--motions).  Lower is better.  Reported as % change = 100*(exp(dE)-1).
  1 scenes              validity table, a-priori groups (optional --groups scene,group), control contrast lin@1 vs lin@15,
                        scene x method heat map, scene agreement (descriptive only).
  2 true methods        method@r vs lin@r, paired over scenes, for every r in --step2-rates; t-CI (n small), win count, exact sign test,
                        Holm within (lighting, rate).  Verdict uses the margin --margin (default 10 %):
                        better>d / worse>d  CI completely beyond the margin; equivalent  CI inside +-margin; better / worse  CI excludes 0;
                        inconclusive otherwise.  Retained = non-inferior to lin at --retention-rate (CI upper bound < +margin).
  3 virtual sampling    VS(method, vm, count) vs method@lo-rate (lower anchor) and vs method@hi-rate (upper anchor, non-inferiority),
                        gap closure (v_lo - v_vs)/(v_lo - v_hi) only in scenes where the anchor gap exceeds the margin,
                        VS-type ranking (exploratory).
  4 PSNR                (optional) merged at configuration level; trade-off table, Pareto set, metric agreement.
  gate                  motions in the data that are not primary (e.g. trans-x/y): control ratio lin@1/lin@15 in coarse bands ->
                        informative or not (decides whether the remaining translation configs are worth rendering).
  sensitivity           stride (only if the input holds several strides; the main run is stride 1 only), motion, leave-one-scene-out, leave-one-VOLUME-out and volume-level analysis (scenes of one volume are not
                        independent: Head1/Head2, ...), per-band profile (exploratory).

    python analyze_main.py --blti out_blti --psnr psnr_table.csv --out results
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

try:  # exact t quantile if scipy is there, otherwise a table
    from scipy import stats as _st
except Exception:  # pragma: no cover
    _st = None
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
         11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}


def tcrit(df: int) -> float:
    if _st is not None:
        return float(_st.t.ppf(0.975, df))
    return _T975.get(df, 1.96 + 2.4 / max(df, 1))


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


def paired_stats(d, delta: float, min_n: int, n_boot: int, rng) -> dict:
    """d = per-scene differences of log theta (variant - baseline); negative = variant is more stable."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    r = dict(n=n, pct=np.nan, ci_lo=np.nan, ci_hi=np.nan, boot_lo=np.nan, boot_hi=np.nan, wins=0, losses=0,
             sign_p=np.nan, verdict=f"n<{min_n}", noninferior=False)
    if n == 0:
        r["verdict"] = "no data"
        return r
    m = float(d.mean())
    r.update(pct=100 * (math.exp(m) - 1), wins=int((d < 0).sum()), losses=int((d > 0).sum()))
    if n < min_n:
        return r
    se = float(d.std(ddof=1)) / math.sqrt(n)
    t = tcrit(n - 1)
    lo, hi = m - t * se, m + t * se
    r["ci_lo"], r["ci_hi"] = 100 * (math.exp(lo) - 1), 100 * (math.exp(hi) - 1)
    bs = rng.choice(d, (n_boot, n)).mean(axis=1)
    r["boot_lo"], r["boot_hi"] = (100 * (math.exp(x) - 1) for x in np.percentile(bs, [2.5, 97.5]))
    r["sign_p"] = sign_p(r["wins"], r["losses"])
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
    """paired_stats of var - base over scenes sc, then the ceiling rule.  C = censor table of this lighting (scene x CFG, bool),
    cv / cb = config tuples of variant / baseline."""
    d = (var - base).reindex(sc)
    st = paired_stats(d, args.margin, args.min_n, args.boot, rng)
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


def cfg_label(m, r, vm, cnt) -> str:
    return f"{m}@{r}" if vm == "none" else f"{m}@{r}+{vm}x{cnt}"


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
    prim = [k for k in range(K) if args.band_range[0] <= lam[k] <= args.band_range[1]]
    if len(prim) < 2:
        raise SystemExit(f"fewer than 2 primary bands in {args.band_range} px (wavelengths {np.round(lam, 2)})")
    print(f"sigma0={sigma0}  K={K}  band wavelengths {np.round(lam, 2).tolist()}  primary bands {prim} ({np.round(lam[prim], 1).tolist()} px)")

    df = df.reset_index(drop=True)
    wkey = KEY + ["start_frame"]
    bad = (df["border_mass_max"] > args.max_border) | (df["edge_mass_min"] < args.min_edge)
    df["win_bad"] = bad.groupby([df[c] for c in wkey]).transform("any")

    # validity table (before dropping)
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
        for k in prim:
            mk[f"v{k}"] = med[:, k] >= args.min_rmss          # constant within a KEY group (median over the group)
        nvalid = mk.groupby(KEY)[[f"v{k}" for k in prim]].first().sum(axis=1)
        val["n_valid_primary_bands"] = nvalid.reindex(val.index)
    else:
        val["n_valid_primary_bands"] = len(prim)
    val["endpoint_ok"] = (val["n_valid_primary_bands"] >= args.min_bands) & (val["n_windows"] - val["n_windows_dropped"] >= 1)

    Lc = [f"L{k}" for k in range(K)]
    X = pd.concat([d[KEY + CFG].reset_index(drop=True), pd.DataFrame(L, columns=Lc)], axis=1)
    # ceiling: primary cells (valid, unmasked) at theta >= ceil_frac*sqrt(3)
    Lp = L[:, prim]
    X["ceil_n"] = (Lp >= math.log(args.ceil_frac * SQ3)).sum(axis=1)
    X["cells"] = np.isfinite(Lp).sum(axis=1)
    # R2: silhouette flag per window, max over all configurations of the window key
    sil_cols = [f"sil_{k}" for k in prim]
    if all(c in d.columns for c in sil_cols) and d[sil_cols].notna().any().any():
        sp = d[sil_cols].mean(axis=1)
        X["sil_flag"] = (sp.groupby([d[c] for c in wkey]).transform("max") >= args.sil_flag).to_numpy()
        fl = d.loc[X["sil_flag"].to_numpy()].groupby(KEY)["start_frame"].nunique()
        val["n_windows_sil_flagged"] = fl.reindex(val.index).fillna(0).astype(int)
    else:
        X["sil_flag"] = False
        val["n_windows_sil_flagged"] = np.nan
        print("[warn] no sil_* columns: R2 silhouette sensitivity skipped")

    def agg(Y):
        g = Y.groupby(KEY + CFG)
        Q = g[Lc].mean()
        Q["nwin"] = g.size()
        Q["ceil_n"], Q["cells"] = g["ceil_n"].sum(), g["cells"].sum()
        return Q

    P = agg(X)
    P_r2 = agg(X[~X["sil_flag"]]) if X["sil_flag"].any() else None
    return P, P_r2, val.reset_index(), dict(K=K, sigma0=sigma0, lam=lam, prim=prim, Lc=Lc)


def censor_tables(P: pd.DataFrame, stride: int, motions, args):
    """share of primary cells at ceiling per (scene, lit, config) over the primary motions; censored = share >= ceil_share.
    Returns (long table, {lit: scene x CFG bool pivot})."""
    e = P.reset_index()
    e = e[(e["stride"] == stride) & e["motion"].isin(motions)]
    g = e.groupby(["scene", "lit"] + CFG).agg(ceil_n=("ceil_n", "sum"), cells=("cells", "sum")).reset_index()
    g["share_at_ceiling"] = g["ceil_n"] / g["cells"].where(g["cells"] > 0)
    g["censored"] = g["share_at_ceiling"] >= args.ceil_share
    g["_c"] = g["censored"].astype(float)
    C = {lit: gl.pivot_table(index="scene", columns=CFG, values="_c", aggfunc="max") > 0.5 for lit, gl in g.groupby("lit")}
    g = g.drop(columns="_c")
    return g, C


def endpoint(P: pd.DataFrame, bands, Lc, min_bands) -> pd.Series:
    sub = P[[Lc[k] for k in bands]]
    E = sub.mean(axis=1)
    E[sub.notna().sum(axis=1) < min_bands] = np.nan
    return E.rename("E")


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
    return Wl[cfg] if cfg in Wl.columns else None


def lname(lit: bool) -> str:
    return "lit" if lit else "unlit"


# ----------------------------------------------------------------------------------------------------------------- steps
def step1(W, val, groups, args, out):
    rows = []
    for lit, Wl in W.items():
        a, b = getw(Wl, ("lin", args.lo_rate, "none", 0)), getw(Wl, ("lin", args.hi_rate, "none", 0))
        if a is None or b is None:
            continue
        for s in Wl.index:
            rows.append(dict(lighting=lname(lit), scene=s, lin_lo=math.exp(a[s]), lin_hi=math.exp(b[s]),
                             control_ratio=math.exp(a[s] - b[s]) if np.isfinite(a[s] - b[s]) else np.nan))
    ctl = pd.DataFrame(rows)
    ctl.to_csv(out / "step1_control_contrast.csv", index=False, float_format="%.4f")
    # scene agreement: correlation of the scene effect vectors (all non-lin true methods @ lo-rate vs lin@lo-rate)
    agree = []
    for lit, Wl in W.items():
        base = getw(Wl, ("lin", args.lo_rate, "none", 0))
        if base is None:
            continue
        vec = {}
        for m in METHOD_ORDER[1:]:
            for r in args.step2_rates:
                s, b = getw(Wl, (m, r, "none", 0)), getw(Wl, ("lin", r, "none", 0))
                if s is not None and b is not None:
                    vec[f"{m}@{r}"] = s - b
        if len(vec) >= 3:
            M = pd.DataFrame(vec)
            C = M.T.corr()  # scene x scene
            C.index.name = "scene"
            C.insert(0, "lighting", lname(lit))
            agree.append(C.reset_index())
    if agree:
        pd.concat(agree).to_csv(out / "step1_scene_agreement.csv", index=False, float_format="%.3f")
    return ctl


def step2(W, scenes_by_group, args, rng, C=None):
    C = C or {}
    rows = []
    for lit, Wl in W.items():
        for gname, sc in scenes_by_group.items():
            for r in args.step2_rates:
                base = getw(Wl, ("lin", r, "none", 0))
                if base is None:
                    continue
                for m in METHOD_ORDER[1:]:
                    s = getw(Wl, (m, r, "none", 0))
                    if s is None:
                        continue
                    st = contrast(s, base, sc, C.get(lit), (m, r, "none", 0), ("lin", r, "none", 0), args, rng)
                    rows.append(dict(lighting=lname(lit), group=gname, rate=r, method=m,
                                     confirmatory=bool(r == args.lo_rate and m in args.confirm_methods), **st))
    t = pd.DataFrame(rows)
    if not t.empty:
        t["holm_p"] = t.groupby(["lighting", "group", "rate"])["sign_p"].transform(lambda x: pd.Series(holm(x.to_numpy()), index=x.index))
    return t


def retained(t2, args) -> dict:
    out = {}
    for lit in ("unlit", "lit"):
        s = t2[(t2.lighting == lit) & (t2.group == "all") & (t2.rate == args.retention_rate)] if not t2.empty else t2
        if s.empty:
            continue
        if s["verdict"].str.startswith("n<").any():
            out[lit] = ["lin"] + [m for m in METHOD_ORDER[1:] if m in set(s.method)]
            print(f"[warn] {lit}: too few scenes for retention decision, keeping all methods")
        else:
            out[lit] = ["lin"] + [m for m in METHOD_ORDER[1:] if m in set(s[s.noninferior].method)]
    return out


def step3(W, scenes_by_group, keep, args, rng, C=None):
    C = C or {}
    rows, rank_rows = [], []
    ln_up = math.log(1 + args.margin)
    for lit, Wl in W.items():
        methods = keep.get(lname(lit), METHOD_ORDER)
        for gname, sc in scenes_by_group.items():
            for m in methods:
                v1, v15 = getw(Wl, (m, args.lo_rate, "none", 0)), getw(Wl, (m, args.hi_rate, "none", 0))
                if v1 is None:
                    continue
                gap = (v1 - v15) if v15 is not None else None
                gap_pct = 100 * (math.exp(gap.reindex(sc).mean()) - 1) if gap is not None else np.nan
                for vm in VM_ORDER:
                    for cnt in args.vs_counts:
                        vs = getw(Wl, (m, args.lo_rate, vm, cnt))
                        if vs is None:
                            continue
                        cvs, clo, chi = (m, args.lo_rate, vm, cnt), (m, args.lo_rate, "none", 0), (m, args.hi_rate, "none", 0)
                        s1 = contrast(vs, v1, sc, C.get(lit), cvs, clo, args, rng)
                        row = dict(lighting=lname(lit), group=gname, method=m, vm=vm, cnt=cnt, n=s1["n"],
                                   pct_vs_lo=s1["pct"], lo_ci_lo=s1["ci_lo"], lo_ci_hi=s1["ci_hi"], lo_wins=s1["wins"],
                                   lo_losses=s1["losses"], lo_sign_p=s1["sign_p"], lo_verdict=s1["verdict"],
                                   lo_lower_bound=s1["lower_bound"], lo_cens_scenes=s1["cens_scenes"], anchor_gap_pct=gap_pct)
                        if v15 is not None:
                            s15 = contrast(vs, v15, sc, C.get(lit), cvs, chi, args, rng)
                            row.update(pct_vs_hi=s15["pct"], hi_ci_lo=s15["ci_lo"], hi_ci_hi=s15["ci_hi"],
                                       hi_verdict=s15["verdict"], noninferior_to_hi=s15["noninferior"],
                                       hi_lower_bound=s15["lower_bound"], hi_cens_scenes=s15["cens_scenes"])
                            g_ = gap.reindex(sc)
                            elig = g_ > ln_up
                            gc = ((v1 - vs).reindex(sc) / g_)[elig].dropna()
                            row.update(n_gap_scenes=int(len(gc)),
                                       gap_closure_median=float(gc.median()) if len(gc) else np.nan,
                                       gap_closure_mean=float(gc.mean()) if len(gc) else np.nan)
                        rows.append(row)
                # VS-type ranking (exploratory): mean rank over scenes per count
                for cnt in args.vs_counts:
                    cols = {vm: getw(Wl, (m, args.lo_rate, vm, cnt)) for vm in VM_ORDER}
                    cols = {k: v.reindex(sc) for k, v in cols.items() if v is not None}
                    if len(cols) < 2:
                        continue
                    M = pd.DataFrame(cols).dropna()
                    if len(M) < args.min_n:
                        continue
                    rk = M.rank(axis=1).mean()
                    best = M.mean().idxmin()
                    for vm in M.columns:
                        rank_rows.append(dict(lighting=lname(lit), group=gname, method=m, cnt=cnt, vm=vm, n=len(M),
                                              mean_rank=float(rk[vm]), best_type=(vm == best),
                                              pct_vs_best=100 * (math.exp(M[vm].mean() - M[best].mean()) - 1)))
    return pd.DataFrame(rows), pd.DataFrame(rank_rows)


def gate(P, E_all, info, val, args, out):
    motions = sorted(set(E_all.index.get_level_values("motion")) - set(args.motions))
    if not motions:
        return pd.DataFrame()
    lam, K, Lc = info["lam"], info["K"], info["Lc"]
    gb = [k for k in range(K) if args.gate_range[0] <= lam[k] <= args.gate_range[1]]
    Eg = endpoint(P, gb, Lc, 1)
    rows = []
    for mo in motions:
        for stride in sorted(set(Eg.index.get_level_values("stride"))):
            if stride != args.stride:
                continue
            W = wide(Eg, stride, [mo])
            for lit, Wl in W.items():
                a, b = getw(Wl, ("lin", args.lo_rate, "none", 0)), getw(Wl, ("lin", args.hi_rate, "none", 0))
                if a is None or b is None:
                    continue
                ratio = np.exp(a - b).dropna()
                v = val[(val.motion == mo) & (val.lit == lit) & (val.stride == stride)]
                frac = float(v.n_windows_dropped.sum() / max(v.n_windows.sum(), 1))
                n = len(ratio)
                med = float(ratio.median()) if n else np.nan
                share = float((ratio > args.gate_scene_ratio).mean()) if n else np.nan
                ok = bool(n >= args.min_n and med >= args.gate_min_ratio and share >= args.gate_scene_share)
                rows.append(dict(motion=mo, lighting=lname(lit), n_scenes=n, median_ratio=med, share_scenes_above=share,
                                 windows_dropped_frac=frac, informative=ok,
                                 per_scene="; ".join(f"{s}:{r:.2f}" for s, r in ratio.items())))
    t = pd.DataFrame(rows)
    if not t.empty:
        t.to_csv(out / "gate_nonprimary_motions.csv", index=False, float_format="%.3f")
    return t


def sensitivity(P, E_all, info, scenes, args, rng, out):
    # stride
    rows = []
    strides = sorted(set(E_all.index.get_level_values("stride")))
    for s in (strides if len(strides) > 1 else []):          # main run: stride 1 only -> nothing to compare
        Ws = wide(E_all, s, args.motions)
        a = step2(Ws, {"all": scenes}, argparse.Namespace(**{**vars(args), "step2_rates": [args.lo_rate]}), rng)
        if not a.empty:
            a.insert(0, "stride", s)
            rows.append(a)
    sens_stride = pd.concat(rows) if rows else pd.DataFrame()
    # motion
    rows = []
    for mo in args.motions:
        Wm = wide(E_all, args.stride, [mo])
        a = step2(Wm, {"all": scenes}, argparse.Namespace(**{**vars(args), "step2_rates": [args.lo_rate]}), rng)
        if not a.empty:
            a.insert(0, "motion", mo)
            rows.append(a)
    sens_motion = pd.concat(rows) if rows else pd.DataFrame()
    # leave-one-scene-out
    W = wide(E_all, args.stride, args.motions)
    rows = []
    for lit, Wl in W.items():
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
            full = d.mean()
            loo = {sc: 100 * (math.exp(d.drop(sc).mean()) - 1) for sc in d.index}
            rows.append(dict(lighting=lname(lit), method=m, pct_all=100 * (math.exp(full) - 1),
                             loo_min=min(loo.values()), loo_max=max(loo.values()),
                             sign_flips=bool(any(np.sign(v) != np.sign(full) for v in loo.values())),
                             most_influential=max(loo, key=lambda k: abs(loo[k] - 100 * (math.exp(full) - 1)))))
    loo = pd.DataFrame(rows)
    # scenes of one volume share data (Head1/Head2, ...): leave out whole volumes, and analyse at volume level (n = #volumes)
    vol = lambda sc: re.sub(r"\d+$", "", sc)
    rows_v, rows_l = [], []
    for lit, Wl in W.items():
        base = getw(Wl, ("lin", args.lo_rate, "none", 0))
        if base is None:
            continue
        for m in METHOD_ORDER[1:]:
            sm_ = getw(Wl, (m, args.lo_rate, "none", 0))
            if sm_ is None:
                continue
            d = (sm_ - base).reindex(scenes).dropna()
            vols = sorted({vol(x) for x in d.index})
            if len(vols) < 3:
                continue
            full = d.mean()
            dv = d.groupby([vol(x) for x in d.index]).mean()          # one value per volume
            loo_v = {v: 100 * (math.exp(d[[x for x in d.index if vol(x) != v]].mean()) - 1) for v in vols}
            rows_v.append(dict(lighting=lname(lit), method=m, n_volumes=len(vols), pct_all=100 * (math.exp(full) - 1),
                               loo_min=min(loo_v.values()), loo_max=max(loo_v.values()),
                               sign_flips=bool(any(np.sign(x) != np.sign(full) for x in loo_v.values()))))
            st = paired_stats(dv.to_numpy(), args.margin, 3, 10, rng)       # n = number of volumes (>= 3 here)
            rows_l.append(dict(lighting=lname(lit), method=m, n_volumes=st["n"], pct=st["pct"], ci_lo=st["ci_lo"],
                               ci_hi=st["ci_hi"], wins=st["wins"], losses=st["losses"], verdict=st["verdict"]))
    loo_vol, vol_level = pd.DataFrame(rows_v), pd.DataFrame(rows_l)
    # per-band profile (exploratory): method@lo vs lin@lo, mean over primary motions
    Lc, lam = info["Lc"], info["lam"]
    e = P.reset_index()
    e = e[(e.stride == args.stride) & e.motion.isin(args.motions)]
    VB = e.groupby(["scene", "lit"] + CFG)[Lc].mean()
    rows = []
    for lit in (False, True):
        for m in METHOD_ORDER[1:]:
            try:
                A = VB.xs((lit,) + (m, args.lo_rate, "none", 0), level=["lit"] + CFG)
                B = VB.xs((lit,) + ("lin", args.lo_rate, "none", 0), level=["lit"] + CFG)
            except KeyError:
                continue
            D = (A - B).reindex(scenes)
            for k, c in enumerate(Lc):
                st = paired_stats(D[c].to_numpy(), args.margin, args.min_n, 10, rng)
                rows.append(dict(lighting=lname(lit), method=m, band=k, wavelength_px=lam[k], n=st["n"], pct=st["pct"],
                                 ci_lo=st["ci_lo"], ci_hi=st["ci_hi"], wins=st["wins"], losses=st["losses"]))
    prof = pd.DataFrame(rows)
    for name, t in (("sens_stride", sens_stride), ("sens_motion", sens_motion), ("sens_leave_one_scene_out", loo),
                    ("sens_leave_one_volume_out", loo_vol), ("sens_volume_level", vol_level), ("sens_band_profile", prof)):
        if not t.empty:
            t.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
    return sens_stride, sens_motion, loo, prof


def load_psnr(path, level):
    p = pd.read_csv(path)
    if "level" in p.columns and level is not None:
        p = p[p["level"] == level]
    p = normalize(p.assign(trans_type="x", trans_axis="x", stride=1))
    keep = ["scene", "lit"] + CFG + ["psnr_db"] + (["psnr_vs_rate_ref"] if "psnr_vs_rate_ref" in p.columns else [])
    return p[keep]


def step4(E_long, psnr, args, out):
    J = E_long.merge(psnr, on=["scene", "lit"] + CFG, how="inner")
    if J.empty:
        print("[warn] step 4: no overlap between BLTI and PSNR configurations (check naming / lighting / level)")
        return None
    J["theta"] = np.exp(J["E"])
    J.to_csv(out / "step4_joint_scene_config.csv", index=False, float_format="%.5f")
    S = J.groupby(["lit"] + CFG).agg(n_scenes=("E", "count"), theta_gm=("E", lambda x: math.exp(x.mean())),
                                      psnr_mean=("psnr_db", "mean")).reset_index()
    pareto = np.zeros(len(S), bool)
    for lit, idx in S.groupby("lit").groups.items():
        sub = S.loc[idx]
        for i, r in sub.iterrows():
            dom = ((sub.psnr_mean >= r.psnr_mean) & (sub.theta_gm <= r.theta_gm) &
                   ((sub.psnr_mean > r.psnr_mean) | (sub.theta_gm < r.theta_gm))).any()
            pareto[S.index.get_loc(i)] = not dom
    S["pareto"] = pareto
    S["lighting"] = S["lit"].map(lname)
    S["config"] = [cfg_label(*x) for x in S[CFG].itertuples(index=False)]
    S.to_csv(out / "step4_config_summary.csv", index=False, float_format="%.4f")
    # VS vs same-method lo-rate: BLTI change vs PSNR change
    rows = []
    for lit, Jl in J.groupby("lit"):
        base = Jl[(Jl.rate == args.lo_rate) & (Jl.vm == "none")].set_index(["scene", "method"])
        vs = Jl[Jl.vm != "none"]
        for (m, vm, cnt), g in vs.groupby(["method", "vm", "cnt"]):
            g = g.set_index("scene")
            b = base.xs(m, level="method").reindex(g.index)
            dE, dP = (g["E"] - b["E"]).dropna(), (g["psnr_db"] - b["psnr_db"]).dropna()
            both = pd.concat([dE.rename("dE"), dP.rename("dP")], axis=1).dropna()
            if both.empty:
                continue
            rows.append(dict(lighting=lname(lit), method=m, vm=vm, cnt=cnt, n=len(both),
                             blti_pct=100 * (math.exp(both.dE.mean()) - 1), psnr_db=both.dP.mean(),
                             both_better=int(((both.dE < 0) & (both.dP > 0)).sum()),
                             blti_only=int(((both.dE < 0) & (both.dP <= 0)).sum()),
                             psnr_only=int(((both.dE >= 0) & (both.dP > 0)).sum()),
                             neither=int(((both.dE >= 0) & (both.dP <= 0)).sum())))
    pd.DataFrame(rows).to_csv(out / "step4_vs_tradeoff.csv", index=False, float_format="%.4f")
    # metric agreement: Spearman (rank + Pearson) across configurations, per scene
    rows = []
    for (lit, sc), g in J.groupby(["lit", "scene"]):
        if len(g) >= 6:
            rows.append(dict(lighting=lname(lit), scene=sc, n_configs=len(g),
                             spearman_theta_vs_psnr=float(g["E"].rank().corr(g["psnr_db"].rank()))))
    ag = pd.DataFrame(rows)
    if not ag.empty:
        ag.to_csv(out / "step4_metric_agreement.csv", index=False, float_format="%.3f")
    return S, pd.DataFrame(rows), ag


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
    W, args = ctx["W"], ctx["args"]
    lits = [l for l in (False, True) if l in W]
    d = float(args.margin) * 100

    # 1 heat maps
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
                        ax.text(j, i, "0" if round(v) == 0 else f"{v:+.0f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > 0.6 * vlim else INK)
            ax.set_title(f"{lname(lit)}", loc="left", fontsize=10)
            any_ = True
        if any_:
            fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="theta vs lin (%), blue = more stable")
            fig.suptitle(f"Method vs lin at true-sample rate {r}", x=0.02, ha="left", fontsize=11)
            fig.savefig(out / f"fig_heatmap_vs_lin_rate{r}.png", bbox_inches="tight")
        plt.close(fig)

    # 2 forest, step 2
    t2 = ctx["t2"]
    t2 = t2[(t2.group == "all") & t2.ci_lo.notna()] if not t2.empty else t2
    if not t2.empty:
        fig, axes = plt.subplots(1, len(lits), figsize=(4.6 * len(lits), 0.33 * len(t2) / len(lits) + 1.8), sharex=True, squeeze=False)
        for ax, lit in zip(axes[0], lits):
            s = t2[t2.lighting == lname(lit)].sort_values(["rate", "method"], key=lambda c: c.map({m: i for i, m in enumerate(METHOD_ORDER)}) if c.name == "method" else c)
            y = np.arange(len(s))[::-1]
            ax.axvspan(-d, d, color="#efefef", zorder=0)
            ax.axvline(0, color=INK2, lw=0.8)
            for yi, (_, r) in zip(y, s.iterrows()):
                ax.plot([r.ci_lo, r.ci_hi], [yi, yi], color=MCOL[r.method], lw=1.6)
                ax.plot(r.pct, yi, MMARK[r.method], color=MCOL[r.method], ms=6, mec="white", mew=0.8)
            ax.set_yticks(y, [f"{r.method} @{r.rate}" for _, r in s.iterrows()])
            ax.set_title(lname(lit), loc="left", fontsize=10)
            ax.set_xlabel("change of theta vs lin at same rate (%), 95% CI over scenes")
        fig.savefig(out / "fig_step2_forest.png", bbox_inches="tight")
        plt.close(fig)

    # 3 VS curves
    t3 = ctx["t3"]
    t3 = t3[t3.group == "all"] if not t3.empty else t3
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
                    ax.axhline(-100 * (1 - 1 / (1 + gap.iloc[0] / 100)), color=INK2, lw=0.8, ls="--")
                    ax.text(-0.1, -100 * (1 - 1 / (1 + gap.iloc[0] / 100)), f"{m}@{ctx['args'].hi_rate}", va="bottom", ha="left", fontsize=7, color=INK2)
                for vm in VM_ORDER:
                    q = s[s.vm == vm].sort_values("cnt")
                    if q.empty:
                        continue
                    x = [xs[c] for c in q.cnt]
                    ax.plot(x, q.pct_vs_lo, VMARK[vm] + "-", color=VCOL[vm], ms=5, mec="white", mew=0.6, label=vm)
                    if q.lo_ci_lo.notna().all():
                        ax.fill_between(x, q.lo_ci_lo, q.lo_ci_hi, color=VCOL[vm], alpha=0.12, lw=0)
                ax.set_xticks(range(len(cnts)), cnts)
                ax.set_title(f"{m}  -  {lname(lit)}", loc="left", fontsize=9)
                if i == len(methods) - 1:
                    ax.set_xlabel("virtual samples")
                if j == 0:
                    ax.set_ylabel(f"theta vs {m}@{ctx['args'].lo_rate} (%)")
        h, l = axes[0][0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper right", ncol=4, frameon=False, bbox_to_anchor=(1, 1.0))
        fig.savefig(out / "fig_step3_vs_curves.png", bbox_inches="tight")
        plt.close(fig)

    # 4 band profile
    prof = ctx["prof"]
    if not prof.empty:
        fig, axes = plt.subplots(1, len(lits), figsize=(4.6 * len(lits), 3.4), sharey=True, squeeze=False)
        for ax, lit in zip(axes[0], lits):
            ax.axhline(0, color=INK2, lw=0.8)
            lo_, hi_ = args.band_range
            ax.axvspan(lo_, hi_, color="#efefef", zorder=0)
            for m in METHOD_ORDER[1:]:
                q = prof[(prof.method == m) & (prof.lighting == lname(lit))]
                if q.empty:
                    continue
                ax.plot(q.wavelength_px, q.pct, MMARK[m] + "-", color=MCOL[m], ms=4.5, mec="white", mew=0.5, label=m)
            ax.set_xscale("log")
            ax.set_xlabel("band peak wavelength (px)")
            ax.set_title(lname(lit), loc="left", fontsize=10)
        axes[0][0].set_ylabel(f"theta vs lin@{args.lo_rate} (%)")
        axes[0][-1].legend(frameon=False, fontsize=8, ncol=2)
        fig.savefig(out / "fig_band_profile.png", bbox_inches="tight")
        plt.close(fig)

    # 5 stride
    ss = ctx["sens_stride"]
    if not ss.empty and ss.stride.nunique() > 1:
        fig, axes = plt.subplots(1, len(lits), figsize=(4.2 * len(lits), 3.2), sharey=True, squeeze=False)
        for ax, lit in zip(axes[0], lits):
            ax.axhline(0, color=INK2, lw=0.8)
            for m in METHOD_ORDER[1:]:
                q = ss[(ss.method == m) & (ss.lighting == lname(lit))].sort_values("stride")
                if q.empty:
                    continue
                ax.plot(q.stride, q.pct, MMARK[m] + "-", color=MCOL[m], ms=5, mec="white", mew=0.5, label=m)
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted(ss.stride.unique()), [str(s) for s in sorted(ss.stride.unique())])
            ax.set_xlabel("stride (x nominal step)")
            ax.set_title(lname(lit), loc="left", fontsize=10)
        axes[0][0].set_ylabel(f"theta vs lin@{args.lo_rate} (%)")
        axes[0][-1].legend(frameon=False, fontsize=8, ncol=2)
        fig.savefig(out / "fig_stride_sensitivity.png", bbox_inches="tight")
        plt.close(fig)

    # 6 PSNR vs BLTI
    S = ctx.get("S4")
    if S is not None and len(S):
        keep = ctx["keep"]
        fig, axes = plt.subplots(1, len(lits), figsize=(5.0 * len(lits), 4.2), squeeze=False)
        for ax, lit in zip(axes[0], lits):
            s = S[S.lit == lit]
            s = s[(s.vm == "none") | s.method.isin(keep.get(lname(lit), METHOD_ORDER))]
            for _, r in s.iterrows():
                if r.vm == "none":
                    ax.plot(r.psnr_mean, r.theta_gm, MMARK[r.method], color=MCOL[r.method], ms=6, mec="white", mew=0.6)
                else:
                    ax.plot(r.psnr_mean, r.theta_gm, VMARK[r.vm], color=MCOL[r.method], ms=5, mfc="none", mew=1.1)
            pf = s[s.pareto].sort_values("psnr_mean")
            ax.plot(pf.psnr_mean, pf.theta_gm, "-", color=INK2, lw=0.8, zorder=0)
            for _, r in pf.iterrows():
                ax.annotate(r.config, (r.psnr_mean, r.theta_gm), xytext=(4, 4), textcoords="offset points", fontsize=6.5, color=INK2)
            ax.set_xlabel("PSNR (dB), mean over scenes")
            ax.set_ylabel("theta (geometric mean over scenes)")
            ax.set_title(lname(lit) + "  (filled = true sampling, hollow = virtual sampling)", loc="left", fontsize=9)
        fig.savefig(out / "fig_psnr_vs_blti.png", bbox_inches="tight")
        plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------- report
def md(df: pd.DataFrame, cols, fmt=None) -> str:
    if df is None or df.empty:
        return "_no data_\n"
    fmt = fmt or {}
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
    a = ctx["args"]
    s = [f"# BLTI main experiment - analysis report\n",
         f"Endpoint: mean log(theta) over bands with peak wavelength {a.band_range[0]}-{a.band_range[1]} px "
         f"(bands {ctx['info']['prim']}), stride {a.stride}, motions {', '.join(a.motions)}, windows averaged per scene; "
         f"inference unit = scene (n = {len(ctx['scenes'])}). Margin = {100 * a.margin:.0f} %. "
         f"CI = t-interval over scenes on log ratios; sign test exact two-sided; Holm within (lighting, rate).\n"]
    v = ctx["val"]
    bad = v[(~v.endpoint_ok) | (v.n_windows_dropped > 0)]
    s.append("## 0 Validity\n")
    s.append(f"{len(v)} (scene, lighting, motion, stride) cells; {int((~v.endpoint_ok).sum())} without a valid endpoint; "
             f"{int((v.n_windows_dropped > 0).sum())} with dropped windows (border/edge criteria).\n")
    if len(bad):
        s.append(md(bad.head(30), ["scene", "lit", "motion", "stride", "n_windows", "n_windows_dropped", "n_valid_primary_bands", "endpoint_ok"]))
    if "n_windows_sil_flagged" in v.columns and v["n_windows_sil_flagged"].notna().any():
        fl = v[v.n_windows_sil_flagged > 0]
        s.append(f"\nR2 silhouette flag (sensitivity only, threshold {a.sil_flag}): {int(fl.n_windows_sil_flagged.sum())} flagged windows in "
                 f"{len(fl)} cells.\n")
        if len(fl):
            s.append(md(fl, ["scene", "lit", "motion", "n_windows", "n_windows_sil_flagged"]))
    ce = ctx["ceil"]
    s.append(f"\n## Ceiling\nA configuration is censored when >= {100 * a.ceil_share:.0f} % of its primary cells have theta >= "
             f"{a.ceil_frac} x sqrt(3) = {a.ceil_frac * SQ3:.2f}. {int(ce.censored.sum())} of {len(ce)} (scene, lighting, config) are censored.\n")
    if ce.censored.any():
        s.append(md(ce[ce.censored].sort_values(["scene", "lighting", "share_at_ceiling"], ascending=[True, True, False]).head(60),
                    ["scene", "lighting", "config", "share_at_ceiling"], {"share_at_ceiling": "{:.2f}"}))
    s.append("\n## 1 Scenes\n")
    ctl = ctx["ctl"]
    if not ctl.empty:
        g = ctl.groupby("lighting").control_ratio.agg(["median", "min", "max"]).reset_index()
        s.append(f"Control contrast theta(lin@{a.lo_rate}) / theta(lin@{a.hi_rate}) per lighting (descriptive; no scene is excluded for a small value):\n")
        s.append(md(g, ["lighting", "median", "min", "max"], {"median": "{:.2f}", "min": "{:.2f}", "max": "{:.2f}"}))
    s.append("\n## 2 True-sampling methods vs lin (same rate)\n")
    t2 = ctx["t2"]
    t2a = t2[t2.group == "all"] if not t2.empty else t2
    for lit in ("unlit", "lit"):
        q = t2a[t2a.lighting == lit] if "lighting" in t2a.columns else t2a.iloc[0:0]
        if q.empty:
            continue
        s.append(f"### {lit}\n")
        cols = ["rate", "method", "n", "pct", "ci_lo", "ci_hi", "wins", "losses", "sign_p", "holm_p", "verdict", "pct_r2", "verdict_r2",
                "final_verdict", "n_cens_var", "n_cens_base", "confirmatory"]
        s.append(md(q, [c for c in cols if c in q.columns], {"sign_p": "{:.3f}", "holm_p": "{:.3f}"}))
        s.append(f"Retained for step 3 (non-inferior to lin at rate {a.retention_rate}): {', '.join(ctx['keep'].get(lit, []))}\n")
    s.append("\n## 3 Virtual sampling\n")
    t3 = ctx["t3"]
    t3a = t3[t3.group == "all"] if not t3.empty else t3
    for lit in ("unlit", "lit"):
        q = t3a[t3a.lighting == lit] if not t3a.empty else t3a
        if q.empty:
            continue
        s.append(f"### {lit}\n")
        cols = ["method", "vm", "cnt", "n", "pct_vs_lo", "lo_ci_lo", "lo_ci_hi", "lo_final_verdict", "lo_lower_bound", "pct_vs_hi",
                "hi_final_verdict", "anchor_gap_pct", "gap_closure_median", "n_gap_scenes"]
        cols = [c for c in cols if c in q.columns]
        s.append(md(q, cols, {"gap_closure_median": "{:.2f}"}))
    s.append("\n## Translation / non-primary motions (gate)\n")
    s.append(md(ctx["gate"], ["motion", "lighting", "n_scenes", "median_ratio", "share_scenes_above", "windows_dropped_frac", "informative"],
                {"median_ratio": "{:.2f}", "share_scenes_above": "{:.2f}", "windows_dropped_frac": "{:.2f}"}))
    if ctx.get("S4") is not None:
        s.append("\n## 4 PSNR\n")
        S = ctx["S4"]
        s.append("Pareto-optimal configurations (max PSNR, min theta):\n")
        s.append(md(S[S.pareto].sort_values(["lighting", "psnr_mean"]), ["lighting", "config", "psnr_mean", "theta_gm"], {"theta_gm": "{:.3f}", "psnr_mean": "{:.2f}"}))
    s.append("\n## Sensitivity\n")
    s.append(md(ctx["loo"], ["lighting", "method", "pct_all", "loo_min", "loo_max", "sign_flips", "most_influential"]))
    (out / "report.md").write_text("\n".join(s), encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------------- main
def run(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    df = normalize(read_tables(args.blti))
    P, P_r2, val, info = build_tables(df, args)
    E_all = endpoint(P, info["prim"], info["Lc"], args.min_bands)
    val.to_csv(out / "step0_validity.csv", index=False)
    W = wide(E_all, args.stride, args.motions)
    if not W:
        raise SystemExit("no complete (scene, config) data for the primary motions / stride; see step0_validity.csv")
    scenes = sorted(set().union(*[set(w.index) for w in W.values()]))
    groups = {"all": scenes}
    if args.groups:
        g = pd.read_csv(args.groups)
        for name, gg in g.groupby("group"):
            groups[str(name)] = [s for s in gg["scene"] if s in scenes]
    ceil, C = censor_tables(P, args.stride, args.motions, args)
    ceil["lighting"] = ceil["lit"].map(lname)
    ceil["config"] = [cfg_label(*x) for x in ceil[CFG].itertuples(index=False)]
    ceil.drop(columns="lit").to_csv(out / "ceiling_by_config.csv", index=False, float_format="%.4f")
    ctl = step1(W, val, groups, args, out)
    t2 = step2(W, groups, args, rng, C)
    keep = retained(t2, args) if args.retained is None else {"unlit": args.retained, "lit": args.retained}
    t3, rank = step3(W, groups, keep, args, rng, C)
    # R2 silhouette sensitivity: same steps without flagged windows (same retained methods)
    if not t2.empty:
        t2["final_verdict"] = t2["verdict"]
    if not t3.empty:
        t3["lo_final_verdict"] = t3["lo_verdict"]
        if "hi_verdict" in t3.columns:
            t3["hi_final_verdict"] = t3["hi_verdict"]
    if P_r2 is not None:
        E_r2 = endpoint(P_r2, info["prim"], info["Lc"], args.min_bands)
        W_r2 = wide(E_r2, args.stride, args.motions)
        _, C_r2 = censor_tables(P_r2, args.stride, args.motions, args)
        t2r = step2(W_r2, groups, args, np.random.default_rng(args.seed), C_r2)
        t3r, _ = step3(W_r2, groups, keep, args, np.random.default_rng(args.seed), C_r2)
        k2 = ["lighting", "group", "rate", "method"]
        if not t2r.empty:
            t2r.to_csv(out / "sens_r2_step2.csv", index=False, float_format="%.4f")
            t2 = t2.merge(t2r[k2 + ["pct", "verdict"]].rename(columns={"pct": "pct_r2", "verdict": "verdict_r2"}), on=k2, how="left")
            t2["final_verdict"] = np.where(t2["verdict_r2"].isna() | (t2["verdict"] == t2["verdict_r2"]), t2["verdict"], "silhouette-dependent")
        if not t3r.empty and not t3.empty:
            t3r.to_csv(out / "sens_r2_step3.csv", index=False, float_format="%.4f")
            k3 = ["lighting", "group", "method", "vm", "cnt"]
            cols = [c for c in ("pct_vs_lo", "lo_verdict", "hi_verdict") if c in t3r.columns]
            t3 = t3.merge(t3r[k3 + cols].rename(columns={c: c + "_r2" for c in cols}), on=k3, how="left")
            for side in [x for x in ("lo", "hi") if f"{x}_verdict_r2" in t3.columns]:
                a_, b_ = t3[f"{side}_verdict"], t3[f"{side}_verdict_r2"]
                t3[f"{side}_final_verdict"] = np.where(b_.isna() | (a_ == b_), a_, "silhouette-dependent")
    gt = gate(P, E_all, info, val, args, out)
    ss, sm, loo, prof = sensitivity(P, E_all, info, scenes, args, rng, out)
    for name, t in (("step2_true_vs_lin", t2), ("step3_vs", t3), ("step3_vs_type_ranking", rank)):
        if not t.empty:
            t.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
    (out / "retained_methods.json").write_text(json.dumps(keep, indent=1))
    (out / "run_config.json").write_text(json.dumps({**{k: (v if not isinstance(v, Path) else str(v)) for k, v in vars(args).items()},
                                                      "sigma0": info["sigma0"], "band_wavelength_px": info["lam"].round(3).tolist(),
                                                      "primary_bands": info["prim"]}, indent=1, default=str))
    ctx = dict(args=args, W=W, scenes=scenes, val=val, ctl=ctl, t2=t2, t3=t3, keep=keep, gate=gt, info=info, loo=loo,
               prof=prof, sens_stride=ss, ceil=ceil)
    if args.psnr:
        r4 = step4(long_values(E_all, args.stride, args.motions), load_psnr(args.psnr, args.level), args, out)
        if r4 is not None:
            ctx["S4"] = r4[0]
    if not args.no_plots:
        plots(ctx, out)
    write_report(ctx, out)
    # console headline
    print(f"\nscenes: {scenes}")
    if not t2.empty:
        q = t2[(t2.group == "all") & (t2.rate == args.retention_rate)]
        print(f"\nstep 2 at rate {args.retention_rate} (change of theta vs lin):")
        print(q[["lighting", "method", "n", "pct", "ci_lo", "ci_hi", "wins", "losses", "holm_p", "verdict", "final_verdict"]].round(2).to_string(index=False))
    nc = ceil[ceil.censored]
    print(f"\ncensored (scene, lighting, config): {len(nc)} of {len(ceil)}"
          + (f"  e.g. {'; '.join((nc.scene + ' ' + nc.lighting + ' ' + nc.config).head(8))}" if len(nc) else ""))
    print("\nretained for step 3:", keep)
    if not gt.empty:
        print("\ngate (non-primary motions):")
        print(gt.drop(columns="per_scene").round(2).to_string(index=False))
    print(f"\nwrote tables, figures and report.md to {out}")
    return 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blti", nargs="+", help="blti2.py output directory or files")
    ap.add_argument("--psnr", help="psnr_table.csv from psnr_table.py (optional)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--sigma0", type=float, default=None, help="select sigma0 if the input holds several")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--stride", type=int, default=1, help="primary stride (frozen design: 1 = 0.36 deg; other strides only if present)")
    ap.add_argument("--ceil-frac", type=float, default=0.9, help="a primary band cell is at ceiling when theta >= ceil_frac*sqrt(3)")
    ap.add_argument("--ceil-share", type=float, default=0.5, help="a (scene, lighting, config) is censored at this share of cells at ceiling")
    ap.add_argument("--sil-flag", type=float, default=0.5, help="R2: window flagged when mean primary-band sil >= this (sensitivity only)")
    ap.add_argument("--motions", nargs="+", default=["rot-x", "rot-y", "rot-diag"], help="primary motions (averaged per scene)")
    ap.add_argument("--band-range", nargs=2, type=float, default=[5.0, 31.0], metavar=("LO", "HI"), help="primary bands: peak wavelength range in px")
    ap.add_argument("--min-bands", type=int, default=4, help="valid primary bands needed for an endpoint")
    ap.add_argument("--margin", type=float, default=0.10, help="equivalence / relevance margin on theta (fraction)")
    ap.add_argument("--min-n", type=int, default=5, help="minimum scenes for CI / verdict")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-border", type=float, default=0.5, help="drop windows with border_mass_max above this")
    ap.add_argument("--min-edge", type=float, default=0.002, help="drop windows with edge_mass_min below this")
    ap.add_argument("--min-rmss", type=float, default=1e-4, help="mask bands whose median RMS(S) (luminance 0-1) is below this")
    ap.add_argument("--step2-rates", nargs="+", type=int, default=[1, 5, 10, 15])
    ap.add_argument("--retention-rate", type=int, default=1)
    ap.add_argument("--retained", nargs="+", default=None, help="override the retained true methods for step 3")
    ap.add_argument("--confirm-methods", nargs="+", default=["cr", "quadBf", "cubicBf"], help="pre-declared confirmatory methods (flag only)")
    ap.add_argument("--lo-rate", type=int, default=1, help="lower anchor / true rate of virtual sampling")
    ap.add_argument("--hi-rate", type=int, default=15, help="upper anchor")
    ap.add_argument("--vs-counts", nargs="+", type=int, default=[1, 3, 6, 12])
    ap.add_argument("--groups", help="CSV with columns scene,group (a-priori scene groups, optional)")
    ap.add_argument("--heat-rates", nargs="+", type=int, default=[1, 15])
    ap.add_argument("--gate-range", nargs=2, type=float, default=[14.0, 31.0], help="coarse bands for the motion gate (px)")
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
    base_b = 0.2 * 1.35 ** np.arange(K)

    def gate_(rate, motion):
        if motion == "trans-y":
            return 1.0
        return (0.55 + 0.9 / rate ** 0.6) if motion != "trans-x" else (0.5 + 1.0 / rate ** 0.8)

    rows = []
    for scene in scenes:
        sc_eff = rng.normal(0, 0.05)
        for lit in (False, True):
            for motion in mf:
                for stride in (1, 2):
                    starts = list(range(0, 1000 - 99 * stride, 100))[:10]
                    cfgs = []
                    rates = (1, 5, 10, 15) if motion.startswith("rot") else (1, 15)
                    for m in (fm if motion.startswith("rot") else ["lin"]):
                        for r in rates:
                            cfgs.append((m, r, "n", 0, fm[m] * gate_(r, motion)))
                    if motion.startswith("rot"):
                        for m in ("lin", "cr", "quadBf"):
                            g1, g15 = fm[m] * gate_(1, motion), fm[m] * gate_(15, motion)
                            for vm in tf:
                                for cnt in (1, 3, 6, 12):
                                    cfgs.append((m, 1, vm, cnt, g15 + (g1 - g15) / (1 + 1.0 * cnt) * tf[vm]))
                    for (m, r, vm, cnt, g) in cfgs:
                        for a in starts:
                            th = base_b * g * mf[motion] * stride ** 0.4 * math.exp(sc_eff + rng.normal(0, 0.03))
                            th = th * np.exp(rng.normal(0, 0.02, K))
                            rmss = np.full(K, 0.006)
                            if scene == "Aneurism2" and lit and motion == "rot-x":
                                rmss[3] = 1e-9
                            bm = 0.9 if (scene == "Head1" and motion == "trans-x" and a >= 500) else 0.1
                            row = dict(dataset_name=scene, level=1, method=m, lighting_enabled=lit, true_samples=r,
                                       virtual_sampling_method=vm, virtual_samples=cnt, trans_type=motion.split("-")[0],
                                       trans_axis=motion.split("-")[1], sigma0=0.5, stride=stride, window_len=100,
                                       start_frame=a, n_centers=98, edge_mass_mean=0.2, edge_mass_min=0.15, border_mass_max=bm)
                            silv = 0.9 if (scene == "ML2" and not lit and motion == "rot-x" and a >= 500 and m == "lin" and r == 1) else 0.0
                            for k in range(K):
                                row[f"blti_{k}"] = th[k]
                                row[f"rmsr_{k}"] = th[k] * rmss[k]
                                row[f"rmss_{k}"] = rmss[k]
                                row[f"sil_{k}"] = silv
                            rows.append(row)
    d = pd.DataFrame(rows)
    (root / "blti").mkdir(parents=True, exist_ok=True)
    d.to_parquet(root / "blti" / "part-00000.parquet")
    # PSNR table: better stability <-> higher PSNR, plus noise
    pr = []
    for (scene, lit, m, r, vm, cnt), g in d[d.trans_type == "rot"].groupby(["dataset_name", "lighting_enabled", "method", "true_samples", "virtual_sampling_method", "virtual_samples"]):
        if g.stride.iloc[0] != 1 and False:
            pass
        th = g[g.stride == 1]["blti_4"].mean()
        pr.append(dict(dataset_name=scene, level=1, method=m, lighting_enabled=lit, true_samples=r, virtual_sampling_method=vm,
                       virtual_samples=cnt, psnr_db=34 - 8 * math.log(th / 0.3) + rng.normal(0, 0.3), psnr_std=0.5, n_directions=100,
                       psnr_vs_rate_ref=np.nan, reference_mode="analytic"))
    pd.DataFrame(pr).to_csv(root / "psnr_table.csv", index=False)


def selftest() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        make_synthetic(root)
        a = parse_args(["--blti", str(root / "blti"), "--psnr", str(root / "psnr_table.csv"), "--out", str(root / "res")])
        run(a)
        res = root / "res"
        t2 = pd.read_csv(res / "step2_true_vs_lin.csv")
        t3 = pd.read_csv(res / "step3_vs.csv")
        gt = pd.read_csv(res / "gate_nonprimary_motions.csv")
        val = pd.read_csv(res / "step0_validity.csv")
        keep = json.load(open(res / "retained_methods.json"))
        q = t2[(t2.group == "all") & (t2.rate == 1)].set_index(["lighting", "method"])
        chk = []
        for lit in ("unlit", "lit"):
            chk.append(("cr@1 better>margin " + lit, q.loc[(lit, "cr"), "verdict"] == "better>margin"))
            chk.append(("cr@1 pct ~ -20 " + lit, abs(q.loc[(lit, "cr"), "pct"] + 20) < 3))
            chk.append(("quadB@1 worse>margin " + lit, q.loc[(lit, "quadB"), "verdict"] == "worse>margin"))
            chk.append(("cubicB@1 equivalent " + lit, q.loc[(lit, "cubicB"), "verdict"] == "equivalent"))
            chk.append(("retained contains cr and not quadB " + lit, "cr" in keep[lit] and "quadB" not in keep[lit] and "lin" in keep[lit]))
        s3 = t3[(t3.group == "all") & (t3.method == "cr") & (t3.vm == "crvs") & (t3.cnt == 12) & (t3.lighting == "unlit")].iloc[0]
        chk.append(("crvs x12 improves on cr@1", s3.pct_vs_lo < -30 and s3.lo_verdict == "better>margin"))
        chk.append(("crvs x12 non-inferior to cr@15", bool(s3.noninferior_to_hi)))
        chk.append(("gap closure in (0.7, 1.3)", 0.7 < s3.gap_closure_median < 1.3))
        s1 = t3[(t3.group == "all") & (t3.method == "cr") & (t3.vm == "linvs") & (t3.cnt == 1) & (t3.lighting == "unlit")].iloc[0]
        chk.append(("linvs x1 worse than crvs x12", s1.pct_vs_lo > s3.pct_vs_lo))
        g = gt.set_index(["motion", "lighting"])
        chk.append(("gate trans-x informative", bool(g.loc[("trans-x", "unlit"), "informative"])))
        chk.append(("gate trans-y not informative", not bool(g.loc[("trans-y", "unlit"), "informative"])))
        chk.append(("Head1 trans-x windows dropped", int(val[(val.scene == "Head1") & (val.motion == "trans-x")].n_windows_dropped.sum()) > 0))
        chk.append(("band mask applied (Aneurism2 lit rot-x)", int(val[(val.scene == "Aneurism2") & val.lit & (val.motion == "rot-x") & (val.stride == 1)].n_valid_primary_bands.iloc[0]) == 5))
        chk.append(("step 4 outputs exist", (res / "step4_config_summary.csv").exists() and (res / "step4_vs_tradeoff.csv").exists()))
        ag = pd.read_csv(res / "step4_metric_agreement.csv")
        chk.append(("metric agreement strongly negative", ag.spearman_theta_vs_psnr.median() < -0.8))
        chk.append(("figures exist", all((res / f).exists() for f in ("fig_step2_forest.png", "fig_step3_vs_curves.png", "fig_heatmap_vs_lin_rate1.png", "fig_psnr_vs_blti.png", "fig_band_profile.png"))))
        chk.append(("report exists", (res / "report.md").exists()))
        lv = pd.read_csv(res / "sens_leave_one_volume_out.csv")
        vl = pd.read_csv(res / "sens_volume_level.csv")
        chk.append(("volume-level outputs (4 volumes)", len(lv) > 0 and int(vl.n_volumes.iloc[0]) == 4 and int(lv.n_volumes.iloc[0]) == 4))
        chk.append(("cr never flips sign when a volume is left out", not bool(lv[lv.method == "cr"].sign_flips.any())))
        # R2: flag of one config (lin@1) removes the window for all configs of that window key (stride 1: 5 windows >= 500)
        f = val[(val.scene == "ML2") & ~val.lit & (val.motion == "rot-x") & (val.stride == 1)]
        chk.append(("R2 flags 5 ML2-unlit rot-x windows", int(f.n_windows_sil_flagged.iloc[0]) == 5))
        chk.append(("R2 outputs + final_verdict", (res / "sens_r2_step2.csv").exists() and "final_verdict" in t2.columns
                    and set(t2.final_verdict.dropna()) <= set(t2.verdict.dropna()) | {"silhouette-dependent"}))
        ce = pd.read_csv(res / "ceiling_by_config.csv")
        chk.append(("ceiling table complete, nothing censored in synthetic", len(ce) > 0 and not ce.censored.any()))
        # censoring rule on a hand-made contrast
        sc = [f"s{i}" for i in range(8)]
        cfg_v, cfg_b = ("cr", 1, "none", 0), ("lin", 1, "none", 0)
        cols = pd.MultiIndex.from_tuples([cfg_v, cfg_b], names=CFG)
        ns = argparse.Namespace(margin=0.10, min_n=5, boot=200)
        rg = np.random.default_rng(0)
        eq_v, eq_b = pd.Series(np.log(1.6) + np.linspace(-0.01, 0.01, 8), index=sc), pd.Series(np.log(1.6), index=sc)
        C0 = pd.DataFrame(False, index=sc, columns=cols)
        C1 = C0.copy(); C1.loc["s0", cfg_b] = True
        C2 = C0.copy(); C2.loc["s0", cfg_v] = True
        C3 = pd.DataFrame(True, index=sc, columns=cols)
        chk.append(("censor: no censoring -> equivalent", contrast(eq_v, eq_b, sc, C0, cfg_v, cfg_b, ns, rg)["verdict"] == "equivalent"))
        r1 = contrast(eq_v, eq_b, sc, C1, cfg_v, cfg_b, ns, rg)
        chk.append(("censor: base censored -> inconclusive-censored, lower bound", r1["verdict"] == "inconclusive-censored" and r1["lower_bound"] and r1["noninferior"]))
        r2 = contrast(eq_v, eq_b, sc, C2, cfg_v, cfg_b, ns, rg)
        chk.append(("censor: variant censored -> not non-inferior", not r2["noninferior"] and r2["n_cens_var"] == 1))
        chk.append(("censor: both censored everywhere -> saturated", contrast(eq_v, eq_b, sc, C3, cfg_v, cfg_b, ns, rg)["verdict"] == "saturated"))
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
