#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pilot_analysis.py - pilot study that fixes the design parameters of the main experiment BEFORE it is rendered.

Pilot data: only lin@1 and lin@15 (true sampling, no virtual sampling) -> contains none of the contrasts of H1-H3, so the
choices made here cannot be tuned to the hypotheses.  Both configurations are also part of the main experiment (no waste).

Input  --blti   blti2.py output (parquet/csv) of the pilot sequences, computed with
                 --sigma0 0.5 --K 9 --strides 1 2 4 5 --window 100 --hop 100 --frames 1000
       --null   (optional) blti2.py output of the SAME configurations rendered with a phase offset
                 (rotation: start angle + half a step = 0.18 deg; translation: start position + half a step = 0.0005).
                 Same sequence names as the main pilot, kept in a separate folder.

Questions answered (one table each, all in <out>/)
  A  window_resampling.csv   how many 100-frame windows (view-angle coverage) does a scene need?  Error of the scene-level control
                             contrast (lin@15 vs lin@1) when only k of the 10 windows of the full orbit are used, over all subsets of
                             k windows and over "spread" subsets; also the error of the 8-scene mean (what the inference uses).
  B  stride_sensitivity.csv  how much of the stride-1 effect is kept at stride 2/4/5 (stride s == s x step), all windows and matched starts.
  C  null_contrast.csv       what does "the same configuration" look like?  Scene-level difference between a sequence and its
                             phase-shifted copy: SD, 95th percentile, verdict at the margin, and whether an equivalence claim is
                             attainable with n scenes (SD must stay below  log(1+margin)*sqrt(n)/t(n-1) ).  Suggested margin.
  D  margin_vs_gap.csv       margin as a share of the lin@1 -> lin@15 gap per scene (gap closure of step 3 needs gap > margin).
  E  band_profile.csv        per-band control contrast (which bands respond to the sampling rate) -> evidence for the primary bands.
  F  motions.csv             control contrast per motion, between-axis spread, error of single-axis endpoints vs the 3-axis mean,
                             and the translation gate preview.
  report.md, run_config.json and three figures (resampling, stride, bands).

Endpoint conventions are those of analyze_main.py (log theta, mean over primary bands, scene = unit, validity rules).

    python pilot_analysis.py --blti pilot_blti --null pilot_null_blti --out pilot_results
    python pilot_analysis.py --selftest
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_main import band_wavelengths, normalize, paired_stats, read_tables, tcrit  # noqa: E402

KEY = ["scene", "lit", "motion", "stride"]
WK = KEY + ["start_frame"]
C_UNLIT, C_LIT = "#257de0", "#f47230"          # categorical slots 1 and 2 of the reference palette


def pct(x):
    return 100 * (np.exp(x) - 1)


# ------------------------------------------------------------------------------------------------------------- window table
def window_table(df: pd.DataFrame, args):
    """one row per (scene, lit, motion, stride, start_frame, rate): endpoint E and per-band log theta."""
    df = normalize(df)
    cols_b = sorted([c for c in df.columns if re.fullmatch(r"blti_\d+", c)], key=lambda c: int(c.split("_")[1]))
    K = len(cols_b)
    cols_s = [c for c in (f"rmss_{k}" for k in range(K)) if c in df.columns]
    if "sigma0" in df.columns:
        sig = sorted(df["sigma0"].unique())
        if args.sigma0 is not None:
            df = df[np.isclose(df["sigma0"], args.sigma0)]
            sigma0 = args.sigma0
        elif len(sig) == 1:
            sigma0 = float(sig[0])
        else:
            raise SystemExit(f"several sigma0 values {sig}; choose one with --sigma0")
    else:
        sigma0 = args.sigma0 or 0.5
    if "level" in df.columns and args.level is not None:
        df = df[df["level"] == args.level]
    df = df[(df["method"] == "lin") & (df["vm"] == "none") & df["rate"].isin([args.lo_rate, args.hi_rate])]
    if df.empty:
        raise SystemExit("no lin@lo / lin@hi rows found")
    df = df.reset_index(drop=True)
    lam = band_wavelengths(sigma0, K)
    prim = [k for k in range(K) if args.band_range[0] <= lam[k] <= args.band_range[1]]
    bad = (df["border_mass_max"] > args.max_border) | (df["edge_mass_min"] < args.min_edge)
    df["win_bad"] = bad.groupby([df[c] for c in WK]).transform("any")
    d = df[~df["win_bad"]].reset_index(drop=True)
    L = np.log(np.where(d[cols_b].to_numpy(float) > 0, d[cols_b].to_numpy(float), np.nan))
    if cols_s:
        med = d.groupby(KEY)[cols_s].transform("median").to_numpy(float)
        L[med < args.min_rmss] = np.nan
    Lc = [f"L{k}" for k in range(K)]
    T = pd.concat([d[WK + ["rate"]], pd.DataFrame(L, columns=Lc)], axis=1)
    sub = T[[Lc[k] for k in prim]]
    T["E"] = sub.mean(axis=1)
    T.loc[sub.notna().sum(axis=1) < args.min_bands, "E"] = np.nan
    info = dict(K=K, sigma0=sigma0, lam=lam, prim=prim, Lc=Lc, dropped=int(df["win_bad"].groupby([df[c] for c in WK]).first().sum()))
    return T, info


def contrast(T, lo, hi, Lc):
    """per window: log theta(hi) - log theta(lo); negative = the higher rate is more stable."""
    a = T[T["rate"] == lo].set_index(WK)[["E"] + Lc]
    b = T[T["rate"] == hi].set_index(WK)[["E"] + Lc]
    idx = a.index.intersection(b.index)
    C = (b.loc[idx] - a.loc[idx]).reset_index().rename(columns={"E": "d"})
    return C.dropna(subset=["d"])


def scene_d(C, motions, stride=1, starts=None, col="d"):
    """scene-level contrast: mean over windows (optionally a subset of start frames), then over the motions (all required)."""
    c = C[(C["stride"] == stride) & C["motion"].isin(motions)]
    if starts is not None:
        c = c[c["start_frame"].isin(starts)]
    pm = c.groupby(["scene", "lit", "motion"])[col].mean().reset_index()
    g = pm.groupby(["scene", "lit"])[col].agg(["mean", "count"]).reset_index()
    return g[g["count"] == len(motions)].drop(columns="count").rename(columns={"mean": col})


# ------------------------------------------------------------------------------------------------------------- A resampling
def resampling(C, args):
    rows = []
    mot = args.motions
    c = C[(C["stride"] == 1) & C["motion"].isin(mot)]
    for lit, cl in c.groupby("lit"):
        w = cl.groupby(["scene", "start_frame", "motion"])["d"].mean().reset_index()
        M = w.groupby(["scene", "start_frame"])["d"].agg(["mean", "count"]).reset_index()
        M = M[M["count"] == len(mot)].pivot(index="scene", columns="start_frame", values="mean")
        W = M.shape[1]
        if W < 2:
            continue
        A = M.to_numpy(float)
        full = np.nanmean(A, axis=1)
        full_mean = float(np.nanmean(full))
        for k in range(1, W + 1):
            def evaluate(subsets):
                e = []
                for s in subsets:
                    with np.errstate(all="ignore"):
                        sub = np.nanmean(A[:, list(s)], axis=1)
                    e.append(sub - full)
                e = np.array(e)                                   # subsets x scenes
                if len(e) == 0:
                    return np.nan, np.nan, np.nan, np.nan, np.nan
                rm_scene = np.sqrt(np.nanmean(e ** 2, axis=0))     # per scene
                me = np.nanmean(e, axis=1)                         # error of the scene mean, per subset
                return (float(np.nanmedian(rm_scene)), float(np.nanmax(rm_scene)),
                        float(np.sqrt(np.nanmean(me ** 2))), float(np.nanpercentile(np.abs(me), 95)),
                        float(np.nanmean(np.abs(e) <= math.log(1 + args.tol))))
            allsub = list(itertools.combinations(range(W), k))
            a = evaluate(allsub)
            sp = {tuple(sorted({int(round(o + j * W / k)) % W for j in range(k)})) for o in range(W)}
            sp = [s for s in sp if len(s) == k]
            b = evaluate(sp)
            rows.append(dict(lit=lit, k=k, n_windows=W, n_subsets=len(allsub), full_effect_pct=pct(full_mean),
                             scene_rmse_median_pct=pct(a[0]), scene_rmse_max_pct=pct(a[1]),
                             mean_rmse_pct=pct(a[2]), mean_p95_abs_pct=pct(a[3]), share_within_tol=a[4],
                             spread_scene_rmse_median_pct=pct(b[0]) if b[0] == b[0] else np.nan,
                             spread_mean_p95_abs_pct=pct(b[3]) if b[3] == b[3] else np.nan))
    R = pd.DataFrame(rows)
    rec = {}
    for lit, g in R.groupby("lit"):
        ok = g[(g["scene_rmse_median_pct"] <= args.tol * 100) & (g["mean_p95_abs_pct"] <= args.tol * 100)]
        rec[bool(lit)] = int(ok["k"].min()) if len(ok) else None
    return R, rec


# ------------------------------------------------------------------------------------------------------------- B stride
def stride_sens(C, args):
    rows = []
    strides = sorted(C["stride"].unique())
    starts_all = [set(C[C["stride"] == s]["start_frame"]) for s in strides]
    common = set.intersection(*starts_all) if starts_all else set()
    rng = np.random.default_rng(args.seed)
    base = {}
    for variant, starts in (("all windows", None), ("matched starts", common)):
        for s in strides:
            D = scene_d(C, args.motions, s, starts)
            for lit, g in D.groupby("lit"):
                st = paired_stats(g["d"].to_numpy(), args.margin, args.min_n, 2000, rng)
                dm = float(g["d"].mean())
                if s == strides[0]:
                    base[(variant, lit)] = dm
                rows.append(dict(variant=variant, lit=lit, stride=s, step_deg=args.step_deg * s, n_scenes=st["n"],
                                 effect_pct=st["pct"], ci_lo=st["ci_lo"], ci_hi=st["ci_hi"],
                                 scene_sd_log=float(g["d"].std(ddof=1)) if len(g) > 1 else np.nan,
                                 retained=dm / base[(variant, lit)] if base.get((variant, lit)) else np.nan,
                                 n_windows=int(C[(C["stride"] == s) & (C["start_frame"].isin(starts) if starts is not None else True)]["start_frame"].nunique())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------- C null contrast
def null_contrast(Tm, Tn, args):
    rows, scene_rows = [], []
    rng = np.random.default_rng(args.seed)
    for rate in (args.lo_rate, args.hi_rate):
        a = Tm[Tm["rate"] == rate].set_index(WK)["E"]
        b = Tn[Tn["rate"] == rate].set_index(WK)["E"]
        idx = a.index.intersection(b.index)
        if not len(idx):
            continue
        N = (b.loc[idx] - a.loc[idx]).dropna().rename("d").reset_index()
        for stride in (1,):
            D = scene_d(N, args.motions, stride)
            for lit, g in D.groupby("lit"):
                d = g["d"].to_numpy()
                st = paired_stats(d, args.margin, args.min_n, 2000, rng)
                n = len(d)
                sd = float(d.std(ddof=1)) if n > 1 else np.nan
                sd_max = math.log(1 + args.margin) * math.sqrt(n) / tcrit(n - 1) if n > 1 else np.nan
                rows.append(dict(rate=rate, lit=lit, level="scene", n=n, mean_pct=st["pct"], sd_log=sd,
                                 p95_abs_pct=float(np.percentile(np.abs(pct(d)), 95)),
                                 max_abs_pct=float(np.abs(pct(d)).max()), ci_lo=st["ci_lo"], ci_hi=st["ci_hi"],
                                 verdict=st["verdict"], sd_limit_for_equivalence=sd_max,
                                 equivalence_attainable=bool(sd < sd_max) if sd == sd else False))
            for lit, g in N[(N["stride"] == stride) & N["motion"].isin(args.motions)].groupby("lit"):   # scene x motion level (rotations)
                d = g.groupby(["scene", "motion"])["d"].mean().to_numpy()
                rows.append(dict(rate=rate, lit=lit, level="scene x motion", n=len(d), mean_pct=pct(d.mean()),
                                 sd_log=float(d.std(ddof=1)), p95_abs_pct=float(np.percentile(np.abs(pct(d)), 95)),
                                 max_abs_pct=float(np.abs(pct(d)).max())))
    R = pd.DataFrame(rows)
    sc = R[R["level"] == "scene"]
    sugg = None
    if len(sc):
        sugg = max(100 * args.margin, float(sc["p95_abs_pct"].max()))
    return R, sugg


# ------------------------------------------------------------------------------------------------------------- D margin vs gap
def margin_vs_gap(C, args):
    D = scene_d(C, args.motions, 1)
    m = -math.log(1 - args.margin)                       # a 'margin-sized' reduction on the log scale
    D["gap_log"] = -D["d"]
    D["gap_pct"] = -pct(D["d"])
    D["margin_share_of_gap"] = m / D["gap_log"]
    D["gap_exceeds_margin"] = D["gap_log"] > m
    return D.rename(columns={"d": "d_log"})


# ------------------------------------------------------------------------------------------------------------- E band profile
def band_profile(C, info, args):
    rows = []
    c = C[(C["stride"] == 1) & C["motion"].isin(args.motions)]
    for k in range(info["K"]):
        col = f"L{k}"
        D = scene_d(c.dropna(subset=[col]), args.motions, 1, col=col)
        for lit, g in D.groupby("lit"):
            v = g[col].to_numpy()
            rows.append(dict(band=k, wavelength_px=float(info["lam"][k]), lit=lit, n_scenes=len(v),
                             median_pct=pct(np.median(v)) if len(v) else np.nan,
                             q25_pct=pct(np.percentile(v, 25)) if len(v) else np.nan,
                             q75_pct=pct(np.percentile(v, 75)) if len(v) else np.nan,
                             scenes_below_margin=int((v < math.log(1 - args.margin)).sum()),
                             primary=k in info["prim"]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------- F motions
def motions_table(C, info, args):
    rows = []
    rng = np.random.default_rng(args.seed)
    allm = sorted(C["motion"].unique())
    c1 = C[C["stride"] == 1]
    lam = info["lam"]
    gate_bands = [k for k in range(info["K"]) if args.gate_range[0] <= lam[k] <= args.gate_range[1]]
    for lit in (False, True):
        cl = c1[c1["lit"] == lit]
        per = {}
        for m in allm:
            D = scene_d(cl, [m], 1)
            if D.empty:
                continue
            per[m] = D.set_index("scene")["d"]
        rot = [m for m in args.motions if m in per]
        mean3 = pd.concat([per[m] for m in rot], axis=1).mean(axis=1) if rot else None
        for m, v in per.items():
            st = paired_stats(v.to_numpy(), args.margin, args.min_n, 2000, rng)
            row = dict(lit=lit, motion=m, primary=m in args.motions, n_scenes=len(v), effect_pct=st["pct"],
                       ci_lo=st["ci_lo"], ci_hi=st["ci_hi"], scene_sd_log=float(v.std(ddof=1)) if len(v) > 1 else np.nan)
            if mean3 is not None and m in rot:
                e = (v - mean3).dropna()
                row["single_axis_rmse_vs_mean_pct"] = pct(float(np.sqrt((e ** 2).mean())))
            if m not in args.motions and gate_bands:                    # gate preview (coarse-band ratio lin@1/lin@15)
                cm = cl[cl["motion"] == m].copy()
                cm["g"] = cm[[f"L{k}" for k in gate_bands]].mean(axis=1)
                G = scene_d(cm.dropna(subset=["g"]), [m], 1, col="g")
                ratio = np.exp(-G["g"].to_numpy())
                if len(ratio):
                    row.update(gate_n=len(ratio), gate_median_ratio=float(np.median(ratio)),
                               gate_share_above=float((ratio > args.gate_scene_ratio).mean()),
                               gate_pass=bool(np.median(ratio) >= args.gate_min_ratio
                                              and (ratio > args.gate_scene_ratio).mean() >= args.gate_scene_share
                                              and len(ratio) >= args.min_n))
            rows.append(row)
        if rot:
            vals = np.array([pct(per[m].mean()) for m in rot])
            rows.append(dict(lit=lit, motion="(spread of rotation means)", primary=True, n_scenes=len(per[rot[0]]),
                             effect_pct=float(vals.max() - vals.min())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------- plots / report
def plots(R, S, B, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {False: C_UNLIT, True: C_LIT}
    nm = {False: "unlit", True: "lit"}
    mk = {False: "o", True: "s"}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})
    if len(R):
        fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
        for lit, g in R.groupby("lit"):
            ax[0].plot(g["k"], g["scene_rmse_median_pct"], marker=mk[bool(lit)], color=col[bool(lit)], lw=1.6, ms=4.5, label=nm[bool(lit)])
            ax[1].plot(g["k"], g["mean_p95_abs_pct"], marker=mk[bool(lit)], color=col[bool(lit)], lw=1.6, ms=4.5, label=nm[bool(lit)])
        for a, t in zip(ax, ("per scene: median RMSE over scenes", "8-scene mean: 95th percentile of |error|")):
            a.set_title(t, fontsize=9, loc="left")
            a.set_xlabel("windows used per sequence (k of 10, 36° each)")
            a.axhline(5, color="#666", lw=0.8, ls="--")
        ax[0].set_ylabel("error of the control contrast (%)")
        ax[0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / "fig_resampling.png", dpi=170)
        plt.close(fig)
    if len(S):
        s = S[S["variant"] == "matched starts"]
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        for lit, g in s.groupby("lit"):
            x = np.arange(len(g)) + (0.06 if lit else -0.06)
            ax.errorbar(x, g["effect_pct"], yerr=[g["effect_pct"] - g["ci_lo"], g["ci_hi"] - g["effect_pct"]], fmt=mk[bool(lit)],
                        color=col[bool(lit)], ms=5, lw=1.2, capsize=2.5, label=nm[bool(lit)])
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels([f"{int(a)}\n{b:.2f}°" for a, b in zip(g["stride"], g["step_deg"])])
        ax.set_xlabel("stride / step per frame")
        ax.set_ylabel("lin@15 vs lin@1 (%), 95% CI over scenes")
        ax.axhline(0, color="#666", lw=0.8)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / "fig_stride.png", dpi=170)
        plt.close(fig)
    if len(B):
        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        for lit, g in B.groupby("lit"):
            g = g.sort_values("band")
            ax.fill_between(g["wavelength_px"], g["q25_pct"], g["q75_pct"], color=col[bool(lit)], alpha=0.15, lw=0)
            ax.plot(g["wavelength_px"], g["median_pct"], marker=mk[bool(lit)], color=col[bool(lit)], lw=1.6, ms=4.5, label=nm[bool(lit)])
        ax.set_xscale("log")
        ax.axhline(0, color="#666", lw=0.8)
        ax.set_xlabel("band peak wavelength (px)")
        ax.set_ylabel("lin@15 vs lin@1 (%), median and IQR over scenes")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / "fig_bands.png", dpi=170)
        plt.close(fig)


def md(df, floatfmt="{:.2f}"):
    if df is None or not len(df):
        return "_(none)_\n"
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) and v == v else str(v) for v in r) + " |")
    return "\n".join(out) + "\n"


def report(ctx, out: Path):
    a = ctx
    L = ["# Pilot report\n",
         f"sigma0={a['info']['sigma0']}, K={a['info']['K']}, primary bands {a['info']['prim']} "
         f"({np.round(a['info']['lam'][a['info']['prim']], 1).tolist()} px), motions {a['args'].motions}, margin {a['args'].margin:.0%}, tolerance {a['args'].tol:.0%}.\n",
         "## A  Window resampling (view-angle coverage)\n",
         f"Smallest k with median per-scene RMSE <= {a['args'].tol:.0%} and 95th percentile of the 8-scene-mean error <= {a['args'].tol:.0%}: "
         f"{ {('lit' if k else 'unlit'): v for k, v in a['rec'].items()} } (None = not reached with the windows available).\n",
         md(a["R"], "{:.1f}"),
         "## B  Stride\n", md(a["S"], "{:.2f}"),
         "## C  Null contrast (same configuration, phase-shifted)\n" if a["Nc"] is not None else "## C  Null contrast: not provided (--null)\n"]
    if a["Nc"] is not None:
        L += [md(a["Nc"], "{:.3f}"), f"Suggested margin = max(configured margin, largest scene-level 95th percentile) = {a['sugg']:.1f} %.\n"]
    L += ["## D  Margin versus anchor gap\n", md(a["G"], "{:.3f}"),
          "## E  Per-band control contrast\n", md(a["B"], "{:.1f}"),
          "## F  Motions and translation gate preview\n", md(a["M"], "{:.2f}")]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")


# ------------------------------------------------------------------------------------------------------------- driver
def run(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Tm, info = window_table(read_tables(args.blti), args)
    C = contrast(Tm, args.lo_rate, args.hi_rate, info["Lc"])
    print(f"windows: {C['start_frame'].nunique()} start frames, strides {sorted(C['stride'].unique())}, scenes {C['scene'].nunique()}")
    R, rec = resampling(C, args)
    S = stride_sens(C, args)
    G = margin_vs_gap(C, args)
    B = band_profile(C, info, args)
    M = motions_table(C, info, args)
    Nc = sugg = None
    if args.null:
        Tn, _ = window_table(read_tables(args.null), args)
        Nc, sugg = null_contrast(Tm, Tn, args)
        Nc.to_csv(out / "null_contrast.csv", index=False)
    R.to_csv(out / "window_resampling.csv", index=False)
    S.to_csv(out / "stride_sensitivity.csv", index=False)
    G.to_csv(out / "margin_vs_gap.csv", index=False)
    B.to_csv(out / "band_profile.csv", index=False)
    M.to_csv(out / "motions.csv", index=False)
    (out / "run_config.json").write_text(json.dumps({k: v for k, v in vars(args).items()}, indent=1, default=str))
    if not args.no_plots:
        plots(R, S, B, out)
    ctx = dict(args=args, info=info, R=R, rec=rec, S=S, Nc=Nc, sugg=sugg, G=G, B=B, M=M)
    report(ctx, out)
    print(f"recommended k (windows): {rec}")
    if sugg is not None:
        print(f"suggested margin: {sugg:.1f} %")
    print(f"wrote {out}/")
    return 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blti", nargs="+")
    ap.add_argument("--null", nargs="+", default=None)
    ap.add_argument("--out", default="pilot_results")
    ap.add_argument("--sigma0", type=float, default=None)
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--motions", nargs="+", default=["rot-x", "rot-y", "rot-diag"])
    ap.add_argument("--band-range", nargs=2, type=float, default=[5.0, 31.0], metavar=("LO", "HI"))
    ap.add_argument("--min-bands", type=int, default=4)
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--tol", type=float, default=0.05, help="tolerated error of the scene-level contrast when windows are dropped")
    ap.add_argument("--min-n", type=int, default=5)
    ap.add_argument("--lo-rate", type=int, default=1)
    ap.add_argument("--hi-rate", type=int, default=15)
    ap.add_argument("--step-deg", type=float, default=0.36)
    ap.add_argument("--max-border", type=float, default=0.5)
    ap.add_argument("--min-edge", type=float, default=0.002)
    ap.add_argument("--min-rmss", type=float, default=1e-4)
    ap.add_argument("--gate-range", nargs=2, type=float, default=[14.0, 31.0])
    ap.add_argument("--gate-min-ratio", type=float, default=1.5)
    ap.add_argument("--gate-scene-ratio", type=float, default=1.3)
    ap.add_argument("--gate-scene-share", type=float, default=2 / 3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    return ap.parse_args(argv)


# ------------------------------------------------------------------------------------------------------------- selftest
def make_synthetic(root: Path, null: bool, seed=3, K=9):
    """known truth: rate-15 effect only in bands >= 3 with scene amplitude and view-angle modulation, weaker for larger strides;
    translation weaker; null copy = same values + N(0, 0.03) in log theta."""
    rng = np.random.default_rng(seed)
    scenes = ["Head1", "Head2", "Tree1", "Tree2", "Aneurism1", "Aneurism2", "ML1", "ML2"]
    motions = [("rot", "x"), ("rot", "y"), ("rot", "diag"), ("trans", "x"), ("trans", "y")]
    sdecay = {1: 1.0, 2: 0.85, 4: 0.5, 5: 0.3}
    bandw = np.clip((np.arange(K) - 1) / 3.0, 0, 1)
    rows = []
    amp = {(s, lit): 0.55 + 0.25 * rng.standard_normal() for s in scenes for lit in (False, True)}
    phase = {s: rng.uniform(0, 6.28) for s in scenes}
    base = {s: rng.normal(0, 0.3, K) for s in scenes}
    for s in scenes:
        for lit in (False, True):
            for tt, ax in motions:
                A = amp[(s, lit)] * (1.0 if tt == "rot" else 0.15)
                for stride in (1, 2, 4, 5):
                    starts = [a for a in range(0, 1000, 100) if a + 99 * stride <= 999]
                    for a in starts:
                        view = 1 + 0.4 * math.sin(2 * math.pi * a / 1000 * 2 + phase[s])
                        for rate in (1, 15):
                            eff = -A * view * sdecay[stride] * bandw if rate == 15 else 0 * bandw
                            lt = base[s] + np.log(1.0) + eff
                            if null:
                                lt = lt + rng.normal(0, 0.03, K)
                            r = dict(dataset_name=s, level=1, method="lin", lighting_enabled=lit, true_samples=rate,
                                     virtual_sampling_method="n", virtual_samples=0, trans_type=tt, trans_axis=ax,
                                     sigma0=0.5, stride=stride, window_len=100, start_frame=a, n_centers=98,
                                     edge_mass_mean=0.02, edge_mass_min=0.01, border_mass_max=0.1)
                            for k in range(K):
                                r[f"blti_{k}"] = float(np.exp(lt[k]))
                                r[f"rmss_{k}"] = 1e-2
                            rows.append(r)
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(root / "pilot.csv", index=False)


def selftest() -> int:
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make_synthetic(tmp / "main", False)
        make_synthetic(tmp / "null", True, seed=11)
        # the null copy must be built from the same truth -> reuse the main amplitudes: make it the main data plus noise
        m = pd.read_csv(tmp / "main" / "pilot.csv")
        n = m.copy()
        rng = np.random.default_rng(5)
        for k in range(9):
            n[f"blti_{k}"] = n[f"blti_{k}"] * np.exp(rng.normal(0, 0.03, len(n)))
        (tmp / "null" / "pilot.csv").write_text(n.to_csv(index=False))
        args = parse_args(["--blti", str(tmp / "main"), "--null", str(tmp / "null"), "--out", str(tmp / "res")])
        run(args)
        R = pd.read_csv(tmp / "res" / "window_resampling.csv")
        S = pd.read_csv(tmp / "res" / "stride_sensitivity.csv")
        N = pd.read_csv(tmp / "res" / "null_contrast.csv")
        B = pd.read_csv(tmp / "res" / "band_profile.csv")
        M = pd.read_csv(tmp / "res" / "motions.csv")

        def check(name, cond):
            nonlocal ok
            print(("PASS " if cond else "FAIL ") + name)
            ok &= bool(cond)
        r = R[R["lit"] == False].sort_values("k")  # noqa: E712
        check("resampling error shrinks with k and is 0 at k=10", r["scene_rmse_median_pct"].is_monotonic_decreasing and r["scene_rmse_median_pct"].iloc[-1] < 1e-6)
        # the synthetic view dependence has a period of 5 windows: pairs spread by 5 windows alias with it (no gain over k=1) and
        # k=5 spread subsets cover exactly one period (zero error).  Spread subsets are NOT generally better than random ones.
        check("spread columns agree with random at k=1 and k=10, alias at k=2 and cancel at k=5 (known periodic truth)",
              abs(float(r[r["k"] == 1]["spread_scene_rmse_median_pct"].iloc[0]) - float(r[r["k"] == 1]["scene_rmse_median_pct"].iloc[0])) < 1e-9
              and abs(float(r[r["k"] == 2]["spread_scene_rmse_median_pct"].iloc[0]) - float(r[r["k"] == 1]["scene_rmse_median_pct"].iloc[0])) < 1e-9
              and float(r[r["k"] == 5]["spread_scene_rmse_median_pct"].iloc[0]) < 1e-6)
        s = S[(S["variant"] == "matched starts") & (S["lit"] == False)].sort_values("stride")  # noqa: E712
        check("retained effect falls with stride (1 > 2 > 4 > 5)", s["retained"].is_monotonic_decreasing and abs(s["retained"].iloc[0] - 1) < 1e-9)
        check("stride-5 retained ~ 0.3", abs(s["retained"].iloc[-1] - 0.3) < 0.08)
        nn = N[(N["level"] == "scene") & (N["rate"] == 1)]
        check("null contrast: SD about 0.03/sqrt(3*~10) small, verdict equivalent, equivalence attainable", (nn["sd_log"] < 0.03).all() and (nn["verdict"] == "equivalent").all() and nn["equivalence_attainable"].all())
        b = B[B["lit"] == False].sort_values("band")  # noqa: E712
        check("bands 0-1 show no effect, bands >=4 clearly negative", b[b["band"] <= 1]["median_pct"].abs().max() < 3 and (b[b["band"] >= 4]["median_pct"] < -20).all())
        t = M[(M["motion"] == "trans-x") & (M["lit"] == False)]  # noqa: E712
        check("translation gate fails for the weak synthetic translation effect", len(t) == 1 and (t["gate_pass"] == False).all())  # noqa: E712
        rot = M[(M["motion"] == "rot-y") & (M["lit"] == False)]  # noqa: E712
        check("single-axis endpoint error is tiny when axes agree", float(rot["single_axis_rmse_vs_mean_pct"].iloc[0]) < 1.0)
        check("report and figures written", all((tmp / "res" / f).exists() for f in ("report.md", "fig_resampling.png", "fig_stride.png", "fig_bands.png")))
        dst = Path(__file__).resolve().parent / "pilot_selftest_results"
        if dst.exists():
            import shutil
            shutil.rmtree(dst)
        import shutil
        shutil.copytree(tmp / "res", dst)
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    a = parse_args()
    if a.selftest:
        sys.exit(selftest())
    if not a.blti:
        sys.exit("--blti is required")
    sys.exit(run(a))
