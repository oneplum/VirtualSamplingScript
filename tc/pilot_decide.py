#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pilot_decide.py - pilot tasks 8 (choose ONE stride, window screening, ML2 rule) and 9 (ceiling-band diagnostic).

Input: blti2.py output of the pilot (lin@1 and lin@15, 8 scenes x unlit/lit x 5 motions), one folder per stride, computed with the
TILED design (hop = 100 x stride, so every stride covers the whole 360 deg circle):
    python blti2.py -i pilot -o pilot_blti_s1 --strides 1 --hop 100 --workers N
    python blti2.py -i pilot -o pilot_blti_s2 --strides 2 --hop 200 --workers N
    python blti2.py -i pilot -o pilot_blti_s5 --strides 5 --hop 500 --workers N
    python pilot_decide.py --blti pilot_blti_s1 pilot_blti_s2 pilot_blti_s5 --out pilot_decide

Stride choice (pre-stated, uses precision and robustness, not the size of the lin@1 -> lin@15 gap alone):
  an eligible stride covers the full circle and has the lin@1 anchor below the ceiling-saturation limit (task 9);
  among eligible strides take the one with the highest split-half reliability of the scene-level contrast (windows split into two
  disjoint halves; correlation across the 16 scene x lighting units); ties (within 0.05) go to the smaller stride (the one that is
  closest to what is actually displayed in an animation).  Everything is reported so that the rule can be challenged.

Ceiling (task 9): for independent noise between frames the lag-1 correlation of successive band differences is rho = -1/2 and
theta = sqrt(3).  A band cell (one band of one window) is 'at ceiling' when theta >= CEIL_FRAC * sqrt(3) (default 0.9, rho <= -0.42).
Cells at ceiling cannot show that a method is worse, they censor differences: the endpoint of a configuration whose primary-band cells
are >= 50 % at ceiling is a lower bound of its instability.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot_analysis as pa  # noqa: E402
from analyze_main import paired_stats, read_tables, tcrit  # noqa: E402

SQ3 = math.sqrt(3.0)


def spearman(a, b):
    a, b = pd.Series(a), pd.Series(b)
    return float(a.rank().corr(b.rank())) if len(a) > 2 else np.nan


def stride_table(C, T, info, args, rng):
    rows = []
    strides = sorted(C["stride"].unique())
    lc_thr = math.log(args.ceil_frac * SQ3)
    prim = [f"L{k}" for k in info["prim"]]
    for s in strides:
        starts = sorted(C[C["stride"] == s]["start_frame"].unique())
        halves = (starts[0::2], starts[1::2])
        D = {lit: pa.scene_d(C, args.motions, s) for lit in (False, True)}
        Dall = pa.scene_d(C, args.motions, s)
        # split half over the 16 units
        h = []
        for hs in halves:
            x = pa.scene_d(C, args.motions, s, hs)
            h.append(x.set_index(["scene", "lit"])["d"])
        hh = pd.concat(h, axis=1, keys=["A", "B"]).dropna()
        r_half = float(hh["A"].corr(hh["B"])) if len(hh) > 2 else np.nan
        rho_half = spearman(hh["A"], hh["B"])
        rms_half = float(np.sqrt(((hh["A"] - hh["B"]) ** 2).mean() / 2)) if len(hh) else np.nan   # error of a half-based estimate
        for lit, g in Dall.groupby("lit"):
            v = g["d"].to_numpy()
            st = paired_stats(v, args.margin, args.min_n, 2000, rng)
            sd = float(v.std(ddof=1))
            n = len(v)
            m = float(v.mean())
            ts = T[(T["stride"] == s) & (T["lit"] == lit) & T["motion"].isin(args.motions)]
            cell = {}
            for rate in (args.lo_rate, args.hi_rate):
                c = ts[ts["rate"] == rate][prim].to_numpy(float).ravel()
                c = c[np.isfinite(c)]
                cell[rate] = float((c >= lc_thr).mean()) if len(c) else np.nan
            rows.append(dict(lit=lit, stride=s, step_deg=args.step_deg * s, windows=len(starts), window_span_deg=args.step_deg * s * 100,
                             frame_loads_per_seq=len(starts) * 100, n_scenes=n, effect_pct=st["pct"], ci_lo=st["ci_lo"], ci_hi=st["ci_hi"],
                             verdict_at_margin=st["verdict"], scenes_improved=st["wins"], scene_sd_log=sd, t_paired=m / (sd / math.sqrt(n)),
                             dz=m / sd, scenes_beyond_margin=int((v < math.log(1 - args.margin)).sum()),
                             ceiling_lin1=cell[args.lo_rate], ceiling_lin15=cell[args.hi_rate],
                             split_half_r_all16=r_half, split_half_spearman_all16=rho_half, split_half_rms_log=rms_half))
    S = pd.DataFrame(rows)
    # cross-stride agreement of the per-unit contrast
    base = pa.scene_d(C, args.motions, strides[0]).set_index(["scene", "lit"])["d"]
    ag = {}
    for s in strides:
        x = pa.scene_d(C, args.motions, s).set_index(["scene", "lit"])["d"]
        j = pd.concat([base, x], axis=1, keys=["a", "b"]).dropna()
        ag[s] = (float(j["a"].corr(j["b"])), spearman(j["a"], j["b"]))
    S["agree_with_stride1_pearson"] = S["stride"].map(lambda s: ag[s][0])
    S["agree_with_stride1_spearman"] = S["stride"].map(lambda s: ag[s][1])
    return S


def ceiling_tables(T, info, args):
    lc_thr = math.log(args.ceil_frac * SQ3)
    prim = [f"L{k}" for k in info["prim"]]
    t = T[T["motion"].isin(args.motions)]
    rows, brow = [], []
    for (sc, lit, rate, s), g in t.groupby(["scene", "lit", "rate", "stride"]):
        v = g[prim].to_numpy(float)
        ok = np.isfinite(v)
        frac = float((v[ok] >= lc_thr).mean()) if ok.any() else np.nan
        rows.append(dict(scene=sc, lit=lit, rate=rate, stride=s, cells=int(ok.sum()), frac_at_ceiling=frac,
                         median_theta_primary=float(np.exp(np.nanmedian(v))) if ok.any() else np.nan,
                         p90_theta_primary=float(np.exp(np.nanpercentile(v, 90))) if ok.any() else np.nan,
                         censored=bool(frac >= args.ceil_share) if frac == frac else False))
    for (lit, rate, s), g in t.groupby(["lit", "rate", "stride"]):
        for k in range(info["K"]):
            x = g[f"L{k}"].to_numpy(float)
            x = x[np.isfinite(x)]
            brow.append(dict(lit=lit, rate=rate, stride=s, band=k, wavelength_px=float(info["lam"][k]),
                             frac_at_ceiling=float((x >= lc_thr).mean()) if len(x) else np.nan,
                             median_theta=float(np.exp(np.median(x))) if len(x) else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(brow)


def screening(raw, args):
    """window level diagnostics at the chosen/each stride: counts per scene x lit, and what the rules would drop."""
    d = raw.copy()
    prim = [f"sil_{k}" for k in range(2, 8)]
    d["sil_prim"] = d[prim].mean(axis=1)
    d["rule_edge"] = d["edge_mass_min"] < args.min_edge
    d["rule_border"] = d["border_mass_max"] > args.max_border
    d["rule_zero"] = d["zero_weight_frames"] > 0
    d["sil_flag"] = d["sil_prim"] >= args.sil_flag
    g = d.groupby(["scene", "lit", "stride"])
    R = g.agg(windows=("start_frame", "size"), drop_edge=("rule_edge", "sum"), drop_border=("rule_border", "sum"),
              any_zero_weight=("rule_zero", "sum"), white_frac_mean=("white_frac_mean", "mean"), white_frac_max=("white_frac_max", "max"),
              sil_median=("sil_prim", "median"), sil_p90=("sil_prim", lambda x: x.quantile(0.9)), sil_max=("sil_prim", "max"),
              sil_flagged=("sil_flag", "sum")).reset_index()
    return R


def ml2_rule(C, raw, args):
    """lin@15 vs lin@1 contrast of a scene with and without the silhouette-flagged windows (flag = max over the two rates)."""
    d = raw.copy()
    d["sil_prim"] = d[[f"sil_{k}" for k in range(2, 8)]].mean(axis=1)
    f = d.groupby(pa.WK)["sil_prim"].max().rename("sil_max_rates").reset_index()
    X = C.merge(f, on=pa.WK, how="left")
    rows = []
    for stride in sorted(X["stride"].unique()):
        for (sc, lit), g in X[(X["stride"] == stride) & X["motion"].isin(args.motions)].groupby(["scene", "lit"]):
            row = dict(scene=sc, lit=lit, stride=stride, windows=len(g))
            for thr in (None, args.sil_flag):
                gg = g if thr is None else g[g["sil_max_rates"] < thr]
                pm = gg.groupby("motion")["d"].mean()
                row[f"d_{'all' if thr is None else 'sil<%.2f' % thr}"] = float(pm.mean()) if len(pm) == len(args.motions) else np.nan
                row[f"n_{'all' if thr is None else 'sil<%.2f' % thr}"] = len(gg)
            rows.append(row)
    R = pd.DataFrame(rows)
    return R, X


def figure(S, out: Path, margin: float, ceil_share: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {False: pa.C_UNLIT, True: pa.C_LIT}
    nm = {False: "unlit", True: "lit"}
    mk = {False: "o", True: "s"}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3))
    strides = sorted(S["stride"].unique())
    for lit, g in S.groupby("lit"):
        g = g.sort_values("stride")
        x = np.arange(len(g)) + (0.07 if lit else -0.07)
        ax[0].errorbar(x, g["effect_pct"], yerr=[g["effect_pct"] - g["ci_lo"], g["ci_hi"] - g["effect_pct"]], fmt=mk[bool(lit)],
                       color=col[bool(lit)], ms=5, lw=1.2, capsize=2.5, label=nm[bool(lit)])
        ax[1].plot(x, 100 * g["ceiling_lin1"], marker=mk[bool(lit)], color=col[bool(lit)], lw=1.4, ms=5, label=nm[bool(lit)])
    lab = [f"{s}\n{0.36 * s:.2f}°/frame\n{int(S[S['stride'] == s]['windows'].iloc[0])} windows" for s in strides]
    for a in ax:
        a.set_xticks(range(len(strides)))
        a.set_xticklabels(lab)
        a.set_xlim(-0.4, len(strides) - 0.6)
    ax[0].axhline(0, color="#666", lw=0.8)
    ax[0].axhline(-100 * margin, color="#666", lw=0.8, ls="--")
    ax[0].set_ylabel("lin@15 vs lin@1 (%), 95% CI over 8 scenes")
    ax[0].legend(frameon=False)
    ax[1].axhline(100 * ceil_share, color="#666", lw=0.8, ls="--")
    ax[1].set_ylim(0, 100)
    ax[1].set_ylabel("lin@1 band cells at ceiling, pooled (%)")
    fig.tight_layout()
    fig.savefig(out / "fig_stride_decision.png", dpi=170)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blti", nargs="+", required=True)
    ap.add_argument("--out", default="pilot_decide")
    ap.add_argument("--sigma0", type=float, default=None)
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--motions", nargs="+", default=["rot-x", "rot-y", "rot-diag"])
    ap.add_argument("--band-range", nargs=2, type=float, default=[5.0, 31.0])
    ap.add_argument("--min-bands", type=int, default=4)
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--min-n", type=int, default=5)
    ap.add_argument("--lo-rate", type=int, default=1)
    ap.add_argument("--hi-rate", type=int, default=15)
    ap.add_argument("--step-deg", type=float, default=0.36)
    ap.add_argument("--max-border", type=float, default=0.5)
    ap.add_argument("--min-edge", type=float, default=0.002)
    ap.add_argument("--min-rmss", type=float, default=1e-4)
    ap.add_argument("--ceil-frac", type=float, default=0.9, help="a band cell is at ceiling when theta >= ceil_frac*sqrt(3)")
    ap.add_argument("--ceil-share", type=float, default=0.5, help="a configuration is censored when this share of its primary cells is at ceiling")
    ap.add_argument("--sil-flag", type=float, default=0.5, help="window flagged silhouette-dominated when its mean primary-band sil >= this")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    raw = pa.normalize(read_tables(a.blti))
    if "level" in raw.columns:
        raw = raw[raw["level"] == a.level]
    raw = raw[(raw["method"] == "lin") & (raw["vm"] == "none") & raw["rate"].isin([a.lo_rate, a.hi_rate])].reset_index(drop=True)
    T, info = pa.window_table(read_tables(a.blti), a)
    C = pa.contrast(T, a.lo_rate, a.hi_rate, info["Lc"])
    print(f"windows after validity rules: {len(C)} paired; strides {sorted(C['stride'].unique())}; primary bands {info['prim']} "
          f"({np.round(info['lam'][info['prim']], 1).tolist()} px)")

    S = stride_table(C, T, info, a, rng)
    CE, CB = ceiling_tables(T, info, a)
    SC = screening(raw, a)
    ML, X = ml2_rule(C, raw, a)
    S.to_csv(out / "stride_decision.csv", index=False)
    figure(S, out, a.margin, a.ceil_share)
    CE.to_csv(out / "ceiling_by_config.csv", index=False)
    CB.to_csv(out / "ceiling_by_band.csv", index=False)
    SC.to_csv(out / "window_screening.csv", index=False)
    ML.to_csv(out / "silhouette_sensitivity.csv", index=False)

    # pre-stated rule
    elig = []
    for s, g in S.groupby("stride"):
        full_circle = bool((g["windows"] * g["window_span_deg"]).min() >= 359.9)
        sat = float(g["ceiling_lin1"].max())
        elig.append(dict(stride=s, full_circle=full_circle, max_lin1_ceiling=sat, eligible=full_circle and sat < a.ceil_share,
                         reliability=float(g["split_half_r_all16"].iloc[0])))
    E = pd.DataFrame(elig)
    best = None
    ok = E[E["eligible"]]
    if len(ok):
        top = ok["reliability"].max()
        best = int(ok[ok["reliability"] >= top - 0.05]["stride"].min())
    E.to_csv(out / "stride_rule.csv", index=False)
    (out / "decision.json").write_text(json.dumps(dict(chosen_stride=best, rule=E.to_dict("records"), args={k: str(v) for k, v in vars(a).items()}), indent=1))
    print(S.round(3).to_string())
    print(E.round(3).to_string())
    print("chosen stride by rule:", best)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
