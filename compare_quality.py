#!/usr/bin/env python3
"""
compare_quality.py - temporal stability (BLTI, analyze_main.py) vs static quality (PSNR, psnr_main.py), stage 1: rot-y.

The 100 PSNR views of rot-y (frames 0, 10, ..., 990) are the 100 directions of the static quality study of Hrycak et
al. References as in that study: true sampling vs the Trilinear level-0 rendering (analytic for ML); virtual sampling
vs the same method with 15 times the true samples.

Part 1, reproduction of the static results of Hrycak et al. (all eight scenes, as in the paper)
  true sampling     PSNR difference to Trilinear at the same rate, averaged over the scenes (and the 100 views);
                    methods ranked by it; with the number of scenes in which the method is above Trilinear.
  virtual sampling  per scene, method, lighting and count: which VS type has the highest PSNR, and the three statements
                    of the paper: with lighting Catmull-Rom VS above Hermite VS; monotone Hermite VS not above Hermite VS;
                    linear VS lowest. Counted over the cases (scene x method x count).
Part 2, temporal vs static (per band; both sides on the same scenes: those with a temporal verdict for every compared
configuration in that band)
  true sampling     per lighting, rate and band: the five methods ranked by the scene mean of the static difference to
                    Trilinear (higher = better) and by the scene mean of the temporal score (lower = more stable), with
                    the win counts of both sides and the Spearman rank correlation of the two rankings.
  virtual sampling  per method, lighting, count and band: the four VS types ranked by the scene mean of PSNR (vs the
                    same method at 15x) and of the temporal score (vs the same method at rate 15), with the number of
                    scenes in which each type is best on each side and the Spearman rank correlation.
Appendix, static ranking per motion (optional, --psnr-roots): the static rankings of part 1 (scene means, all scenes)
  for every motion, each compared with rot-y by the Spearman rank correlation. If the static ranking does not change
  with the motion, the agreement of the temporal verdicts with rot-y (agreement_with_roty.csv of analyze_main.py)
  carries the temporal-vs-static relation of rot-y over to the other motions. A scene with an infinite PSNR in a motion
  (target identical to its reference) is left out of that motion and listed.
Translation (stage 3, with --psnr-roots): the static ranking changes with translation, so part 2 is also run for
  trans-x and trans-y (PSNR of the 100 views of each translation; temporal cells that pass the translation gate).

    python compare_quality.py --cells results/cells.csv --psnr-ts psnr/ts_shared/rot-y/psnr_config.csv \
        --psnr-vs psnr/vs/rot-y/psnr_config.csv --out results/quality_rot-y
    python compare_quality.py ... --psnr-roots psnr psnr_transC      (appendix: all motions)
    python compare_quality.py --selftest
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TS = ["cr", "quadB", "quadBf", "cubicB", "cubicBf"]
METHODS = ["lin"] + TS
VTYPES = ["linvs", "crvs", "hermvs", "monhermvs"]
COUNTS = [1, 3, 6, 12]
RATES = [1, 5, 10, 15]
BANDS = list(range(1, 9))
VERDICT = ("better", "worse", "tie")
MOTION = "rot-y"


def lit_name(x):
    return "lit" if bool(x) else "unlit"


def load_psnr(path):
    p = pd.read_csv(path)
    p["lighting"] = p["lighting_enabled"].map(lit_name)
    p["scene"] = p["dataset_name"].astype(str)
    if (p.get("n_inf", 0) > 0).any():
        raise SystemExit(f"{path}: infinite PSNR values; exclude those scenes first")
    return p


def spearman(a, b):
    a, b = pd.Series(a).rank(), pd.Series(b).rank()
    if a.nunique() < 2 or b.nunique() < 2:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def order_string(names, values, ascending):
    s = pd.Series(values, index=names).sort_values(ascending=ascending)
    return " > ".join(s.index)


# ------------------------------------------------------------------------------------------------ part 1
def reproduce_ts(P):
    rows = []
    for (lt, r), g in P.groupby(["lighting", "true_samples"]):
        w = g.pivot_table(index="scene", columns="method", values="mean_psnr_db")
        d = w[TS].sub(w["lin"], axis=0)
        for m in TS:
            rows.append(dict(lighting=lt, rate=int(r), method=m, n_scenes=int(d[m].notna().sum()),
                             mean_dpsnr_db=float(d[m].mean()), min_dpsnr_db=float(d[m].min()),
                             max_dpsnr_db=float(d[m].max()), scenes_above_lin=int((d[m] > 0).sum())))
    t = pd.DataFrame(rows)
    t["rank"] = t.groupby(["lighting", "rate"]).mean_dpsnr_db.rank(ascending=False).astype(int)
    return t


def reproduce_vs(V):
    w = V.pivot_table(index=["scene", "method", "lighting", "virtual_samples"], columns="virtual_sampling_method",
                      values="mean_psnr_db")[VTYPES]
    best = w.idxmax(axis=1)
    rows = []
    for lt in ("unlit", "lit"):
        x = w.xs(lt, level="lighting")
        b = best.xs(lt, level="lighting")
        rows.append(dict(lighting=lt, cases=len(x),
                         crvs_above_hermvs=int((x.crvs > x.hermvs).sum()),
                         monhermvs_not_above_hermvs=int((x.monhermvs <= x.hermvs).sum()),
                         linvs_lowest=int((x.linvs == x.min(axis=1)).sum()),
                         **{f"best_{v}": int((b == v).sum()) for v in VTYPES},
                         **{f"mean_psnr_{v}": float(x[v].mean()) for v in VTYPES}))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ part 2
def compare_ts(C, P, motion=MOTION):
    c = C[(C.family == "ts") & (C.motion == motion)]
    rows = []
    for (lt, r, k), g in c.groupby(["lighting", "rate", "band"]):
        ok = g[g.status.isin(VERDICT)]
        scenes = sorted(set.intersection(*[set(ok[ok.method == m].scene) for m in TS])) if not ok.empty else []
        if not scenes:
            continue
        tw = ok[ok.scene.isin(scenes)].pivot_table(index="scene", columns="method", values="score_log")[TS]
        pw = P[(P.lighting == lt) & (P.true_samples == r) & P.scene.isin(scenes)].pivot_table(
            index="scene", columns="method", values="mean_psnr_db")
        sd = pw[TS].sub(pw["lin"], axis=0).loc[scenes]
        tm, sm = tw.mean(), sd.mean()
        rows.append(dict(lighting=lt, rate=int(r), band=int(k), n_scenes=len(scenes), scenes=" ".join(scenes),
                         static_order=order_string(TS, sm.values, ascending=False),
                         temporal_order=order_string(TS, tm.values, ascending=True),
                         spearman=spearman(-sm.values, tm.values),
                         **{f"static_mean_db_{m}": float(sm[m]) for m in TS},
                         **{f"temporal_mean_pct_{m}": float(100 * (np.exp(tm[m]) - 1)) for m in TS},
                         **{f"static_wins_{m}": int((sd[m] > 0).sum()) for m in TS},
                         **{f"temporal_wins_{m}": int((tw[m] < 0).sum()) for m in TS}))
    return pd.DataFrame(rows)


def compare_vs(C, V, motion=MOTION):
    c = C[(C.family == "vs") & (C.motion == motion)]
    rows = []
    for (m, lt, n, k), g in c.groupby(["method", "lighting", "count", "band"]):
        ok = g[g.status.isin(VERDICT)]
        scenes = sorted(set.intersection(*[set(ok[ok.vmethod == v].scene) for v in VTYPES])) if not ok.empty else []
        if not scenes:
            continue
        tw = ok[ok.scene.isin(scenes)].pivot_table(index="scene", columns="vmethod", values="score_log")[VTYPES]
        pw = V[(V.method == m) & (V.lighting == lt) & (V.virtual_samples == n) & V.scene.isin(scenes)].pivot_table(
            index="scene", columns="virtual_sampling_method", values="mean_psnr_db")[VTYPES].loc[scenes]
        tm, sm = tw.mean(), pw.mean()
        tb, sb = tw.idxmin(axis=1), pw.idxmax(axis=1)
        rows.append(dict(method=m, lighting=lt, count=int(n), band=int(k), n_scenes=len(scenes), scenes=" ".join(scenes),
                         static_order=order_string(VTYPES, sm.values, ascending=False),
                         temporal_order=order_string(VTYPES, tm.values, ascending=True),
                         spearman=spearman(-sm.values, tm.values),
                         **{f"static_mean_db_{v}": float(sm[v]) for v in VTYPES},
                         **{f"temporal_mean_pct_{v}": float(100 * (np.exp(tm[v]) - 1)) for v in VTYPES},
                         **{f"static_best_{v}": int((sb == v).sum()) for v in VTYPES},
                         **{f"temporal_best_{v}": int((tb == v).sum()) for v in VTYPES}))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ appendix
MOTIONS = ["rot-x", "rot-y", "rot-diag", "trans-x", "trans-y"]


def load_motion(roots, kind, motion):
    """psnr_config.csv of one motion from all roots (translation is split over two roots); scenes with an infinite
    PSNR in this motion are left out and returned."""
    parts = [pd.read_csv(Path(r) / kind / motion / "psnr_config.csv") for r in roots
             if (Path(r) / kind / motion / "psnr_config.csv").exists()]
    if not parts:
        return None, []
    p = pd.concat(parts, ignore_index=True)
    p["lighting"] = p["lighting_enabled"].map(lit_name)
    p["scene"] = p["dataset_name"].astype(str)
    bad = sorted(set(p.loc[p.n_inf > 0, "scene"]))
    return p[~p.scene.isin(bad)], bad


def static_by_motion(roots):
    ts_rows, vs_rows, dropped = [], [], []
    for mo in MOTIONS:
        P, bp = load_motion(roots, "ts_shared", mo)
        V, bv = load_motion(roots, "vs", mo)
        for kind, b in (("ts", bp), ("vs", bv)):
            if b:
                dropped.append(dict(motion=mo, psnr=kind, scenes_left_out=" ".join(b)))
        if P is not None:
            r = reproduce_ts(P)
            for (lt, rt), g in r.groupby(["lighting", "rate"]):
                g = g.set_index("method").loc[TS]
                ts_rows.append(dict(motion=mo, lighting=lt, rate=int(rt), n_scenes=int(g.n_scenes.max()),
                                    order=order_string(TS, g.mean_dpsnr_db.values, ascending=False),
                                    **{f"mean_dpsnr_db_{m}": float(g.mean_dpsnr_db[m]) for m in TS}))
        if V is not None:
            w = V.pivot_table(index=["method", "lighting", "virtual_samples"], columns="virtual_sampling_method",
                              values="mean_psnr_db", aggfunc="mean")[VTYPES]
            for (m, lt, n), x in w.iterrows():
                vs_rows.append(dict(motion=mo, method=m, lighting=lt, count=int(n),
                                    order=order_string(VTYPES, x.values, ascending=False),
                                    **{f"mean_psnr_db_{v}": float(x[v]) for v in VTYPES}))
    ts, vs = pd.DataFrame(ts_rows), pd.DataFrame(vs_rows)

    def vs_roty(t, key, cols):
        ref = t[t.motion == "rot-y"][key + cols + ["order"]].rename(columns={c: c + "_roty" for c in cols + ["order"]})
        t = t.merge(ref, on=key, how="left")
        t["spearman_vs_roty"] = [spearman(np.asarray([r[c] for c in cols], float), np.asarray([r[c + "_roty"] for c in cols], float))
                                 for _, r in t.iterrows()]
        t["same_order_as_roty"] = t.order == t.order_roty
        return t.drop(columns=[c + "_roty" for c in cols])

    if not ts.empty:
        ts = vs_roty(ts, ["lighting", "rate"], [f"mean_dpsnr_db_{m}" for m in TS])
    if not vs.empty:
        vs = vs_roty(vs, ["method", "lighting", "count"], [f"mean_psnr_db_{v}" for v in VTYPES])
    return ts, vs, pd.DataFrame(dropped)


# ------------------------------------------------------------------------------------------------ run
def tbl(t, cols=None):
    if t is None or t.empty:
        return "(none)"
    t = t[cols] if cols else t
    return "```\n" + t.to_string(index=False, float_format=lambda x: f"{x:.2f}") + "\n```"


def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    C = pd.read_csv(a.cells)
    P, V = load_psnr(a.psnr_ts), load_psnr(a.psnr_vs)
    rts, rvs = reproduce_ts(P), reproduce_vs(V)
    cts, cvs = compare_ts(C, P), compare_vs(C, V)
    for name, t in (("reproduction_ts", rts), ("reproduction_vs", rvs), ("comparison_ts", cts), ("comparison_vs", cvs)):
        t.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
    rank_ts = rts.pivot_table(index=["lighting", "rate"], columns="method", values="rank").reset_index()
    md = ["# Temporal vs static quality, rot-y (stage 1)", "",
          "Static: PSNR on the 100 rot-y views (the directions of Hrycak et al.). Temporal: BLTI score (analyze_main.py). "
          "Static higher = better; temporal lower = more stable. Rankings use the scene means; win counts alongside. "
          "Spearman: +1 = the two rankings agree, -1 = reversed.", "",
          "## Part 1: reproduction of the static results of Hrycak et al. (all eight scenes)",
          "True sampling, PSNR difference to Trilinear (scene mean, dB), scenes above Trilinear, rank:",
          tbl(rts), "Ranks:", tbl(rank_ts),
          "Virtual sampling, cases = scene x method x count:", tbl(rvs), "",
          "## Part 2: true sampling, static vs temporal ranking per band (same scenes on both sides)",
          tbl(cts, ["lighting", "rate", "band", "n_scenes", "static_order", "temporal_order", "spearman"]), "",
          "## Part 2: virtual sampling, static vs temporal ranking of the VS types per band",
          tbl(cvs, ["method", "lighting", "count", "band", "n_scenes", "static_order", "temporal_order", "spearman"])]
    summary = dict(
        ts_spearman_median={lt: float(g.spearman.median()) for lt, g in cts.groupby("lighting")},
        vs_spearman_median={lt: float(g.spearman.median()) for lt, g in cvs.groupby("lighting")},
        rows=dict(comparison_ts=len(cts), comparison_vs=len(cvs)))
    if getattr(a, "psnr_roots", None):
        sts, svs, sdrop = static_by_motion(a.psnr_roots)
        for name, t in (("static_by_motion_ts", sts), ("static_by_motion_vs", svs), ("static_by_motion_left_out", sdrop)):
            t.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
        agg = svs.groupby(["motion", "lighting"]).agg(cases=("order", "size"), same_order_as_roty=("same_order_as_roty", "sum"),
                                                      spearman_median=("spearman_vs_roty", "median")).reset_index()
        md += ["", "## Appendix: static ranking per motion (scene means, all scenes), compared with rot-y",
               "Scenes left out of a motion (infinite PSNR):", tbl(sdrop),
               "True sampling:", tbl(sts, ["motion", "lighting", "rate", "n_scenes", "order", "same_order_as_roty", "spearman_vs_roty"]),
               "Virtual sampling (cases = method x count), order of the four VS types:", tbl(agg)]
        tr_ts, tr_vs = [], []
        for mo in ("trans-x", "trans-y"):
            Pm, _ = load_motion(a.psnr_roots, "ts_shared", mo)
            Vm, _ = load_motion(a.psnr_roots, "vs", mo)
            if Pm is not None:
                x = compare_ts(C, Pm, mo)
                if not x.empty:
                    tr_ts.append(x.assign(motion=mo))
            if Vm is not None:
                x = compare_vs(C, Vm, mo)
                if not x.empty:
                    tr_vs.append(x.assign(motion=mo))
        tts = pd.concat(tr_ts, ignore_index=True) if tr_ts else pd.DataFrame()
        tvs = pd.concat(tr_vs, ignore_index=True) if tr_vs else pd.DataFrame()
        tts.to_csv(out / "comparison_ts_translation.csv", index=False, float_format="%.4f")
        tvs.to_csv(out / "comparison_vs_translation.csv", index=False, float_format="%.4f")
        md += ["", "## Translation (stage 3): true sampling, static vs temporal ranking per band (cells that pass the gate)",
               tbl(tts, ["motion", "lighting", "rate", "band", "n_scenes", "static_order", "temporal_order", "spearman"]
                   if not tts.empty else None), "",
               "## Translation (stage 3): virtual sampling, static vs temporal ranking of the VS types per band",
               tbl(tvs, ["motion", "method", "lighting", "count", "band", "n_scenes", "static_order", "temporal_order", "spearman"]
                   if not tvs.empty else None)]
        summary["translation"] = dict(
            ts_rows=len(tts), vs_rows=len(tvs),
            ts_spearman_median={f"{m} {l}": float(g.spearman.median()) for (m, l), g in tts.groupby(["motion", "lighting"])} if not tts.empty else {},
            vs_spearman_median={f"{m} {l}": float(g.spearman.median()) for (m, l), g in tvs.groupby(["motion", "lighting"])} if not tvs.empty else {},
            ts_n_scenes_range=[int(tts.n_scenes.min()), int(tts.n_scenes.max())] if not tts.empty else [],
            vs_n_scenes_range=[int(tvs.n_scenes.min()), int(tvs.n_scenes.max())] if not tvs.empty else [])
        summary["static_by_motion"] = dict(
            ts_same_order_as_roty=f"{int(sts.same_order_as_roty.sum())} of {len(sts)}",
            ts_spearman_min=float(sts.spearman_vs_roty.min()),
            vs_same_order_as_roty=f"{int(svs.same_order_as_roty.sum())} of {len(svs)}",
            vs_spearman_median=float(svs.spearman_vs_roty.median()))
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print("written to", out)
    return 0


# ------------------------------------------------------------------------------------------------ selftest
def selftest():
    """known truth: static order cubicBf > quadBf > cr > quadB > cubicB; temporal order exactly reversed;
    VS: static crvs > hermvs > monhermvs > linvs, temporal the same order."""
    import tempfile
    rng = np.random.default_rng(2)
    scenes = ["S1", "S2", "S3", "S4", "S5"]
    s_eff = {"lin": 0, "cubicBf": 3, "quadBf": 2, "cr": 1, "quadB": -1, "cubicB": -2}
    t_eff = {"cubicBf": 0.3, "quadBf": 0.2, "cr": 0.1, "quadB": -0.1, "cubicB": -0.2}
    vs_s = {"crvs": 3, "hermvs": 2, "monhermvs": 1, "linvs": 0}
    vs_t = {"crvs": 0.1, "hermvs": 0.2, "monhermvs": 0.3, "linvs": 0.4}
    P, V, C = [], [], []
    for sc in scenes:
        for lt in (False, True):
            for r in RATES:
                for m in METHODS:
                    P.append(dict(dataset_name=sc, lighting_enabled=lt, true_samples=r, method=m, n_inf=0,
                                  mean_psnr_db=30 + s_eff[m] + rng.normal(0, 0.05)))
                for m in TS:
                    for k in BANDS:
                        C.append(dict(family="ts", motion=MOTION, lighting=lit_name(lt), rate=r, band=k, scene=sc,
                                      method=m, vmethod="none", count=0, status="better" if t_eff[m] < 0 else "worse",
                                      score_log=t_eff[m] + rng.normal(0, 0.01)))
            for m in METHODS:
                for n in COUNTS:
                    for v in VTYPES:
                        V.append(dict(dataset_name=sc, lighting_enabled=lt, method=m, virtual_samples=n,
                                      virtual_sampling_method=v, n_inf=0, mean_psnr_db=25 + vs_s[v] + rng.normal(0, 0.05)))
                        for k in BANDS:
                            C.append(dict(family="vs", motion=MOTION, lighting=lit_name(lt), rate=1, band=k, scene=sc,
                                          method=m, vmethod=v, count=n, status="worse",
                                          score_log=vs_t[v] + rng.normal(0, 0.01)))
    C = pd.DataFrame(C)
    C.loc[(C.scene == "S5") & (C.family == "ts") & (C.method == "cr") & (C.band == 8), "status"] = "saturated"
    with tempfile.TemporaryDirectory() as d:
        pd.DataFrame(P).to_csv(Path(d) / "ts.csv", index=False)
        pd.DataFrame(V).to_csv(Path(d) / "vs.csv", index=False)
        C.to_csv(Path(d) / "cells.csv", index=False)
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            run(argparse.Namespace(cells=str(Path(d) / "cells.csv"), psnr_ts=str(Path(d) / "ts.csv"),
                                   psnr_vs=str(Path(d) / "vs.csv"), out=str(Path(d) / "out")))
        cts = pd.read_csv(Path(d) / "out" / "comparison_ts.csv")
        cvs = pd.read_csv(Path(d) / "out" / "comparison_vs.csv")
        rts = pd.read_csv(Path(d) / "out" / "reproduction_ts.csv")
        rvs = pd.read_csv(Path(d) / "out" / "reproduction_vs.csv")
        # appendix: two motions with the same static ranking, one (rot-x) with quadB and cubicB swapped and an infinite scene
        root = Path(d) / "psnr"
        for mo in ("rot-y", "rot-x"):
            for kind, src in (("ts_shared", "ts.csv"), ("vs", "vs.csv")):
                q = pd.read_csv(Path(d) / src)
                if mo == "rot-x" and kind == "ts_shared":
                    q.loc[q.method == "quadB", "mean_psnr_db"] -= 2.0
                    q.loc[(q.dataset_name == "S1"), "n_inf"] = 1
                (root / kind / mo).mkdir(parents=True, exist_ok=True)
                q.to_csv(root / kind / mo / "psnr_config.csv", index=False)
        sts, svs, sdrop = static_by_motion([root])
        Ct = C.copy()
        Ct["motion"] = "trans-x"
        cts_tr = compare_ts(Ct, load_psnr(Path(d) / "ts.csv"), "trans-x")
        cts_none = compare_ts(Ct, load_psnr(Path(d) / "ts.csv"))
    checks = [
        ("reproduction: static ranking cubicBf, quadBf, cr, quadB, cubicB",
         (rts[rts.lighting == "lit"].set_index(["rate", "method"]).loc[1].sort_values("rank").index.tolist()
          == ["cubicBf", "quadBf", "cr", "quadB", "cubicB"])),
        ("ts: temporal order is the reverse of the static order (spearman -1)", np.allclose(cts.spearman, -1)),
        ("ts: a scene saturated for one method is dropped for all methods in that band",
         (cts[cts.band == 8].n_scenes == 4).all() and (cts[cts.band != 8].n_scenes == 5).all()),
        ("vs: static and temporal orders agree (spearman +1)", np.allclose(cvs.spearman, 1)),
        ("vs reproduction: crvs above hermvs and linvs lowest in every case",
         (rvs.crvs_above_hermvs == rvs.cases).all() and (rvs.linvs_lowest == rvs.cases).all()),
        ("appendix: rot-y identical to itself, rot-x with quadB/cubicB swapped differs",
         sts[sts.motion == "rot-y"].same_order_as_roty.all() and not sts[sts.motion == "rot-x"].same_order_as_roty.any()
         and (sts[sts.motion == "rot-x"].spearman_vs_roty < 1).all()),
        ("appendix: scene with infinite PSNR left out of that motion only",
         list(sdrop.scenes_left_out) == ["S1"] and (sts[sts.motion == "rot-x"].n_scenes == 4).all()
         and (sts[sts.motion == "rot-y"].n_scenes == 5).all()),
        ("appendix: VS orders identical in both motions", svs.same_order_as_roty.all()),
        ("translation: part 2 runs on the chosen motion only", len(cts_tr) == len(cts) and cts_none.empty),
    ]
    for n, ok in checks:
        print(("PASS " if ok else "FAIL ") + n)
    return 0 if all(ok for _, ok in checks) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells")
    ap.add_argument("--psnr-ts")
    ap.add_argument("--psnr-vs")
    ap.add_argument("--psnr-roots", nargs="+", help="psnr_main.py output roots for the appendix (all motions)")
    ap.add_argument("--out", default="quality_rot-y")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not (a.cells and a.psnr_ts and a.psnr_vs):
        ap.error("--cells, --psnr-ts and --psnr-vs are required")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
