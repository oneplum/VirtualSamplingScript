#!/usr/bin/env python3
"""
pilot_analysis.py - pilot of the temporal-coherence experiment (BLTI). It selects the render step and reports the
measurement checks that the main analysis uses.

Known contrast: Trilinear at rate 15 vs rate 1 (more samples along the ray reduce ray-step artifacts). No compared
method (Catmull-Rom, B-splines, virtual sampling) enters the pilot, so no decision made here can favour one of them.

Fixed by design (not decided here): sigma0 0.5, K 9, bands 1-8, windows of 100 frames, border 16 px, window validity
and hard-edge rules, ceiling rule.

Decided here
  render step       for rotation and for translation, among 1, 2 and 5 times the rendered step
                    (0.36 / 0.72 / 1.8 deg per frame; 0.001 / 0.002 / 0.005 per frame).
  translation gate  per scene, lighting, translation motion and band, at the rendered step (ten windows): BLTI is
                    applicable to the translation if the known contrast shows rate 15 more stable in >= 9 of the 10
                    windows (gate "pass"); otherwise "fail"; cells that are excluded, insufficient or saturated cannot
                    be evaluated. The main analysis reads this table (translation_gate.csv) and reports translation
                    results only in the cells that pass. It is a check of the measurement with the known contrast,
                    not a comparison of methods.

Analysis unit and verdicts (the same as in the main analysis)
  score    per scene, lighting, motion, band: mean over the windows of log(theta_rate15 / theta_rate1), paired within
           each window. Negative = rate 15 more stable. The windows cover the whole orbit (whole translation path), so
           the score is an orbit mean. Reported with the number of windows that have the same sign (descriptive).
  verdict  the sign of the score: rate 15 better (score < 0) or worse (score > 0).
  scenes   counts over the eight scenes; descriptive, no test across scenes.
  Cell status: excluded (hard-edge rule), insufficient (a window removed by the validity rule: the score no longer
  covers the whole orbit), saturated (>= 50 % of the windows of rate 1 or rate 15 at the ceiling), better, worse.

Step rule, per motion family (rotation: rot-x/rot-y/rot-diag; translation: trans-x/trans-y). Every window has 100
frames at every step, so the windows are measured with the same precision; steps 1, 2 and 5 give 10, 5 and 2 windows
that all cover the whole orbit, so their scores are comparable orbit means. A cell (scene x lighting x motion x band)
counts only if it is eligible (not excluded, insufficient or saturated) at every step. For a larger step, count the
cells in which the known contrast is at least as strong as at the smallest step (score_step <= score_smallest). The
largest step for which this holds in at least half of the cells is chosen; otherwise the smallest step. If the step
has no effect, each cell holds with probability about 1/2, and either choice is acceptable.

Input
  --blti     blti.py output directories, one per step, windows of 100 frames tiling the 1,000 rendered frames:
               python blti.py -i <pilot_renders> -o blti_s1 --strides 1 --window 100 --hop 100 --sigma0 0.5 --K 9 --border 16
               python blti.py -i <pilot_renders> -o blti_s2 --strides 2 --window 100 --hop 200 --sigma0 0.5 --K 9 --border 16
               python blti.py -i <pilot_renders> -o blti_s5 --strides 5 --window 100 --hop 500 --sigma0 0.5 --K 9 --border 16
  --renders  (optional) pilot render root: image motion per frame step (optical flow), an image-based check that does
             not use BLTI.

    python pilot_analysis.py --blti blti_s1 blti_s2 blti_s5 --renders <pilot_renders> --out pilot_report
    python pilot_analysis.py --selftest
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------------------------ design and rules
ROT = ["rot-x", "rot-y", "rot-diag"]
TRANS = ["trans-x", "trans-y"]
FAMILIES = {"rotation": ROT, "translation": TRANS}
STEP_UNIT = {"rotation": (0.36, "deg"), "translation": (0.001, "per frame")}  # rendered step
ORTHO = ["Head1", "Head2", "Aneurism1", "Aneurism2"]  # orthographic scenes; the others are perspective
LO, HI = 1, 15                                         # known contrast: Trilinear rate 1 vs rate 15
BANDS = list(range(1, 9))                              # band 0 (sigma 0.5-0.71 px) is undersampled on the pixel grid
N_FRAMES = 1000                                        # rendered frames per sequence (one orbit / one path)
WIN_FRAMES = 100                                       # frames per window (of the strided sequence)
STEP_SHARE = 0.5                                       # step rule: share of cells with a contrast at least as strong
CEIL = 0.9 * math.sqrt(3)                              # a window is at the ceiling at theta >= this
CEIL_SHARE = 0.5                                       # saturated if >= this share of the windows of either rate
MAX_BORDER, MIN_EDGE = 0.5, 0.002                      # window validity (image-based)
MAX_HARDEDGE = 0.03                                    # scene exclusion: median share of edge weight on hard boundaries
N_DRAW = 500                                           # random window subsets per k (sequence-count check)
ELIGIBLE = ("better", "worse")
GATE_K = 9                                             # translation gate: rate 15 better in >= 9 of 10 windows


def n_windows(stride):
    return N_FRAMES // (WIN_FRAMES * int(stride))


# ------------------------------------------------------------------------------------------------ loading
def read_tables(paths):
    files = []
    for p in map(Path, paths):
        files += [f for f in sorted(p.rglob("*")) if f.suffix in (".parquet", ".csv") and "per_frame" not in f.parts] \
            if p.is_dir() else [p]
    if not files:
        raise SystemExit("no .parquet/.csv files found in --blti")
    df = pd.concat([pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f) for f in files], ignore_index=True)
    df["scene"] = df["dataset_name"].astype(str)
    lit = df["lighting_enabled"]
    if lit.dtype == object:
        lit = lit.astype(str).str.lower().isin(["true", "l", "1", "lit", "yes"])
    df["lit"] = np.where(lit.astype(bool), "lit", "unlit")
    df["rate"] = df["true_samples"].astype(int)
    df["motion"] = df["trans_type"].astype(str) + "-" + df["trans_axis"].astype(str)
    df["stride"] = df["stride"].astype(int)
    df["start_frame"] = df["start_frame"].astype(int)
    df = df[(df["method"].astype(str) == "lin") & df["rate"].isin([LO, HI])].copy()
    wl = df["window_len"].astype(int).unique()
    if len(wl) != 1 or int(wl[0]) != WIN_FRAMES:
        raise SystemExit(f"every step must use windows of {WIN_FRAMES} frames; found {sorted(wl)}")
    missing = [f"blti_{k}" for k in BANDS if f"blti_{k}" not in df]
    if missing:
        raise SystemExit(f"missing BLTI bands {missing}: compute with K >= {max(BANDS) + 1}")
    print(f"read {len(files)} file(s), {len(df)} Trilinear rows; strides {sorted(df.stride.unique())}")
    return df


# ------------------------------------------------------------------------------------------------ validity
def validity(df):
    """window rule (image-based, both rates alike) and hard-edge scene exclusion."""
    key = ["scene", "lit", "motion", "stride", "start_frame"]
    bad = (df["edge_mass_min"] < MIN_EDGE) | (df["border_mass_max"] > MAX_BORDER)
    df = df.assign(bad=bad.groupby([df[k] for k in key]).transform("any"))
    dropped = (df[df.bad].groupby(["scene", "lit", "motion", "stride"])["start_frame"]
               .apply(lambda s: " ".join(map(str, sorted(s.unique())))).rename("dropped_window_starts").reset_index())
    s1 = df[df.stride == df.stride.min()]
    if s1["hardedge_wmass_mean"].isna().any():
        raise SystemExit("hardedge_wmass_mean contains NaN: compute the pilot BLTI without --no-sil")
    he = s1.groupby(["scene", "lit"])["hardedge_wmass_mean"].median().rename("hardedge_median").reset_index()
    he["excluded"] = he.hardedge_median >= MAX_HARDEDGE
    keep, ex = he[~he.excluded].hardedge_median, he[he.excluded].hardedge_median
    he_range = [float(keep.max()) if len(keep) else 0.0, float(ex.min()) if len(ex) else float("inf")]
    return df, dropped, he, he_range


# ------------------------------------------------------------------------------------------------ cells
def cells(df, excl_set):
    """one row per (scene, lit, motion, stride, band): score, same-sign windows and status."""
    rows = []
    for (sc, lt, mo, st), g in df.groupby(["scene", "lit", "motion", "stride"]):
        a = g[g.rate == HI].set_index("start_frame")
        b = g[g.rate == LO].set_index("start_frame")
        starts = sorted(set(a.index) & set(b.index))
        bad = set(g.loc[g.bad, "start_frame"])
        good = [s for s in starts if s not in bad]
        insufficient = len(good) < n_windows(st)
        for k in BANDS:
            c = f"blti_{k}"
            ta, tb = a.loc[good, c].to_numpy(float), b.loc[good, c].to_numpy(float)
            d = np.log(np.clip(ta, 1e-9, None)) - np.log(np.clip(tb, 1e-9, None))
            score = float(d.mean()) if len(d) else np.nan
            sat_hi = float((ta >= CEIL).mean()) if len(ta) else np.nan
            sat_lo = float((tb >= CEIL).mean()) if len(tb) else np.nan
            if (sc, lt) in excl_set:
                status = "excluded"
            elif insufficient:
                status = "insufficient"
            elif max(sat_hi, sat_lo) >= CEIL_SHARE:
                status = "saturated"
            else:
                status = "better" if score < 0 else "worse"
            rows.append(dict(scene=sc, lighting=lt, motion=mo, stride=int(st), band=k,
                             projection="orthographic" if sc in ORTHO else "perspective",
                             n_windows=len(good), windows_same_sign=int((np.sign(d) == np.sign(score)).sum()) if len(d) else 0,
                             windows_better=int((d < 0).sum()),
                             score_log=score, score_pct=float(100 * (np.exp(score) - 1)) if len(d) else np.nan,
                             sd_log=float(d.std(ddof=1)) if len(d) > 1 else np.nan,
                             ceiling_share_rate1=sat_lo, ceiling_share_rate15=sat_hi, status=status))
    return pd.DataFrame(rows)


def choose_step(C):
    """per motion family: share of common eligible cells whose contrast at a larger stride is at least as strong as
    at the smallest stride; the largest stride with share >= STEP_SHARE, otherwise the smallest."""
    out, rows = {}, []
    strides = sorted(int(s) for s in C.stride.unique())
    s0 = strides[0]
    key = ["scene", "lighting", "motion", "band"]
    for fam, motions in FAMILIES.items():
        c = C[C.motion.isin(motions)]
        if c.empty:
            continue
        ok = c.assign(e=c.status.isin(ELIGIBLE)).pivot_table(index=key, columns="stride", values="e", aggfunc="all")
        ok = ok.reindex(columns=strides).fillna(False).astype(bool)
        common = ok[ok.all(axis=1)].index
        sc = c.pivot_table(index=key, columns="stride", values="score_log").reindex(index=common, columns=strides)
        chosen, share = s0, {}
        for st in strides:
            share[st] = float((sc[st] <= sc[s0]).mean()) if len(common) else np.nan
            rows.append(dict(family=fam, stride=st, step=st * STEP_UNIT[fam][0], unit=STEP_UNIT[fam][1],
                             windows=n_windows(st), common_cells=len(common),
                             median_score_pct=float(100 * (np.exp(sc[st].median()) - 1)) if len(common) else np.nan,
                             cells_better=int((sc[st] < 0).sum()),
                             share_at_least_as_strong_as_smallest=share[st]))
            if st > s0 and share[st] >= STEP_SHARE:
                chosen = st
        out[fam] = dict(stride=int(chosen), step=round(chosen * STEP_UNIT[fam][0], 6), unit=STEP_UNIT[fam][1],
                        common_cells=len(common), share_at_least_as_strong={int(s): share[s] for s in strides})
    return out, pd.DataFrame(rows)


def translation_gate(C):
    """per scene, lighting, translation motion and band at stride 1 (the rendered step, ten windows)."""
    g = C[(C.stride == 1) & C.motion.isin(TRANS)].copy()
    g["gate"] = np.where(g.status.isin(ELIGIBLE), np.where(g.windows_better >= GATE_K, "pass", "fail"), g.status)
    cols = ["scene", "lighting", "motion", "band", "projection", "n_windows", "windows_better", "score_log",
            "ceiling_share_rate1", "ceiling_share_rate15", "gate"]
    return g[cols].sort_values(["lighting", "motion", "scene", "band"]).reset_index(drop=True)


def scene_counts(C):
    """counts over scenes per stride, lighting, motion, band (the 'count scenes' level)."""
    t = C.groupby(["stride", "lighting", "motion", "band", "status"]).size().unstack("status", fill_value=0)
    cols = ["better", "worse", "saturated", "insufficient", "excluded"]
    for s in cols:
        if s not in t:
            t[s] = 0
    return t[cols].reset_index()


def window_resampling(df, C, rng):
    """with only k of the ten stride-1 windows (random subsets): 95th-percentile error of the score and share of
    subsets whose score has the same sign as with all ten (eligible rotation cells)."""
    d = df[(df.stride == 1) & df.motion.isin(ROT) & ~df.bad]
    elig = C[(C.stride == 1) & C.motion.isin(ROT) & C.status.isin(ELIGIBLE)]
    elig = set(map(tuple, elig[["scene", "lighting", "motion", "band"]].to_numpy()))
    rows = []
    for (sc, lt, mo), g in d.groupby(["scene", "lit", "motion"]):
        a = g[g.rate == HI].set_index("start_frame").sort_index()
        b = g[g.rate == LO].set_index("start_frame").sort_index()
        for k in BANDS:
            if (sc, lt, mo, k) not in elig:
                continue
            x = (np.log(a[f"blti_{k}"]) - np.log(b[f"blti_{k}"])).dropna().to_numpy()
            full = x.mean()
            for n in range(1, len(x) + 1):
                sub = np.array([x[rng.choice(len(x), n, replace=False)].mean() for _ in range(N_DRAW)])
                rows.append(dict(k=n, p95_abs_err_log=float(np.quantile(np.abs(sub - full), 0.95)),
                                 same_sign=float((np.sign(sub) == np.sign(full)).mean())))
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    return t.groupby("k").agg(err_median=("p95_abs_err_log", "median"), err_max=("p95_abs_err_log", "max"),
                              same_sign_median=("same_sign", "median"), same_sign_min=("same_sign", "min")).reset_index()


# ------------------------------------------------------------------------------------------------ image motion
def image_motion(root, strides, pairs_every=50):
    """optical-flow displacement between frames t and t+s (s = stride) of the Trilinear rate-15 unlit renders,
    on structured pixels."""
    import cv2
    rows = []
    for seq in sorted(p for p in Path(root).rglob("*") if p.is_dir() and "-lin-n-15-" in p.name):
        frames = sorted(seq.glob("*.png"), key=lambda x: int(x.stem.rsplit("-", 1)[-1]))
        if len(frames) < 2:
            continue
        motion = "-".join(seq.name.split("-")[-2:])
        fam = "rotation" if motion in ROT else "translation"
        gray = {}

        def img(i):
            if i not in gray:
                gray[i] = cv2.cvtColor(cv2.imread(str(frames[i])), cv2.COLOR_BGR2GRAY)
            return gray[i]

        for st in strides:
            mags = []
            for t in range(0, len(frames) - st, pairs_every):
                a, b = img(t), img(t + st)
                flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 5, 7, 1.5, 0)
                g = np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))
                q = np.quantile(g, 0.95)
                mask = g >= 0.25 * q if q > 0 else np.zeros_like(g, bool)
                if mask.sum() > 50:
                    mags.append(np.hypot(flow[..., 0], flow[..., 1])[mask])
            if mags:
                m = np.concatenate(mags)
                rows.append(dict(scene=seq.name.split("-")[0], motion=motion, stride=int(st),
                                 step=st * STEP_UNIT[fam][0], unit=STEP_UNIT[fam][1], pairs=len(mags),
                                 median_px=float(np.median(m)), p90_px=float(np.quantile(m, 0.9)),
                                 p99_px=float(np.quantile(m, 0.99))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ main
def _dumps(obj):
    """json with numpy scalars converted; non-finite floats become null."""
    def conv(x):
        if isinstance(x, dict):
            return {str(k): conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        if isinstance(x, np.generic):
            x = x.item()
        if isinstance(x, float) and not math.isfinite(x):
            return None
        return x
    return json.dumps(conv(obj), indent=1)


def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    df = read_tables(a.blti)
    df, dropped, he, he_range = validity(df)
    excl_set = set(map(tuple, he.loc[he.excluded, ["scene", "lit"]].to_numpy()))
    C = cells(df, excl_set)
    steps, stab = choose_step(C)
    if steps.get("translation", {}).get("stride", 1) != 1:
        print("warning: translation step > rendered step; the gate below is computed at the rendered step and has to be "
              "computed again on renders at the chosen step")
    gate = translation_gate(C)
    counts = scene_counts(C)
    resamp = window_resampling(df, C, rng)
    strides = sorted(int(s) for s in C.stride.unique())
    motion = image_motion(a.renders, strides) if a.renders else pd.DataFrame()

    for name, t in (("cells", C), ("step_comparison", stab), ("translation_gate", gate), ("scene_counts", counts),
                    ("validity_dropped", dropped),
                    ("scene_hardedge", he), ("window_resampling", resamp), ("image_motion", motion)):
        if t is not None and not t.empty:
            t.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")

    dec = dict(
        render_step=steps,
        sequences=dict(windows=n_windows(1), window_frames=WIN_FRAMES, window_deg=WIN_FRAMES * STEP_UNIT["rotation"][0]),
        bands=BANDS,
        excluded_scene_lighting=sorted(f"{s} {l}" for s, l in excl_set),
        hardedge_threshold=MAX_HARDEDGE, hardedge_same_result_between=he_range,
        dropped_windows=dropped.to_dict("records"),
        translation_gate=dict(file="translation_gate.csv", rule=f"rate 15 better in >= {GATE_K} of {n_windows(1)} windows",
                              counts={f"{lt} {pj}": gs.to_dict() for (lt, pj), gs in
                                      gate.groupby(["lighting", "projection"]).gate.value_counts().groupby(level=[0, 1])}),
        rules=dict(STEP_SHARE=STEP_SHARE, CEIL=CEIL, CEIL_SHARE=CEIL_SHARE, MAX_BORDER=MAX_BORDER, MIN_EDGE=MIN_EDGE,
                   MAX_HARDEDGE=MAX_HARDEDGE))
    (out / "decisions.json").write_text(_dumps(dec), encoding="utf-8")

    def tbl(t):
        if t is None or t.empty:
            return "(no data)"
        return "```\n" + t.to_string(index=False, float_format=lambda x: f"{x:.3f}") + "\n```"

    s1 = C[(C.stride == 1) & C.motion.isin(ROT)]
    heat = s1.pivot_table(index=["lighting", "scene"], columns="band", values="score_pct", aggfunc="median")
    md = ["# Pilot report (BLTI)", "",
          "Known contrast: Trilinear rate 15 vs rate 1 (score < 0: rate 15 more stable). Unit: scene; verdict = sign of the score.", "",
          "## Decisions", "```", _dumps(dec), "```", "",
          "## Step: known contrast per stride (cells eligible at every stride)", tbl(stab), "",
          "## Translation gate (scene x band cells per lighting, motion and projection; file translation_gate.csv)",
          tbl(gate.groupby(["lighting", "motion", "projection", "gate"]).size().unstack("gate", fill_value=0).reset_index()), "",
          "## Validity", f"Scene exclusion (median hard-edge share >= {MAX_HARDEDGE}):", tbl(he),
          "Windows removed by the validity rule:", tbl(dropped), "",
          "## Known contrast at stride 1, rotations (score in percent, median over the three axes; rows scene, columns band)",
          tbl(heat.reset_index()), "",
          "## Counts over scenes (stride, lighting, motion, band)", tbl(counts), "",
          "## Ten windows: score with k random windows (95th-percentile error in log; share of subsets with the same sign)",
          tbl(resamp), "",
          "## Image motion per frame step (optical flow, Trilinear rate 15 unlit, structured pixels)", tbl(motion)]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(_dumps(dict(render_step=steps, excluded=dec["excluded_scene_lighting"], hardedge_range=he_range)))
    print("written to", out)
    return 0


# ------------------------------------------------------------------------------------------------ selftest
def _synthetic(stride_factor, seed=3):
    """known truth: rate 15 lowers theta for rotations and lit translations by an amount multiplied by
    stride_factor[stride]; ML2 unlit has hard edges; Aneurism1 lit rate 1 saturates; Tree2 unlit rot-x has a blank
    window at stride 1."""
    rng = np.random.default_rng(seed)
    scenes = ["Head1", "Head2", "Tree1", "Tree2", "Aneurism1", "Aneurism2", "ML1", "ML2"]
    K = 9
    rows = []
    for si, sc in enumerate(scenes):
        for lt in (False, True):
            for mo in ROT + TRANS:
                for st in (1, 2, 5):
                    for i in range(n_windows(st)):
                        for r in (LO, HI):
                            th = 0.5 + 0.05 * np.arange(K)
                            if r == HI and (mo in ROT or lt):
                                th = th * np.exp(-(0.3 + 0.05 * si) * stride_factor[st])
                            th = th * np.exp(rng.normal(0, 0.05, K))
                            if sc == "Aneurism1" and lt and r == LO:
                                th = np.full(K, 1.7)
                            edge_min = 0.0 if (sc == "Tree2" and not lt and mo == "rot-x" and st == 1 and i == 3) else 0.05
                            row = dict(dataset_name=sc, method="lin", lighting_enabled=lt, true_samples=r,
                                       trans_type=mo.split("-")[0], trans_axis=mo.split("-")[1], stride=st,
                                       window_len=WIN_FRAMES, start_frame=i * WIN_FRAMES * st, edge_mass_min=edge_min,
                                       border_mass_max=0.1, hardedge_wmass_mean=0.08 if (sc == "ML2" and not lt) else 0.004)
                            row.update({f"blti_{k}": th[k] for k in range(K)})
                            rows.append(row)
    return pd.DataFrame(rows)


def _run_synthetic(stride_factor):
    import contextlib
    import io
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        _synthetic(stride_factor).to_csv(Path(d) / "blti.csv", index=False)
        with contextlib.redirect_stdout(io.StringIO()):
            run(argparse.Namespace(blti=[d], renders=None, out=str(Path(d) / "out"), seed=1))
        dec = json.loads((Path(d) / "out" / "decisions.json").read_text())
        C = pd.read_csv(Path(d) / "out" / "cells.csv")
        G = pd.read_csv(Path(d) / "out" / "translation_gate.csv")
    gp = Path(tempfile.gettempdir()) / "pilot_selftest_gate.csv"
    G.to_csv(gp, index=False)
    _LAST_GATE[:] = [gp]
    return dec, C


_LAST_GATE = []


def selftest():
    dec, C = _run_synthetic({1: 1.0, 2: 0.5, 5: 0.2})          # effect shrinks with the stride
    c1 = C[C.stride == 1]
    tree = C[(C.scene == "Tree2") & (C.lighting == "unlit") & (C.motion == "rot-x")].groupby("stride").status.first()
    checks = [
        ("ML2 unlit excluded", dec["excluded_scene_lighting"] == ["ML2 unlit"]),
        ("hard-edge range brackets 0.03", dec["hardedge_same_result_between"][0] < 0.03 < dec["hardedge_same_result_between"][1]),
        ("blank window -> Tree2 unlit rot-x insufficient at stride 1 only",
         tree.get(1) == "insufficient" and tree.get(2) == "better" and tree.get(5) == "better"),
        ("Aneurism1 lit saturated", (C[(C.scene == "Aneurism1") & (C.lighting == "lit")].status == "saturated").all()),
        ("rotation: every eligible stride-1 cell has rate 15 better",
         (c1[c1.motion.isin(ROT) & c1.status.isin(ELIGIBLE)].status == "better").all()),
        ("bands 1-8 only", sorted(C.band.unique()) == BANDS),
        ("window counts 10 / 5 / 2", dec["sequences"]["windows"] == 10
         and C.groupby("stride").n_windows.max().to_dict() == {1: 10, 2: 5, 5: 2}),
        ("effect shrinks with the stride -> stride 1 for rotation", dec["render_step"]["rotation"]["stride"] == 1),
    ]
    G = pd.read_csv(_LAST_GATE[0]) if _LAST_GATE else pd.DataFrame()
    # unlit translations have no effect: a cell passes by chance with probability P(>= 9 of 10) = 11/1024 (about 1 %)
    gu = G[(G.lighting == "unlit") & G.gate.isin(["pass", "fail"])]
    checks += [("translation gate: lit passes, unlit fails except chance passes (<= 5 %)",
                not G.empty and set(G[(G.lighting == "lit") & ~G.gate.isin(["saturated"])].gate) == {"pass"}
                and len(gu) > 0 and (gu.gate == "pass").mean() <= 0.05)]
    dec2, _ = _run_synthetic({1: 1.0, 2: 1.3, 5: 1.6})          # effect grows with the stride
    checks += [("effect grows with the stride -> stride 5 for rotation and translation",
                dec2["render_step"]["rotation"]["stride"] == 5 and dec2["render_step"]["translation"]["stride"] == 5),
               ("json handles numpy scalars and inf",
                _dumps({"a": np.int64(2), "b": [np.float64(1.5), float("inf")]}) == json.dumps({"a": 2, "b": [1.5, None]}, indent=1))]
    for n, ok in checks:
        print(("PASS " if ok else "FAIL ") + n)
    return 0 if all(ok for _, ok in checks) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blti", nargs="+")
    ap.add_argument("--renders")
    ap.add_argument("--out", default="pilot_report")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.blti:
        ap.error("--blti is required")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
