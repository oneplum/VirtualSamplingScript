#!/usr/bin/env python3
"""
pilot_analysis.py - pilot of the temporal-coherence experiment (BLTI). Design and rules: experiment_design.md.

Input
  --blti    blti.py output folders, one per stride (windows of 100 frames tiling the 1,000 rendered frames)
  --motion  image_motion.csv (optical flow per stride), or
  --renders pilot render root, to compute it here

    python pilot_analysis.py --blti blti_s1 blti_s2 blti_s5 [--motion image_motion.csv] [--renders [sequence directory]] --out [directory]
    python pilot_analysis.py --selftest
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROT = ["rot-x", "rot-y", "rot-diag"]
TRANS = ["trans-x", "trans-y"]
FAMILIES = {"rotation": ROT, "translation": TRANS}
STEP_UNIT = {"rotation": (0.36, "deg"), "translation": (0.001, "per frame")}
ORTHO = ["Head1", "Head2", "Aneurism1", "Aneurism2"]
LO, HI = 1, 15
N_FRAMES = 1000
WIN_FRAMES = 100
IMG_W = 512

# 3: invalid data
MIN_EDGE = 0.002
MAX_BORDER = 0.5
MAX_HARDEDGE = 0.03

# cell status
CEIL = 0.9 * math.sqrt(3)
CEIL_SHARE = 0.5
ELIGIBLE = ("better", "worse", "tie")

# 1: valid bands and window count
BAND_MAX_SAT = 0.25
BAND_MAX_WL = 0.25
T_HALF = 5
T_MIN_SAME_SIGN = 0.95
N_DRAW = 500

# 2: render step
STEP_MAX_FLOW = 0.25
STEP_SHARE = 0.5

# sign counts (bands over scenes, gate over windows)
CHANCE_MAX = 0.05


def n_windows(stride):
    return N_FRAMES // (WIN_FRAMES * int(stride))


def chance(m, n):
    return sum(math.comb(n, i) for i in range(m, n + 1)) / 2**n


def need(n):
    for m in range(n + 1):
        if chance(m, n) <= CHANCE_MAX:
            return m
    return n + 1


# ---------------------------------------------------------------------------
# Loading blti.py output (Trilinear, rate 1 and 15)
# ---------------------------------------------------------------------------


def read_tables(paths):
    files, wl = [], None
    for p in map(Path, paths):
        if p.is_dir():
            files += [f for f in sorted(p.rglob("*")) if f.suffix in (".parquet", ".csv") and "per_frame" not in f.parts]
            bj = p / "bands.json"
            if bj.exists() and wl is None:
                wl = json.loads(bj.read_text())["peak_wavelength_px"]
        else:
            files.append(p)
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
    if set(df["window_len"].astype(int)) != {WIN_FRAMES}:
        raise SystemExit(f"every stride must use windows of {WIN_FRAMES} frames")
    bands = sorted(int(c.split("_")[1]) for c in df.columns if c.startswith("blti_") and c.split("_")[1].isdigit())
    if wl is None:
        wl = [2.6682231283184983 * math.sqrt(2) ** k for k in range(max(bands) + 1)]
    print(f"read {len(files)} file(s), {len(df)} Trilinear rows; strides {sorted(df.stride.unique())}; bands {bands}")
    return df, bands, wl


# ---------------------------------------------------------------------------
# 3: invalid data (window rule, hard-edge scene exclusion)
# ---------------------------------------------------------------------------


def validity(df):
    key = ["scene", "lit", "motion", "stride", "start_frame"]
    bad = (df["edge_mass_min"] < MIN_EDGE) | (df["border_mass_max"] > MAX_BORDER)
    df = df.assign(bad=bad.groupby([df[k] for k in key]).transform("any"))
    dropped = (
        df[df.bad]
        .groupby(["scene", "lit", "motion", "stride"])["start_frame"]
        .apply(lambda s: " ".join(map(str, sorted(s.unique()))))
        .rename("dropped_window_starts")
        .reset_index()
    )
    s1 = df[df.stride == df.stride.min()]
    if s1["hardedge_wmass_mean"].isna().any():
        raise SystemExit("hardedge_wmass_mean contains NaN: compute the pilot BLTI without --no-sil")
    he = s1.groupby(["scene", "lit"])["hardedge_wmass_mean"].median().rename("hardedge_median").reset_index()
    he["excluded"] = he.hardedge_median >= MAX_HARDEDGE
    keep, ex = he[~he.excluded].hardedge_median, he[he.excluded].hardedge_median
    he_range = [float(keep.max()) if len(keep) else 0.0, float(ex.min()) if len(ex) else float("inf")]
    excl = set(map(tuple, he.loc[he.excluded, ["scene", "lit"]].to_numpy()))
    return df, dropped, he, he_range, excl


# ---------------------------------------------------------------------------
# Cells: score and status per scene, lighting, motion, stride, band
# ---------------------------------------------------------------------------


def cells(df, bands, excl):
    rows, diffs = [], {}
    for (sc, lt, mo, st), g in df.groupby(["scene", "lit", "motion", "stride"]):
        a = g[g.rate == HI].set_index("start_frame")
        b = g[g.rate == LO].set_index("start_frame")
        starts = sorted(set(a.index) & set(b.index))
        bad = set(g.loc[g.bad, "start_frame"])
        good = [s for s in starts if s not in bad]
        insufficient = len(good) < n_windows(st)
        for k in bands:
            c = f"blti_{k}"
            ta, tb = a.loc[good, c].to_numpy(float), b.loc[good, c].to_numpy(float)
            d = np.log(np.clip(ta, 1e-9, None)) - np.log(np.clip(tb, 1e-9, None))
            score = float(d.mean()) if len(d) else np.nan
            sat = max(float((ta >= CEIL).mean()), float((tb >= CEIL).mean())) if len(d) else np.nan
            if (sc, lt) in excl:
                status = "excluded"
            elif insufficient:
                status = "insufficient"
            elif sat >= CEIL_SHARE:
                status = "saturated"
            else:
                status = "better" if score < 0 else "worse" if score > 0 else "tie"
            diffs[(sc, lt, mo, int(st), k)] = d
            rows.append(
                dict(scene=sc, lighting=lt, motion=mo, stride=int(st), band=k, n_windows=len(good),
                     windows_better=int((d < 0).sum()), score_log=score,
                     score_pct=float(100 * (np.exp(score) - 1)) if len(d) else np.nan, ceiling_share=sat, status=status)
            )
    return pd.DataFrame(rows), diffs


# ---------------------------------------------------------------------------
# 1: valid bands and window count
# ---------------------------------------------------------------------------


def band_validity(C, bands, wl):
    s0 = C.stride.min()
    r = C[(C.stride == s0) & C.motion.isin(ROT) & (C.status != "excluded")]
    ev_all = r[r.status != "insufficient"]
    all_sat = ev_all.groupby(["scene", "lighting"]).status.apply(lambda s: bool((s == "saturated").all()))
    unscored = set(all_sat[all_sat].index)
    r = r[[(sc, lt) not in unscored for sc, lt in zip(r.scene, r.lighting)]]
    rows = []
    for k in bands:
        for lt in ("unlit", "lit"):
            g = r[(r.band == k) & (r.lighting == lt)]
            ev = g[g.status != "insufficient"]
            sat_share = float((ev.status == "saturated").mean()) if len(ev) else np.nan
            el = g[g.status.isin(ELIGIBLE)]
            per_scene = el.groupby("scene").score_log.mean()
            n = len(per_scene)
            nd = need(n) if n else 0
            better = int((per_scene < 0).sum())
            ok_a = bool(sat_share < BAND_MAX_SAT) if len(ev) else False
            ok_b = bool(n > 0 and better >= nd)
            ok_c = bool(wl[k] <= IMG_W * BAND_MAX_WL)
            rows.append(dict(band=k, lighting=lt, peak_wavelength_px=wl[k], cells=len(ev), saturated_share=sat_share,
                             scenes=n, scenes_better=better, scenes_needed=nd,
                             median_score_pct=float(100 * (np.exp(per_scene.median()) - 1)) if n else np.nan,
                             a_not_saturated=ok_a, b_contrast=ok_b, c_scale=ok_c, valid=ok_a and ok_b and ok_c))
    T = pd.DataFrame(rows)
    ok = T.groupby("band").valid.all()
    run, best = [], []
    for k in bands:
        run = run + [k] if ok[k] else []
        if len(run) > len(best):
            best = list(run)
    return T, best, sorted(f"{sc} {lt}" for sc, lt in unscored)


def window_count_check(C, diffs, valid_bands, rng):
    s0 = C.stride.min()
    el = C[(C.stride == s0) & C.motion.isin(ROT) & C.status.isin(ELIGIBLE) & C.band.isin(valid_bands)]
    shares = []
    for r in el.itertuples():
        d = diffs[(r.scene, r.lighting, r.motion, r.stride, r.band)]
        if len(d) <= T_HALF:
            continue
        sub = np.array([d[rng.choice(len(d), T_HALF, replace=False)].mean() for _ in range(N_DRAW)])
        shares.append(float((np.sign(sub) == np.sign(d.mean())).mean()))
    med = float(np.median(shares)) if shares else np.nan
    return dict(half_windows=T_HALF, cells=len(shares), median_same_sign=med,
                share_cells_ge_095=float(np.mean(np.array(shares) >= 0.95)) if shares else np.nan,
                ok=bool(shares) and med >= T_MIN_SAME_SIGN)


# ---------------------------------------------------------------------------
# 2: render step (image motion and known contrast)
# ---------------------------------------------------------------------------


def image_motion(root, strides, pairs_every=50):
    import cv2

    rows = []
    for seq in sorted(p for p in Path(root).rglob("*") if p.is_dir() and "-lin-n-15-" in p.name):
        frames = sorted(seq.glob("*.png"), key=lambda x: int(x.stem.rsplit("-", 1)[-1]))
        if len(frames) < 2:
            continue
        motion = "-".join(seq.name.split("-")[-2:])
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
                rows.append(dict(scene=seq.name.split("-")[0], motion=motion, stride=int(st), pairs=len(mags),
                                 median_px=float(np.median(m))))
    return pd.DataFrame(rows)


def choose_step(C, motion, valid_bands, wl):
    strides = sorted(int(s) for s in C.stride.unique())
    s0 = strides[0]
    flow_max = STEP_MAX_FLOW * wl[min(valid_bands)] if valid_bands else np.nan
    key = ["scene", "lighting", "motion", "band"]
    out, rows = {}, []
    for fam, motions in FAMILIES.items():
        c = C[C.motion.isin(motions) & C.band.isin(valid_bands)]
        if c.empty:
            continue
        ok = c.assign(e=c.status.isin(ELIGIBLE)).pivot_table(index=key, columns="stride", values="e", aggfunc="all")
        ok = ok.reindex(columns=strides).fillna(False).astype(bool)
        common = ok[ok.all(axis=1)].index
        sc = c.pivot_table(index=key, columns="stride", values="score_log").reindex(index=common, columns=strides)
        m = motion[motion.motion.isin(motions)] if not motion.empty else motion
        acceptable = []
        for st in strides:
            flow = float(m[m.stride == st].median_px.median()) if not m.empty and (m.stride == st).any() else np.nan
            ok_a = bool(flow <= flow_max) if not np.isnan(flow) else None
            share = float((sc[st] <= sc[s0]).mean()) if len(common) else np.nan
            ok_b = bool(share >= STEP_SHARE) if len(common) else False
            if ok_a is not False and ok_b:
                acceptable.append(st)
            rows.append(dict(family=fam, stride=st, step=st * STEP_UNIT[fam][0], unit=STEP_UNIT[fam][1],
                             median_flow_px=flow, flow_limit_px=flow_max, a_motion_small=ok_a, common_cells=len(common),
                             share_at_least_as_strong=share, b_contrast_kept=ok_b, acceptable=st in acceptable))
        finest_flow_ok = rows[-len(strides)]["a_motion_small"]
        if finest_flow_ok is False:
            decision = "smaller step needed"
            chosen = s0
        else:
            chosen = max(acceptable) if acceptable else s0
            decision = "ok" if acceptable else "no stride meets (b); finest kept"
        out[fam] = dict(stride=int(chosen), step=round(chosen * STEP_UNIT[fam][0], 6), unit=STEP_UNIT[fam][1],
                        decision=decision, flow_checked=not m.empty)
    return out, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Translation gate
# ---------------------------------------------------------------------------


def translation_gate(C, stride, valid_bands):
    g = C[(C.stride == stride) & C.motion.isin(TRANS) & C.band.isin(valid_bands)].copy()
    n = n_windows(stride)
    nd = need(n)
    p = chance(nd, n) if nd <= n else 0.0
    g["gate"] = np.where(g.status.isin(ELIGIBLE), np.where(g.windows_better >= nd, "pass", "fail"), g.status)
    g["projection"] = np.where(g.scene.isin(ORTHO), "orthographic", "perspective")
    cols = ["scene", "lighting", "motion", "band", "projection", "n_windows", "windows_better", "score_log", "ceiling_share", "gate"]
    return g[cols].sort_values(["lighting", "motion", "scene", "band"]).reset_index(drop=True), nd, n, p


# ---------------------------------------------------------------------------
# Run: tables, decisions.json, report.md
# ---------------------------------------------------------------------------


def _dumps(obj):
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
    df, bands, wl = read_tables(a.blti)
    df, dropped, he, he_range, excl = validity(df)
    C, diffs = cells(df, bands, excl)
    BV, valid_bands, unscored = band_validity(C, bands, wl)
    tcheck = window_count_check(C, diffs, valid_bands, rng)
    strides = sorted(int(s) for s in C.stride.unique())
    if a.motion:
        motion = pd.read_csv(a.motion)
    elif a.renders:
        motion = image_motion(a.renders, strides)
    else:
        motion = pd.DataFrame()
    steps, ST = choose_step(C, motion, valid_bands, wl)
    gs = steps.get("translation", {}).get("stride", strides[0])
    gate, nd, n, p = translation_gate(C, gs, valid_bands)

    for name, t in (("cells", C), ("band_validity", BV), ("step_choice", ST), ("translation_gate", gate),
                    ("validity_dropped", dropped), ("scene_hardedge", he)):
        if t is not None and not t.empty:
            t.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")

    dec = dict(
        excluded_scene_lighting=sorted(f"{s} {l}" for s, l in excl),
        hardedge_threshold=MAX_HARDEDGE,
        hardedge_same_result_between=he_range,
        dropped_windows=dropped.to_dict("records"),
        parameters=dict(bands_tested=bands, saturated_in_every_band=unscored, bands_valid_per_band=BV.groupby("band").valid.all().to_dict(),
                        bands_used=valid_bands,
                        sigma0_equivalent=round(0.5 * math.sqrt(2) ** min(valid_bands), 4) if valid_bands else None,
                        top_band_tested=max(bands), top_band_is_limit=bool(valid_bands and max(valid_bands) == max(bands)),
                        window_count=tcheck),
        render_step=steps,
        translation_gate=dict(stride=gs, rule=f"rate 15 better in >= {nd} of {n} windows", chance_pass=p,
                              counts=gate.gate.value_counts().to_dict()),
        rules=dict(MIN_EDGE=MIN_EDGE, MAX_BORDER=MAX_BORDER, MAX_HARDEDGE=MAX_HARDEDGE, CEIL=CEIL, CEIL_SHARE=CEIL_SHARE,
                   BAND_MAX_SAT=BAND_MAX_SAT, CHANCE_MAX=CHANCE_MAX, BAND_MAX_WL=BAND_MAX_WL, IMG_W=IMG_W,
                   T_HALF=T_HALF, T_MIN_SAME_SIGN=T_MIN_SAME_SIGN, STEP_MAX_FLOW=STEP_MAX_FLOW, STEP_SHARE=STEP_SHARE),
    )
    (out / "decisions.json").write_text(_dumps(dec), encoding="utf-8")

    def tbl(t):
        if t is None or t.empty:
            return "(no data)"
        return "```\n" + t.to_string(index=False, float_format=lambda x: f"{x:.3f}") + "\n```"

    md = ["# Pilot report (BLTI)", "",
          "Known contrast: Trilinear rate 15 vs rate 1 (score < 0: rate 15 more stable).", "",
          "## Decisions", "```", _dumps(dec), "```", "",
          "## 3 Invalid data", f"Scene exclusion (median hard-edge share >= {MAX_HARDEDGE}):", tbl(he),
          "Windows removed:", tbl(dropped), "",
          "## 1 Valid bands (rotations, finest stride)", tbl(BV), "",
          "## 2 Render step", tbl(ST), "",
          "## Translation gate (cells per lighting and motion)",
          tbl(gate.groupby(["lighting", "motion", "gate"]).size().unstack("gate", fill_value=0).reset_index())]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(_dumps(dict(excluded=dec["excluded_scene_lighting"], bands_used=valid_bands,
                      window_count_ok=tcheck["ok"], render_step=steps)))
    print("written to", out)
    return 0


# ---------------------------------------------------------------------------
# Self-test on synthetic data with known truth
# ---------------------------------------------------------------------------


def _synthetic(stride_factor, seed=3):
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
                                eff = np.full(K, 0.3 + 0.05 * si) * stride_factor[st]
                                eff[0] = 0.0
                                th = th * np.exp(-eff)
                            th = th * np.exp(rng.normal(0, 0.05, K))
                            th[0] = 1.6 + rng.normal(0, 0.02)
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


def _run_synthetic(stride_factor, flow_per_stride):
    import contextlib
    import io
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        _synthetic(stride_factor).to_csv(Path(d) / "blti.csv", index=False)
        mrows = [dict(scene="Head1", motion=mo, stride=st, median_px=flow_per_stride * st) for mo in ROT + TRANS
                 for st in (1, 2, 5)]
        pd.DataFrame(mrows).to_csv(Path(d) / "motion.csv", index=False)
        with contextlib.redirect_stdout(io.StringIO()):
            run(argparse.Namespace(blti=[str(Path(d) / "blti.csv")], motion=str(Path(d) / "motion.csv"), renders=None,
                                   out=str(Path(d) / "out"), seed=1))
        dec = json.loads((Path(d) / "out" / "decisions.json").read_text())
        G = pd.read_csv(Path(d) / "out" / "translation_gate.csv")
    return dec, G


def selftest():
    dec, G = _run_synthetic({1: 1.0, 2: 0.5, 5: 0.2}, 0.3)
    p = dec["parameters"]
    checks = [
        ("ML2 unlit excluded", dec["excluded_scene_lighting"] == ["ML2 unlit"]),
        ("hard-edge range brackets 0.03",
         dec["hardedge_same_result_between"][0] < 0.03 < dec["hardedge_same_result_between"][1]),
        ("band 0 saturated and without contrast -> not valid", p["bands_valid_per_band"]["0"] is False),
        ("bands 1-8 valid and used", p["bands_used"] == list(range(1, 9))),
        ("sigma0 equivalent of band 1 = 0.7071", p["sigma0_equivalent"] == 0.7071),
        ("Aneurism1 lit saturated in every band -> reported, left out of the share",
         p["saturated_in_every_band"] == ["Aneurism1 lit"]),
        ("window count check passes", p["window_count"]["ok"] is True),
        ("effect shrinks with the stride -> stride 1", dec["render_step"]["rotation"]["stride"] == 1),
        ("need(n): 6->6, 7->7, 8->7, 10->9, 5->5, 2->impossible",
         [need(n) for n in (6, 7, 8, 10, 5, 2)] == [6, 7, 7, 9, 5, 3]),
        ("gate: lit passes (saturated cells aside)", set(G[(G.lighting == "lit") & (G.gate != "saturated")].gate) == {"pass"}),
        ("gate: unlit mostly fails", (G[G.lighting == "unlit"].gate == "pass").mean() <= 0.05),
    ]
    dec2, _ = _run_synthetic({1: 1.0, 2: 1.3, 5: 1.6}, 0.1)
    checks += [("effect grows, small motion -> stride 5", dec2["render_step"]["rotation"]["stride"] == 5)]
    dec3, _ = _run_synthetic({1: 1.0, 2: 1.3, 5: 1.6}, 0.3)
    checks += [("flow 0.3 px per step, limit 0.94 px -> stride 2 (stride 5 moves 1.5 px)",
                dec3["render_step"]["rotation"]["stride"] == 2 and dec3["render_step"]["rotation"]["decision"] == "ok")]
    dec4, _ = _run_synthetic({1: 1.0, 2: 1.3, 5: 1.6}, 2.0)
    checks += [("flow too large at the finest stride -> smaller step needed",
                dec4["render_step"]["rotation"]["decision"] == "smaller step needed")]
    for name, ok in checks:
        print(("PASS " if ok else "FAIL ") + name)
    return 0 if all(ok for _, ok in checks) else 1


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blti", nargs="+")
    ap.add_argument("--motion", help="image_motion.csv (scene, motion, stride, median_px)")
    ap.add_argument("--renders", help="pilot render root, to compute the image motion here")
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
