#!/usr/bin/env python3
"""
analyze_main.py - main analysis of the temporal-coherence experiment (BLTI), scene by scene.

Design (experiment_design.md)
  bands      1-8 (sigma0 0.5, K 9), each reported on its own; no band groups.
  windows    ten windows of 100 frames (36 deg, 1/10 of the translation path), start 0, hop 100, stride 1.
  score      per scene, lighting, motion, band and comparison: mean over the ten windows of log(theta_config /
             theta_baseline), paired within each window. Negative = the configuration is more stable. The number of
             windows with the same sign and the SD over the windows are reported with it (descriptive).
  verdict    the sign of the score: better (score < 0) or worse (score > 0); tie if exactly 0.
  scenes     counts over the eight scenes per comparison, lighting, motion and band; descriptive, no test across scenes,
             no scene averages, no margin. Without a true difference each scene's sign is close to a coin flip, so
             counts near 4:4 are expected by chance.
  motions    rot-x, rot-y, rot-diag, trans-x, trans-y, each reported on its own.

Comparisons
  ts         true sampling: method m (cr, quadB, quadBf, cubicB, cubicBf) at rate r vs Trilinear at the same rate,
             r = 1, 5, 10, 15.
  vs         virtual sampling: method m at rate 1 with virtual-sampling type v and count n vs the same method at rate 15
             (as in Hrycak et al.); anchor: the same method at rate 1 without virtual sampling vs rate 15. Both use the
             same baseline, so the share of the rate-1 gap that virtual sampling removes is 1 - score_vs / score_anchor
             (reported where the anchor score is positive, i.e. rate 15 is more stable than rate 1).

Validity (image-based, never from BLTI values)
  window     a window is removed for every configuration of a scene, lighting and motion if, in any configuration,
             edge_mass_min < 0.002 (blank frame) or border_mass_max > 0.5 (most edge weight in the 16 px border).
             A cell with a removed window no longer covers the whole orbit: status "insufficient".
  scene      a (scene, lighting) is excluded if the median hardedge_wmass_mean over all its sequences is >= 0.03
             (flat-colour silhouettes); the range of thresholds that gives the same exclusion is reported.
  ceiling    a window is at the ceiling at theta >= 0.9 sqrt(3); a cell is "saturated" if >= 50 % of the windows of
             the configuration or of the baseline are at the ceiling.
  translation gate, per scene, lighting, translation motion and band: the known contrast Trilinear rate 15 vs rate 1
             must show rate 15 more stable in >= 9 of the 10 windows (a check of the measurement, not a comparison of
             methods). Translation cells whose gate fails or cannot be evaluated are "not_applicable".
  Status order: excluded, insufficient, not_applicable, saturated, better / worse / tie.

    python analyze_main.py --blti D:/data/main/blti D:/data/trans/blti --out results
    python analyze_main.py --selftest
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------------------------ design
ROT = ["rot-x", "rot-y", "rot-diag"]
TRANS = ["trans-x", "trans-y"]
MOTIONS = ROT + TRANS
ORTHO = ["Head1", "Head2", "Aneurism1", "Aneurism2"]  # orthographic scenes; the others are perspective
METHODS = ["lin", "cr", "quadB", "quadBf", "cubicB", "cubicBf"]
TS_COMPARE = ["cr", "quadB", "quadBf", "cubicB", "cubicBf"]
RATES = [1, 5, 10, 15]
VMETHODS = ["linvs", "crvs", "hermvs", "monhermvs"]
VCOUNTS = [1, 3, 6, 12]
BANDS = list(range(1, 9))
N_WIN = 10
WIN_FRAMES = 100
CEIL = 0.9 * math.sqrt(3)
CEIL_SHARE = 0.5
MAX_BORDER, MIN_EDGE = 0.5, 0.002
MAX_HARDEDGE = 0.03
GATE_K = 9
STATUSES = ["better", "worse", "tie", "saturated", "not_applicable", "insufficient", "excluded"]


def cfg_id(m, r, v="none", n=0):
    return f"{m}@{int(r)}" if v == "none" else f"{m}@{int(r)}+{v}x{int(n)}"


def comparisons():
    """(family, label, method, rate, vmethod, count, configuration id, baseline id)."""
    out = []
    for r in RATES:
        for m in TS_COMPARE:
            out.append(dict(family="ts", label=f"{m} vs lin @{r}", method=m, rate=r, vmethod="none", count=0,
                            config=cfg_id(m, r), baseline=cfg_id("lin", r)))
    for m in METHODS:
        out.append(dict(family="vs_anchor", label=f"{m}@1 vs {m}@15", method=m, rate=1, vmethod="none", count=0,
                        config=cfg_id(m, 1), baseline=cfg_id(m, 15)))
        for v in VMETHODS:
            for n in VCOUNTS:
                out.append(dict(family="vs", label=f"{m}@1+{v}x{n} vs {m}@15", method=m, rate=1, vmethod=v, count=n,
                                config=cfg_id(m, 1, v, n), baseline=cfg_id(m, 15)))
    return out


GATE = dict(config=cfg_id("lin", 15), baseline=cfg_id("lin", 1))


# ------------------------------------------------------------------------------------------------ loading
def read_tables(paths):
    files = []
    for p in map(Path, paths):
        files += [f for f in sorted(p.rglob("*")) if f.suffix in (".parquet", ".csv") and "per_frame" not in f.parts] \
            if p.is_dir() else [p]
    if not files:
        raise SystemExit("no .parquet/.csv files found in --blti")
    df = pd.concat([pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f) for f in files], ignore_index=True)
    df = df[df["stride"].astype(int) == 1].copy()
    wl = df["window_len"].astype(int).unique()
    if len(wl) != 1 or int(wl[0]) != WIN_FRAMES:
        raise SystemExit(f"windows must have {WIN_FRAMES} frames; found {sorted(wl)}")
    missing = [f"blti_{k}" for k in BANDS if f"blti_{k}" not in df]
    if missing:
        raise SystemExit(f"missing BLTI bands {missing}")
    df["scene"] = df["dataset_name"].astype(str)
    lit = df["lighting_enabled"]
    if lit.dtype == object:
        lit = lit.astype(str).str.lower().isin(["true", "l", "1", "lit", "yes"])
    df["lit"] = np.where(lit.astype(bool), "lit", "unlit")
    df["motion"] = df["trans_type"].astype(str) + "-" + df["trans_axis"].astype(str)
    df["start_frame"] = df["start_frame"].astype(int)
    vm = df["virtual_sampling_method"].astype(str)
    df["cfg"] = [cfg_id(m, r, v, n) for m, r, v, n in
                 zip(df["method"].astype(str), df["true_samples"].astype(int), vm, df["virtual_samples"].astype(int))]
    key = ["scene", "lit", "motion", "cfg", "start_frame"]
    dup = int(df.duplicated(key).sum())
    if dup:
        raise SystemExit(f"{dup} duplicate (scene, lighting, motion, configuration, window) rows")
    print(f"read {len(files)} file(s), {len(df)} rows; {df.scene.nunique()} scenes, {df.cfg.nunique()} configurations, "
          f"motions {sorted(df.motion.unique())}")
    return df


# ------------------------------------------------------------------------------------------------ validity
def validity(df):
    key = ["scene", "lit", "motion", "start_frame"]
    bad = (df["edge_mass_min"] < MIN_EDGE) | (df["border_mass_max"] > MAX_BORDER)
    badw = bad.groupby([df[k] for k in key]).any()
    dropped = badw[badw].reset_index()[key]
    dropped_cells = set(map(tuple, dropped[["scene", "lit", "motion"]].drop_duplicates().to_numpy()))
    he = df.groupby(["scene", "lit"])["hardedge_wmass_mean"].median().rename("hardedge_median").reset_index()
    he["excluded"] = he.hardedge_median >= MAX_HARDEDGE
    keep, ex = he[~he.excluded].hardedge_median, he[he.excluded].hardedge_median
    he_range = [float(keep.max()) if len(keep) else 0.0, float(ex.min()) if len(ex) else float("inf")]
    excl = set(map(tuple, he.loc[he.excluded, ["scene", "lit"]].to_numpy()))
    return dropped, dropped_cells, he, he_range, excl


# ------------------------------------------------------------------------------------------------ cells
def theta_tables(df):
    """band -> wide table of theta, index (scene, lit, motion, start_frame), columns = configuration."""
    idx = ["scene", "lit", "motion", "start_frame"]
    return {k: df.pivot_table(index=idx, columns="cfg", values=f"blti_{k}", aggfunc="first") for k in BANDS}


def contrast_cells(T, config, baseline):
    """per (scene, lit, motion, band): score, SD, same-sign windows, windows, ceiling shares."""
    out = []
    for k, W in T.items():
        if config not in W or baseline not in W:
            continue
        a, b = W[config], W[baseline]
        d = np.log(np.clip(a, 1e-9, None)) - np.log(np.clip(b, 1e-9, None))
        g = pd.DataFrame({"d": d, "lo": d < 0, "hi": d > 0, "ca": a >= CEIL, "cb": b >= CEIL}).dropna(subset=["d"])
        grp = g.groupby(level=["scene", "lit", "motion"])
        s = grp["d"].agg(score_log="mean", sd_log="std", n_windows="size")
        s["windows_better"] = grp["lo"].sum().astype(int)
        s["windows_worse"] = grp["hi"].sum().astype(int)
        s["ceiling_share_config"] = grp["ca"].mean()
        s["ceiling_share_baseline"] = grp["cb"].mean()
        s["band"] = k
        out.append(s.reset_index())
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def gate_table(T, excl, dropped_cells):
    g = contrast_cells(T, GATE["config"], GATE["baseline"])
    g = g[g.motion.isin(TRANS)].copy()
    g["projection"] = np.where(g.scene.isin(ORTHO), "orthographic", "perspective")
    sat = np.maximum(g.ceiling_share_config, g.ceiling_share_baseline) >= CEIL_SHARE
    ex = [(s, l) in excl for s, l in zip(g.scene, g.lit)]
    ins = [(s, l, m) in dropped_cells for s, l, m in zip(g.scene, g.lit, g.motion)]
    g["gate"] = np.select([ex, ins, sat, g.windows_better >= GATE_K], ["excluded", "insufficient", "saturated", "pass"],
                          default="fail")
    return g


def status_of(C, excl, dropped_cells, gate):
    gp = set(map(tuple, gate.loc[gate.gate == "pass", ["scene", "lit", "motion", "band"]].to_numpy()))
    st = []
    for r in C.itertuples(index=False):
        if (r.scene, r.lit) in excl:
            st.append("excluded")
        elif (r.scene, r.lit, r.motion) in dropped_cells or r.n_windows < N_WIN:
            st.append("insufficient")
        elif r.motion in TRANS and (r.scene, r.lit, r.motion, r.band) not in gp:
            st.append("not_applicable")
        elif max(r.ceiling_share_config, r.ceiling_share_baseline) >= CEIL_SHARE:
            st.append("saturated")
        elif r.score_log < 0:
            st.append("better")
        elif r.score_log > 0:
            st.append("worse")
        else:
            st.append("tie")
    return st


def all_cells(T, excl, dropped_cells, gate):
    parts = []
    for c in comparisons():
        x = contrast_cells(T, c["config"], c["baseline"])
        if x.empty:
            continue
        for k, v in c.items():
            x[k] = v
        parts.append(x)
    C = pd.concat(parts, ignore_index=True)
    C["status"] = status_of(C, excl, dropped_cells, gate)
    C["score_pct"] = 100 * (np.exp(C.score_log) - 1)
    C["windows_same_sign"] = np.where(C.score_log < 0, C.windows_better, np.where(C.score_log > 0, C.windows_worse, 0))
    C["projection"] = np.where(C.scene.isin(ORTHO), "orthographic", "perspective")
    C = C.rename(columns={"lit": "lighting"})
    # share of the rate-1 gap removed by virtual sampling (same baseline, rate 15)
    an = C[C.family == "vs_anchor"].set_index(["method", "scene", "lighting", "motion", "band"])["score_log"]
    vs = C.family == "vs"
    key = list(zip(C.loc[vs, "method"], C.loc[vs, "scene"], C.loc[vs, "lighting"], C.loc[vs, "motion"], C.loc[vs, "band"]))
    a = an.reindex(pd.MultiIndex.from_tuples(key, names=an.index.names)).to_numpy() if key else np.array([])
    C["gap_removed"] = np.nan
    if key:
        C.loc[vs, "gap_removed"] = np.where(a > 0, 1 - C.loc[vs, "score_log"].to_numpy() / a, np.nan)
    cols = ["family", "label", "method", "rate", "vmethod", "count", "config", "baseline", "scene", "projection",
            "lighting", "motion", "band", "status", "score_log", "score_pct", "windows_same_sign", "windows_better",
            "windows_worse", "n_windows", "sd_log", "ceiling_share_config", "ceiling_share_baseline", "gap_removed"]
    return C[cols]


def scene_counts(C):
    key = ["family", "label", "method", "rate", "vmethod", "count", "lighting", "motion", "band"]
    t = C.groupby(key + ["status"]).size().unstack("status", fill_value=0)
    for s in STATUSES:
        if s not in t:
            t[s] = 0
    return t[STATUSES].reset_index()


# ------------------------------------------------------------------------------------------------ report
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


def compact(N, family, motions):
    """better:worse per band for each comparison, lighting and motion (other statuses as a suffix)."""
    t = N[(N.family == family) & N.motion.isin(motions)].copy()
    if t.empty:
        return pd.DataFrame()

    def cell(r):
        s = f"{r.better}:{r.worse}"
        extra = "".join(f" {lab}{getattr(r, col)}" for col, lab in (("saturated", "s"), ("not_applicable", "n"),
                                                                    ("insufficient", "i"), ("tie", "t")) if getattr(r, col))
        return s + extra
    t["cell"] = [cell(r) for r in t.itertuples(index=False)]
    w = t.pivot_table(index=["label", "lighting", "motion"], columns="band", values="cell", aggfunc="first")
    w.columns = [f"b{c}" for c in w.columns]
    order = {lab: i for i, lab in enumerate(c["label"] for c in comparisons())}
    w = w.reset_index()
    w["o"] = w.label.map(order)
    return w.sort_values(["o", "lighting", "motion"]).drop(columns="o")


def write_report(out, dec, N, gate, he, dropped):
    def tbl(t):
        if t is None or t.empty:
            return "(none)"
        return "```\n" + t.to_string(index=False, float_format=lambda x: f"{x:.3f}") + "\n```"
    gs = gate.groupby(["lit", "motion", "projection", "gate"]).size().unstack("gate", fill_value=0).reset_index()
    md = ["# Main analysis (BLTI), scene by scene", "",
          "Score: mean over the ten windows of log(theta_config / theta_baseline); verdict = sign (better = more stable). "
          "Cells: better:worse over the scenes; s saturated, n not applicable (translation gate), i insufficient, t tie. "
          "Without a true difference, counts near 4:4 are expected by chance.", "",
          "## Settings and validity", "```", _dumps(dec), "```",
          "Scene exclusion (median hard-edge share):", tbl(he), "Removed windows:", tbl(dropped), "",
          "## Translation gate (scene x band cells per lighting, motion and projection)", tbl(gs), ""]
    for fam, title in (("ts", "True sampling vs Trilinear at the same rate"),
                       ("vs_anchor", "Rate 1 vs rate 15, same method (anchor for virtual sampling)"),
                       ("vs", "Virtual sampling (rate 1) vs the same method at rate 15")):
        for mname, mot in (("rotation", ROT), ("translation", TRANS)):
            md += [f"## {title}: {mname}", tbl(compact(N, fam, mot)), ""]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------ run
def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = read_tables(a.blti)
    dropped, dropped_cells, he, he_range, excl = validity(df)
    T = theta_tables(df)
    gate = gate_table(T, excl, dropped_cells)
    C = all_cells(T, excl, dropped_cells, gate)
    N = scene_counts(C)
    for name, t in (("cells", C), ("scene_counts", N), ("translation_gate", gate), ("scene_hardedge", he),
                    ("validity_dropped", dropped)):
        t.to_csv(out / f"{name}.csv", index=False, float_format="%.5f")
    dec = dict(blti=[str(p) for p in a.blti], scenes=sorted(df.scene.unique()), configurations=int(df.cfg.nunique()),
               bands=BANDS, windows=N_WIN, excluded_scene_lighting=sorted(f"{s} {l}" for s, l in excl),
               hardedge_threshold=MAX_HARDEDGE, hardedge_same_result_between=he_range,
               insufficient_scene_lighting_motion=sorted(" ".join(x) for x in dropped_cells),
               status_totals=C.status.value_counts().to_dict(),
               rules=dict(CEIL=CEIL, CEIL_SHARE=CEIL_SHARE, MAX_BORDER=MAX_BORDER, MIN_EDGE=MIN_EDGE,
                          MAX_HARDEDGE=MAX_HARDEDGE, GATE_K=GATE_K))
    (out / "run_config.json").write_text(_dumps(dec), encoding="utf-8")
    write_report(out, dec, N, gate, he, dropped)
    print(_dumps({k: dec[k] for k in ("excluded_scene_lighting", "hardedge_same_result_between",
                                      "insufficient_scene_lighting_motion", "status_totals")}))
    print("written to", out)
    return 0


# ------------------------------------------------------------------------------------------------ selftest
def _synthetic(seed=5):
    """known truth (4 scenes, rot-y and trans-x):
      quadB is 20 % more stable than lin at every rate, cr 20 % less stable, the others equal;
      rate 15 is 50 % more stable than rate 1 for every method (rotation; translation lit only);
      hermvs x12 reaches rate 15 (gap removed 1), linvs removes a quarter of the gap;
      Tree1 unlit has hard edges (excluded); Head2 lit rot-y has a blank window (insufficient);
      Aneurism1 lit rate 1 saturates."""
    rng = np.random.default_rng(seed)
    scenes = ["Head1", "Head2", "Tree1", "Aneurism1"]
    rows = []
    cfgs = [(m, r, "none", 0) for m in METHODS for r in RATES] + \
           [(m, 1, v, n) for m in METHODS for v in VMETHODS for n in VCOUNTS]
    for sc in scenes:
        for lt in (False, True):
            for mo in ("rot-y", "trans-x"):
                responds = mo.startswith("rot") or lt
                for m, r, v, n in cfgs:
                    lg = {"quadB": -0.223, "cr": 0.182}.get(m, 0.0)
                    gap = 0.693 if responds else 0.0
                    if v == "none":
                        lg += gap * (15 - r) / 14
                    else:
                        lg += gap * {"hermvs": max(0.0, 1 - n / 12), "linvs": 0.75}.get(v, 0.5)
                    for i in range(N_WIN):
                        th = np.exp(np.log(0.4 + 0.03 * np.arange(9)) + lg + rng.normal(0, 0.02, 9))
                        if sc == "Aneurism1" and lt and r == 1 and v == "none":
                            th = np.full(9, 1.7)
                        blank = sc == "Head2" and lt and mo == "rot-y" and i == 4 and m == "cr" and r == 5
                        row = dict(dataset_name=sc, method=m, true_samples=r, virtual_sampling_method=v,
                                   virtual_samples=n, lighting_enabled=lt, trans_type=mo.split("-")[0],
                                   trans_axis=mo.split("-")[1], stride=1, window_len=WIN_FRAMES, start_frame=100 * i,
                                   edge_mass_min=0.0 if blank else 0.05, border_mass_max=0.1,
                                   hardedge_wmass_mean=0.09 if (sc == "Tree1" and not lt) else 0.003)
                        row.update({f"blti_{k}": th[k] for k in range(9)})
                        rows.append(row)
    return pd.DataFrame(rows)


def selftest():
    import contextlib
    import io
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        _synthetic().to_parquet(Path(d) / "blti.parquet")
        with contextlib.redirect_stdout(io.StringIO()):
            run(argparse.Namespace(blti=[d], out=str(Path(d) / "out")))
        C = pd.read_csv(Path(d) / "out" / "cells.csv")
        dec = json.loads((Path(d) / "out" / "run_config.json").read_text())
        G = pd.read_csv(Path(d) / "out" / "translation_gate.csv")
    valid = C[C.status.isin(["better", "worse"])]
    q = valid[(valid.family == "ts") & (valid.method == "quadB")]
    cr = valid[(valid.family == "ts") & (valid.method == "cr")]
    h12 = valid[(valid.family == "vs") & (valid.vmethod == "hermvs") & (valid["count"] == 12)]
    l1 = valid[(valid.family == "vs") & (valid.vmethod == "linvs") & (valid["count"] == 1)]
    checks = [
        ("Tree1 unlit excluded", dec["excluded_scene_lighting"] == ["Tree1 unlit"]),
        ("blank window -> Head2 lit rot-y insufficient for every comparison",
         (C[(C.scene == "Head2") & (C.lighting == "lit") & (C.motion == "rot-y")].status == "insufficient").all()),
        ("Aneurism1 lit: comparisons involving rate 1 without virtual sampling saturated",
         (C[(C.scene == "Aneurism1") & (C.lighting == "lit") & (C.motion == "rot-y") & (C.rate == 1)
            & (C.family != "vs")].status == "saturated").all()),
        ("quadB better than lin in every valid cell", len(q) > 0 and (q.status == "better").all()),
        ("cr worse than lin in every valid cell", len(cr) > 0 and (cr.status == "worse").all()),
        ("quadB score about -20 %", abs(q.score_pct.median() + 20) < 2),
        ("translation gate: lit passes, unlit fails",
         set(G[(G.lit == "lit") & (G.gate != "saturated")].gate) == {"pass"}
         and set(G[(G.lit == "unlit") & (G.gate != "excluded")].gate) == {"fail"}),
        ("unlit translation cells not applicable",
         (C[(C.motion == "trans-x") & (C.lighting == "unlit") & (C.status != "excluded")].status == "not_applicable").all()),
        ("hermvs x12 removes the whole gap", len(h12) > 0 and abs(h12.gap_removed.median() - 1) < 0.1),
        ("linvs x1 removes a quarter of the gap", len(l1) > 0 and abs(l1.gap_removed.median() - 0.25) < 0.1),
        ("bands 1-8, ten windows", sorted(C.band.unique()) == BANDS and C.n_windows.max() == N_WIN),
        ("json handles numpy scalars and inf",
         _dumps({"a": np.int64(2), "b": [np.float64(1.5), float("inf")]}) == json.dumps({"a": 2, "b": [1.5, None]}, indent=1)),
    ]
    for n, ok in checks:
        print(("PASS " if ok else "FAIL ") + n)
    return 0 if all(ok for _, ok in checks) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blti", nargs="+", help="blti.py output directories (rotation and translation)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.blti:
        ap.error("--blti is required")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
