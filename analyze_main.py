#!/usr/bin/env python3
"""
analyze_main.py - compares the temporal coherence (BLTI) of the samplings, per scene, lighting, motion and band.

Input
  -i        one or more output folders of blti.py; every scene, lighting, motion and sampling found there is used
  --pilot   output folder of pilot_analysis.py (decisions.json, windows.csv, invalid_windows.csv)
Output
  -o        cells.csv               theta of both sides, score and status per comparison, scene, lighting, motion and band
            scene_counts.csv        number of scenes per status, mean score over the scenes
            ranking.csv             ranks of the true-sampling methods at the same rate (ts), and of the combinations with
                                    virtual sampling at the same count (combo), from the scenes with a score for all of them
            ranking_excluded.csv    the other scenes, each on its own; saturated samplings share the last rank
            motion_agreement.csv    scenes with the same / the opposite sign as in the reference motion
            run_config.json         settings, bands, missing sequences
            report.md               tables for reading

    python analyze_main.py -i [blti directory] [blti directory] --pilot [directory] -o [directory]
    python analyze_main.py -i [blti directory] --pilot [directory] -o [directory] --baseline-method lin --reference-rate 15 --reference-motion rot-y
    python analyze_main.py --selftest
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WIN_FRAMES = 100
NOISE_FLOOR = [0.01] * 5 + [0.02] * 6 + [0.03]
CEIL = [math.sqrt(3) / (1 + f) for f in NOISE_FLOOR]
CEIL_SHARE = 0.5
STATUSES = ["better", "worse", "tie", "better_censored", "worse_censored", "saturated", "insufficient"]
BETTER, WORSE, JUDGED = ["better", "better_censored"], ["worse", "worse_censored"], ["better", "worse", "tie"]
FAMILIES = {"ts": "True sampling vs the baseline method at the same rate",
            "vs_gain": "Virtual sampling vs the same method and rate without virtual sampling",
            "vs": "Virtual sampling (and count 0: without it) vs the same method at the reference rate",
            "combo": "Virtual sampling vs the baseline method at the reference rate"}


# ---------------------------------------------------------------------------
# 1: BLTI tables, comparisons, pilot decisions
# ---------------------------------------------------------------------------


def sampling_id(m, r, v="none", n=0):
    return f"{m}@{int(r)}" if v == "none" else f"{m}@{int(r)}+{v}x{int(n)}"


def comparisons(df, baseline_method, reference_rate):
    S = df[["method", "true_samples", "virtual_sampling_method", "virtual_samples"]].drop_duplicates()
    S = sorted(S.itertuples(index=False, name=None), key=lambda x: (x[0] != baseline_method, *x))
    found = {sampling_id(*x) for x in S}
    with_vs = {(m, r) for m, r, v, n in S if v != "none"}
    out, skipped = [], []
    for m, r, v, n in S:
        if v == "none":
            pairs = [("ts", sampling_id(baseline_method, r))] if m != baseline_method else []
            if (m, r) in with_vs and r != reference_rate:
                pairs.append(("vs", sampling_id(m, reference_rate)))
        else:
            pairs = [("vs_gain", sampling_id(m, r)), ("vs", sampling_id(m, reference_rate)),
                     ("combo", sampling_id(baseline_method, reference_rate))]
        for family, baseline in pairs:
            tested = sampling_id(m, r, v, n)
            c = dict(family=family, label=f"{tested} vs {baseline}", method=m, rate=int(r), vmethod=v, count=int(n), tested=tested, baseline=baseline)
            (out if baseline in found else skipped).append(c)
    return out, [c["label"] for c in skipped]


def read_tables(paths):
    files = []
    for p in map(Path, paths):
        files += [f for f in sorted(p.rglob("*")) if f.suffix in (".parquet", ".csv") and "per_frame" not in f.parts] \
            if p.is_dir() else [p]
    if not files:
        raise SystemExit("no .parquet/.csv files found in --blti")
    df = pd.concat([pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f) for f in files], ignore_index=True)
    wl = df["window_len"].astype(int).unique()
    if len(wl) != 1 or int(wl[0]) != WIN_FRAMES:
        raise SystemExit(f"windows must have {WIN_FRAMES} frames; found {sorted(wl)}")
    df["scene"] = df["dataset_name"].astype(str)
    lit = df["lighting_enabled"]
    if lit.dtype == object:
        lit = lit.astype(str).str.lower().isin(["true", "l", "1", "lit", "yes"])
    df["lit"] = np.where(lit.astype(bool), "lit", "unlit")
    df["motion"] = df["trans_type"].astype(str) + "-" + df["trans_axis"].astype(str)
    df["start_frame"] = df["start_frame"].astype(int)
    vm = df["virtual_sampling_method"].astype(str)
    df["sampling"] = [sampling_id(m, r, v, n) for m, r, v, n in
                 zip(df["method"].astype(str), df["true_samples"].astype(int), vm, df["virtual_samples"].astype(int))]
    key = ["scene", "lit", "motion", "sampling", "start_frame"]
    dup = int(df.duplicated(key).sum())
    if dup:
        raise SystemExit(f"{dup} duplicate (scene, lighting, motion, sampling, window) rows")
    df["true_samples"], df["virtual_samples"] = df["true_samples"].astype(int), df["virtual_samples"].astype(int)
    print(f"read {len(files)} file(s), {len(df)} rows; {df.scene.nunique()} scenes, {df.sampling.nunique()} samplings, "
          f"motions {sorted(df.motion.unique())}")
    return df


def missing_sequences(df):
    have = set(map(tuple, df[["scene", "lit", "motion", "sampling"]].drop_duplicates().values))
    return sorted((*g, s) for g in {h[:3] for h in have} for s in df.sampling.unique() if (*g, s) not in have)


def load_pilot(pilot, df):
    dec = json.loads((Path(pilot) / "decisions.json").read_text(encoding="utf-8"))
    bands = {}
    for t in sorted(df["trans_type"].unique()):
        bands[t] = [int(k) for k in dec.get(t, {}).get("bands", [])]
        missing = [k for k in bands[t] if f"blti_{k}" not in df]
        if not bands[t] or missing:
            raise SystemExit(f"{t}: no bands from the pilot" if missing == [] else f"{t}: missing BLTI bands {missing}")
        if dec[t]["stride"] != 1:
            raise SystemExit(f"{t}: the pilot chose a larger step, but its windows were checked at the rendered step; repeat the pilot at that step")
    idx = ["scene", "lit", "motion", "start_frame"]
    checked, invalid = (pd.read_csv(Path(pilot) / f, keep_default_na=False).assign(lit=lambda x: x.lighting, motion=lambda x: x.type + "-" + x.axis)
                        for f in ("windows.csv", "invalid_windows.csv"))
    missing = set(map(tuple, df[idx].drop_duplicates().values)) - set(map(tuple, checked[idx].values))
    if missing:
        raise SystemExit(f"{len(missing)} windows were not checked by the pilot, e.g. {sorted(missing)[0]}")
    return (bands, checked.drop_duplicates(idx).groupby(idx[:3]).size(),
            invalid.astype({"start_frame": int, "invalid_from_band": int}).groupby(idx)["invalid_from_band"].min())


# ---------------------------------------------------------------------------
# 2: score and status per comparison, scene, lighting, motion and band
# ---------------------------------------------------------------------------


def wide(df, column):
    return df.pivot_table(index=["scene", "lit", "motion", "start_frame"], columns="sampling", values=column, aggfunc="first")


def theta_tables(df, bands):
    return {k: wide(df[df["trans_type"].isin([t for t in bands if k in bands[t]])], f"blti_{k}") for k in sorted({k for b in bands.values() for k in b})}


def contrast_cells(T, Z, n_checked, invalid, tested, baseline):
    out = []
    for k, W in T.items():
        if tested not in W or baseline not in W:
            continue
        a, b = W[tested], W[baseline]
        la, lb = np.log(np.clip(a, 1e-9, None)), np.log(np.clip(b, 1e-9, None))
        d = la - lb
        g = pd.DataFrame({"d": d, "la": la, "lb": lb, "lo": d < 0, "hi": d > 0, "ca": a >= CEIL[k], "cb": b >= CEIL[k]}, dtype=float).dropna(subset=["d"])
        bad = (invalid.reindex(g.index) <= k) | (Z.reindex(g.index)[[tested, baseline]].max(axis=1) > 0)
        g[bad] = np.nan
        grp = g.groupby(level=["scene", "lit", "motion"])
        s = grp["d"].agg(score_log="mean", sd_log="std", n_windows="count")
        s["theta_tested"], s["theta_baseline"] = np.exp(grp["la"].mean()), np.exp(grp["lb"].mean())
        s["windows_better"] = grp["lo"].sum().astype(int)
        s["windows_worse"] = grp["hi"].sum().astype(int)
        s["windows_invalid"] = bad.groupby(level=["scene", "lit", "motion"]).sum().astype(int)
        s["windows_checked"] = n_checked.reindex(s.index)
        s["ceiling_share_tested"] = grp["ca"].mean()
        s["ceiling_share_baseline"] = grp["cb"].mean()
        s["band"] = k
        out.append(s.reset_index())
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def status_of(C):
    st = []
    for r in C.itertuples(index=False):
        floor = math.log(1 + NOISE_FLOOR[r.band])
        if r.n_windows < r.windows_checked / 2 or r.n_windows + r.windows_invalid < r.windows_checked:
            st.append("insufficient")
        elif max(r.ceiling_share_tested, r.ceiling_share_baseline) >= CEIL_SHARE:
            sat_t, sat_b = r.ceiling_share_tested >= CEIL_SHARE, r.ceiling_share_baseline >= CEIL_SHARE
            if not sat_t and r.score_log <= -floor:
                st.append("better_censored")
            elif not sat_b and r.score_log >= floor:
                st.append("worse_censored")
            else:
                st.append("saturated")
        elif r.score_log <= -floor:
            st.append("better")
        elif r.score_log >= floor:
            st.append("worse")
        else:
            st.append("tie")
    return st


def all_cells(comps, T, Z, n_checked, invalid):
    parts = []
    for c in comps:
        x = contrast_cells(T, Z, n_checked, invalid, c["tested"], c["baseline"])
        if x.empty:
            continue
        for k, v in c.items():
            x[k] = v
        parts.append(x)
    C = pd.concat(parts, ignore_index=True)
    C["status"] = status_of(C)
    C["score_pct"] = 100 * (np.exp(C.score_log) - 1)
    C["windows_same_sign"] = np.where(C.score_log < 0, C.windows_better, np.where(C.score_log > 0, C.windows_worse, 0))
    C = C.rename(columns={"lit": "lighting"})
    cols = ["family", "label", "method", "rate", "vmethod", "count", "tested", "baseline", "scene",
            "lighting", "motion", "band", "status", "theta_tested", "theta_baseline", "score_log", "score_pct", "windows_same_sign", "windows_better",
            "windows_worse", "n_windows", "windows_invalid", "windows_checked", "sd_log", "ceiling_share_tested", "ceiling_share_baseline"]
    return C[cols]


# ---------------------------------------------------------------------------
# 3: over the scenes: counts, rankings, agreement between motions
# ---------------------------------------------------------------------------


def scene_counts(C):
    key = ["family", "label", "method", "rate", "vmethod", "count", "lighting", "motion", "band"]
    t = C.groupby(key + ["status"]).size().unstack("status", fill_value=0)
    for s in STATUSES:
        if s not in t:
            t[s] = 0
    t = t[STATUSES].copy()
    t["better_all"], t["worse_all"] = t[BETTER].sum(axis=1), t[WORSE].sum(axis=1)
    v = C[C.status.isin(JUDGED)].groupby(key)["score_log"]
    m = pd.DataFrame({"n_scenes_mean": v.size(), "mean_log": v.mean(), "min_log": v.min(), "max_log": v.max()})
    for c in ("mean", "min", "max"):
        m[f"{c}_pct"] = 100 * (np.exp(m[f"{c}_log"]) - 1)
    return t.join(m, how="left").reset_index()


def ranks(score, saturated, band):
    floor = math.log(1 + NOISE_FLOOR[band])
    valid = score[~saturated]
    return pd.Series({x: 1 + (len(valid) if saturated[x] else int((valid <= score[x] - floor).sum())) for x in score.index})


def rank_rows(info, score, common, scenes):
    mean = score.loc[common].mean()
    rank = ranks(mean, pd.Series(False, index=mean.index), info["band"])
    return [dict(info, sampling=x, rank=rank[x], mean_log=mean[x], mean_pct=100 * (math.exp(mean[x]) - 1), n_scenes=len(common),
                 scenes=" ".join(common), excluded_scenes=" ".join(x for x in scenes if x not in common)) for x in mean.index]


def rankings(C):
    head = ["family", "rate", "count", "lighting", "motion", "band"]
    ranked = C[C.family.isin(["ts", "combo"])]
    base = ranked.drop_duplicates(head + ["scene"])
    base = base.assign(tested=base.baseline, score_log=0.0, status=np.where(base.status == "insufficient", "insufficient", "tie"),
                       ceiling_share_tested=base.ceiling_share_baseline)
    used, excluded = [], []
    for key, g in pd.concat([base, ranked]).groupby(head, sort=False):
        info = dict(zip(head, key))
        score, status, share = (g.pivot(index="scene", columns="tested", values=v)[list(g.tested.unique())]
                                for v in ("score_log", "status", "ceiling_share_tested"))
        scenes = sorted(C[(C.lighting == info["lighting"]) & (C.motion == info["motion"])].scene.unique())
        common = [x for x in score.index if status.loc[x].isin(JUDGED).all()]
        rest = [x for x in scenes if x not in common]
        if common:
            used += rank_rows(info, score, common, scenes)
        for sc in rest:
            st = status.loc[sc].fillna("missing") if sc in status.index else pd.Series("missing", index=status.columns)
            reason = next((x for x in ("missing", "insufficient") if (st == x).any()), "saturated")
            sat = share.loc[sc] >= CEIL_SHARE if reason == "saturated" else None
            rank = ranks(score.loc[sc], sat, info["band"]) if reason == "saturated" else {}
            excluded += [dict(info, scene=sc, reason=reason, sampling=x, rank=rank.get(x), saturated=sat[x] if reason == "saturated" else None,
                              score_log=score.loc[sc, x] if reason == "saturated" else None) for x in st.index]
    R = pd.DataFrame(used, columns=head + ["sampling", "rank", "mean_log", "mean_pct", "n_scenes", "scenes", "excluded_scenes"])
    E = pd.DataFrame(excluded, columns=head + ["scene", "reason", "sampling", "rank", "saturated", "score_log"])
    return R, E.astype({"rank": "Int64", "saturated": "boolean"})


def motion_agreement(C, reference):
    v = C[C.status.isin(BETTER + WORSE)].copy()
    v["status"] = np.where(v.status.isin(BETTER), "better", "worse")
    key = ["family", "label", "method", "rate", "vmethod", "count", "lighting", "scene", "band"]
    ref = v[v.motion == reference][key + ["status"]].rename(columns={"status": "reference"})
    o = v[v.motion != reference].merge(ref, on=key)
    o["same"] = o.status == o.reference
    g = o.groupby(key[:-2] + ["motion", "band"])["same"].agg(same="sum", n="size").reset_index()
    g["same"] = g["same"].astype(int)
    g["opposite"] = g.n - g.same
    return g.drop(columns="n")


# ---------------------------------------------------------------------------
# 4: report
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


def band_table(t, labels):
    w = t.pivot_table(index=["label", "lighting", "motion"], columns="band", values="cell", aggfunc="first")
    w.columns = [f"b{c}" for c in w.columns]
    w = w.reset_index()
    return w.assign(o=w.label.map({x: i for i, x in enumerate(labels)})).sort_values(["o", "lighting", "motion"]).drop(columns="o")


def count_cell(r):
    s = f"{r.better_all}:{r.worse_all}" + (f" {r.mean_pct:+.0f}%" if r.n_scenes_mean > 0 else "")
    if r.better_censored or r.worse_censored:
        s += f" c{r.better_censored}:{r.worse_censored}"
    return s + "".join(f" {x}{n}" for x, n in (("s", r.saturated), ("i", r.insufficient), ("t", r.tie)) if n)


def write_report(out, dec, N, A, labels, reference):
    def tbl(t):
        return "(none)" if t.empty else "```\n" + band_table(t, labels).to_string(index=False) + "\n```"
    N = N.assign(cell=[count_cell(r) for r in N.itertuples(index=False)])
    A = A.assign(cell=A.same.astype(str) + ":" + A.opposite.astype(str))
    md = ["# Main analysis (BLTI)", "",
          "Cells: scenes better:worse, mean score in percent (negative = more stable), "
          "c better:worse with one side saturated (not in the mean), s saturated, i insufficient, t tie.", "",
          "```", _dumps(dec), "```", ""]
    for part, title in ((N[N.motion == reference], reference), (N[N.motion != reference], "other motions")):
        md += [f"# {title}", ""]
        for family, text in FAMILIES.items():
            md += [f"## {text}: {title}", tbl(part[part.family == family]), ""]
            if title != reference:
                md += [f"Scenes with the same:opposite sign as in {reference}:", tbl(A[A.family == family]), ""]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = read_tables(a.blti)
    bands, n_checked, invalid = load_pilot(a.pilot, df)
    comps, skipped = comparisons(df, a.baseline_method, a.reference_rate)
    if not comps:
        raise SystemExit("no comparison possible: baseline method or reference rate not in the BLTI tables")
    if a.reference_motion not in set(df.motion):
        raise SystemExit(f"reference motion {a.reference_motion} not in the BLTI tables")
    missing = missing_sequences(df)
    T, Z = theta_tables(df, bands), wide(df, "zero_weight_frames")
    C = all_cells(comps, T, Z, n_checked, invalid)
    N = scene_counts(C)
    A = motion_agreement(C, a.reference_motion)
    R, E = rankings(C)
    for name, t in (("cells", C), ("scene_counts", N), ("ranking", R), ("ranking_excluded", E), ("motion_agreement", A)):
        t.to_csv(out / f"{name}.csv", index=False, float_format="%.5f")
    dec = dict(blti=[str(p) for p in a.blti], pilot=str(a.pilot), baseline_method=a.baseline_method, reference_rate=a.reference_rate,
               reference_motion=a.reference_motion, scenes=sorted(df.scene.unique()), motions=sorted(df.motion.unique()),
               samplings=int(df.sampling.nunique()), comparisons={f: sum(c["family"] == f for c in comps) for f in FAMILIES},
               comparisons_without_baseline=skipped, missing_sequences=[" ".join(m) for m in missing],
               bands=bands, windows_per_sequence=sorted(set(n_checked.tolist())), invalid_windows_pilot=len(invalid),
               insufficient_scene_lighting_motion=sorted({f"{r.scene} {r.lighting} {r.motion}" for r in C[C.status == "insufficient"].itertuples()}),
               status_totals=C.status.value_counts().to_dict(),
               rules=dict(NOISE_FLOOR=NOISE_FLOOR, CEIL=CEIL, CEIL_SHARE=CEIL_SHARE))
    (out / "run_config.json").write_text(_dumps(dec), encoding="utf-8")
    write_report(out, dec, N, A, [c["label"] for c in comps], a.reference_motion)
    print(_dumps({k: dec[k] for k in ("comparisons", "bands", "invalid_windows_pilot", "insufficient_scene_lighting_motion", "status_totals")}))
    print(f"missing sequences: {len(missing)}; comparisons without baseline: {len(skipped)}")
    print("written to", out)
    return 0


# ---------------------------------------------------------------------------
# Self-test: tables with known truth
# ---------------------------------------------------------------------------


def _synthetic(seed=5):
    rng = np.random.default_rng(seed)
    methods, rates = ["lin", "cr", "quadB", "quadBf", "cubicB", "cubicBf"], [1, 5, 10, 15]
    vmethods, counts = ["linvs", "crvs", "hermvs", "monhermvs"], [1, 3, 6, 12]
    scenes = ["Head1", "Head2", "Tree1", "Aneurism1"]
    rows = []
    samplings = [(m, r, "none", 0) for m in methods for r in rates] + \
           [(m, 1, v, n) for m in methods for v in vmethods for n in counts]
    for sc in scenes:
        for lt in (False, True):
            for mo in ("rot-y", "trans-x"):
                responds = mo.startswith("rot") or lt
                for m, r, v, n in samplings:
                    lg = {"quadB": -0.223, "cr": 0.182}.get(m, 0.0)
                    gap = 0.693 if responds else 0.0
                    if v == "none":
                        lg += gap * (15 - r) / 14
                    else:
                        lg += gap * {"hermvs": max(0.0, 1 - n / 12), "linvs": 0.75}.get(v, 0.5)
                    for i in range(10):
                        th = np.exp(np.log(0.4 + 0.03 * np.arange(9)) + lg + rng.normal(0, 0.005, 9))
                        if sc == "Aneurism1" and lt and r == 1 and v == "none":
                            th = np.full(9, 1.73)
                        zero = sc == "Head2" and lt and mo == "rot-y" and i == 4 and m == "cr" and r == 5
                        if zero:
                            th = np.full(9, 9.0)
                        if m == "quadB" and mo == "rot-y" and sc == "Head1" and lt and i < 2:
                            th[6:] *= 5
                        if m == "quadB" and mo == "rot-y" and sc == "Tree1" and not lt and i < 6:
                            th = th * 5
                        row = dict(dataset_name=sc, method=m, true_samples=r, virtual_sampling_method=v,
                                   virtual_samples=n, lighting_enabled=lt, trans_type=mo.split("-")[0],
                                   trans_axis=mo.split("-")[1], window_len=WIN_FRAMES, start_frame=100 * i,
                                   zero_weight_frames=int(zero))
                        row.update({f"blti_{k}": th[k] for k in range(9)})
                        rows.append(row)
    return pd.DataFrame(rows)


def selftest():
    import contextlib
    import io
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        bd = Path(d) / "blti"
        bd.mkdir()
        full = _synthetic()
        full.to_parquet(bd / "blti.parquet")
        part = Path(d) / "part"
        part.mkdir()
        full[full.method.isin(["lin", "cr"]) & full.true_samples.isin([1, 5]) & full.virtual_samples.isin([0, 3])
             & (full.trans_type == "rot") & ~((full.dataset_name == "Tree1") & (full.method == "cr") & (full.true_samples == 5))
             ].to_parquet(part / "blti.parquet")
        pd_ok = Path(d) / "pilot"
        pd_ok.mkdir()
        pilot = {"rot": {"stride": 1, "bands": list(range(1, 9))}, "trans": {"stride": 1, "bands": list(range(3, 9))}}

        win = pd.DataFrame([dict(scene=s, lighting=l, type=t, axis=x, start_frame=100 * i) for s in ("Head1", "Head2", "Tree1", "Aneurism1")
                            for l in ("lit", "unlit") for t, x in (("rot", "y"), ("trans", "x")) for i in range(10)])
        h1 = win[(win.scene == "Head1") & (win.lighting == "lit") & (win.type == "rot") & (win.start_frame < 200)]
        t1 = win[(win.scene == "Tree1") & (win.lighting == "unlit") & (win.type == "rot") & (win.start_frame < 600)]
        pd.concat([h1.assign(invalid_from_band=6), t1.assign(invalid_from_band=0)]).to_csv(pd_ok / "invalid_windows.csv", index=False)

        def stops(p, checked=win, blti=bd, rate=15):
            checked.to_csv(pd_ok / "windows.csv", index=False)
            (pd_ok / "decisions.json").write_text(json.dumps(p), encoding="utf-8")
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    run(argparse.Namespace(blti=[blti], pilot=str(pd_ok), out=str(Path(d) / "out"), baseline_method="lin",
                                           reference_rate=rate, reference_motion="rot-y"))
            except SystemExit:
                return True
            return False

        stop_family, stop_band = stops({"rot": pilot["rot"]}), stops({**pilot, "rot": {"stride": 1, "bands": [8, 9]}})
        stop_step, stop_window = stops({**pilot, "rot": {"stride": 2, "bands": [3]}}), stops(pilot, win[1:])
        stops(pilot, blti=part, rate=5)
        Ep = pd.read_csv(Path(d) / "out" / "ranking_excluded.csv")
        Cp = pd.read_csv(Path(d) / "out" / "cells.csv")
        small = json.loads((Path(d) / "out" / "run_config.json").read_text(encoding="utf-8"))
        stops(pilot)
        full_config = json.loads((Path(d) / "out" / "run_config.json").read_text(encoding="utf-8"))
        A = pd.read_csv(Path(d) / "out" / "motion_agreement.csv")
        Ns = pd.read_csv(Path(d) / "out" / "scene_counts.csv")
        C = pd.read_csv(Path(d) / "out" / "cells.csv")
        R = pd.read_csv(Path(d) / "out" / "ranking.csv")
        E = pd.read_csv(Path(d) / "out" / "ranking_excluded.csv")
    Nq = Ns[(Ns.family == "ts") & (Ns.method == "quadB") & (Ns.n_scenes_mean > 0)]
    valid = C[C.status.isin(["better", "worse"])]
    q = valid[(valid.family == "ts") & (valid.method == "quadB")]
    cr = valid[(valid.family == "ts") & (valid.method == "cr")]
    judged = C[C.status.isin(["better", "worse", "tie"]) & ((C.motion == "rot-y") | (C.lighting == "lit"))]
    h12 = judged[(judged.vmethod == "hermvs") & (judged["count"] == 12)]
    l1 = judged[(judged.vmethod == "linvs") & (judged["count"] == 1)]
    c0 = judged[(judged.family == "vs") & (judged["count"] == 0)]
    flat = C[(C.motion == "trans-x") & (C.lighting == "unlit") & C.family.isin(["vs", "vs_gain"])]
    an = C[(C.scene == "Aneurism1") & (C.lighting == "lit")]
    ts5 = R[(R.family == "ts") & (R.rate == 5) & (R.motion == "rot-y")]
    t = C[(C.family == "ts") & (C.method == "quadB") & (C.scene == "Head1") & (C.lighting == "unlit") & (C.motion == "rot-y") & (C.band == 4)].set_index("rate")
    order = ts5.pivot_table(index="sampling", columns=["lighting", "band"], values="rank")
    x12 = R[(R.family == "combo") & (R["count"] == 12) & (R.motion == "rot-y")].pivot_table(index="sampling", columns=["lighting", "band"], values="rank")
    level = ["lin@15"] + [f"{m}@1+hermvsx12" for m in ("lin", "quadBf", "cubicB", "cubicBf")]
    mixed = pd.DataFrame([("ts", 1, 0, m, "lin", sc, "lit", "rot-y", 5, st, x, share, 0.0) for sc, m, st, x, share in
                          (("A", "a", "better", -0.30, 0.0), ("A", "b", "better", -0.29, 0.0), ("A", "c", "better", -0.10, 0.0),
                           ("B", "a", "better", -0.10, 0.0), ("B", "b", "better", -0.20, 0.0), ("B", "c", "worse_censored", 0.40, 0.8),
                           ("C", "a", "better", -0.90, 0.0), ("C", "b", "insufficient", 0.0, 0.0), ("C", "c", "better", -0.10, 0.0),
                           ("D", "a", "worse_censored", 0.30, 0.5), ("D", "b", "worse_censored", 0.35, 0.9), ("D", "c", "tie", 0.0, 0.0))],
                         columns=["family", "rate", "count", "tested", "baseline", "scene", "lighting", "motion", "band", "status",
                                  "score_log", "ceiling_share_tested", "ceiling_share_baseline"])
    Rm, Em = rankings(mixed)
    em = {sc: g["rank"].tolist() for sc, g in Em[Em.reason == "saturated"].groupby("scene")}
    checks = [
        ("theta of both sides as generated (quadB and lin at rate 15), their ratio is the score, theta falls with the rate",
         abs(t.theta_baseline[15] - 0.52) < 0.01 and abs(t.theta_tested[15] - 0.52 * math.exp(-0.223)) < 0.01
         and np.allclose(np.log(C.theta_tested / C.theta_baseline), C.score_log, atol=1e-4, equal_nan=True) and t.theta_baseline.is_monotonic_decreasing),
        ("ranking at rate 5: quadB first, cr last, lin and the equal methods share rank 2",
         (order.loc["quadB@5"] == 1).all() and (order.loc["cr@5"] == 6).all() and (order.drop(["quadB@5", "cr@5"]) == 2).mean(axis=None) > 0.9),
        ("ranking of the combinations x12: 24 and lin@15; quadB+hermvs first, lin@15 and the combinations that reach it share rank 2",
         len(x12) == 25 and (x12.loc["quadB@1+hermvsx12"] == 1).all() and (x12.loc[level] == 2).mean(axis=None) > 0.9
         and (x12.drop(level + ["quadB@1+hermvsx12"]) > 6).all(axis=None)),
        ("ranking uses only common scenes: Tree1 unlit rot-y insufficient, Aneurism1 lit rate 1 saturated",
         (ts5[ts5.lighting == "unlit"].excluded_scenes == "Tree1").all() and (ts5[ts5.lighting == "lit"].n_scenes == 4).all()
         and (R[(R.family == "ts") & (R.rate == 1) & (R.lighting == "lit")].excluded_scenes == "Aneurism1").all()
         and set(zip(E.scene, E.reason)) == {("Tree1", "insufficient"), ("Aneurism1", "saturated")}),
        ("ranking by hand (lin, a, b, c): common scene A 4 1 1 3; B 3 2 1 4 (saturated last); D 1 3 3 1 (saturated share the last rank); C not ranked",
         Rm["rank"].tolist() == [4, 1, 1, 3] and set(Rm.scenes) == {"A"} and em == {"B": [3, 2, 1, 4], "D": [1, 3, 3, 1]}
         and set(Em[Em["rank"].isna()].scene) == {"C"}),
        ("ranking: a scene with a missing sequence is excluded as missing", set(Ep[(Ep.family == "ts") & (Ep.rate == 5)].reason) >= {"missing"}),
        ("comparisons follow from the data: 20 ts, 96 vs_gain, 96 + 6 (count 0) vs, 96 combo; nothing missing",
         full_config["comparisons"] == dict(ts=20, vs_gain=96, vs=102, combo=96) and not full_config["missing_sequences"] and not full_config["comparisons_without_baseline"]),
        ("smaller data set (2 methods, rates 1 and 5, one count, one motion): 2 ts, 8 vs_gain, 8 + 2 vs, 8 combo; missing sequences listed",
         small["comparisons"] == dict(ts=2, vs_gain=8, vs=10, combo=8) and set(Cp.motion) == {"rot-y"}
         and small["missing_sequences"] == ["Tree1 lit rot-y cr@5", "Tree1 unlit rot-y cr@5"]),
        ("window without edge weights -> left out only in the comparisons with this sampling (9 windows, verdict from them)",
         set(C[(C.scene == "Head2") & (C.windows_invalid > 0)].label) == {"cr@5 vs lin@5"}
         and (C[(C.scene == "Head2") & (C.windows_invalid > 0)][["n_windows", "status"]] == [9, "worse"]).all(axis=None)),
        ("two windows invalid from band 6 on -> 8 windows in bands 6-8, 10 in the others, for every comparison",
         (C[(C.scene == "Head1") & (C.lighting == "lit") & (C.motion == "rot-y")].groupby("band").n_windows.agg(["min", "max"]).values.tolist()
          == [[10, 10]] * 5 + [[8, 8]] * 3)),
        ("six of ten windows invalid -> insufficient in every comparison and band, and only there",
         (C[(C.scene == "Tree1") & (C.lighting == "unlit") & (C.motion == "rot-y")].status == "insufficient").all()
         and (C.status == "insufficient").sum() == ((C.scene == "Tree1") & (C.lighting == "unlit") & (C.motion == "rot-y")).sum()),
        ("stop if the pilot chose a larger step or did not check a window", stop_step and stop_window),
        ("stop if the pilot has no bands for a motion type, or a band is missing in the BLTI tables", stop_family and stop_band),
        ("bands per motion type", all(sorted(C[C.motion == m].band.unique()) == list(range(k, 9)) for m, k in (("rot-y", 1), ("trans-x", 3)))),
        ("Aneurism1 lit: both sides at rate 1 saturated -> no verdict",
         (C[(C.scene == "Aneurism1") & (C.lighting == "lit") & (C.rate == 1) & (C.family == "ts")].status == "saturated").all()),
        ("Aneurism1 lit: only the baseline (rate 1 without virtual sampling) saturated -> better_censored; vs rate 15 not affected",
         (an[an.family == "vs_gain"].status == "better_censored").all() and an[(an.family == "vs") & (an["count"] > 0)].status.isin(["better", "worse", "tie"]).all()),
        ("Aneurism1 lit: count 0 (rate 1 saturated) vs rate 15 -> worse_censored", (an[(an.family == "vs") & (an["count"] == 0)].status == "worse_censored").all()),
        ("count 0 is rate 1 vs rate 15: worse by a factor 2 where the rate has an effect",
         (c0.status == "worse").all() and abs(c0.score_pct.median() - 100) < 3 and set(c0.method) == {"lin", "cr", "quadB", "quadBf", "cubicB", "cubicBf"}),
        ("status rule for saturated cells", status_of(pd.DataFrame(
            [(s, "lit", "rot-y", 1, 10, 0, 10, t, b, x) for s, t, b, x in
             (("a", 0.0, 0.5, -1.0), ("b", 0.5, 0.0, 1.0), ("c", 0.0, 1.0, 1.0), ("d", 1.0, 0.0, -1.0), ("e", 1.0, 1.0, -1.0))],
            columns=["scene", "lit", "motion", "band", "n_windows", "windows_invalid", "windows_checked", "ceiling_share_tested", "ceiling_share_baseline", "score_log"])) == ["better_censored", "worse_censored", "saturated", "saturated", "saturated"]),
        ("half of the windows valid -> verdict, fewer -> insufficient, missing window -> insufficient; also for 40 windows", status_of(pd.DataFrame(
            [(1, v, i, n, 0.0, 0.0, 1.0) for v, i, n in ((5, 5, 10), (4, 6, 10), (9, 0, 10), (20, 20, 40), (19, 21, 40), (40, 0, 40))],
            columns=["band", "n_windows", "windows_invalid", "windows_checked", "ceiling_share_tested", "ceiling_share_baseline", "score_log"]))
         == ["worse", "insufficient", "insufficient", "worse", "insufficient", "worse"]),
        ("differences below the noise floor: tie, or saturated if one side is saturated", status_of(pd.DataFrame(
            [("a", "lit", "rot-y", k, 10, 0, 10, 0.0, b, x) for k, b, x in
             ((4, 0.0, 0.009), (4, 0.0, -0.011), (5, 0.0, 0.019), (5, 0.0, -0.019), (5, 0.0, 0.021), (5, 1.0, -0.019))],
            columns=["scene", "lit", "motion", "band", "n_windows", "windows_invalid", "windows_checked", "ceiling_share_tested", "ceiling_share_baseline", "score_log"])) == ["tie", "better", "tie", "tie", "worse", "saturated"]),
        ("equal methods (quadBf vs lin): no clear difference in more than 90 % of the cells",
         (C[(C.family == "ts") & (C.method == "quadBf") & C.status.isin(["better", "worse", "tie"])].status == "tie").mean() > 0.9),
        ("rate without effect (unlit trans-x): virtual sampling is a tie with rate 1 and with rate 15",
         set(flat.family) == {"vs", "vs_gain"} and (flat.status == "tie").groupby(flat.family).mean().min() > 0.9),
        ("censored scenes are counted but not averaged",
         (Ns.better_all + Ns.worse_all == Ns.better + Ns.worse + Ns.better_censored + Ns.worse_censored).all()
         and (Ns.n_scenes_mean.fillna(0) == Ns.better + Ns.worse + Ns.tie).all() and (Ns.better_censored > 0).any()),
        ("quadB better than lin in every valid cell", len(q) > 0 and (q.status == "better").all()),
        ("cr worse than lin in every valid cell", len(cr) > 0 and (cr.status == "worse").all()),
        ("quadB score about -20 %", abs(q.score_pct.median() + 20) < 2),
        ("unlit translation cells keep their verdict",
         C[(C.motion == "trans-x") & (C.lighting == "unlit")].status.isin(["better", "worse", "tie"]).all()),
        ("hermvs x12: theta half of rate 1, no clear difference from rate 15",
         (h12[h12.family == "vs_gain"].status == "better").all() and abs(h12[h12.family == "vs_gain"].score_pct.median() + 50) < 2
         and (h12[h12.family == "vs"].status == "tie").mean() > 0.9),
        ("linvs x1: better than rate 1 (about -16 %), worse than rate 15 (about +68 %)",
         (l1[l1.family == "vs_gain"].status == "better").all() and abs(l1[l1.family == "vs_gain"].score_pct.median() + 16) < 2
         and (l1[l1.family == "vs"].status == "worse").all() and abs(l1[l1.family == "vs"].score_pct.median() - 68) < 3),
        ("bands 1-8, ten windows", sorted(C.band.unique()) == list(range(1, 9)) and C.n_windows.max() == 10),
        ("scene mean of quadB vs lin about -20 % with min <= mean <= max",
         len(Nq) > 0 and abs(Nq.mean_pct.median() + 20) < 2 and (Nq.min_pct <= Nq.mean_pct).all() and (Nq.mean_pct <= Nq.max_pct).all()),
        ("quadB vs lin: trans-x agrees with rot-y in every scene with a verdict in both",
         len(A[(A.family == "ts") & (A.method == "quadB")]) > 0
         and (A[(A.family == "ts") & (A.method == "quadB")].opposite == 0).all()),
        ("json handles numpy scalars and inf",
         _dumps({"a": np.int64(2), "b": [np.float64(1.5), float("inf")]}) == json.dumps({"a": 2, "b": [1.5, None]}, indent=1)),
    ]
    for n, ok in checks:
        print(("PASS " if ok else "FAIL ") + n)
    return 0 if all(ok for _, ok in checks) else 1


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--blti", nargs="+", help="output directories of blti.py")
    ap.add_argument("--pilot", help="output directory of pilot_analysis.py")
    ap.add_argument("-o", "--out", default="results")
    ap.add_argument("--baseline-method", default="lin", help="true sampling: every other method is compared with this one at the same rate")
    ap.add_argument("--reference-rate", type=int, default=15, help="virtual sampling: rate of the same method that it is compared with")
    ap.add_argument("--reference-motion", default="rot-y", help="the other motions are compared with this one")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.blti or not a.pilot:
        ap.error("-i and --pilot are required")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
