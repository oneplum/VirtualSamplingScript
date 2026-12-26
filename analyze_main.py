#!/usr/bin/env python3
"""
analyze_main.py - compares the temporal coherence (BLTI) of the samplings, per scene, lighting, motion and band.

Input
  -i        one or more output folders of blti.py; every scene, lighting, motion and sampling found there is used
  --pilot   output folder of pilot_analysis.py (decisions.json; windows.csv to check that every window was measured)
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
STATUSES = ["better", "worse", "tie", "better_censored", "worse_censored", "saturated", "insufficient", "motion_limit"]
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
    pilot_file = json.loads((Path(pilot) / "decisions.json").read_text(encoding="utf-8"))
    dec = pilot_file["steps_and_bands"]
    bands = {}
    for t in sorted(df["trans_type"].unique()):
        bands[t] = [int(k) for k in dec.get(t, {}).get("bands", [])]
        missing = [k for k in bands[t] if f"blti_{k}" not in df]
        if not bands[t] or missing:
            raise SystemExit(f"{t}: no bands from the pilot" if missing == [] else f"{t}: missing BLTI bands {missing}")
        if dec[t]["stride"] != 1:
            raise SystemExit(f"{t}: the pilot chose a larger step, but its windows were checked at the rendered step; repeat the pilot at that step")
    idx = ["scene", "lit", "motion", "start_frame"]
    checked = pd.read_csv(Path(pilot) / "windows.csv", keep_default_na=False).assign(lit=lambda x: x.lighting, motion=lambda x: x.type + "-" + x.axis)
    missing = set(map(tuple, df[idx].drop_duplicates().values)) - set(map(tuple, checked[idx].values))
    if missing:
        raise SystemExit(f"{len(missing)} windows were not checked by the pilot, e.g. {sorted(missing)[0]}")
    first = {tuple(k.rsplit(" ", 2)): v for t in bands for k, v in dec[t]["first_band"].items()}
    missing = set(map(tuple, df[idx[:3]].drop_duplicates().values)) - set(first)
    if missing:
        raise SystemExit(f"{len(missing)} scene/lighting/motion without a first band from the pilot, e.g. {sorted(missing)[0]}")
    invalid = pd.DataFrame(pilot_file["invalid_windows"], columns=["scene", "lighting", "motion", "start_frame", "invalid_from_band"]).rename(columns={"lighting": "lit"})
    return (bands, pd.Series(first).rename_axis(idx[:3]), checked.drop_duplicates(idx).groupby(idx[:3]).size(),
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


def all_cells(comps, T, Z, first, n_checked, invalid):
    parts = []
    for c in comps:
        x = contrast_cells(T, Z, n_checked, invalid, c["tested"], c["baseline"])
        if x.empty:
            continue
        for k, v in c.items():
            x[k] = v
        parts.append(x)
    C = pd.concat(parts, ignore_index=True)
    fast = C.band.to_numpy() < first.reindex(pd.MultiIndex.from_frame(C[["scene", "lit", "motion"]])).to_numpy()
    C["status"] = np.where(fast, "motion_limit", status_of(C))
    C.loc[fast, ["theta_tested", "theta_baseline", "score_log", "sd_log", "ceiling_share_tested", "ceiling_share_baseline"]] = np.nan
    C.loc[fast, ["n_windows", "windows_better", "windows_worse"]] = 0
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
    t["n_scenes"] = t[STATUSES].sum(axis=1) - t["motion_limit"]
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
    base = base.assign(tested=base.baseline, score_log=0.0, status=np.where(base.status.isin(["insufficient", "motion_limit"]), base.status, "tie"),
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
            reason = next((x for x in ("motion_limit", "missing", "insufficient") if (st == x).any()), "saturated")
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
    return s + "".join(f" {x}{n}" for x, n in (("s", r.saturated), ("i", r.insufficient), ("t", r.tie), ("m", r.motion_limit)) if n)


def scenes_per_band(C):
    return C[C.status != "motion_limit"].groupby(["lighting", "motion", "band"]).scene.nunique().unstack("band").astype("Int64").rename(columns=lambda k: f"b{k}").reset_index()


def write_report(out, dec, C, N, A, labels, reference):
    def tbl(t):
        return "(none)" if t.empty else "```\n" + band_table(t, labels).to_string(index=False) + "\n```"
    N = N.assign(cell=[count_cell(r) for r in N.itertuples(index=False)])
    A = A.assign(cell=A.same.astype(str) + ":" + A.opposite.astype(str))
    md = ["# Main analysis (BLTI)", "",
          "Cells: scenes better:worse, mean score in percent (negative = more stable), "
          "c better:worse with one side saturated (not in the mean), s saturated, i insufficient, t tie, m motion above the limit of the band (not compared).", "",
          "```", _dumps(dec), "```", "",
          "# Scenes per band", "", "```", scenes_per_band(C).to_string(index=False, na_rep="-"), "```", ""]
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
    bands, first, n_checked, invalid = load_pilot(a.pilot, df)
    comps, skipped = comparisons(df, a.baseline_method, a.reference_rate)
    if not comps:
        raise SystemExit("no comparison possible: baseline method or reference rate not in the BLTI tables")
    if a.reference_motion not in set(df.motion):
        raise SystemExit(f"reference motion {a.reference_motion} not in the BLTI tables")
    missing = missing_sequences(df)
    T, Z = theta_tables(df, bands), wide(df, "zero_weight_frames")
    C = all_cells(comps, T, Z, first, n_checked, invalid)
    N = scene_counts(C)
    A = motion_agreement(C, a.reference_motion)
    R, E = rankings(C)
    for name, t in (("cells", C), ("scene_counts", N), ("ranking", R), ("ranking_excluded", E), ("motion_agreement", A)):
        t.to_csv(out / f"{name}.csv", index=False, float_format="%.5f")
    dec = dict(blti=[str(p) for p in a.blti], pilot=str(a.pilot), baseline_method=a.baseline_method, reference_rate=a.reference_rate,
               reference_motion=a.reference_motion, scenes=sorted(df.scene.unique()), motions=sorted(df.motion.unique()),
               samplings=int(df.sampling.nunique()), comparisons={f: sum(c["family"] == f for c in comps) for f in FAMILIES},
               comparisons_without_baseline=skipped, missing_sequences=[" ".join(m) for m in missing],
               bands=bands, first_band={" ".join(k): int(v) for k, v in first.items()}, windows_per_sequence=sorted(set(n_checked.tolist())), invalid_windows_pilot=len(invalid),
               insufficient_scene_lighting_motion=sorted({f"{r.scene} {r.lighting} {r.motion}" for r in C[C.status == "insufficient"].itertuples()}),
               status_totals=C.status.value_counts().to_dict(),
               rules=dict(NOISE_FLOOR=NOISE_FLOOR, CEIL=CEIL, CEIL_SHARE=CEIL_SHARE))
    (out / "run_config.json").write_text(_dumps(dec), encoding="utf-8")
    write_report(out, dec, C, N, A, [c["label"] for c in comps], a.reference_motion)
    print(_dumps({k: dec[k] for k in ("comparisons", "bands", "invalid_windows_pilot", "insufficient_scene_lighting_motion", "status_totals")}))
    print(f"missing sequences: {len(missing)}; comparisons without baseline: {len(skipped)}")
    print("written to", out)
    return 0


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
    a = ap.parse_args(argv)
    if not a.blti or not a.pilot:
        ap.error("-i and --pilot are required")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
