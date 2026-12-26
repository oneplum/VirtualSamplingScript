#!/usr/bin/env python3
"""
test_analyze_main.py - checks analyze_main.py on generated BLTI tables with known truth.

    python tests/test_analyze_main.py
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyze_main import WIN_FRAMES, _dumps, rankings, run, status_of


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


def main():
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
        bad = pd.concat([h1.assign(invalid_from_band=6), t1.assign(invalid_from_band=0)])
        bad = bad.assign(motion=bad.type + "-" + bad.axis).drop(columns=["type", "axis"]).to_dict("records")

        limits = win.drop_duplicates(["scene", "lighting", "type"]).drop(columns="start_frame").assign(first_band=1)
        limits.loc[(limits.scene == "Tree1") & (limits.lighting == "lit") & (limits.type == "trans"), "first_band"] = 6

        def stops(p, checked=win, blti=bd, rate=15, first=limits):
            p = {t: dict(v, first_band={f"{x.scene} {x.lighting} {x.type}-{x.axis}": x.first_band for x in first[first.type == t].itertuples()})
                 for t, v in p.items()}
            checked.to_csv(pd_ok / "windows.csv", index=False)
            (pd_ok / "decisions.json").write_text(json.dumps(dict(steps_and_bands=p, invalid_windows=bad)), encoding="utf-8")
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    run(argparse.Namespace(blti=[blti], pilot=str(pd_ok), out=str(Path(d) / "out"), baseline_method="lin",
                                           reference_rate=rate, reference_motion="rot-y"))
            except SystemExit:
                return True
            return False

        stop_family, stop_band = stops({"rot": pilot["rot"]}), stops({**pilot, "rot": {"stride": 1, "bands": [8, 9]}})
        stop_first = stops(pilot, first=limits[1:])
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
        report = (Path(d) / "out" / "report.md").read_text(encoding="utf-8")
    limit = (C.scene == "Tree1") & (C.lighting == "lit") & (C.motion == "trans-x") & (C.band < 6)
    n_limit = Ns[(Ns.lighting == "lit") & (Ns.motion == "trans-x")]
    r_limit = R[(R.lighting == "lit") & (R.motion == "trans-x") & (R.rate == 5)]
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
         and (R[(R.family == "ts") & (R.rate == 1) & (R.lighting == "lit") & (R.motion == "rot-y")].excluded_scenes == "Aneurism1").all()
         and set(zip(E.scene, E.reason)) == {("Tree1", "insufficient"), ("Aneurism1", "saturated"), ("Tree1", "motion_limit")}),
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
        ("Tree1 lit trans-x valid from band 6 on -> motion_limit in bands 3-5 of every comparison, without values, and only there",
         limit.sum() == 3 * C.label.groupby(C.family).nunique().sum() and ((C.status == "motion_limit") == limit).all()
         and C[limit][["theta_tested", "theta_baseline", "score_log", "score_pct"]].isna().all(axis=None) and C[~limit].score_log.notna().sum() > 0),
        ("scenes per band: lit trans-x 3 scenes in bands 3-5, 4 in bands 6-8, also in the ranking and the report",
         (n_limit.n_scenes == np.where(n_limit.band < 6, 3, 4)).all() and (r_limit.n_scenes == np.where(r_limit.band < 6, 3, 4)).all()
         and (E[(E.motion == "trans-x") & (E.reason == "motion_limit")].band.max() == 5) and "# Scenes per band" in report),
        ("stop if the pilot chose a larger step, did not check a window or has no first band for a sequence", stop_step and stop_window and stop_first),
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


if __name__ == "__main__":
    sys.exit(main())
