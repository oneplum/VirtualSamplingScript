#!/usr/bin/env python3
"""
plot_heatmaps.py - heatmaps of the scene-by-scene BLTI analysis (cells.csv of analyze_main.py).

Every figure: rows = blocks of the eight scenes, columns = blocks of bands 1-8.
Colour = score = mean over the ten windows of log(theta_config / theta_baseline), on one diverging scale for all
figures: blue = configuration more stable (better), red = less stable (worse), gray = no difference.
Grey cells with a letter: S saturated, N not applicable (translation gate), I insufficient, X excluded.
Dot: >= 9 of the 10 windows have the sign of the score (descriptive, not used for the verdict).

Stage 1, rot-y (main line), folder roty/
  ts_<lighting>                rows: rate 1, 5, 10, 15; columns: cr, quadB, quadBf, cubicB, cubicBf vs Trilinear.
  vs_<lighting>_<method>       rows: linear, Catmull-Rom, Hermite, monotone Hermite VS; columns: rate 1 without VS,
                               then 1, 3, 6, 12 virtual samples; all vs the same method at rate 15.
All motions, folder all_motions/ (stages 2 and 3; rows: motion)
  ts_<lighting>_rate<r>        columns: the five methods vs Trilinear at rate r.
  vs_<lighting>_<method>_<v>   columns: rate 1 without VS, then 1, 3, 6, 12 virtual samples of type v.

    python plot_heatmaps.py --cells results/cells.csv --out results/heatmaps
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

MOTIONS = ["rot-x", "rot-y", "rot-diag", "trans-x", "trans-y"]
SCENES = ["Head1", "Head2", "Aneurism1", "Aneurism2", "Tree1", "Tree2", "ML1", "ML2"]  # orthographic, then perspective
SCENE_LABEL = {"Aneurism1": "Aneurysm1", "Aneurism2": "Aneurysm2"}
BANDS = list(range(1, 9))
TS_METHODS = ["cr", "quadB", "quadBf", "cubicB", "cubicBf"]
METHODS = ["lin", "cr", "quadB", "quadBf", "cubicB", "cubicBf"]
VMETHODS = ["linvs", "crvs", "hermvs", "monhermvs"]
VCOUNTS = [1, 3, 6, 12]
RATES = [1, 5, 10, 15]
NAME = {"lin": "Trilinear", "cr": "Catmull-Rom", "quadB": "quad. B-spline", "quadBf": "quad. B-spline (pf)",
        "cubicB": "cubic B-spline", "cubicBf": "cubic B-spline (pf)", "linvs": "linear VS", "crvs": "Catmull-Rom VS",
        "hermvs": "Hermite VS", "monhermvs": "monotone Hermite VS"}
LIMIT = np.log(2.0)                                   # colour scale: score clipped at -/+ log 2 (-50 % / +100 %)
CMAP = LinearSegmentedColormap.from_list("bluegrayred", ["#0f4a96", "#519ced", "#efefef", "#f08a8b", "#a3202a"])
STATUS_MARK = {"saturated": "S", "not_applicable": "N", "insufficient": "I", "excluded": "X"}
STATUS_FILL = "#c8c8c8"
TEXT = "#191919"
GAP = "#ffffff"


def _samples(n):
    return f"{n} sample{'s' if n > 1 else ''}"


def block_matrix(C, row_blocks, col_blocks):
    """row_blocks / col_blocks: lists of (label, filter dict); each row block holds the eight scenes, each column
    block the eight bands. A cell takes the row filter and the column filter together; a column filter with
    "own_rows": True ignores the row filter keys that it does not set (the rate-1 anchor has no VS type)."""
    nrow, ncol = len(row_blocks) * len(SCENES), len(col_blocks) * len(BANDS)
    S = np.full((nrow, ncol), np.nan)
    ST = np.full((nrow, ncol), "", dtype=object)
    CONS = np.zeros((nrow, ncol), bool)
    sidx = {s: j for j, s in enumerate(SCENES)}
    for rb, (_, rf) in enumerate(row_blocks):
        for cb, (_, cf) in enumerate(col_blocks):
            sub = C
            cf = dict(cf)
            own = cf.pop("own_rows", False)
            for k, v in ({**cf} if own else {**rf, **cf}).items():
                sub = sub[sub[k] == v]
            for r in sub.itertuples(index=False):
                if r.scene not in sidx:
                    continue
                i = rb * len(SCENES) + sidx[r.scene]
                j = cb * len(BANDS) + (int(r.band) - 1)
                ST[i, j] = r.status
                if r.status in ("better", "worse", "tie"):
                    S[i, j] = r.score_log
                    CONS[i, j] = r.windows_same_sign >= 9
    return S, ST, CONS


def draw(S, ST, CONS, row_blocks, col_blocks, title, path):
    nrow, ncol = S.shape
    cell = 0.17
    fig, ax = plt.subplots(figsize=(ncol * cell + 2.6, nrow * cell + 2.0))
    norm = TwoSlopeNorm(vmin=-LIMIT, vcenter=0.0, vmax=LIMIT)
    shown = np.clip(S, -LIMIT, LIMIT)
    rgba = CMAP(norm(np.nan_to_num(shown)))
    special = np.isin(ST, list(STATUS_MARK))
    rgba[special] = matplotlib.colors.to_rgba(STATUS_FILL)
    rgba[ST == ""] = matplotlib.colors.to_rgba(GAP)
    ax.imshow(rgba, aspect="equal", interpolation="nearest")
    for i, j in zip(*np.nonzero(special)):
        ax.text(j, i, STATUS_MARK[ST[i, j]], ha="center", va="center", fontsize=4.5, color=TEXT)
    yi, xj = np.nonzero(CONS)
    dark = np.abs(np.nan_to_num(shown[yi, xj])) > 0.45 * LIMIT
    ax.scatter(xj[~dark], yi[~dark], s=1.6, c=TEXT, linewidths=0)
    ax.scatter(xj[dark], yi[dark], s=1.6, c="#ffffff", linewidths=0)
    for b in range(1, len(col_blocks)):
        ax.axvline(b * len(BANDS) - 0.5, color=GAP, lw=2.2)
    for m in range(1, len(row_blocks)):
        ax.axhline(m * len(SCENES) - 0.5, color=GAP, lw=2.2)
    ax.set_xticks(range(ncol))
    ax.set_xticklabels([str(b) for _ in col_blocks for b in BANDS], fontsize=5, color="#666666")
    ax.set_yticks(range(nrow))
    ax.set_yticklabels([SCENE_LABEL.get(s, s) for _ in row_blocks for s in SCENES], fontsize=5.5, color=TEXT)
    ax.tick_params(length=0, pad=1.5)
    for b, (t, _) in enumerate(col_blocks):
        ax.text(b * len(BANDS) + (len(BANDS) - 1) / 2, -1.2, t, ha="center", va="bottom", fontsize=6.5, color=TEXT)
    for m, (t, _) in enumerate(row_blocks):
        ax.text(-5.6, m * len(SCENES) + (len(SCENES) - 1) / 2, t, ha="right", va="center", fontsize=7, color=TEXT,
                rotation=90)
    ax.text((ncol - 1) / 2, nrow + 1.4, "band (peak wavelength 3.8 - 42.7 px)", ha="center", va="top", fontsize=6,
            color="#666666")
    ax.text(-0.5, nrow + 3.2, "S saturated   N not applicable (translation gate)   I insufficient   X excluded   "
            "dot: >= 9 of 10 windows with the sign of the score", ha="left", va="top", fontsize=5.5, color="#666666")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=8, color=TEXT, pad=22, loc="left")
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=CMAP)
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.02, aspect=30)
    cb.set_ticks(np.log([0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0]))
    cb.set_ticklabels(["-50 %", "-33 %", "-20 %", "0", "+25 %", "+50 %", "+100 %"], fontsize=5.5)
    cb.set_label("score (theta ratio to baseline, clipped at -50 % / +100 %): blue = more stable, red = less stable",
                 fontsize=6)
    cb.outline.set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def figure(C, rows, cols, title, path):
    S, ST, CONS = block_matrix(C, rows, cols)
    draw(S, ST, CONS, rows, cols, title, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    C = pd.read_csv(a.cells)
    out = Path(a.out)
    n = 0
    motion_rows = [(m, dict(motion=m)) for m in MOTIONS]
    for lt in ("unlit", "lit"):
        # stage 1: rot-y
        Cy = C[(C.motion == "rot-y") & (C.lighting == lt)]
        figure(Cy, [(f"rate {r}", dict(rate=r)) for r in RATES],
               [(NAME[m], dict(family="ts", method=m)) for m in TS_METHODS],
               f"rot-y, {lt}: true sampling vs Trilinear at the same rate", out / "roty" / f"ts_{lt}")
        n += 1
        for m in METHODS:
            Cm = Cy[Cy.method == m]
            figure(Cm, [(NAME[v].replace(" VS", ""), dict(vmethod=v)) for v in VMETHODS],
                   [("rate 1, no VS", dict(family="vs_anchor", own_rows=True))] +
                   [(_samples(k), dict(family="vs", count=k)) for k in VCOUNTS],
                   f"rot-y, {lt}: {NAME[m]} at rate 1 with virtual sampling vs {NAME[m]} at rate 15 "
                   f"(rows: VS type; first block: rate 1 without VS)", out / "roty" / f"vs_{lt}_{m}")
            n += 1
        # all motions (stages 2 and 3)
        Cl = C[C.lighting == lt]
        for r in RATES:
            figure(Cl, motion_rows, [(NAME[m], dict(family="ts", method=m, rate=r)) for m in TS_METHODS],
                   f"True sampling vs Trilinear at rate {r}, {lt}", out / "all_motions" / f"ts_{lt}_rate{r}")
            n += 1
        for m in METHODS:
            for v in VMETHODS:
                figure(Cl, motion_rows,
                       [("rate 1, no VS", dict(family="vs_anchor", method=m))] +
                       [(_samples(k), dict(family="vs", method=m, vmethod=v, count=k)) for k in VCOUNTS],
                       f"{NAME[m]} at rate 1 with {NAME[v]} vs {NAME[m]} at rate 15, {lt}",
                       out / "all_motions" / f"vs_{lt}_{m}_{v}")
                n += 1
    print(f"{n} figures written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
