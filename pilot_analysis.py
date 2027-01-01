#!/usr/bin/env python3
"""
pilot_analysis.py - measures the image motion of rendered sequences and marks the windows that are dominated by the object outline.

Input
  -i             folder with sequence folders; every scene, lighting and motion found there is used
  --background   background colours of the renders
  --strides      steps between two frames for which the motion is measured
  --bands        first and last band
  --limit        a band of a window is marked if the outline has more than this percentage of the weighted R² or S² in any frame
Output
  -o             image_motion.csv      motion on the image structures in px per frame, per sequence and stride: median and 90 % quantile
                 outline_share.csv     per window and band: largest share of the outline in the weighted R² and S², number of frames above the limit
                 outline_marked.csv    the marked windows with their bands and the frame with the largest share;
                                       exclude (yes or no) and reason are filled in by hand
                 outline_images        one image per sequence with marked windows: the outline and the weighted R² and S² in that frame

    python pilot_analysis.py -i [sequence directory] -o [directory] --background "0,0,255" "77,77,204"
    python pilot_analysis.py -i [sequence directory] -o [directory] --background "0,0,255" "77,77,204" --match "lin-[nl]-15-"     # only some of the sequences
"""

import argparse
import multiprocessing as mp
import os
import re
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from blti import BLTI_EPS, PATTERN, Cfg, band_wavelengths, compute_bands, edge_weights, load_sequences, scales
from common import load_rgb_image, parse_name

FLOW_EVERY = 50


def luminance(rgb):
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def frames_of(path):
    return sorted(path.glob(PATTERN), key=lambda x: int(x.stem.rsplit("-", 1)[-1]))


# ---------------------------------------------------------------------------
# 1: image motion
# ---------------------------------------------------------------------------


def flow_on_structures(a, b):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    flow = dis.calc(a, b, None)
    g = np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))
    q = np.quantile(g, 0.95)
    mask = g >= 0.25 * q if q > 0 else np.zeros_like(g, bool)
    return np.hypot(flow[..., 0], flow[..., 1])[mask]


def measure_motion(frames, strides):
    motion = {s: [] for s in strides}
    for t in range(0, len(frames), FLOW_EVERY):
        first = np.round(luminance(load_rgb_image(frames[t]))).astype(np.uint8)
        for s in strides:
            if t + s < len(frames):
                motion[s].append(flow_on_structures(first, np.round(luminance(load_rgb_image(frames[t + s]))).astype(np.uint8)))
    rows = []
    for s in strides:
        px = np.concatenate(motion[s]) if motion[s] else np.empty(0)
        if not len(px):
            raise ValueError(f"no motion measurable at stride {s} ({len(frames)} frames)")
        rows.append(dict(stride=s, median_px=float(np.median(px)), p90_px=float(np.quantile(px, 0.9))))
    return rows


# ---------------------------------------------------------------------------
# 2: share of the outline in the weighted R² and S²
# ---------------------------------------------------------------------------


def outline_pixels(rgb, colors, width):
    square = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    background = np.any([np.all(rgb == c, axis=-1) for c in colors], axis=0).astype(np.uint8)
    areas = cv2.connectedComponents(background, connectivity=4)[1]
    inside = cv2.erode(background, square, borderValue=0) > 0
    background = np.isin(areas, np.unique(areas[inside])).astype(np.uint8)
    return (cv2.dilate(background, square) & cv2.dilate(1 - background, square)) > 0


def read_frame(path, background, width, sc):
    rgb = load_rgb_image(path)
    grey = luminance(rgb / 255.0)
    w = edge_weights(grey)
    if w.sum() < BLTI_EPS:
        w = np.ones_like(w)
    return compute_bands(grey, sc), w, outline_pixels(rgb, background, width)


def weighted_squares(before, frame, after, k):
    w = frame[1]
    R = frame[0][k] - 0.5 * (before[0][k] + after[0][k])
    S = 0.5 * (after[0][k] - before[0][k])
    return w * R**2, w * S**2


def outline_shares(paths, background, width, sc):
    shares = np.zeros((len(paths), len(sc) - 1, 2))
    before, frame = (read_frame(p, background, width, sc) for p in paths[:2])
    for t in range(1, len(paths) - 1):
        after = read_frame(paths[t + 1], background, width, sc)
        for k in range(len(sc) - 1):
            for i, x in enumerate(weighted_squares(before, frame, after, k)):
                shares[t, k, i] = x[frame[2]].sum() / x.sum() if x.sum() > 0 else 0
        before, frame = frame, after
    return shares


# ---------------------------------------------------------------------------
# 3: images for the decision by hand
# ---------------------------------------------------------------------------


def band_label(k, wavelength):
    return f"Band {k} ({wavelength:.1f} px)" if wavelength < 10 else f"Band {k} ({wavelength:.0f} px)"


def draw_marked(windows, frames, background, width, sc, first, path):
    wavelengths = band_wavelengths(sc)
    fig, axes = plt.subplots(len(windows), 3, figsize=(10.5, 3.75 * len(windows)), squeeze=False)
    for ax, w in zip(axes, windows):
        t, k = w["start_frame"] + w["peak"][0], w["peak"][1]
        before, frame, after = (read_frame(frames[i], background, width, sc) for i in (t - 1, t, t + 1))
        picture = load_rgb_image(frames[t]).astype(np.uint8)
        picture[frame[2]] = (255, 140, 0)
        ax[0].imshow(picture)
        ax[0].set_title(f"Window {w['start_frame']}, frame {t}", fontsize=10)
        ax[0].set_ylabel("marked bands:\n" + w["bands"], fontsize=10)
        for a, x, name, share in zip(ax[1:], weighted_squares(before, frame, after, k), ("R²", "S²"), w["peak_shares"]):
            x = np.sqrt(x)
            a.imshow(x, cmap="Blues", vmin=0, vmax=np.quantile(x[x > 0], 0.99) if x.any() else 1)
            a.set_title(f"{band_label(first + k, wavelengths[k])}: weight × {name}, outline {100 * share:.0f} %", fontsize=10)
    for a in axes.flat:
        a.set(xticks=[], yticks=[])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4: all sequences
# ---------------------------------------------------------------------------


def measure(job):
    seq, a, background, out = job
    cv2.setNumThreads(1)
    frames = frames_of(seq)
    info = parse_name(seq.name)
    key = dict(scene=info.dataset_name, lighting="lit" if info.lighting_enabled else "unlit", motion=f"{info.trans_type}-{info.trans_axis}")
    first, last = a.bands
    sc = scales(Cfg.sigma0, last + 1)[first:]
    motion = [dict(sequence=seq.name, **key, **m) for m in measure_motion(frames, a.strides)]
    table, marked = [], []
    for start in range(0, len(frames) - Cfg.window + 1, Cfg.window):
        shares = outline_shares(frames[start : start + Cfg.window], background, a.outline_width, sc)
        above = (shares > a.limit / 100).any(axis=2)
        for k in range(last - first + 1):
            table.append(dict(sequence=seq.name, **key, start_frame=start, band=first + k, max_share_r2=shares[:, k, 0].max(),
                              max_share_s2=shares[:, k, 1].max(), frames_above_limit=int(above[:, k].sum())))
        if above.any():
            t, k, _ = np.unravel_index(shares.argmax(), shares.shape)
            marked.append(dict(key, start_frame=start, bands=" ".join(str(first + b) for b in np.flatnonzero(above.any(axis=0))),
                               frames_above_limit=int(above.any(axis=1).sum()), frame=int(start + t), share=shares.max(), exclude="", reason="",
                               peak=(t, k), peak_shares=shares[t, k]))
    if marked:
        draw_marked(marked, frames, background, a.outline_width, sc, first, out / "outline_images" / f"{seq.name}.png")
    return motion, table, [{c: v for c, v in m.items() if not c.startswith("peak")} for m in marked]


def filled_in(path):
    return path.exists() and pd.read_csv(path, sep=None, engine="python", dtype=str, encoding="utf-8-sig", encoding_errors="replace").exclude.notna().any()


def run(a):
    out = Path(a.output_dir)
    if filled_in(out / "outline_marked.csv"):
        raise SystemExit(f"{out / 'outline_marked.csv'} is already filled in; use another --output-dir (nothing was changed)")
    seqs = [p for p in load_sequences(Path(a.input_dir)) if re.search(a.match, p.name)]
    if not seqs:
        raise SystemExit("no sequences found")
    (out / "outline_images").mkdir(parents=True, exist_ok=True)
    background = [tuple(map(int, c.split(","))) for c in a.background]
    motion, table, marked = [], [], []
    with mp.Pool(min(a.workers or os.cpu_count() or 1, len(seqs))) as pool:
        for i, (m, t, w) in enumerate(pool.imap(measure, [(p, a, background, out) for p in seqs]), 1):
            motion += m
            table += t
            marked += w
            print(f"[{i}/{len(seqs)}] {seqs[i - 1].name}", flush=True)
    motion, table = pd.DataFrame(motion), pd.DataFrame(table)
    marked = pd.DataFrame(marked, columns=["scene", "lighting", "motion", "start_frame", "bands", "frames_above_limit", "frame", "share", "exclude", "reason"])
    motion.to_csv(out / "image_motion.csv", index=False, float_format="%.4f")
    table.to_csv(out / "outline_share.csv", index=False, float_format="%.4f")
    marked.to_csv(out / "outline_marked.csv", index=False, float_format="%.2f", encoding="utf-8-sig")
    print("\nImage motion in px per frame (90 % quantile)")
    print(motion.pivot_table(index=["scene", "lighting", "stride"], columns="motion", values="p90_px").round(2).to_string())
    print(f"\nMarked: {len(marked)} of {table.groupby(['sequence', 'start_frame']).ngroups} windows, "
          f"{(table.frames_above_limit > 0).sum()} of {len(table)} windows x bands")
    for name in table.groupby("sequence").filter(lambda x: (x.max_share_r2 + x.max_share_s2).max() == 0).sequence.unique():
        print(f"no outline found in {name}: check --background")
    print("written to", out)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input-dir", required=True)
    ap.add_argument("-o", "--output-dir", default="pilot_report")
    ap.add_argument("--background", nargs="+", required=True, metavar="R,G,B", help="background colours of the renders")
    ap.add_argument("--match", default="", metavar="REGEX", help="only sequences whose name matches this regular expression")
    ap.add_argument("--strides", type=int, nargs="+", default=[1, 2, 4], help="steps between two frames for the motion (default: 1 2 4)")
    ap.add_argument("--bands", type=int, nargs=2, default=[1, 11], metavar=("FIRST", "LAST"), help="bands to check (default: 1 11)")
    ap.add_argument("--limit", type=float, default=50, metavar="PERCENT", help="share of the outline above which a band is marked (default: 50)")
    ap.add_argument("--outline-width", type=int, default=3, metavar="PX", help="px on each side of the outline that count as outline")
    ap.add_argument("--workers", type=int, default=0, help="sequences measured in parallel (0 = all CPU cores)")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
