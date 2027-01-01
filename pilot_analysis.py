#!/usr/bin/env python3
"""
pilot_analysis.py - measures the image motion of rendered sequences and marks the windows that are dominated by the cut edge of the volume data.

Cut edge: where an edge of the volume box (the data end there) meets the background. The position of the box is computed from the camera and the
pose, so the outline of the object itself (head, shoulders) does not count. Cut lines that run across a face of the box are not found.

Input
  -i             folder with sequence folders; every scene, lighting and motion found there is used
  --background   background colours of the renders
  --strides      steps between two frames for which the motion is measured
  --bands        first and last band
  --limit        a band of a window is marked if the cut edge has more than this percentage of the weighted R² or S² in any frame
  --few-frames   a band with at most this many frames above the limit stays unmarked if they change its mean Φ by less than --noise-floor
  --noise-floor  in percent: one number for all bands, band=number for single bands (as in analyze_main.py)
Output
  -o             image_motion.csv      motion on the image structures in px per frame, per sequence and stride: median and 90 % quantile
                 cut_edge_share.csv    per window and band: largest share of the cut edge in the weighted R² and S², number of frames above the limit,
                                       change of the mean Φ (in %) caused by these frames, marked or not, mean Φ with and without the cut edge
                 cut_edge_frames.csv   the marked windows frame by frame: Φ and the two shares
                 cut_edge_marked.csv   the marked windows with their bands and the frame with the largest share;
                                       exclude (yes or no) and reason are filled in by hand
                 cut_edge_images       one image per sequence with marked windows: the cut edge and the weighted R² and S² in that frame

    python pilot_analysis.py -i [sequence directory] -o [directory] --background "0,0,255" "77,77,204" --noise-floor 1 10=4 11=7
    python pilot_analysis.py -i [sequence directory] -o [directory] --background "0,0,255" "77,77,204" --noise-floor 1 --match "lin-[nl]-15-"     # only some of the sequences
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

from analyze_main import read_noise_floor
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
# 2: where the volume box ends in the image (camera and poses as in the renderer and temporal.gsc)
# ---------------------------------------------------------------------------

EYE_Z, FIELD_OF_VIEW, NEAR = 2.0, 45.0, 0.11
TURN, SHIFT_START, SHIFT = 0.36, 0.5, -0.001  # per frame: degrees, and box lengths along x or y
CORNERS = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.abs(CORNERS[i] - CORNERS[j]).sum() == 1]
AXES = {"x": (1, 0, 0), "y": (0, 1, 0), "diag": (3**-0.5, 3**-0.5, 3**-0.5)}


def rotation(axis, degrees):
    x, y, z = AXES[axis]
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    cross = np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])  # the renderer turns clockwise
    return c * np.eye(3) + (1 - c) * np.outer((x, y, z), (x, y, z)) + s * cross


ML_START = [[0.84378463, -0.535941601, 0.0281707458], [0.262970418, 0.458637923, 0.848821521], [-0.467838824, -0.708814919, 0.527927518]]
# scene: projection, rotation at the start, distance moved towards the camera; the cut edge is checked only for these scenes (not for the vessels)
BOXES = {
    "Head1": ("parallel", rotation("y", 180) @ rotation("x", -90), 0),
    "Head2": ("parallel", rotation("y", -90) @ rotation("x", -90), 0),
    "ML1": ("perspective", ML_START, 0),
    "ML2": ("perspective", ML_START, 0),
    "Tree1": ("perspective", [[-0.202214763, 0.978688002, -0.0357658304], [-0.202166244, -0.00598103832, 0.979332626], [0.958247483, 0.205267921, 0.199067056]], 1.5),
    "Tree2": ("perspective", [[-0.969087362, 0.246711731, 0.00148320443], [-0.012833355, -0.0564099029, 0.998324871], [0.246383488, 0.96744591, 0.0578331985]], 0.8),
}


def box_edges(scene, motion, frame, size):
    projection, start, towards_camera = BOXES[scene]
    kind, axis = motion.split("-")
    turn = rotation(axis, TURN * frame) if kind == "rot" else np.eye(3)
    corners = CORNERS @ (turn @ np.array(start)).T + (0, 0, towards_camera)
    if kind == "trans":
        corners[:, "xy".index(axis)] += SHIFT_START + SHIFT * frame
    distance = EYE_Z - corners[:, 2]
    lines, cut = [], []
    for i, j in EDGES:  # the renderer cuts the box in front of the camera and closes it with a new face
        ends = [corners[c] for c in (i, j) if distance[c] >= NEAR]
        if len(ends) == 1:
            ends.append(corners[i] + (corners[j] - corners[i]) * (distance[i] - NEAR) / (distance[i] - distance[j]))
            cut.append(ends[1])
        if ends:
            lines.append(ends)
    if cut:
        cut = np.array(cut)
        x, y = (cut - cut.mean(axis=0))[:, :2].T
        cut = cut[np.argsort(np.arctan2(y, x))]
        lines += list(zip(cut, np.roll(cut, -1, axis=0)))
    lines = np.array(lines)
    xy = lines[..., :2] * 2
    if projection == "perspective":
        xy = lines[..., :2] / (EYE_Z - lines[..., 2:]) / np.tan(np.radians(FIELD_OF_VIEW / 2))
    return np.stack([1 + xy[..., 0], 1 - xy[..., 1]], axis=-1) * size / 2


def box_edge_pixels(scene, motion, frame, size, width):
    image = np.zeros((size, size), np.uint8)
    for start, end in np.round((box_edges(scene, motion, frame, size) - 0.5) * 16).astype(int).tolist():
        cv2.line(image, start, end, 1, 1, cv2.LINE_8, 4)  # coordinates in 1/16 px
    return cv2.dilate(image, np.ones((2 * width + 1, 2 * width + 1), np.uint8)) > 0


def outline_pixels(rgb, colors, width):
    square = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    background = np.any([np.all(rgb == c, axis=-1) for c in colors], axis=0).astype(np.uint8)
    areas = cv2.connectedComponents(background, connectivity=4)[1]
    inside = cv2.erode(background, square, borderValue=0) > 0
    background = np.isin(areas, np.unique(areas[inside])).astype(np.uint8)
    return (cv2.dilate(background, square) & cv2.dilate(1 - background, square)) > 0


def cut_edge_pixels(rgb, colors, scene, motion, frame, width):
    return box_edge_pixels(scene, motion, frame, len(rgb), width) & outline_pixels(rgb, colors, width)


# ---------------------------------------------------------------------------
# 3: share of the cut edge in the weighted R² and S²
# ---------------------------------------------------------------------------


def read_frame(path, sc):
    rgb = load_rgb_image(path)
    grey = luminance(rgb / 255.0)
    w = edge_weights(grey)
    if w.sum() < BLTI_EPS:
        w = np.ones_like(w)
    return compute_bands(grey, sc), w, rgb


def weighted_squares(before, frame, after, k):
    w = frame[1]
    R = frame[0][k] - 0.5 * (before[0][k] + after[0][k])
    S = 0.5 * (after[0][k] - before[0][k])
    return w * R**2, w * S**2


def cut_edge_shares(paths, start, colors, scene, motion, width, sc):
    n = len(sc) - 1
    shares, phi, phi_rest = np.zeros((Cfg.window, n, 2)), np.full((Cfg.window, n), np.nan), np.full((Cfg.window, n), np.nan)
    before, frame = (read_frame(paths[start + t], sc) for t in (0, 1))
    for t in range(1, Cfg.window - 1):
        after = read_frame(paths[start + t + 1], sc)
        edge = cut_edge_pixels(frame[2], colors, scene, motion, start + t, width)
        weight, weight_rest = frame[1].sum(), frame[1][~edge].sum()
        for k in range(n):
            squares = weighted_squares(before, frame, after, k)
            total, on_edge = [x.sum() for x in squares], [x[edge].sum() for x in squares]
            shares[t, k] = [e / s if s > 0 else 0 for e, s in zip(on_edge, total)]
            phi[t, k] = np.sqrt(total[0] / weight) / max(np.sqrt(total[1] / weight), BLTI_EPS)
            if weight_rest > BLTI_EPS:  # Φ with weight 0 on the cut edge
                R, S = (np.sqrt(max(s - e, 0) / weight_rest) for e, s in zip(on_edge, total))
                phi_rest[t, k] = R / max(S, BLTI_EPS)
        before, frame = frame, after
    return shares, phi, phi_rest


def change_of_mean(phi, above):
    rest = phi[~above & np.isfinite(phi)]
    return 100 * (np.nanmean(phi) / rest.mean() - 1) if len(rest) and rest.mean() > 0 else np.nan


# ---------------------------------------------------------------------------
# 4: images for the decision by hand
# ---------------------------------------------------------------------------


def band_label(k, wavelength):
    return f"Band {k} ({wavelength:.1f} px)" if wavelength < 10 else f"Band {k} ({wavelength:.0f} px)"


def draw_marked(windows, frames, colors, width, sc, first, path):
    wavelengths = band_wavelengths(sc)
    fig, axes = plt.subplots(len(windows), 3, figsize=(10.5, 3.75 * len(windows)), squeeze=False)
    for ax, w in zip(axes, windows):
        t, k = w["start_frame"] + w["peak"][0], w["peak"][1]
        before, frame, after = (read_frame(frames[i], sc) for i in (t - 1, t, t + 1))
        picture = load_rgb_image(frames[t]).astype(np.uint8)
        picture[cut_edge_pixels(frame[2], colors, w["scene"], w["motion"], t, width)] = (225, 30, 30)
        ax[0].imshow(picture)
        ax[0].set_title(f"Window {w['start_frame']}, frame {t}", fontsize=10)
        ax[0].set_ylabel("marked bands:\n" + w["bands"], fontsize=10)
        for a, x, name, share in zip(ax[1:], weighted_squares(before, frame, after, k), ("R²", "S²"), w["peak_shares"]):
            x = np.sqrt(x)
            a.imshow(x, cmap="Blues", vmin=0, vmax=np.quantile(x[x > 0], 0.99) if x.any() else 1)
            a.set_title(f"{band_label(first + k, wavelengths[k])}: weight × {name}, cut edge {100 * share:.0f} %", fontsize=10)
    for a in axes.flat:
        a.set(xticks=[], yticks=[])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5: all sequences
# ---------------------------------------------------------------------------


def measure(job):
    seq, a, colors, floor, out = job
    cv2.setNumThreads(1)
    frames = frames_of(seq)
    info = parse_name(seq.name)
    key = dict(scene=info.dataset_name, lighting="lit" if info.lighting_enabled else "unlit", motion=f"{info.trans_type}-{info.trans_axis}")
    first, last = a.bands
    sc = scales(Cfg.sigma0, last + 1)[first:]
    motion = [dict(sequence=seq.name, **key, **m) for m in measure_motion(frames, a.strides)]
    table, by_frame, marked = [], [], []
    if key["scene"] not in BOXES:
        return motion, table, by_frame, marked
    for start in range(0, len(frames) - Cfg.window + 1, Cfg.window):
        shares, phi, phi_rest = cut_edge_shares(frames, start, colors, key["scene"], key["motion"], a.edge_width, sc)
        above = (shares > a.limit / 100).any(axis=2)
        count = above.sum(axis=0)
        change = np.array([change_of_mean(phi[:, k], above[:, k]) for k in range(len(count))])
        no_effect = (count <= a.few_frames) & (np.abs(change) < [100 * floor[first + k] for k in range(len(count))])
        mark = (count > 0) & ~no_effect
        for k in range(len(count)):
            table.append(dict(sequence=seq.name, **key, start_frame=start, band=first + k, max_share_r2=shares[:, k, 0].max(),
                              max_share_s2=shares[:, k, 1].max(), frames_above_limit=int(count[k]), change_of_mean_pct=change[k],
                              marked="yes" if mark[k] else "no", phi=np.nanmean(phi[:, k]),
                              phi_without_cut_edge=phi_rest[1:-1, k].mean()))
        if mark.any():
            t, k, _ = np.unravel_index((shares * mark[:, None]).argmax(), shares.shape)
            marked.append(dict(key, start_frame=start, bands=" ".join(str(first + b) for b in np.flatnonzero(mark)),
                               frames_above_limit=int(above[:, mark].any(axis=1).sum()), frame=int(start + t), share=shares[t, k].max(), exclude="", reason="",
                               peak=(t, k), peak_shares=shares[t, k]))
            by_frame += [dict(key, start_frame=start, frame=start + i, band=first + b, phi=phi[i, b], share_r2=shares[i, b, 0], share_s2=shares[i, b, 1])
                         for i in range(1, Cfg.window - 1) for b in range(last - first + 1)]
    if marked:
        draw_marked(marked, frames, colors, a.edge_width, sc, first, out / "cut_edge_images" / f"{seq.name}.png")
    return motion, table, by_frame, [{c: v for c, v in m.items() if not c.startswith("peak")} for m in marked]


def filled_in(path):
    return path.exists() and pd.read_csv(path, sep=None, engine="python", dtype=str, encoding="utf-8-sig", encoding_errors="replace").exclude.notna().any()


def run(a):
    out = Path(a.output_dir)
    if filled_in(out / "cut_edge_marked.csv"):
        raise SystemExit(f"{out / 'cut_edge_marked.csv'} is already filled in; use another --output-dir (nothing was changed)")
    seqs = [p for p in load_sequences(Path(a.input_dir)) if re.search(a.match, p.name)]
    if not seqs:
        raise SystemExit("no sequences found")
    colors = [tuple(int(v) for v in c.split(",")) for c in a.background]
    floor = read_noise_floor(a.noise_floor, range(a.bands[0], a.bands[1] + 1))
    (out / "cut_edge_images").mkdir(parents=True, exist_ok=True)
    motion, table, by_frame, marked = [], [], [], []
    with mp.Pool(min(a.workers or os.cpu_count() or 1, len(seqs))) as pool:
        for i, (m, t, f, w) in enumerate(pool.imap(measure, [(p, a, colors, floor, out) for p in seqs]), 1):
            motion += m
            table += t
            by_frame += f
            marked += w
            print(f"[{i}/{len(seqs)}] {seqs[i - 1].name}", flush=True)
    motion, table = pd.DataFrame(motion), pd.DataFrame(table)
    marked = pd.DataFrame(marked, columns=["scene", "lighting", "motion", "start_frame", "bands", "frames_above_limit", "frame", "share", "exclude", "reason"])
    motion.to_csv(out / "image_motion.csv", index=False, float_format="%.4f")
    table.to_csv(out / "cut_edge_share.csv", index=False, float_format="%.4f")
    pd.DataFrame(by_frame).to_csv(out / "cut_edge_frames.csv", index=False, float_format="%.5f")
    marked.to_csv(out / "cut_edge_marked.csv", index=False, float_format="%.2f", encoding="utf-8-sig")
    print("\nImage motion in px per frame (90 % quantile)")
    print(motion.pivot_table(index=["scene", "lighting", "stride"], columns="motion", values="p90_px").round(2).to_string())
    if len(table):
        print(f"\nMarked: {len(marked)} of {table.groupby(['sequence', 'start_frame']).ngroups} windows, "
              f"{(table.marked == 'yes').sum()} of {len(table)} windows x bands; "
              f"above the limit in few frames without effect: {((table.frames_above_limit > 0) & (table.marked == 'no')).sum()}")
    print("cut edge not checked for:", ", ".join(sorted(set(motion.scene) - set(BOXES))) or "-")
    print("written to", out)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input-dir", required=True)
    ap.add_argument("-o", "--output-dir", default="pilot_report")
    ap.add_argument("--background", nargs="+", required=True, metavar="R,G,B", help="background colours")
    ap.add_argument("--match", default="", metavar="REGEX", help="only sequences whose name matches this regular expression")
    ap.add_argument("--strides", type=int, nargs="+", default=[1, 2, 4], help="steps between two frames for the motion (default: 1 2 4)")
    ap.add_argument("--bands", type=int, nargs=2, default=[1, 11], metavar=("FIRST", "LAST"), help="bands to check (default: 1 11)")
    ap.add_argument("--limit", type=float, default=50, metavar="PERCENT", help="share of the cut edge above which a band is marked (default: 50)")
    ap.add_argument("--few-frames", type=int, default=10, metavar="N", help="largest number of frames that counts as few (default: 10)")
    ap.add_argument("--noise-floor", nargs="+", required=True, metavar="PERCENT", help="one number, band=number, or both")
    ap.add_argument("--edge-width", type=int, default=3, metavar="PX", help="px on each side of the cut edge that count as cut edge")
    ap.add_argument("--workers", type=int, default=0, help="sequences measured in parallel (0 = all CPU cores)")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
