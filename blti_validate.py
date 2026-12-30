#!/usr/bin/env python3
"""
blti_validate.py - validation of BLTI on generated turntable images with added flicker of known type and amplitude.

Two images: the cylinder fills the whole image, or covers 20 % of it on a uniform background.
One run answers three questions for bands 1 to 11
  1. Does BLTI rise with the flicker?            mean over the repeats, at the slowest speed
  2. Which difference is distinguishable?        spread over the repeats (only the random flicker maps change)
  3. Up to which speed does BLTI see flicker?    the same at faster speeds

Output
  -o        blti_validate_result.csv  theta of every generated image sequence
            trend.csv                 mean theta over the repeats per image, speed, band, flicker type and amplitude; value of the flicker alone (theory)
            trend_0.2px.png           1. all bands at the slowest speed
            noise_floor.csv           2. smallest distinguishable relative difference per image, speed and band
            trend_band[1-11].png      3. all speeds in one band
            smallest_amplitude.csv, smallest_amplitude.png
                                      3. smallest flicker amplitude that raises theta by more than the noise floor

    python blti_validate.py -o [directory] [--workers N]
"""

import argparse
import math
import multiprocessing as mp
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import blti

N = 512
FRAMES = 100
COVER = {"full": 1.0, "object": 0.2}
BACKGROUND = 86 / 255
SPEEDS = (0.2, 0.4, 0.8, 1.6, 3.2)
AMPLITUDES = (0.05, 0.1, 0.2, 0.5, 1.0)
PERIODS = {"random": None, "period 2": 2, "period 4": 4, "period 8": 8, "period 16": 16}
REPEATS = 50
SEED = 2027

BANDS = range(1, 12)
SC = blti.scales(0.5, 12)
WL = blti.band_wavelengths(SC)

MEAN = 0.5
CONTRAST = 0.12
RADIUS = 0.6
WAVES = 900
WAVELENGTHS = np.geomspace(WL[0], 2 * WL[-1], WAVES)
SHARES = np.array([np.interp(np.log(WAVELENGTHS), np.log(WL[BANDS[0]:]), row) for row in np.eye(len(BANDS))])
ROUNDS = 300
TOLERANCE = 0.01

COLORS = ("#257de0", "#f47230", "#00b894", "#d28e05", "#d2508c")
LINES = ("-", ":")
THEORY = "#222222"
BLUES = ("#86b6ef", "#5598e7", "#2a78d6", "#184f95", "#0a2547")
SHADES = ("#0d366b", "#1c5cab", "#3987e5", "#86b6ef", "#cde2fb")


# ---------------------------------------------------------------------------
# Generated images: turning cylinder + amplitude * flicker map
# ---------------------------------------------------------------------------


def side_of(image):
    return round(N * math.sqrt(COVER[image]))


def make_waves(rng):
    direction = rng.normal(size=(3, WAVES))
    k = 2 * np.pi / WAVELENGTHS * direction / np.linalg.norm(direction, axis=0)
    return k, rng.uniform(0, 2 * np.pi, WAVES)


def draw_cylinder(waves, side, turn, gain=1.0):
    (kx, ky, kz), phase = waves
    x = np.arange(side) - (side - 1) / 2
    z = np.sqrt((RADIUS * side) ** 2 - x**2)
    u, v = x * math.cos(turn) - z * math.sin(turn), x * math.sin(turn) + z * math.cos(turn)
    rows = gain * np.exp(1j * (np.outer(x, ky) + phase))
    return (rows @ np.exp(1j * (np.outer(kx, u) + np.outer(kz, v)))).real.astype(np.float32)


def object_area(texture):
    side = texture.shape[0]
    margin = (N - side) // 2
    return np.s_[margin:margin + side, margin:margin + side]


def place(texture, background):
    image = np.full((N, N), background, np.float32)
    image[object_area(texture)] = texture
    return image


def split_into_bands(texture):
    area = object_area(texture)
    return np.array([b[area] for b in blti.compute_bands(place(texture, 0), SC[BANDS[0]:])])


def band_variation(texture):
    return np.sqrt(np.mean(np.square(split_into_bands(texture)), axis=(1, 2)))


def make_base(image, speed):
    side = side_of(image)
    waves = make_waves(np.random.default_rng([SEED, 0]))
    base = np.array([draw_cylinder(waves, side, speed / (RADIUS * side) * t) for t in range(FRAMES)])
    return base / np.std(base)


def make_flicker_map(side, variation, rng):
    waves = make_waves(rng)
    parts = [draw_cylinder(waves, side, 0, share) for share in SHARES]
    bands = np.array([split_into_bands(p) for p in parts]).transpose(1, 0, 2, 3).reshape(len(BANDS), len(parts), -1)
    power = bands @ bands.transpose(0, 2, 1) / bands.shape[2]
    gain = np.ones(len(parts))
    for _ in range(ROUNDS):
        ratio = variation / np.sqrt(np.einsum("i,kij,j->k", gain, power, gain))
        gain *= ratio
    if np.abs(ratio - 1).max() > TOLERANCE:
        return make_flicker_map(side, variation, rng)
    return np.tensordot(gain.astype(np.float32), parts, 1)


def flicker_at(maps, kind, t):
    if PERIODS[kind] is None:
        return maps[t]
    phase = 2 * math.pi * t / PERIODS[kind]
    return maps[0] * math.cos(phase) + maps[1] * math.sin(phase)


def make_image(texture):
    return np.clip(np.rint(255 * place(MEAN + CONTRAST * texture, BACKGROUND)), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Theta of one sequence, all sequences of one repeat
# ---------------------------------------------------------------------------


def compute_theta(images):
    out = []
    before = current = w = None
    for image in images:
        image = np.float32(image / 255.0)
        bands = blti.compute_bands(image, SC[BANDS[0]:])
        if before is not None:
            R = [c - 0.5 * (p + n) for p, c, n in zip(before, current, bands)]
            S = [0.5 * (n - p) for p, n in zip(before, bands)]
            out.append([blti.weighted_rms(w, r) / max(blti.weighted_rms(w, s), blti.BLTI_EPS) for r, s in zip(R, S)])
        w = blti.edge_weights(image)
        before, current = current, bands
    return np.mean(out, axis=0)


def rows_of(theta, **case):
    return [dict(**case, band=k, theta=x) for k, x in zip(BANDS, theta)]


def run_without_flicker(job):
    image, speed = job
    return rows_of(compute_theta(map(make_image, make_base(image, speed))), image=image, speed=speed, flicker_type="none", amplitude=0.0, repeat=0)


def run_repeat(job):
    image, speed, repeat = job
    base = make_base(image, speed)
    variation = np.sqrt(np.mean([band_variation(b) ** 2 for b in base], axis=0))
    rng = np.random.default_rng([SEED, 1 + repeat])
    maps = [make_flicker_map(side_of(image), variation, rng) for _ in range(FRAMES)]
    rows = []
    for kind in PERIODS:
        flicker = [flicker_at(maps, kind, t) for t in range(FRAMES)]
        for a in AMPLITUDES:
            theta = compute_theta(make_image(b + a * f) for b, f in zip(base, flicker))
            rows += rows_of(theta, image=image, speed=speed, flicker_type=kind, amplitude=a, repeat=repeat)
    return rows


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def flicker_only(kind):
    period = PERIODS[kind]
    return math.sqrt(3) if period is None else math.inf if period == 2 else math.tan(math.pi / period)


def summarize(result):
    case = ["image", "speed", "band", "flicker_type", "amplitude"]
    trend = result[result.flicker_type != "none"].groupby(case).theta.agg(["mean", "std"]).reset_index()
    still = result[result.flicker_type == "none"].set_index(case[:3]).theta
    trend.insert(5, "without_flicker", still.loc[pd.MultiIndex.from_frame(trend[case[:3]])].values)
    trend["flicker_only"] = trend.flicker_type.map(flicker_only)
    return trend


def noise_floor(trend):
    spread = 2 * math.sqrt(2) * trend["std"] / trend["mean"]
    return spread.groupby([trend.image, trend.speed, trend.band]).max().rename("noise_floor").reset_index()


def smallest_amplitude(trend, floor):
    T = trend.merge(floor, on=["image", "speed", "band"])
    T["seen"] = T["mean"] / T.without_flicker - 1 > T.noise_floor
    rows = []
    for (image, kind, speed, band), g in T.sort_values("amplitude").groupby(["image", "flicker_type", "speed", "band"]):
        seen = g.seen.values[::-1].cumprod()[::-1].astype(bool)
        a = g.amplitude.values[seen][0] if seen.any() else math.nan
        rows.append(dict(image=image, flicker_type=kind, speed=speed, band=band, smallest_amplitude=a))
    table = pd.DataFrame(rows).pivot(index=["image", "flicker_type", "speed"], columns="band", values="smallest_amplitude")
    return table.reindex(pd.MultiIndex.from_product([COVER, PERIODS, SPEEDS], names=table.index.names))


def plot_panels(trend, panels, lines, title, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    columns = 4 if len(panels) > 5 else 3
    fig, axes = plt.subplots(math.ceil((len(panels) + 1) / columns), columns, figsize=(12, 9 if columns == 4 else 8), sharey=True)
    x = np.arange(len(AMPLITUDES) + 1)
    for ax, (name, panel) in zip(axes.flat, panels.items()):
        for line, color in lines.values():
            for image, style in zip(COVER, LINES):
                g = trend[(trend[[*panel, *line]] == pd.Series({**panel, **line})).all(axis=1) & (trend.image == image)].sort_values("amplitude")
                ax.plot(x, [g.without_flicker.iloc[0], *g["mean"]], style, color=color, lw=2)
                if math.isfinite(g.flicker_only.iloc[0]):
                    ax.plot([x[-1] + 0.15, x[-1] + 0.6], [g.flicker_only.iloc[0]] * 2, color=THEORY, lw=2)
        ax.set_title(name, fontsize=12)
        ax.set_yscale("log")
        ax.set_ylim(0.02, 600)
        ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        ax.minorticks_off()
        ax.set_xticks(x, ["0", *(f"{a:g}" for a in AMPLITUDES)])
        ax.tick_params(labelsize=10)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Φ", fontsize=12)
    handles = [Line2D([], [], color=color, lw=2, label=label) for label, (_, color) in lines.items()]
    handles += [Line2D([], [], color="#555555", ls=style, lw=2, label=f"cylinder {100 * COVER[image]:.0f} % of the image") for image, style in zip(COVER, LINES)]
    handles += [Line2D([], [], color=THEORY, lw=2, label="flicker only (theory)")]
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(handles=handles, loc="center", frameon=False, fontsize=11)
    fig.suptitle(title, fontsize=13)
    fig.supxlabel("Relative flicker amplitude", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_trends(trend, folder):
    bands = {f"Band {band} ({WL[band]:.0f} px)": dict(band=band) for band in BANDS}
    kinds = {kind: (dict(flicker_type=kind), color) for kind, color in zip(PERIODS, COLORS)}
    slowest = min(SPEEDS)
    plot_panels(trend[trend.speed == slowest], bands, kinds, f"Motion {slowest:g} px per frame", folder / f"trend_{slowest:g}px.png")
    kinds = {kind: dict(flicker_type=kind) for kind in PERIODS}
    speeds = {f"{speed:g} px per frame": (dict(speed=speed), color) for speed, color in zip(SPEEDS, BLUES)}
    for title, band in bands.items():
        plot_panels(trend[trend.band == band["band"]], kinds, speeds, title, folder / f"trend_band{band['band']}.png")


def plot_smallest_amplitude(table, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    fig, axes = plt.subplots(len(PERIODS), len(COVER), figsize=(12, 9), sharex=True, sharey=True, squeeze=False)
    levels = table.values.reshape(len(COVER), len(PERIODS), len(SPEEDS), len(BANDS))
    cmap = ListedColormap(SHADES)
    cmap.set_bad("#f0efec")
    for row, kind in enumerate(PERIODS):
        for col, image in enumerate(COVER):
            ax, values = axes[row, col], levels[col, row]
            level = np.where(np.isfinite(values), np.searchsorted(AMPLITUDES, np.nan_to_num(values)), np.nan)
            ax.pcolormesh(level, cmap=cmap, vmin=-0.5, vmax=len(AMPLITUDES) - 0.5, edgecolors="white", linewidth=2)
            for (i, j), a in np.ndenumerate(values):
                color = "white" if level[i, j] < 3 else "#333333"
                ax.text(j + 0.5, i + 0.5, f"{a:g}" if np.isfinite(a) else "–", ha="center", va="center", fontsize=8, color=color)
            ax.set_yticks(np.arange(len(SPEEDS)) + 0.5, [f"{s:g}" for s in SPEEDS])
            ax.set_xticks(np.arange(len(BANDS)) + 0.5, BANDS)
            ax.set_title(f"{kind}, cylinder {100 * COVER[image]:.0f} % of the image", fontsize=10, loc="left")
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)
    fig.suptitle("Smallest relative flicker amplitude that raises Φ above the noise floor (–: none)", fontsize=11)
    fig.supxlabel("Band")
    fig.supylabel("Motion (px per frame)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=0, help="parallel processes (0 = all CPU cores)")
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)

    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cases = [(image, speed) for image in COVER for speed in SPEEDS]
    jobs = [(*case, repeat) for repeat in range(REPEATS) for case in cases]
    rows = []
    with mp.get_context("spawn").Pool(a.workers or os.cpu_count(), initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        for r in pool.imap(run_without_flicker, cases):
            rows += r
        for i, r in enumerate(pool.imap_unordered(run_repeat, jobs), 1):
            rows += r
            print(f"{i}/{len(jobs)}", flush=True)

    result = pd.DataFrame(rows).sort_values(["image", "speed", "flicker_type", "amplitude", "repeat", "band"])
    result.to_csv(a.output_dir / "blti_validate_result.csv", index=False, float_format="%.6g")
    trend = summarize(result)
    trend.to_csv(a.output_dir / "trend.csv", index=False, float_format="%.6g")
    floor = noise_floor(trend)
    floor.to_csv(a.output_dir / "noise_floor.csv", index=False, float_format="%.6g")
    table = smallest_amplitude(trend, floor)
    table.to_csv(a.output_dir / "smallest_amplitude.csv", na_rep="none")
    plot_trends(trend, a.output_dir)
    plot_smallest_amplitude(table, a.output_dir / "smallest_amplitude.png")

    print("\nNoise floor in % per image, speed and band")
    print((100 * floor.pivot(index=["image", "speed"], columns="band", values="noise_floor")).round(2).to_string())
    print("\nSmallest relative flicker amplitude that raises theta by more than the noise floor")
    print(table.to_string(na_rep="none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
