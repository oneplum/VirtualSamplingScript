#!/usr/bin/env python3
"""
blti_validate.py - validation of BLTI on generated turntable images with added flicker of known type and amplitude.

A textured cylinder turns about its vertical axis; it covers the whole image, or a part of it on a uniform background.
All speeds use the same texture and, within one repeat, the same flicker maps. The flicker amplitude is relative to the
variation of the cylinder over one full turn.
One run answers three questions for bands 1 to 11
  1. Does BLTI rise with the flicker?            mean over the repeats, at every speed
  2. Which difference is distinguishable?        spread over the repeats (only the random flicker maps change)
  3. Up to which speed does BLTI see flicker?    smallest amplitude above that difference

Output
  -o        blti_validate_result.csv  theta of every generated image sequence; sequences found here are not computed again
            settings.json             cover and constants of this script; a folder is only continued with the same values
            trend.csv                 mean theta over the repeats per speed, band, flicker type and amplitude; value of the flicker alone (theory)
            1. trend_[speed]px.png       theta over the flicker amplitude, one figure per speed
            2. noise_floor.csv, .png     smallest distinguishable relative difference per speed and band
            3. trend_band[band].png      theta over the flicker amplitude, one figure per band with all speeds
               smallest_amplitude.csv, .png
                                         smallest flicker amplitude that raises theta by more than the noise floor
            Tables and figures show the chosen speeds, flicker types, amplitudes and repeats.

    python blti_validate.py -o [directory]                         everything (default values)
    python blti_validate.py -o [directory] --speeds 0.2 0.4 25.6   only these speeds; only the missing sequences are computed
    python blti_validate.py -o [directory] --flicker-types random 2 2+8 2:3+8:1
    python blti_validate.py -o [new directory] --cover 100         cylinder without background
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import blti

N = 512
FRAMES = 100
COVER = 20
BACKGROUND = 86 / 255
SPEEDS = (0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8)
AMPLITUDES = (0.05, 0.1, 0.2, 0.5, 1.0)
FLICKER_TYPES = ("random", "2", "4", "8", "16")
REPEATS = 50
CASE = ["speed", "flicker_type", "amplitude", "repeat"]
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

COLORS = ("#257de0", "#f47230", "#00b894", "#d28e05", "#d2508c", "#4a3aa7", "#e34948", "#008300")
Y_MAX = 2.05
SHADES = ("#0d366b", "#1c5cab", "#3987e5", "#86b6ef", "#cde2fb")


# ---------------------------------------------------------------------------
# Generated images: turning cylinder + amplitude * flicker map
# ---------------------------------------------------------------------------


def side_of(cover):
    return round(N * math.sqrt(cover / 100))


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


def turn_cylinder(cover, step):
    waves = make_waves(np.random.default_rng([SEED, 0]))
    return np.array([draw_cylinder(waves, side_of(cover), step * t) for t in range(FRAMES)])


def measure_full_turn(cover):
    turn = turn_cylinder(cover, 2 * math.pi / FRAMES)
    std = np.std(turn)
    return std, np.sqrt(np.mean([band_variation(frame / std) ** 2 for frame in turn], axis=0))


def make_base(cover, speed, std):
    return turn_cylinder(cover, speed / (RADIUS * side_of(cover))) / std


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


def waves_of(kind):
    if not re.fullmatch(r"\d+(:\d*\.?\d+)?(\+\d+(:\d*\.?\d+)?)*", kind):
        raise ValueError(kind)
    waves = [(*map(float, part.split(":")), 1.0)[:2] for part in kind.split("+")]
    if min(period for period, _ in waves) < 2 or min(weight for _, weight in waves) == 0:
        raise ValueError(kind)
    total = math.sqrt(sum(weight**2 for _, weight in waves))
    return [(period, weight / total) for period, weight in waves]


def flicker_at(maps, kind, t):
    if kind == "none":
        return 0
    if kind == "random":
        return maps[t]
    flicker = 0
    for i, (period, weight) in enumerate(waves_of(kind)):
        phase = 2 * math.pi * t / period
        flicker = flicker + weight * (maps[2 * i] * math.cos(phase) + maps[2 * i + 1] * math.sin(phase))
    return flicker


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


def list_sequences(a):
    sequences = []
    for repeat in range(a.repeats):
        for speed in a.speeds:
            if repeat == 0:
                sequences.append((speed, "none", 0.0, repeat))
            for kind in a.flicker_types:
                for amplitude in a.amplitudes:
                    sequences.append((speed, kind, amplitude, repeat))
    return pd.DataFrame(sequences, columns=CASE)


def compute_repeat(job):
    cover, repeat, sequences = job
    std, variation = measure_full_turn(cover)
    rng = np.random.default_rng([SEED, 1 + repeat])
    maps = [make_flicker_map(side_of(cover), variation, rng) for _ in range(FRAMES)]
    rows = []
    for speed, group in sequences.groupby("speed"):
        base = make_base(cover, speed, std)
        for kind, a in zip(group.flicker_type, group.amplitude):
            theta = compute_theta(make_image(b + a * flicker_at(maps, kind, t)) for t, b in enumerate(base))
            rows += [(speed, kind, a, repeat, k, x) for k, x in zip(BANDS, theta)]
    return pd.DataFrame(rows, columns=[*CASE, "band", "theta"])


def compute_missing(sequences, cover, path, workers):
    done = pd.read_csv(path, keep_default_na=False, dtype={"flicker_type": str})[CASE].drop_duplicates() if path.exists() else pd.DataFrame(columns=CASE)
    missing = sequences[~pd.MultiIndex.from_frame(sequences).isin(pd.MultiIndex.from_frame(done))]
    jobs = [(cover, repeat, group) for repeat, group in missing.groupby("repeat")]
    print(f"{len(sequences)} sequences, {len(missing)} to compute in {len(jobs)} repeats", flush=True)
    if not jobs:
        return
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with mp.get_context("spawn").Pool(min(workers, len(jobs)), initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        for i, rows in enumerate(pool.imap_unordered(compute_repeat, jobs), 1):
            rows.to_csv(path, mode="a", header=not path.exists(), index=False, float_format="%.6g")
            print(f"{i}/{len(jobs)}", flush=True)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def name_of(kind):
    return kind if kind == "random" else f"period {kind}"


def flicker_only(kind):
    if kind == "random":
        return math.sqrt(3)
    r = sum((weight * (1 - math.cos(2 * math.pi / period))) ** 2 for period, weight in waves_of(kind))
    s = sum((weight * math.sin(2 * math.pi / period)) ** 2 for period, weight in waves_of(kind))
    return math.inf if s < 1e-12 else math.sqrt(r / s)


def summarize(result):
    case = ["speed", "band", "flicker_type", "amplitude"]
    trend = result[result.flicker_type != "none"].groupby(case).theta.agg(["mean", "std"]).reset_index()
    still = result[result.flicker_type == "none"].set_index(case[:2]).theta
    trend.insert(4, "without_flicker", still.loc[pd.MultiIndex.from_frame(trend[case[:2]])].values)
    trend["flicker_only"] = trend.flicker_type.map(flicker_only)
    return trend


def noise_floor(trend):
    spread = 2 * math.sqrt(2) * trend["std"] / trend["mean"]
    return spread.groupby([trend.speed, trend.band]).max().rename("noise_floor").reset_index()


def smallest_amplitude(trend, floor):
    T = trend.merge(floor, on=["speed", "band"])
    T["seen"] = T["mean"] / T.without_flicker - 1 > T.noise_floor
    rows = []
    for (kind, speed, band), g in T.sort_values("amplitude").groupby(["flicker_type", "speed", "band"]):
        seen = g.seen.values[::-1].cumprod()[::-1].astype(bool)
        a = g.amplitude.values[seen][0] if seen.any() else math.nan
        rows.append(dict(flicker_type=kind, speed=speed, band=band, smallest_amplitude=a))
    return pd.DataFrame(rows).pivot(index=["flicker_type", "speed"], columns="band", values="smallest_amplitude")


def plot_trend(trend, panels, title, a, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows = math.ceil((len(panels) + 1) / 4)
    fig, axes = plt.subplots(rows, 4, figsize=(12, 1.1 + 2.8 * rows), sharey=True, squeeze=False)
    x = np.arange(len(a.amplitudes) + 1)
    for ax, (speed, band, name) in zip(axes.flat, panels):
        largest = []
        for kind, color in zip(a.flicker_types, COLORS):
            g = trend[(trend.speed == speed) & (trend.band == band) & (trend.flicker_type == kind)].sort_values("amplitude")
            ax.plot(x, [g.without_flicker.iloc[0], *g["mean"]], color=color, lw=2)
            if flicker_only(kind) > Y_MAX:
                largest.append(g["mean"].max())
            else:
                ax.plot([x[-1] + 0.15, x[-1] + 0.6], [flicker_only(kind)] * 2, color="#222222", lw=2)
        if largest:
            ax.text(x[-1] + 0.6, Y_MAX, f"up to {max(largest):.3g}", ha="right", va="bottom", fontsize=10, color="#333333")
        ax.axhline(g.without_flicker.iloc[0], color="#999999", lw=1, ls="--", zorder=0)
        ax.set_title(name, fontsize=12, pad=20)
        ax.set_ylim(0, Y_MAX)
        ax.set_yticks([0, 0.5, 1, 1.5, 2])
        ax.set_xticks(x, ["0", *(f"{x:g}" for x in a.amplitudes)])
        ax.tick_params(labelsize=10)
        ax.grid(axis="y", color="#eeeeee", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Φ", fontsize=12)
    handles = [Line2D([], [], color=color, lw=2, label=name_of(kind) + (" (leaves the axis)" if flicker_only(kind) > Y_MAX else "")) for kind, color in zip(a.flicker_types, COLORS)]
    handles += [Line2D([], [], color="#222222", lw=2, label="flicker only (theory)")]
    handles += [Line2D([], [], color="#999999", lw=1, ls="--", label="no flicker (motion only)")]
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    axes.flat[-1].legend(handles=handles, loc="center", frameon=False, fontsize=11)
    fig.suptitle(f"{title}, cylinder {a.cover} % of the image", fontsize=13)
    fig.supxlabel("Relative flicker amplitude", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_noise_floor(floor, a, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    shades = LinearSegmentedColormap.from_list("", SHADES[3::-1])
    percent = 100 * floor.pivot(index="band", columns="speed", values="noise_floor")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(percent.index, percent.max(axis=1), color="#222222", lw=5, alpha=0.25, label="largest value of the band")
    for i, speed in enumerate(a.speeds):
        ax.plot(percent.index, percent[speed], "-o", color=shades(i / max(len(a.speeds) - 1, 1)), lw=2, ms=5, label=f"{speed:g} px per frame")
    for band, value in percent.max(axis=1).items():
        ax.annotate(f"{value:.1f}", (band, value), (0, 8), textcoords="offset points", ha="center", fontsize=9, color="#333333")
    ax.set_ylim(0, 1.12 * percent.max().max())
    ax.set_xticks(BANDS)
    ax.set_xlabel("Band", fontsize=12)
    ax.set_ylabel("Noise floor (% of Φ)", fontsize=12)
    ax.set_title(f"Smallest distinguishable difference of Φ, cylinder {a.cover} % of the image", fontsize=12, pad=12)
    ax.grid(axis="y", color="#eeeeee", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_smallest_amplitude(table, a, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    fig, axes = plt.subplots(len(a.flicker_types), figsize=(8, 1 + len(a.flicker_types) * (0.7 + 0.23 * len(a.speeds))), sharex=True, sharey=True, squeeze=False)
    steps = len(a.amplitudes)
    cmap = LinearSegmentedColormap.from_list("", SHADES, steps)
    cmap.set_bad("#f0efec")
    for ax, kind in zip(axes.flat, a.flicker_types):
        values = table.loc[kind].values
        level = np.where(np.isfinite(values), np.searchsorted(a.amplitudes, np.nan_to_num(values)), np.nan)
        ax.pcolormesh(level, cmap=cmap, vmin=-0.5, vmax=steps - 0.5, edgecolors="white", linewidth=2)
        for (i, j), v in np.ndenumerate(values):
            color = "white" if level[i, j] < 0.6 * steps else "#333333"
            ax.text(j + 0.5, i + 0.5, f"{v:g}" if np.isfinite(v) else "–", ha="center", va="center", fontsize=8, color=color)
        ax.set_yticks(np.arange(len(a.speeds)) + 0.5, [f"{s:g}" for s in a.speeds])
        ax.set_xticks(np.arange(len(BANDS)) + 0.5, BANDS)
        ax.set_title(name_of(kind), fontsize=10, loc="left")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.suptitle(f"Smallest relative flicker amplitude that raises Φ above the noise floor\n(–: none), cylinder {a.cover} % of the image", fontsize=11)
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
    ap.add_argument("--cover", type=int, default=COVER, metavar="PERCENT", help="part of the image covered by the cylinder (default %(default)s); 100 = no background")
    ap.add_argument("--speeds", type=float, nargs="+", default=SPEEDS, metavar="PX", help="motion at the front of the cylinder in px per frame")
    ap.add_argument("--flicker-types", nargs="+", default=FLICKER_TYPES, metavar="TYPE", help="random, a period in frames (8), a mixture of periods (2+8) or a mixture with relative amplitudes (2:3+8:1); the squares of the weights are scaled to sum 1, so the total strength is always the same")
    ap.add_argument("--amplitudes", type=float, nargs="+", default=AMPLITUDES, metavar="A", help="relative flicker amplitudes; 0 is always included")
    ap.add_argument("--repeats", type=int, default=REPEATS, help="number of random sets of flicker maps, at least 2")
    ap.add_argument("--workers", type=int, default=0, help="parallel processes (0 = all CPU cores)")
    a = ap.parse_args()
    a.speeds, a.amplitudes = sorted(set(a.speeds)), sorted(set(a.amplitudes))
    a.flicker_types = list(dict.fromkeys(a.flicker_types))
    for kind in a.flicker_types:
        try:
            flicker_only(kind)
        except ValueError:
            ap.error(f"unknown flicker type: {kind}")
    if len(a.flicker_types) > len(COLORS):
        ap.error(f"at most {len(COLORS)} flicker types")
    if a.repeats < 2 or min(a.speeds) <= 0 or min(a.amplitudes) <= 0 or not 0 < a.cover <= 100:
        ap.error("needs at least 2 repeats, speeds and amplitudes above 0, and a cover from 1 to 100")

    a.output_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(cover=a.cover, N=N, FRAMES=FRAMES, SEED=SEED, MEAN=MEAN, CONTRAST=CONTRAST, BACKGROUND=BACKGROUND, RADIUS=RADIUS, WAVES=WAVES, ROUNDS=ROUNDS, TOLERANCE=TOLERANCE)
    note = a.output_dir / "settings.json"
    if note.exists() and json.loads(note.read_text()) != settings:
        ap.error(f"{note} has another cover or other constants; use a new --output-dir")
    note.write_text(json.dumps(settings, indent=2))

    path = a.output_dir / "blti_validate_result.csv"
    sequences = list_sequences(a)
    compute_missing(sequences, a.cover, path, a.workers or os.cpu_count())
    result = pd.read_csv(path, keep_default_na=False, dtype={"flicker_type": str}).merge(sequences, on=CASE)
    trend = summarize(result)
    trend.to_csv(a.output_dir / "trend.csv", index=False, float_format="%.6g")
    floor = noise_floor(trend)
    floor.to_csv(a.output_dir / "noise_floor.csv", index=False, float_format="%.6g")
    table = smallest_amplitude(trend, floor).loc[a.flicker_types]
    table.to_csv(a.output_dir / "smallest_amplitude.csv", na_rep="none")
    for speed in a.speeds:
        panels = [(speed, band, f"Band {band} ({WL[band]:.0f} px)") for band in BANDS]
        plot_trend(trend, panels, f"Motion {speed:g} px per frame", a, a.output_dir / f"trend_{speed:g}px.png")
    for band in BANDS:
        panels = [(speed, band, f"{speed:g} px per frame") for speed in a.speeds]
        plot_trend(trend, panels, f"Band {band} ({WL[band]:.0f} px)", a, a.output_dir / f"trend_band{band}.png")
    plot_noise_floor(floor, a, a.output_dir / "noise_floor.png")
    plot_smallest_amplitude(table, a, a.output_dir / "smallest_amplitude.png")

    print("\nNoise floor in % per speed and band")
    print((100 * floor.pivot(index="speed", columns="band", values="noise_floor")).round(2).to_string())
    print("\nSmallest relative flicker amplitude that raises theta by more than the noise floor")
    print(table.to_string(na_rep="none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
