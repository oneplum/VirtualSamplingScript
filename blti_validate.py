#!/usr/bin/env python3
"""
blti_validate.py - is BLTI usable, and under which conditions? Generated images with added flicker of known strength.

Output
  -o        usability.csv    1. theta per band for growing flicker, up to flicker only; if this fails, the script stops
            noise_floor.csv  2. variation of theta when only the random numbers of the flicker change
            band_limits.csv  2. noise floor and saturation threshold per band
            step_limit.csv   3. rise of theta from 5 to 10 % flicker per band, motion and speed
            step_limit.png   3. smallest rise per speed, and the noise floors
  exit code 1 if BLTI is not usable or no step passes

    python blti_validate.py -o [directory] [--workers N]
"""

import argparse
import math
import multiprocessing as mp
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import blti

N = 512
K = 12
SC = blti.scales(0.5, K)
WL = blti.band_wavelengths(SC)
LIMIT = math.sqrt(3)

FRAMES = 100
LEVELS = (0.05, 0.1, 0.2, 0.4, 0.8)
SHIFT = 0.5
CONTRAST = 0.12
TOL = 0.05

SPEEDS = (1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 6, 1 / 4, 3 / 8)
MOTIONS = ("stripes", "horizontal", "diagonal", "rotation")
WAVES = 60
REPEATS = 100
CHUNK = 5


# ---------------------------------------------------------------------------
# Generated images
# ---------------------------------------------------------------------------


def make_texture(rng):
    f2 = np.fft.fftfreq(2 * N)[:, None] ** 2 + np.fft.rfftfreq(2 * N)[None, :] ** 2
    g = [np.exp(-2 * np.pi**2 * s**2 * f2) for s in SC]
    h = sum((a - b) / np.sqrt(((a - b) ** 2).mean()) for a, b in zip(g, g[1:]))
    c = np.fft.rfft2(rng.normal(size=(2 * N, 2 * N))) * h
    return c / np.fft.irfft2(c).std()


def shift_texture(coef, d):
    fx = np.fft.rfftfreq(2 * N)
    return np.fft.irfft2(coef * np.exp(-2j * np.pi * fx * d), s=(2 * N, 2 * N))[:N, :N]


def sum_of_waves(n, kx, ky, phase):
    x = np.arange(n) - (n - 1) / 2
    return ((np.exp(1j * np.outer(x, ky)) * np.exp(1j * phase)) @ np.exp(1j * np.outer(kx, x))).real


def make_moving_pattern(motion, n, wavelength, d, rng):
    m = 1 if motion == "stripes" else WAVES
    a = np.zeros(1) if m == 1 else rng.uniform(0, 2 * np.pi, m)
    phase = rng.uniform(0, 2 * np.pi, m)
    k = 2 * np.pi / wavelength
    x = np.arange(n) - (n - 1) / 2
    turn = d / np.median(np.hypot(x[:, None], x[None, :])) if motion == "rotation" else 0.0
    ux, uy = (math.sqrt(0.5), math.sqrt(0.5)) if motion == "diagonal" else (0.0, 0.0) if motion == "rotation" else (1.0, 0.0)
    out = []
    for t in range(FRAMES):
        kx, ky = k * np.cos(a + turn * t), k * np.sin(a + turn * t)
        out.append(sum_of_waves(n, kx, ky, phase - (kx * ux + ky * uy) * d * t).astype(np.float32))
    return out


def image_size(k):
    return int(min(N, max(128, math.ceil(8 * WL[k]))))


def make_flicker(n, rng):
    return [rng.normal(size=(n, n)).astype(np.float32) for _ in range(FRAMES)]


def extract_band(frames, k):
    B = [blti.compute_bands(f, SC[k:k + 2])[0] for f in frames]
    return B, float(np.std(B))


def compute_theta(pattern, noise, a, weighted=True):
    (F, B, s), (NF, NB, sn) = pattern, noise
    G = [b.astype(float) / s + a * x.astype(float) / sn for b, x in zip(B, NB)]
    out = []
    for t in range(1, FRAMES - 1):
        w = blti.edge_weights(F[t].astype(float) / s + a * NF[t].astype(float) / sn) if weighted else np.ones_like(G[t])
        out.append(blti.weighted_rms(w, G[t] - 0.5 * (G[t - 1] + G[t + 1])) / blti.weighted_rms(w, 0.5 * (G[t + 1] - G[t - 1])))
    return float(np.mean(out))


# ---------------------------------------------------------------------------
# 1. Usability: does more flicker give a larger theta, up to sqrt(3) for flicker only?
# ---------------------------------------------------------------------------

ALL_LEVELS = (0.0, *LEVELS, math.inf)


def theta_at_flicker_level(i):
    a = ALL_LEVELS[i]
    base = make_texture(np.random.default_rng(0))
    rng = np.random.default_rng(1 + i)
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for t in range(FRAMES):
            n = shift_texture(make_texture(rng), 0)
            f = n if a == math.inf else shift_texture(base, SHIFT * t) + a * n
            g = np.clip(np.rint(255 * (0.5 + CONTRAST * f)), 0, 255).astype(np.uint8)
            paths.append(Path(tmp) / f"s-{t}.png")
            cv2.imwrite(str(paths[-1]), np.repeat(g[..., None], 3, axis=2))
        vals, _ = blti.compute_blti(paths, blti.Cfg(bands=(0, K - 1), window=FRAMES, sc=SC))
    return np.mean([v[0] for v in vals.values()], axis=0)


def check_usability(T):
    grows = [all(b > a or min(a, b) >= (1 - TOL) * LIMIT for a, b in zip(T[:, k], T[1:, k])) for k in range(K)]
    limit = [abs(T[-1, k] / LIMIT - 1) <= TOL for k in range(K)]
    names = ["flicker only" if a == math.inf else f"{100 * a:.0f} %" for a in ALL_LEVELS]
    D = pd.DataFrame(T.T, columns=names).rename_axis("band")
    return D.assign(grows=grows, limit_is_sqrt3=limit)


# ---------------------------------------------------------------------------
# 2. Noise floor: how much does theta change by chance?
# ---------------------------------------------------------------------------


def repeat_with_new_flicker(job):
    k, chunk = job
    n = image_size(k)
    F = make_moving_pattern("horizontal", n, WL[k], SPEEDS[0] * WL[k], np.random.default_rng([200, k]))
    pattern = F, *extract_band(F, k)
    rng = np.random.default_rng([300, k, chunk])
    rows = []
    for _ in range(CHUNK):
        NF = make_flicker(n, rng)
        noise = NF, *extract_band(NF, k)
        rows += [dict(band=k, flicker=a, theta=compute_theta(pattern, noise, a)) for a in LEVELS]
    return rows


def noise_floors(chance):
    floor = np.ceil(chance.max(axis=1)) / 100
    return pd.DataFrame({"noise_floor": floor, "saturation": LIMIT / (1 + floor)})


# ---------------------------------------------------------------------------
# 3. Step limit: up to which speed does doubled flicker change theta by at least the noise floor in every band?
# ---------------------------------------------------------------------------


def theta_rise_per_speed(job):
    k, motion = job
    n = image_size(k)
    NF = make_flicker(n, np.random.default_rng([100, k]))
    noise = NF, *extract_band(NF, k)
    rng = np.random.default_rng([101, k, MOTIONS.index(motion)])
    rows = []
    for q in SPEEDS:
        F = make_moving_pattern(motion, n, WL[k], q * WL[k], rng)
        pattern = F, *extract_band(F, k)
        lo, hi = (compute_theta(pattern, noise, a, weighted=motion != "stripes") for a in LEVELS[:2])
        rows.append(dict(band=k, motion=motion, speed=q, theta_5=lo, theta_10=hi, rise=hi / lo - 1))
    return rows


def plot_step_limit(smallest, floors, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(len(smallest))
    ax.plot(x, 100 * smallest.values, "o-", color="#1b4f72", lw=1.8)
    for i, v in zip(x, 100 * smallest.values):
        above = v >= 100 * floors.max()
        ax.annotate(f"{v:.1f} %".replace("-", "−"), (i, v), xytext=(4, 10) if above else (-7, -13), ha="left" if above else "right",
                    textcoords="offset points", fontsize=9)
    for floor, bands in floors.groupby(floors).groups.items():
        ax.axhline(100 * floor, color="#d35400", ls="--", lw=1.2)
        name = f"band {bands[0]}" if len(bands) == 1 else f"bands {bands[0]}–{bands[-1]}"
        ax.text(x[0], 100 * floor, f"noise floor {100 * floor:.0f} %, {name}", color="#d35400", fontsize=8, va="center",
                bbox=dict(fc="white", ec="none", pad=1))
    ax.set_yscale("symlog", linthresh=1)
    ax.set_yticks([0, 1, 2, 5, 10, 20, 50, 100], ["0", "1", "2", "5", "10", "20", "50", "100"])
    ax.set_xticks(x, [speed_name(q) for q in smallest.index])
    ax.set(xlabel="Motion per frame (λ = wavelength of the band)", ylabel="Smallest rise of θ (%),\n5 → 10 % flicker", ylim=(-0.6, 180),
           xlim=(-0.2, len(x) - 0.4))
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=200, bbox_inches="tight")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def speed_name(q):
    return "3λ/8" if q == 3 / 8 else f"λ/{round(1 / q)}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output-dir", type=Path, default=Path("blti_validation"))
    ap.add_argument("--workers", type=int, default=0, help="parallel processes (0 = all CPU cores)")
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)

    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")  # one thread per process
    bands = range(K - 1, -1, -1)
    with mp.Pool(a.workers or os.cpu_count(), initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        # 1. usability: without it the other two tests are meaningless
        usability = check_usability(np.array(pool.map(theta_at_flicker_level, range(len(ALL_LEVELS)), chunksize=1)))
        usability.to_csv(a.output_dir / "usability.csv", float_format="%.4f", encoding="utf-8")
        usable = bool(usability[["grows", "limit_is_sqrt3"]].all(axis=None))
        print("1. Usability: theta for growing flicker\n" + usability.round(3).to_string())
        print(f"   {'PASS' if usable else 'FAIL: BLTI is not usable, stopped'}", flush=True)
        if not usable:
            return 1

        # 2. noise floor
        jobs = [(k, c) for k in bands for c in range(REPEATS // CHUNK)]
        repeats = pd.DataFrame([r for x in pool.imap(repeat_with_new_flicker, jobs) for r in x])
        g = repeats.groupby(["band", "flicker"]).theta
        spread = pd.DataFrame({"theta": g.mean(), "sd_pct": 100 * g.std() / g.mean()}).reset_index()
        spread.to_csv(a.output_dir / "noise_floor.csv", index=False, float_format="%.4f")
        chance = 2 * math.sqrt(2) * spread.pivot(index="band", columns="flicker", values="sd_pct")
        limits = noise_floors(chance)
        limits.to_csv(a.output_dir / "band_limits.csv", float_format="%.4f")
        print("\n2. Noise floor: 2 * sqrt(2) * standard deviation of theta in %, only the random numbers change")
        print(chance.round(2).join(limits.round(3)).to_string(), flush=True)

        # 3. step limit
        jobs = [(k, m) for k in bands for m in MOTIONS]
        rises = pd.DataFrame([r for x in pool.imap(theta_rise_per_speed, jobs) for r in x])

    smallest = rises.groupby(["speed", "band"]).rise.min().unstack()
    ok = (smallest >= limits.noise_floor).all(axis=1)
    passed = [q for i, q in enumerate(SPEEDS) if ok.loc[list(SPEEDS[: i + 1])].all()]
    rises.assign(speed=rises.speed.map(speed_name)).to_csv(a.output_dir / "step_limit.csv", index=False, float_format="%.4f",
                                                         encoding="utf-8-sig")
    plot_step_limit(smallest.min(axis=1), limits.noise_floor, a.output_dir / "step_limit.png")
    print("\n3. Step limit: rise of theta in % from 5 to 10 % flicker (smallest over the motions), noise floor needed in every band")
    table = (100 * smallest.T).round(2)
    table.columns = [f"1/{1 / q:.3g}" for q in smallest.index]
    print(table.to_string())
    print("ok    " + "  ".join(f"{name}: {'yes' if q in passed else 'no'}" for name, q in zip(table.columns, SPEEDS)))

    print(f"\nstep limit  {f'wavelength / {1 / max(passed):.3g}' if passed else 'none'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
