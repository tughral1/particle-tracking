"""Step 6: run the whole pipeline over many noise levels and crowding levels, and grade every run.

Physical picture: film the dark square again and again, with a worse camera each time (lower
signal-to-noise ratio) and with more and more torches in the square (higher density), and
record how well the program finds, follows and labels them. Several videos (seeds) per setting
show how much the result varies by chance.

Run it with `uv run python -m particle_tracking.sweep`. It writes `results/sweep.csv` (one row
per video), `results/sweep_summary.csv` (mean, SD, min and max per setting) and the figures in
`docs/figures/`. `--compare` runs a separate analysis of two settings (linking memory 1 or 2,
alpha threshold 1.3 or 1.5) that the earlier steps flagged; it never changes the defaults itself.

The truth goes from the simulator to `validate.evaluate` only. Detection, linking and
classification receive the video, the detections and the tracks, as in a real lab.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .classify import classify
from .config import AnalysisConfig, SimConfig
from .detect import detect
from .link import link
from .simulate import render_clean, render_frames, simulate_trajectories
from .validate import evaluate

NO_NOISE = math.inf  # the SNR value used for a noise-free video
SNRS = (NO_NOISE, 8.0, 5.0, 3.0, 2.0, 1.5, 1.0)
DENSITIES = (10, 20, 40, 80)  # particles on the default 160 x 160 px field (16 x 16 um)
SEEDS = (3, 4, 5, 6, 7)  # held-out seeds, the same as every earlier report
TUNING_SEEDS = (100, 101)  # the only seeds on which settings may be chosen
ACCURACY_LEVEL = 0.9  # FR6: mark the SNR where accuracy falls below this
MIN_GRADED = 20  # labelled tracks (summed over the seeds of a setting) needed before accuracy means anything
UM_PER_PX = 0.1  # 100 nm per pixel (to read results physically)
S_PER_FRAME = 0.1  # 100 ms per frame

KEY_METRICS = (
    "precision", "recall", "rms_error", "rms_isolated", "purity", "switches", "recovered",
    "recovered_isolated", "recovered_crowded", "one_track", "coverage", "accuracy",
    "accuracy_isolated", "accuracy_crowded", "directed_correct", "diffusive_correct",
    "classified_tracks", "classified_points", "n_graded", "n_isolated", "n_tracks", "seconds",
)


# ---------- one video ----------


def make_video(sim: SimConfig, noisy: bool = True) -> tuple[np.ndarray, pd.DataFrame]:
    """Invent the particles' paths and film them; without noise, the camera records the exact expected photons."""
    rng = np.random.default_rng(sim.seed)
    truth = simulate_trajectories(sim, rng)
    video = render_frames(truth, sim, rng) if noisy else render_clean(truth, sim)
    return video, truth


def sim_config(n_particles: int, snr: float, seed: int, n_frames: int = 60) -> SimConfig:
    """The default video with a chosen number of particles, SNR and seed (no noise: SNR = inf)."""
    return SimConfig(n_particles=n_particles, snr=8.0 if math.isinf(snr) else snr, seed=seed, n_frames=n_frames)


def run_pipeline(sim: SimConfig, noisy: bool, cfg: AnalysisConfig) -> dict:
    """Film one video, then find, follow and label the torches: everything a figure might need."""
    video, truth = make_video(sim, noisy)
    detections = detect(video, cfg)
    tracks = link(detections, cfg)
    labels = classify(tracks, cfg)
    return {"video": video, "truth": truth, "detections": detections, "tracks": tracks, "labels": labels}


def run_one(n_particles: int, snr: float, seed: int, cfg: AnalysisConfig | None = None, n_frames: int = 60) -> dict:
    """Run and grade one video. Returns its settings, the run time in seconds and every official metric."""
    cfg = cfg or AnalysisConfig()
    sim = sim_config(n_particles, snr, seed, n_frames)
    start = time.perf_counter()
    out = run_pipeline(sim, not math.isinf(snr), cfg)
    seconds = time.perf_counter() - start
    metrics = evaluate(out["truth"], out["detections"], out["tracks"], out["labels"])
    metrics["n_visible_particles"] = metrics.pop("n_particles")  # keep the grid's n_particles as the key
    return {**_settings(sim, snr), "seconds": seconds, **metrics}


def _settings(sim: SimConfig, snr: float) -> dict:
    """The columns that say which video a row describes."""
    area_um2 = sim.width * sim.height * UM_PER_PX**2
    return {
        "n_particles": sim.n_particles,
        "snr": snr,
        "seed": sim.seed,
        "n_frames": sim.n_frames,
        "density_per_um2": sim.n_particles / area_um2,
    }


# ---------- the grid ----------


def run_grid(
    snrs=SNRS, densities=DENSITIES, seeds=SEEDS, cfg: AnalysisConfig | None = None,
    n_frames: int = 60, progress: bool = True,
) -> pd.DataFrame:
    """Run every combination of SNR, particle number and seed, one after another (single process)."""
    rows = []
    for n in densities:
        for snr in snrs:
            for seed in seeds:
                rows.append(run_one(n, snr, seed, cfg, n_frames))
            if progress:
                print(f"  {n:3d} particles, SNR {_snr_text(snr):>8}: done", flush=True)
    return pd.DataFrame(rows)


def summarise(rows: pd.DataFrame, metrics=KEY_METRICS) -> pd.DataFrame:
    """Mean, SD, min and max of each metric over the seeds of each setting, ignoring NaN.

    `<metric>_n` counts the seeds with a value: accuracy is NaN for a video in which no track
    was long enough to label. `n_graded_total` is the number of labelled tracks over all seeds,
    and `accuracy_ok` says whether it reaches MIN_GRADED: below that, a mean accuracy of 1.0 can
    rest on one or two tracks.
    """
    metrics = [m for m in metrics if m in rows.columns]
    groups = rows.groupby(["n_particles", "snr"], sort=True)
    parts = [groups["density_per_um2"].first()]
    for m in metrics:
        g = groups[m]
        stats = pd.DataFrame({f"{m}_mean": g.mean(), f"{m}_sd": g.std(ddof=1), f"{m}_min": g.min(),
                              f"{m}_max": g.max(), f"{m}_n": g.count()})
        parts.append(stats)
    if "n_graded" in rows.columns:
        parts.append(groups["n_graded"].sum().rename("n_graded_total"))
    out = pd.concat(parts, axis=1).reset_index()
    if "n_graded_total" in out.columns:
        out["accuracy_ok"] = out["n_graded_total"] >= MIN_GRADED
    return out.sort_values(["n_particles", "snr"], ascending=[True, False]).reset_index(drop=True)


def accuracy_crossing(summary: pd.DataFrame, level: float = ACCURACY_LEVEL) -> pd.DataFrame:
    """For each density, the SNR at which mean classification accuracy first falls below `level`
    (NaN when it never measurably does; the note then says why).

    Walking from the cleanest video to the noisiest, find the first grid point below the level
    (a point with fewer than MIN_GRADED labelled tracks counts as below: there is no measurable
    accuracy there, because almost nothing could be labelled). Between two finite SNRs the
    crossing is interpolated linearly in log SNR. If accuracy is already below at the cleanest
    point, or the drop happens between no noise and the first finite SNR, the note says so.
    """
    rows = []
    for n, s in summary.groupby("n_particles", sort=True):
        s = s.sort_values("snr", ascending=False)
        snr = s["snr"].to_numpy(dtype=float)
        acc = s["accuracy_mean"].to_numpy(dtype=float)
        if "accuracy_ok" in s.columns:
            acc = np.where(s["accuracy_ok"].to_numpy(dtype=bool), acc, np.nan)
        rows.append({"n_particles": n, **_first_crossing(snr, acc, level)})
    return pd.DataFrame(rows, columns=["n_particles", "snr_cross", "note"])


def _first_crossing(snr: np.ndarray, acc: np.ndarray, level: float) -> dict:
    """Where the accuracy curve (highest SNR first) first drops below `level`."""
    below = np.isnan(acc) | (acc < level)
    if below[0]:
        return {"snr_cross": float("nan"), "note": f"below {level:.0%} already at {_snr_text(snr[0])}"}
    for i in range(1, len(snr)):
        if not below[i]:
            continue
        hi, lo = snr[i - 1], snr[i]
        if math.isinf(hi):
            return {"snr_cross": float("nan"), "note": f"drops between no noise and SNR {_snr_text(lo)}"}
        if np.isnan(acc[i]):
            return {"snr_cross": float("nan"), "note": f"at or above {level:.0%} down to SNR {_snr_text(hi)}; "
                                                       f"too few tracks labelled to measure at SNR {_snr_text(lo)}"}
        t = (acc[i - 1] - level) / (acc[i - 1] - acc[i])
        cross = math.exp(math.log(hi) + t * (math.log(lo) - math.log(hi)))
        return {"snr_cross": cross, "note": f"between SNR {_snr_text(hi)} and {_snr_text(lo)}"}
    return {"snr_cross": float("nan"), "note": f"stays at or above {level:.0%} down to SNR {_snr_text(snr[-1])}"}


def _snr_text(snr: float) -> str:
    return "no noise" if math.isinf(snr) else f"{snr:g}"


# ---------- separate analysis: two flagged settings ----------


def compare_settings(seeds, snrs=SNRS, densities=DENSITIES, progress: bool = True) -> pd.DataFrame:
    """Linking memory 1 or 2, and alpha threshold 1.3 or 1.5, on the same videos and detections.

    Each video is detected once, linked with both memories, and each set of tracks is labelled
    with both thresholds, so the four combinations differ only in those settings.
    """
    base = AnalysisConfig()
    rows = []
    for n in densities:
        for snr in snrs:
            for seed in seeds:
                sim = sim_config(n, snr, seed)
                video, truth = make_video(sim, not math.isinf(snr))
                detections = detect(video, base)
                for memory in (1, 2):
                    tracks = link(detections, replace(base, memory=memory))
                    for alpha in (1.3, 1.5):
                        labels = classify(tracks, replace(base, alpha_threshold=alpha))
                        m = evaluate(truth, detections, tracks, labels)
                        m["n_visible_particles"] = m.pop("n_particles")
                        rows.append({**_settings(sim, snr), "memory": memory, "alpha_threshold": alpha, **m})
            if progress:
                print(f"  {n:3d} particles, SNR {_snr_text(snr):>8}: done", flush=True)
    return pd.DataFrame(rows)


def compare_table(rows: pd.DataFrame, metrics=("recovered", "purity", "coverage", "accuracy", "directed_correct",
                                               "diffusive_correct", "classified_points")) -> pd.DataFrame:
    """Mean of each metric per SNR and setting, over seeds and densities (NaN-aware)."""
    return rows.groupby(["snr", "memory", "alpha_threshold"])[list(metrics)].mean().sort_index(ascending=[False, True, True])


# ---------- command line ----------


def main(argv: list[str] | None = None) -> int:
    """Run the sweep (or the settings comparison), write the tables and draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="tiny grid for a smoke test (about 10 s)")
    parser.add_argument("--compare", action="store_true", help="compare memory 1/2 and alpha threshold 1.3/1.5")
    parser.add_argument("--replot", action="store_true", help="redraw the figures from an existing sweep.csv")
    parser.add_argument("--results-dir", default="results", help="where the CSV tables go")
    parser.add_argument("--figures-dir", default="docs/figures", help="where the figures go")
    args = parser.parse_args(argv)
    results = Path(args.results_dir)
    results.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    if args.compare:
        return _main_compare(results, args.quick, start)

    snrs, densities, seeds, n_frames = (SNRS, DENSITIES, SEEDS, 60)
    if args.quick:
        snrs, densities, seeds, n_frames = ((NO_NOISE, 2.0), (10, 20), (3,), 30)
    if args.replot:
        rows = pd.read_csv(results / "sweep.csv")
        densities, seeds, n_frames = tuple(sorted(rows["n_particles"].unique())), tuple(sorted(rows["seed"].unique())), int(rows["n_frames"].iloc[0])
    else:
        print(f"Sweep: {len(snrs)} SNRs x {len(densities)} densities x {len(seeds)} seeds", flush=True)
        rows = run_grid(snrs, densities, seeds, n_frames=n_frames)
        rows.to_csv(results / "sweep.csv", index=False)
    summary = summarise(rows)
    summary.to_csv(results / "sweep_summary.csv", index=False)
    crossing = accuracy_crossing(summary)
    crossing.to_csv(results / "accuracy_crossing.csv", index=False)

    from . import plots  # imported here so the sweep itself does not need matplotlib

    example = 40 if 40 in densities else densities[-1]
    plots.make_all(summary, crossing, Path(args.figures_dir), example_particles=example, seed=seeds[0], n_frames=n_frames)
    _print_headline(summary, crossing)
    print(f"Total time: {time.perf_counter() - start:.0f} s", flush=True)
    return 0


def _main_compare(results: Path, quick: bool, start: float) -> int:
    """Run the settings comparison on the tuning seeds and, separately, the held-out seeds."""
    snrs, densities = ((NO_NOISE, 2.0), (20,)) if quick else (SNRS, DENSITIES)
    tables = []
    for name, seeds in (("tuning", TUNING_SEEDS), ("held-out", SEEDS)):
        seeds = seeds[:1] if quick else seeds
        print(f"Comparison on {name} seeds {seeds}", flush=True)
        rows = compare_settings(seeds, snrs, densities).assign(seed_set=name)
        tables.append(rows)
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(compare_table(rows).round(3))
    pd.concat(tables, ignore_index=True).to_csv(results / "compare.csv", index=False)
    print(f"Total time: {time.perf_counter() - start:.0f} s", flush=True)
    return 0


def _print_headline(summary: pd.DataFrame, crossing: pd.DataFrame) -> None:
    """Print recall, precision, purity, recovered and accuracy (mean over seeds) as SNR x density tables."""
    with pd.option_context("display.width", 200):
        for metric in ("recall", "precision", "purity", "recovered", "accuracy"):
            values = summary[f"{metric}_mean"]
            if metric == "accuracy":
                values = values.where(summary["accuracy_ok"].astype(bool))
            table = summary.assign(value=values).pivot(index="snr", columns="n_particles", values="value")
            table = table.sort_index(ascending=False).rename(index=_snr_text)
            note = f"; NaN = fewer than {MIN_GRADED} labelled tracks" if metric == "accuracy" else ""
            print(f"\n{metric} (mean over seeds; columns = particles per 160 x 160 px{note})")
            print(table.round(3).to_string())
        print("\nSNR where accuracy falls below 90%:")
        print(crossing.to_string(index=False))


if __name__ == "__main__":
    raise SystemExit(main())
