"""Tests for plots.py: each figure function draws a readable PNG from small hand-made inputs."""

from __future__ import annotations

import math

import matplotlib.image as mpimg
import numpy as np
import pandas as pd

from particle_tracking.plots import (
    NO_NOISE_X,
    _snr_x,
    plot_crowding,
    plot_detection_failure,
    plot_example_tracks,
    plot_metrics_vs_snr,
)

METRICS = ("recall", "precision", "recall_n", "rms_isolated", "purity", "recovered", "classified_points", "accuracy", "recovered_isolated", "recovered_crowded",
           "accuracy_isolated", "accuracy_crowded", "n_isolated")


def _summary() -> pd.DataFrame:
    rows = []
    for n in (10, 40):
        for snr in (math.inf, 8.0, 3.0, 1.0):
            row = {"n_particles": n, "snr": snr, "density_per_um2": n / 256}
            for m in METRICS:
                v = 0.9 if m != "n_isolated" else n / 4
                if m == "accuracy" and snr == 1.0:
                    v = float("nan")  # nothing labelled at SNR 1
                row.update({f"{m}_mean": v, f"{m}_min": v - 0.05, f"{m}_max": v + 0.05})
            row["accuracy_ok"] = snr != 1.0
            rows.append(row)
    return pd.DataFrame(rows)


def _assert_png(path, min_width: int = 800) -> None:
    img = mpimg.imread(path)
    assert img.shape[1] >= min_width and img.shape[0] >= 300
    assert img[..., :3].std() > 0.02  # not blank


def test_metrics_vs_snr_figure(tmp_path):
    crossing = pd.DataFrame({"n_particles": [10, 40], "snr_cross": [2.0, np.nan], "note": ["", ""]})
    _assert_png(plot_metrics_vs_snr(_summary(), crossing, tmp_path / "m.png"))


def test_crowding_figure(tmp_path):
    _assert_png(plot_crowding(_summary(), tmp_path / "c.png", snr=8.0))


def test_example_tracks_figure_draws_every_label(tmp_path):
    frame = np.random.default_rng(0).normal(10, 2, size=(160, 160))
    tracks = pd.DataFrame({"particle": np.repeat([0, 1, 2], 20), "frame": np.tile(np.arange(20), 3),
                           "x": np.concatenate([np.arange(20) + 20.0, np.full(20, 80.0), np.full(20, 120.0)]),
                           "y": np.concatenate([np.full(20, 30.0), np.arange(20) + 60.0, np.full(20, 120.0)])})
    labels = pd.DataFrame({"particle": [0, 1, 2], "label": ["directed", "diffusive", "unclassified"]})
    _assert_png(plot_example_tracks(frame, tracks, labels, tmp_path / "t.png", "title", "subtitle"), min_width=700)


def test_detection_failure_figure(tmp_path):
    rng = np.random.default_rng(1)
    frames = [rng.normal(10, 2, size=(160, 160)) for _ in range(3)]
    pts = pd.DataFrame({"x": [50.0, 70.0, 300.0], "y": [50.0, 80.0, 5.0]})  # the last one is outside the crop
    _assert_png(plot_detection_failure(frames, [pts] * 3, [pts] * 3, ["a", "b", "c"], tmp_path / "d.png"))


def test_no_noise_sits_to_the_right_of_every_finite_snr():
    x = _snr_x([1.0, 8.0, math.inf])
    assert x[0] == 0.0 and x[1] == np.log10(8.0) and x[2] == NO_NOISE_X > x[1]
