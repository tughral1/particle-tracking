"""Tests for detect.py: finding spots and their sub-pixel centres, without the answer key.

The tests build videos with simulate.py and grade against its truth. Only the tests see the
truth; the detector receives the image alone.
"""

from __future__ import annotations

import ast
import inspect
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
from particle_tracking import detect as detect_module
from particle_tracking.config import AnalysisConfig, SimConfig
from particle_tracking.detect import (
    detect,
    detect_tiff,
    locate_frame,
    noise_gain_map,
    pixel_noise,
)
from particle_tracking.simulate import render_clean, render_frames, simulate
from particle_tracking.validate import detection_metrics, isolated_particles, match_points

DETECT_SOURCE = Path(detect_module.__file__)


# ---------- helpers (grading uses the official matcher in validate.py) ----------


def _truth(points: list[tuple[int, float, float]]) -> pd.DataFrame:
    """Hand-made truth table: (frame, x, y) per row, all visible."""
    return pd.DataFrame(
        {
            "frame": [p[0] for p in points],
            "particle": list(range(len(points))),
            "x": [float(p[1]) for p in points],
            "y": [float(p[2]) for p in points],
            "motion": ["diffusive"] * len(points),
            "visible": np.ones(len(points), dtype=bool),
        }
    )


def _match(truth: pd.DataFrame, det: pd.DataFrame, cutoff: float) -> tuple[int, int, int, np.ndarray]:
    """(TP, FP, FN, matched distances) from the official one-to-one matcher (validate.match_points)."""
    m = match_points(truth, det, cutoff)
    hit = m["owner"] >= 0
    tp = int(hit.sum())
    n_true = int(truth["visible"].astype(bool).sum())
    return tp, len(det) - tp, n_true - tp, m.loc[hit, "error"].to_numpy()


def _metrics(truth: pd.DataFrame, det: pd.DataFrame, cutoff: float = 3.0) -> dict:
    """Official precision, recall and RMS error (validate.detection_metrics)."""
    return detection_metrics(truth, det, cutoff)


def _isolated_rms(truth: pd.DataFrame, det: pd.DataFrame) -> float:
    """RMS error over isolated particles (never within 6 px of another; validate.isolated_particles)."""
    return detection_metrics(truth, det, isolated=isolated_particles(truth))["rms_isolated"]


# ---------- 1. known answer: a single still spot ----------


@pytest.mark.parametrize("x, y", [(12.3, 20.7), (40.5, 40.5), (30.0, 30.0), (25.25, 33.8), (17.9, 8.1)])
def test_single_still_spot_found_within_0p1_px(x, y):
    cfg = SimConfig(width=48, height=48, n_frames=3)
    video = render_clean(_truth([(f, x, y) for f in range(3)]), cfg)
    det = detect(video)
    assert len(det) == 3  # exactly one per frame (a tie at x.5 must not give two)
    err = np.hypot(det["x"] - x, det["y"] - y)
    assert err.max() < 0.1
    assert (det["frame"].to_numpy() == [0, 1, 2]).all()


def test_still_spot_centre_is_much_better_than_0p1_px_without_noise():
    """The clipped centroid's own bias on a clean spot is tiny (measured about 0.02 px)."""
    cfg = SimConfig(width=48, height=48, n_frames=2)
    rng = np.random.default_rng(21)
    errs = []
    for _ in range(30):
        x, y = rng.uniform(15, 33, size=2)
        det = detect(render_clean(_truth([(0, x, y), (1, x, y)]), cfg))
        errs.extend(np.hypot(det["x"] - x, det["y"] - y))
    assert len(errs) == 60 and max(errs) < 0.06


@pytest.mark.parametrize("assumed_sigma", [1.0, 1.8])
def test_still_spot_found_when_assumed_spot_width_is_wrong(assumed_sigma):
    """A detector whose idea of the spot width is off by about 30% still finds the centre."""
    cfg = SimConfig(width=48, height=48, n_frames=2)
    det = detect(render_clean(_truth([(0, 21.3, 26.6)]), cfg), AnalysisConfig(psf_sigma=assumed_sigma))
    assert len(det) == 1
    assert np.hypot(det["x"].iloc[0] - 21.3, det["y"].iloc[0] - 26.6) < 0.1


def test_still_spot_at_snr8_has_rms_below_0p2_px_and_little_bias():
    cfg = SimConfig(width=40, height=40, n_frames=200, snr=8.0)
    x, y = 19.3, 20.7
    video = render_frames(_truth([(f, x, y) for f in range(200)]), cfg, np.random.default_rng(7))
    det = detect(video)
    tp, fp, fn, d = _match(_truth([(f, x, y) for f in range(200)]), det, cutoff=3.0)
    assert fn <= 2
    # Pure grain gives ~4.3 false spots per 160x160 frame at the default threshold, so ~0.27
    # per 40x40 frame: ~54 expected over 200 frames (35 measured). The bound catches a blow-up.
    assert fp <= 90
    assert np.sqrt(np.mean(d**2)) < 0.2
    # Bias: mean error per axis. Clipping noise at zero pulls the centre slightly towards the
    # nearest pixel centre (measured ~0.04 px here, ~0.05 px at SNR 3); SE ~0.007 px. The
    # 0.05 px bound documents that small pull and fails if it grows.
    matched = det[np.hypot(det["x"] - x, det["y"] - y) <= 3.0]
    assert abs(matched["x"].mean() - x) < 0.05
    assert abs(matched["y"].mean() - y) < 0.05


def test_mass_equals_photons_above_background_in_window():
    cfg = SimConfig(width=48, height=48, n_frames=2)
    video = render_clean(_truth([(0, 24.0, 24.0)]), cfg)
    det = detect(video)
    window = video[0, 21:28, 21:28] - cfg.background
    assert det["mass"].iloc[0] == pytest.approx(window.sum(), rel=1e-9)


# ---------- 2. recall = 1.0 on a noise-free video ----------


def test_noise_free_separated_video_has_full_recall_and_precision():
    rng = np.random.default_rng(11)
    cfg = SimConfig(width=120, height=120, n_frames=10)
    starts = [(15 + 20 * i + rng.uniform(-0.5, 0.5), 15 + 20 * j + rng.uniform(-0.5, 0.5)) for i in range(5) for j in range(5)]
    pts = [(f, sx + 0.37 * f, sy - 0.21 * f) for f in range(10) for sx, sy in starts]
    truth = _truth(pts)
    det = detect(render_clean(truth, cfg))
    tp, fp, fn, d = _match(truth, det, cutoff=1.0)
    assert (tp, fp, fn) == (250, 0, 0)
    assert d.max() < 0.1


def test_noise_free_default_video_misses_only_crowded_particles():
    """On the crowded default video, misses come from overlapping spots, not from noise or edges."""
    cfg = SimConfig(seed=1)
    _, truth = simulate(cfg)
    det = detect(render_clean(truth, cfg))
    m = _metrics(truth, det)
    assert m["precision"] == 1.0
    assert m["recall"] > 0.9
    t = truth[truth["visible"]]
    for f, tf in t.groupby("frame"):
        a = tf[["x", "y"]].to_numpy()
        b = det.loc[det["frame"] == f, ["x", "y"]].to_numpy()
        nearest_det = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1]).min(axis=1)
        nn = np.hypot(a[:, None, 0] - a[None, :, 0], a[:, None, 1] - a[None, :, 1])
        np.fill_diagonal(nn, np.inf)
        lonely = nn.min(axis=1) >= 8.0
        assert (nearest_det[lonely] < 0.1).all(), f"an isolated particle was missed in frame {f}"


def test_two_close_spots_merge_and_two_separated_spots_do_not():
    cfg = SimConfig(width=60, height=40, n_frames=2)
    merged = detect(render_clean(_truth([(0, 20.0, 20.0), (0, 22.5, 20.0)]), cfg))
    assert len(merged) == 1  # 2.5 px < 2 sigma: one blurred blob
    apart = detect(render_clean(_truth([(0, 20.2, 20.0), (0, 28.6, 20.4)]), cfg))
    assert len(apart) == 2
    apart = apart.sort_values("x")
    assert np.hypot(apart["x"].iloc[0] - 20.2, apart["y"].iloc[0] - 20.0) < 0.1
    assert np.hypot(apart["x"].iloc[1] - 28.6, apart["y"].iloc[1] - 20.4) < 0.1


# ---------- 3. independence from the truth (NFR2) ----------


def test_detect_module_imports_nothing_that_holds_truth():
    tree = ast.parse(DETECT_SOURCE.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(("." * node.level) + (node.module or ""))
    assert imported <= {"__future__", "functools", "pathlib", "numpy", "pandas", "tifffile", "scipy", ".config"}


def test_detect_source_never_mentions_truth_files_or_columns():
    code = DETECT_SOURCE.read_text(encoding="utf-8").lower()
    for word in ["truth", "simulate", "validate", "read_csv", "motion", "visible"]:
        assert word not in code, word


def test_importing_detect_does_not_load_simulation_or_validation():
    out = subprocess.run(
        [sys.executable, "-c", "import sys, particle_tracking.detect; "
         "print(sorted(m for m in sys.modules if m.startswith('particle_tracking')))"],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "particle_tracking.simulate" not in out
    assert "particle_tracking.validate" not in out


def test_detect_signatures_take_only_images_and_settings():
    assert list(inspect.signature(detect).parameters) == ["video", "cfg"]
    assert list(inspect.signature(detect_tiff).parameters) == ["path", "cfg"]
    assert list(inspect.signature(locate_frame).parameters) == ["frame", "cfg"]


def test_detect_tiff_works_in_a_folder_without_truth(tmp_path):
    video, _ = simulate(SimConfig(width=40, height=40, n_frames=4, n_particles=3, seed=5))
    tifffile.imwrite(tmp_path / "video.tif", video, photometric="minisblack")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["video.tif"]
    pd.testing.assert_frame_equal(detect_tiff(tmp_path / "video.tif"), detect(video))


def test_detect_tiff_accepts_single_frame_tiff(tmp_path):
    cfg = SimConfig(width=40, height=40, n_frames=2)
    frame = render_clean(_truth([(0, 20.3, 18.6)]), cfg)[0].astype(np.float32)
    tifffile.imwrite(tmp_path / "one.tif", frame)
    det = detect_tiff(tmp_path / "one.tif")
    assert len(det) == 1 and det["frame"].iloc[0] == 0


def test_detect_is_deterministic():
    video, _ = simulate(SimConfig(snr=3.0, seed=4))
    pd.testing.assert_frame_equal(detect(video), detect(video.copy()))


# ---------- 4/5. noisy videos: measured performance against truth ----------

# Seed 3 is used only here; the threshold was tuned on seeds 100 and 101. The floors sit a
# few points below the values measured on seed 3, so a regression fails but noise does not.
# Measured on seed 3 with the official grader (P, R, isolated RMS): SNR 8 0.962/0.951/0.118;
# SNR 3 0.947/0.953/0.383; SNR 1.5 0.910/0.703/0.804. (T2's own helper, which did not cap the
# Hungarian costs and used an 8 px per-frame isolation rule, gave about 0.01 lower P and R.)
FLOORS = {8.0: (0.92, 0.90, 0.20), 3.0: (0.90, 0.90, 0.50), 1.5: (0.85, 0.60, 1.00)}


@pytest.mark.parametrize("snr", [8.0, 3.0, 1.5])
def test_default_video_metrics_meet_floors(snr):
    video, truth = simulate(SimConfig(snr=snr, seed=3))
    det = detect(video)
    m = _metrics(truth, det)
    iso = _isolated_rms(truth, det)
    p_min, r_min, iso_max = FLOORS[snr]
    print(f"SNR {snr}: precision {m['precision']:.3f} recall {m['recall']:.3f} "
          f"RMS {m['rms_error']:.3f} px (isolated {iso:.3f} px)")
    assert m["precision"] >= p_min
    assert m["recall"] >= r_min
    assert iso <= iso_max


def test_recall_drops_at_snr_1p5_and_accuracy_falls_with_snr():
    """Recall is about the same at SNR 8 and 3 (crowding, not noise, limits it there; over
    seeds 3-7 it is 0.929 at both) and collapses at 1.5. Localisation error grows steadily."""
    results = {}
    for snr in [8.0, 3.0, 1.5]:
        video, truth = simulate(SimConfig(snr=snr, seed=3))
        det = detect(video)
        results[snr] = (_metrics(truth, det)["recall"], _isolated_rms(truth, det))
    assert min(results[8.0][0], results[3.0][0]) > results[1.5][0] + 0.15
    assert results[8.0][1] < results[3.0][1] < results[1.5][1]


def test_false_alarm_rate_on_empty_video_matches_threshold():
    """Pure grain on a 160x160 frame (measured on seed 100): about 4.3 false spots at the
    default k = 3.5, 0.7 at k = 4 and 0.03 at k = 5. Seed 11 checks the same ranges."""
    video, _ = simulate(SimConfig(n_particles=0, seed=11))
    n = video.shape[0]
    default = len(detect(video)) / n
    k4 = len(detect(video, AnalysisConfig(threshold=4.0))) / n
    k5 = len(detect(video, AnalysisConfig(threshold=5.0))) / n
    assert 2.5 < default < 7.0
    assert 0.2 < k4 < 1.5
    assert k5 < 0.2


def test_higher_threshold_never_finds_more_spots():
    video, _ = simulate(SimConfig(snr=3.0, seed=6, n_frames=10))
    counts = [len(detect(video, AnalysisConfig(threshold=k))) for k in [3.0, 4.0, 5.0, 6.0]]
    assert counts == sorted(counts, reverse=True)


def test_pixel_noise_estimate_matches_camera_noise():
    """On a flat background, the estimate equals sqrt(B + r^2), even with bright spots present."""
    cfg = SimConfig(n_frames=5, snr=8.0, seed=2)
    video, _ = simulate(cfg)
    expected = np.sqrt(cfg.background + cfg.read_noise**2)
    for frame in video:
        assert pixel_noise(frame) == pytest.approx(expected, rel=0.08)


def test_noise_gain_map_matches_measured_smoothed_noise_everywhere():
    """Monte Carlo: smooth 400 frames of unit noise and compare the SD at each kind of pixel."""
    rng = np.random.default_rng(3)
    shape = (50, 60)
    smoothed = np.stack([detect_module.smooth_frame(rng.normal(size=shape), 1.3) for _ in range(400)])
    measured = smoothed.std(axis=0)
    gain = noise_gain_map(shape, 1.3)
    # SE of a sample SD from n = 400 is SD / sqrt(2n) = 3.5 %; per pixel allow 5 SE.
    for r, c in [(25, 30), (0, 30), (25, 0), (0, 0), (49, 59), (2, 3)]:
        assert gain[r, c] == pytest.approx(measured[r, c], rel=0.18), (r, c)
    # Over the whole image the agreement is much tighter.
    assert np.median(np.abs(gain / measured - 1)) < 0.03


def test_noise_gain_is_higher_at_edges_and_corners():
    gain = noise_gain_map((160, 160), 1.3)
    interior, edge, corner = gain[80, 80], gain[0, 80], gain[0, 0]
    assert interior == pytest.approx(1 / (2 * np.sqrt(np.pi) * 1.3), rel=0.05)  # Gaussian-only value
    assert 1.2 < edge / interior < 1.6
    assert 1.7 < corner / interior < 2.3


def test_false_alarms_are_not_concentrated_at_the_border():
    """The 3 px border band is 7% of a 160x160 frame; its share of false spots should be similar."""
    video, _ = simulate(SimConfig(n_particles=0, seed=12, n_frames=120))
    det = detect(video)
    border = (det["x"] < 3) | (det["y"] < 3) | (det["x"] > 156) | (det["y"] > 156)
    assert len(det) > 50
    assert border.mean() < 0.2


# ---------- 6. failure paths ----------


def _assert_empty_detections(det: pd.DataFrame) -> None:
    assert list(det.columns) == ["frame", "x", "y", "mass"]
    assert len(det) == 0
    assert det["frame"].dtype == np.int64 and det["x"].dtype == np.float64


def test_blank_video_gives_empty_table_with_columns():
    _assert_empty_detections(detect(np.full((3, 30, 30), 10.0)))


def test_all_zero_and_zero_frame_videos_give_empty_tables():
    _assert_empty_detections(detect(np.zeros((2, 20, 20))))
    _assert_empty_detections(detect(np.zeros((0, 20, 20))))


def test_tiny_images_do_not_crash():
    _assert_empty_detections(detect(np.full((2, 1, 1), 5.0)))
    assert isinstance(detect(np.ones((1, 2, 3))), pd.DataFrame)


@pytest.mark.parametrize(
    "x, y, max_err",
    [(0.3, 25.0, 0.8), (25.0, 39.0, 0.8), (0.0, 0.0, 1.1), (39.0, 39.0, 1.1)],
)
def test_spot_at_the_edge_is_found_with_known_inward_pull(x, y, max_err):
    """A spot cut by the edge is found once but pulled inward: measured 0.75 px per cut axis
    for a spot centred on the edge pixel, so about 1.06 px in a corner."""
    cfg = SimConfig(width=40, height=40, n_frames=2)
    det = detect(render_clean(_truth([(0, x, y)]), cfg))
    assert len(det) == 1
    assert np.hypot(det["x"].iloc[0] - x, det["y"].iloc[0] - y) < max_err
    assert 0 <= det["x"].iloc[0] <= 39 and 0 <= det["y"].iloc[0] <= 39


@pytest.mark.parametrize("bad", [np.zeros((20, 20)), np.zeros((1, 2, 20, 20)), np.zeros(5)])
def test_detect_rejects_arrays_that_are_not_videos(bad):
    with pytest.raises(ValueError):
        detect(bad)


def test_integer_video_is_accepted():
    cfg = SimConfig(width=40, height=40, n_frames=2)
    video = np.round(render_clean(_truth([(0, 20.4, 19.2)]), cfg)).astype(np.uint16)
    det = detect(video)
    assert len(det) == 1
    assert np.hypot(det["x"].iloc[0] - 20.4, det["y"].iloc[0] - 19.2) < 0.1
