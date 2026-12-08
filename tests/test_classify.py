"""Tests for classify.py: telling wanderers (diffusion) from travellers (directed) by their MSD.

Known-answer tests feed hand-made or simulated positions. The measured-accuracy tests run the
whole chain (simulate -> detect -> link -> classify) and grade the labels against the truth.
Only the tests see the truth; the classifier receives the track table alone.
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

from particle_tracking import classify as classify_module
from particle_tracking.classify import (
    COLUMNS,
    DIFFUSIVE,
    DIRECTED,
    UNCLASSIFIED,
    classify,
    classify_track,
    fit_msd,
    msd,
)
from particle_tracking.config import AnalysisConfig, SimConfig
from particle_tracking.detect import detect
from particle_tracking.link import link
from particle_tracking.simulate import render_clean, render_frames, simulate_trajectories
from particle_tracking.validate import assign_owners, isolated_particles, label_table

CLASSIFY_SOURCE = Path(classify_module.__file__)
HELD_OUT_SEEDS = [3, 4, 5, 6, 7]


# ---------- helpers ----------


def _track(points, particle: int = 0) -> pd.DataFrame:
    """Hand-made track table: (frame, x, y) per row."""
    return pd.DataFrame(
        {
            "frame": np.array([p[0] for p in points], dtype=np.int64),
            "x": [float(p[1]) for p in points],
            "y": [float(p[2]) for p in points],
            "mass": 100.0,
            "particle": np.int64(particle),
        }
    )


def _line(speed: float, angle_deg: float, frames, x0: float = 50.0, y0: float = 50.0) -> list:
    a = np.deg2rad(angle_deg)
    return [(f, x0 + speed * f * np.cos(a), y0 + speed * f * np.sin(a)) for f in frames]


def _true_tracks(cfg: SimConfig) -> pd.DataFrame:
    """Simulated true positions as a track table (particle, frame, x, y), with no other columns."""
    truth = simulate_trajectories(cfg, np.random.default_rng(cfg.seed))
    return truth[["particle", "frame", "x", "y"]].copy()


# ---------- grader: the official per-track table in validate.py ----------


def grade_labels(truth: pd.DataFrame, tracks: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """One row per track (validate.label_table): owner, purity, label, true_motion, graded,
    correct and isolated (the owner never comes within 6 px of another particle)."""
    return label_table(truth, assign_owners(truth, tracks), labels, isolated_particles(truth))


def accuracy(graded: pd.DataFrame) -> float:
    """Share of graded tracks (labelled, with a true owner) whose label equals the true motion."""
    g = graded[graded["graded"]]
    return float(g["correct"].mean()) if len(g) else float("nan")


def default_run(snr: float | None, seed: int):
    """Default video at an SNR (None = noise-free): truth, tracks and labels."""
    sim = SimConfig(snr=snr or 8.0, seed=seed)
    rng = np.random.default_rng(seed)
    truth = simulate_trajectories(sim, rng)
    video = render_clean(truth, sim) if snr is None else render_frames(truth, sim, rng)
    cfg = AnalysisConfig()
    tracks = link(detect(video, cfg), cfg)
    return truth, tracks, classify(tracks, cfg)


# ---------- 1. constant velocity gives alpha = 2 ----------


@pytest.mark.parametrize("speed", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("angle", [0.0, 37.0, 210.0])
def test_constant_velocity_gives_alpha_two(speed, angle):
    out = classify(_track(_line(speed, angle, range(30))))
    row = out.iloc[0]
    assert abs(row["alpha"] - 2.0) <= 0.1
    assert row["alpha"] == pytest.approx(2.0, abs=1e-9)  # exact for a straight line
    assert row["D"] == pytest.approx(speed**2 / 4)  # MSD = v^2 tau^2 = 4 D tau^2
    assert row["fit_r2"] == pytest.approx(1.0)
    assert row["label"] == DIRECTED


def test_constant_velocity_with_a_bridged_gap_still_gives_alpha_two():
    frames = [f for f in range(30) if f != 7]
    row = classify(_track(_line(1.0, 45.0, frames))).iloc[0]
    assert row["alpha"] == pytest.approx(2.0, abs=1e-9)
    assert row["label"] == DIRECTED


# ---------- 2. pure diffusion gives mean alpha = 1 and D within 10% ----------


@pytest.mark.parametrize(("diffusion", "seed"), [(0.3, 41), (1.0, 42)])
def test_pure_diffusion_gives_mean_alpha_one_and_recovers_d(diffusion, seed):
    cfg = SimConfig(n_particles=300, n_frames=100, frac_directed=0.0, diffusion=diffusion, seed=seed)
    out = classify(_true_tracks(cfg))
    assert len(out) == 300 and (out["label"] != UNCLASSIFIED).all()
    assert abs(out["alpha"].mean() - 1.0) <= 0.1
    assert abs(out["D"].mean() / diffusion - 1.0) <= 0.10
    assert (out["label"] == DIFFUSIVE).mean() >= 0.97


def test_default_directed_paths_are_called_directed():
    """True default travellers (v = 1 px/frame plus D = 0.3 jiggle, 60 frames) have alpha well above 1.5."""
    cfg = SimConfig(n_particles=200, frac_directed=1.0, width=400, height=400, seed=43)
    out = classify(_true_tracks(cfg))
    assert (out["label"] == DIRECTED).mean() >= 0.98
    assert 1.65 <= out["alpha"].mean() <= 1.9  # 4D tau + v^2 tau^2 is not a pure tau^2 at short lags


# ---------- 3. labels follow the threshold ----------


def test_labels_follow_the_threshold_on_a_default_video():
    _, tracks, out = default_run(None, 3)
    cfg = AnalysisConfig()
    done = out[out["label"] != UNCLASSIFIED]
    assert len(done) > 20
    expected = np.where(done["alpha"] > cfg.alpha_threshold, DIRECTED, DIFFUSIVE)
    assert (done["label"].to_numpy() == expected).all()
    assert set(out.loc[out["label"] == UNCLASSIFIED, "particle"]) == set(
        out.loc[out["n_points"] < cfg.min_classify_length, "particle"]
    )
    assert set(out["particle"]) == set(tracks["particle"])  # every track once, none dropped
    assert out["particle"].is_unique


@pytest.mark.parametrize(("threshold", "label"), [(1.9, DIRECTED), (2.5, DIFFUSIVE)])
def test_changing_the_threshold_changes_the_label(threshold, label):
    out = classify(_track(_line(1.0, 0.0, range(30))), AnalysisConfig(alpha_threshold=threshold))
    assert out.iloc[0]["label"] == label


def test_alpha_exactly_at_the_threshold_is_diffusive():
    """'alpha exceeds the threshold' (FR4): equal is not enough."""
    track = _track(_line(1.0, 0.0, range(30)))
    alpha = float(classify(track).iloc[0]["alpha"])  # 2 up to rounding
    assert classify(track, AnalysisConfig(alpha_threshold=alpha)).iloc[0]["label"] == DIFFUSIVE
    assert classify(track, AnalysisConfig(alpha_threshold=alpha - 1e-9)).iloc[0]["label"] == DIRECTED


# ---------- 4. MSD uses real frame lags ----------


def test_msd_uses_frame_lags_not_row_order():
    """x = frame number, frame 5 missing: MSD(tau) = tau^2 exactly at every lag."""
    frames = [f for f in range(12) if f != 5]
    curve = msd(_track([(f, float(f), 0.0) for f in frames]), max_lag=6)
    assert curve["lag"].tolist() == [1, 2, 3, 4, 5, 6]
    np.testing.assert_allclose(curve["msd"], curve["lag"] ** 2)
    # pairs (f, f + tau) with both ends present; the gap at frame 5 removes (5 - tau, 5) and
    # (5, 5 + tau), but at tau = 6 the first of those would start before frame 0
    assert curve["n_pairs"].tolist() == [9, 8, 7, 6, 5, 5]
    # row order would see a 2-px step between frames 4 and 6 and give MSD(1) = 13/10 = 1.3
    xs = np.array(frames, dtype=float)
    assert np.mean(np.diff(xs) ** 2) == pytest.approx(1.3)


def test_msd_known_values_and_unsorted_rows():
    pts = [(2, 1.0, 1.0), (0, 0.0, 0.0), (1, 1.0, 0.0)]  # rows out of time order
    curve = msd(_track(pts), max_lag=5)
    assert curve["lag"].tolist() == [1, 2]
    np.testing.assert_allclose(curve["msd"], [1.0, 2.0])
    assert curve["n_pairs"].tolist() == [2, 1]


def test_msd_lags_with_no_pairs_are_left_out():
    curve = msd(_track([(0, 0.0, 0.0), (3, 3.0, 4.0)]), max_lag=5)
    assert curve["lag"].tolist() == [3]
    assert curve["msd"].tolist() == [25.0]


# ---------- the fit and the lag window ----------


def test_fit_msd_recovers_a_power_law():
    lags = np.arange(2, 11)
    alpha, d, r2 = fit_msd(lags, 4 * 0.7 * lags**1.3)
    assert (alpha, d, r2) == pytest.approx((1.3, 0.7, 1.0))


def test_fit_msd_needs_two_positive_points():
    assert all(np.isnan(fit_msd(np.array([2]), np.array([1.0]))))
    assert all(np.isnan(fit_msd(np.array([2, 3]), np.array([0.0, 1.0]))))
    alpha, _, r2 = fit_msd(np.array([2, 3, 4]), np.array([0.0, 3.0, 4.0]))  # zero skipped
    assert alpha == pytest.approx(np.log(4 / 3) / np.log(4 / 3))
    assert r2 == pytest.approx(1.0)


@pytest.mark.parametrize(("n", "min_length", "n_lags"), [(60, 20, 9), (20, 20, 9), (12, 8, 5), (8, 8, 3)])
def test_lag_window_is_2_to_min_10_or_half_the_track(n, min_length, n_lags):
    cfg = AnalysisConfig(min_classify_length=min_length)
    row = classify_track(_track(_line(1.0, 0.0, range(n))), cfg)
    assert row["n_lags"] == n_lags


def _with_position_error(frac_directed: float, sigma: float, seed: int) -> pd.DataFrame:
    """True default paths (200 particles, 60 frames) with Gaussian position error sigma px per axis."""
    sim = SimConfig(n_particles=200, frac_directed=frac_directed, width=400, height=400, seed=seed)
    tracks = _true_tracks(sim)
    rng = np.random.default_rng(seed + 1000)
    tracks["x"] += rng.normal(0.0, sigma, len(tracks))
    tracks["y"] += rng.normal(0.0, sigma, len(tracks))
    return tracks


def test_skipping_lag_one_keeps_travellers_directed_under_position_error():
    """Position error of 0.56 px per axis (what T2 measures at SNR 1.5) adds 4 sigma^2 = 1.25 px^2
    to every lag. That flattens the start of a traveller's curve; fitting from lag 1 then calls
    many travellers wanderers, while fitting from lag 2 keeps almost all of them directed."""
    tracks = _with_position_error(1.0, 0.56, seed=45)
    from_lag_1 = classify(tracks, AnalysisConfig(msd_min_lag=1))
    from_lag_2 = classify(tracks, AnalysisConfig())
    assert (from_lag_2["label"] == DIRECTED).mean() >= 0.95
    assert (from_lag_1["label"] == DIRECTED).mean() <= 0.85
    assert from_lag_2["alpha"].mean() > from_lag_1["alpha"].mean() + 0.08


def test_position_error_pulls_wanderers_alpha_down_but_not_across_the_threshold():
    """The same error lowers a wanderer's alpha (to about 0.8) and raises its D, but it never makes it
    look directed. Skipping lag 1 reduces the pull a little."""
    tracks = _with_position_error(0.0, 0.56, seed=46)
    from_lag_1 = classify(tracks, AnalysisConfig(msd_min_lag=1))
    from_lag_2 = classify(tracks, AnalysisConfig())
    assert (from_lag_2["label"] == DIFFUSIVE).all()
    assert from_lag_1["alpha"].mean() < from_lag_2["alpha"].mean() < 0.9
    assert from_lag_2["D"].median() > 0.3 * 1.3  # D is overestimated: the reason D is not used to classify


# ---------- 5. short tracks are unclassified, not dropped ----------


def test_tracks_below_the_minimum_are_unclassified_and_kept():
    tracks = pd.concat(
        [_track(_line(1.0, 0.0, range(19)), particle=4), _track(_line(1.0, 90.0, range(20)), particle=9)],
        ignore_index=True,
    )
    out = classify(tracks)
    assert out["particle"].tolist() == [4, 9]
    short, kept = out.iloc[0], out.iloc[1]
    assert short["label"] == UNCLASSIFIED and short["n_points"] == 19 and short["n_lags"] == 0
    assert np.isnan(short["alpha"]) and np.isnan(short["D"]) and np.isnan(short["fit_r2"])
    assert kept["label"] == DIRECTED and kept["n_points"] == 20


def test_min_length_counts_detections_not_frame_span():
    frames = range(0, 38, 2)  # 19 detections spread over 37 frames
    out = classify(_track(_line(1.0, 0.0, frames)))
    assert out.iloc[0]["label"] == UNCLASSIFIED


# ---------- 6. independence (NFR2) ----------


def test_classify_module_imports_nothing_that_holds_truth():
    tree = ast.parse(CLASSIFY_SOURCE.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add("." * node.level + (node.module or ""))
    assert imported <= {"__future__", "numpy", "pandas", ".config"}


def test_classify_source_never_mentions_truth_files_or_columns():
    text = CLASSIFY_SOURCE.read_text(encoding="utf-8").lower()
    for word in ("truth", "visible", '"motion"', "'motion'", "simulate", "validate"):
        assert word not in text


def test_importing_classify_does_not_load_simulation_or_validation():
    code = (
        "import sys, particle_tracking.classify; "
        "print(sorted(m for m in sys.modules if m.startswith('particle_tracking')))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert "simulate" not in out and "validate" not in out and "detect" not in out


def test_classify_signatures_take_only_tracks_and_settings():
    assert list(inspect.signature(classify).parameters) == ["tracks", "cfg"]
    assert list(inspect.signature(classify_track).parameters) == ["track", "cfg"]


def test_classify_does_not_change_its_input_and_is_deterministic():
    _, tracks, _ = default_run(8.0, 4)
    before = tracks.copy()
    first = classify(tracks)
    pd.testing.assert_frame_equal(tracks, before)
    pd.testing.assert_frame_equal(first, classify(tracks))


def test_output_columns_and_types():
    out = classify(_track(_line(1.0, 0.0, range(30))))
    assert list(out.columns) == COLUMNS
    assert out["particle"].dtype == np.int64 and out["n_points"].dtype == np.int64
    assert out["n_lags"].dtype == np.int64
    for c in ("alpha", "D", "fit_r2"):
        assert out[c].dtype == np.float64


# ---------- 7. measured accuracy against the truth (held-out seeds 3-7) ----------


@pytest.fixture(scope="module")
def held_out_grades():
    """Graded labels for every held-out seed at no noise and SNR 8: {snr: [table per seed]}."""
    return {snr: [grade_labels(*default_run(snr, s)) for s in HELD_OUT_SEEDS] for snr in (None, 8.0)}


@pytest.mark.parametrize("snr", [None, 8.0])
def test_default_video_accuracy_meets_floors(held_out_grades, snr):
    graded = held_out_grades[snr]
    per_seed = [accuracy(g) for g in graded]
    assert min(per_seed) >= 0.80
    assert np.mean(per_seed) >= 0.88
    # tracks of isolated particles: the classifier without the crowding limit
    iso = pd.concat(graded)
    iso = iso[iso["isolated"]]
    assert len(iso) >= 20
    assert accuracy(iso) == 1.0
    # most tracks are long enough to classify
    assert np.mean([(g["label"] != UNCLASSIFIED).mean() for g in graded]) >= 0.7


def test_identity_switches_cost_accuracy(held_out_grades):
    """Tracks that follow one torch throughout are classified better than tracks with a switch."""
    allg = pd.concat(held_out_grades[8.0])
    pure = accuracy(allg[allg["purity"] == 1.0])
    mixed = accuracy(allg[allg["purity"] < 1.0])
    assert pure >= 0.95
    assert mixed < pure


# ---------- 8. failure paths ----------


def test_empty_tracks_give_an_empty_table_with_columns():
    empty = pd.DataFrame({"particle": [], "frame": [], "x": [], "y": []})
    out = classify(empty)
    assert len(out) == 0 and list(out.columns) == COLUMNS
    assert out["particle"].dtype == np.int64


@pytest.mark.parametrize("missing", ["particle", "frame", "x", "y"])
def test_missing_column_raises_value_error(missing):
    with pytest.raises(ValueError, match=missing):
        classify(_track(_line(1.0, 0.0, range(30))).drop(columns=missing))


def test_two_positions_in_one_frame_raise_value_error():
    pts = _line(1.0, 0.0, range(25)) + [(3, 10.0, 10.0)]
    with pytest.raises(ValueError):
        classify(_track(pts))


def test_motionless_noise_free_track_is_unclassified():
    out = classify(_track([(f, 5.0, 5.0) for f in range(30)]))
    assert out.iloc[0]["label"] == UNCLASSIFIED and np.isnan(out.iloc[0]["alpha"])
    assert out.iloc[0]["n_points"] == 30
