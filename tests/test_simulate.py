"""Tests for step 1, the simulator: trajectories, rendering, noise, reproducibility and saving.

Statistical tests use fixed seeds and tolerances of about 5 standard errors, so a correct
implementation fails with probability well below 1e-5, while a wrong factor (e.g. variance D
instead of 2D) fails by many standard errors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import tifffile

from particle_tracking.config import SimConfig
from particle_tracking.simulate import (
    DIFFUSIVE,
    DIRECTED,
    render_clean,
    render_frames,
    save_simulation,
    simulate,
    simulate_trajectories,
)

TRUTH_COLUMNS = ["frame", "particle", "x", "y", "motion", "visible"]


def _truth(rows: list[tuple[int, int, float, float, bool]]) -> pd.DataFrame:
    """Hand-built answer key: (frame, particle, x, y, visible)."""
    return pd.DataFrame(
        {
            "frame": [r[0] for r in rows],
            "particle": [r[1] for r in rows],
            "x": [r[2] for r in rows],
            "y": [r[3] for r in rows],
            "motion": [DIFFUSIVE] * len(rows),
            "visible": np.array([r[4] for r in rows], dtype=bool),
        }
    ).astype({"frame": int, "particle": int, "x": float, "y": float})


def _paths(truth: pd.DataFrame, cfg: SimConfig) -> np.ndarray:
    """Positions as an array of shape (n_particles, n_frames, 2), ordered by particle then frame."""
    t = truth.sort_values(["particle", "frame"])
    return t[["x", "y"]].to_numpy().reshape(cfg.n_particles, cfg.n_frames, 2)


# ---------------------------------------------------------------- known-answer rendering


SPOT_CFG = SimConfig(width=100, height=100, n_frames=2, n_particles=1, read_noise=0.0)


def test_spot_at_integer_position_peaks_at_background_plus_peak_photons():
    clean = render_clean(_truth([(0, 0, 50.0, 30.0, True)]), SPOT_CFG)
    assert np.unravel_index(np.argmax(clean[0]), clean[0].shape) == (30, 50)  # [row=y, col=x]
    assert clean[0, 30, 50] == pytest.approx(SPOT_CFG.background + SPOT_CFG.peak_photons, rel=1e-12)
    # Neighbour one pixel away: exp(-1 / (2 sigma^2)) of the peak.
    expected = SPOT_CFG.peak_photons * np.exp(-1.0 / (2 * SPOT_CFG.psf_sigma**2))
    assert clean[0, 30, 51] - SPOT_CFG.background == pytest.approx(expected, rel=1e-12)
    assert clean[0, 31, 50] - SPOT_CFG.background == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("x, y", [(40.3, 55.7), (12.3, 20.7), (70.5, 25.49), (33.9, 66.1)])
def test_subpixel_spot_peaks_at_rounded_pixel_and_centroid_matches(x, y):
    clean = render_clean(_truth([(0, 0, x, y, True)]), SPOT_CFG)
    signal = clean[0] - SPOT_CFG.background
    assert np.unravel_index(np.argmax(signal), signal.shape) == (round(y), round(x))
    rows, cols = np.indices(signal.shape)
    cx = (signal * cols).sum() / signal.sum()
    cy = (signal * rows).sum() / signal.sum()
    assert abs(cx - x) < 0.05
    assert abs(cy - y) < 0.05


def test_spot_total_photons_match_gaussian_integral():
    # Sum of a sampled 2D Gaussian with unit peak is ~ 2*pi*sigma^2 (sigma=1.3 >> sampling error).
    clean = render_clean(_truth([(0, 0, 40.3, 55.7, True)]), SPOT_CFG)
    total = (clean[0] - SPOT_CFG.background).sum()
    expected = SPOT_CFG.peak_photons * 2 * np.pi * SPOT_CFG.psf_sigma**2
    assert total == pytest.approx(expected, rel=1e-3)


def test_spot_only_drawn_in_its_own_frame():
    clean = render_clean(_truth([(1, 0, 40.0, 40.0, True)]), SPOT_CFG)
    assert np.all(clean[0] == SPOT_CFG.background)
    assert clean[1].max() > SPOT_CFG.background


def test_two_spots_add_up():
    a = render_clean(_truth([(0, 0, 30.0, 30.0, True)]), SPOT_CFG)
    b = render_clean(_truth([(0, 1, 33.0, 31.0, True)]), SPOT_CFG)
    both = render_clean(_truth([(0, 0, 30.0, 30.0, True), (0, 1, 33.0, 31.0, True)]), SPOT_CFG)
    np.testing.assert_allclose(both, a + b - SPOT_CFG.background)


def test_invisible_particle_is_not_drawn():
    clean = render_clean(_truth([(0, 0, 50.0, 50.0, False)]), SPOT_CFG)
    assert np.all(clean == SPOT_CFG.background)


def test_spot_near_edge_is_clipped_without_error():
    cfg = SPOT_CFG
    clean = render_clean(
        _truth([(0, 0, 0.0, 0.0, True), (1, 1, cfg.width - 1.0, cfg.height - 1.0, True)]), cfg
    )
    assert clean.shape == (cfg.n_frames, cfg.height, cfg.width)
    assert clean[0, 0, 0] == pytest.approx(cfg.background + cfg.peak_photons)
    assert clean[1, -1, -1] == pytest.approx(cfg.background + cfg.peak_photons)


def test_render_clean_shape_and_background_only():
    cfg = SimConfig(width=30, height=20, n_frames=3, n_particles=0)
    clean = render_clean(_truth([]), cfg)
    assert clean.shape == (3, 20, 30)
    assert np.all(clean == cfg.background)


# ---------------------------------------------------------------- trajectories


def test_truth_table_has_expected_columns_and_size():
    cfg = SimConfig(n_particles=7, n_frames=5)
    truth = simulate_trajectories(cfg, np.random.default_rng(1))
    assert list(truth.columns) == TRUTH_COLUMNS
    assert len(truth) == 7 * 5
    assert sorted(truth["particle"].unique()) == list(range(7))
    assert (truth.groupby("particle")["frame"].apply(list) == [list(range(5))] * 7).all()
    # Motion type is constant per particle.
    assert (truth.groupby("particle")["motion"].nunique() == 1).all()


def test_start_positions_respect_margin():
    cfg = SimConfig(n_particles=200, frac_directed=0.5)
    truth = simulate_trajectories(cfg, np.random.default_rng(2))
    first = truth[truth["frame"] == 0]
    assert first["x"].between(cfg.margin, cfg.width - 1 - cfg.margin).all()
    assert first["y"].between(cfg.margin, cfg.height - 1 - cfg.margin).all()


def test_diffusive_step_variance_is_2D_and_mean_is_zero():
    cfg = SimConfig(n_particles=200, frac_directed=0.0, diffusion=0.3)
    steps = np.diff(_paths(simulate_trajectories(cfg, np.random.default_rng(3)), cfg), axis=1)
    n = steps.shape[0] * steps.shape[1]  # 200 * 59 = 11800 steps per axis
    var_expected = 2 * cfg.diffusion  # 0.6 px^2, dt = 1 frame
    # SE of a sample variance ~ var * sqrt(2 / n); SE of a mean ~ sqrt(var / n).
    var_tol = 5 * var_expected * np.sqrt(2 / n)  # ~0.039
    mean_tol = 5 * np.sqrt(var_expected / n)  # ~0.036
    for axis in (0, 1):
        s = steps[:, :, axis].ravel()
        assert abs(s.var(ddof=1) - var_expected) < var_tol
        assert abs(s.mean()) < mean_tol
    # Axes independent: correlation ~ 0 (SE ~ 1/sqrt(n)).
    r = np.corrcoef(steps[:, :, 0].ravel(), steps[:, :, 1].ravel())[0, 1]
    assert abs(r) < 5 / np.sqrt(n)


@pytest.mark.parametrize("diffusion", [0.05, 1.0])
def test_diffusive_step_variance_scales_with_D(diffusion):
    cfg = SimConfig(n_particles=200, frac_directed=0.0, diffusion=diffusion, width=400, height=400)
    steps = np.diff(_paths(simulate_trajectories(cfg, np.random.default_rng(4)), cfg), axis=1)
    n = steps.shape[0] * steps.shape[1]
    var_expected = 2 * diffusion
    for axis in (0, 1):
        assert abs(steps[:, :, axis].var(ddof=1) - var_expected) < 5 * var_expected * np.sqrt(2 / n)


def test_directed_without_diffusion_moves_exactly_speed_in_constant_direction():
    cfg = SimConfig(n_particles=30, frac_directed=1.0, diffusion=0.0, speed=0.8)
    truth = simulate_trajectories(cfg, np.random.default_rng(5))
    steps = np.diff(_paths(truth, cfg), axis=1)  # (30, 59, 2)
    lengths = np.linalg.norm(steps, axis=2)
    np.testing.assert_allclose(lengths, cfg.speed, atol=1e-9)
    # Every step of a particle equals its first step: a fixed direction.
    np.testing.assert_allclose(steps, np.broadcast_to(steps[:, :1, :], steps.shape), atol=1e-9)
    # Directions differ between particles (random, not all the same).
    angles = np.arctan2(steps[:, 0, 1], steps[:, 0, 0])
    assert np.ptp(angles) > 1.0


def test_directed_with_diffusion_mean_step_is_speed_and_residual_variance_is_2D():
    cfg = SimConfig(n_particles=200, frac_directed=1.0, diffusion=0.3, speed=0.8)
    steps = np.diff(_paths(simulate_trajectories(cfg, np.random.default_rng(6)), cfg), axis=1)
    m = steps.shape[1]  # 59 steps per particle
    # E|step|^2 = v^2 + 2 * (2D) per particle step; estimate v^2 from all steps pooled.
    n_all = steps.shape[0] * m
    v2_est = (steps**2).sum(axis=2).mean() - 4 * cfg.diffusion
    # Var|step|^2 ~ 2*(2D)^2*2 + 4 v^2 (2D) -> SE ~ sqrt(that / n_all) ~ 0.012
    se = np.sqrt((2 * 2 * (2 * cfg.diffusion) ** 2 + 4 * cfg.speed**2 * 2 * cfg.diffusion) / n_all)
    assert abs(v2_est - cfg.speed**2) < 5 * se
    # Per-particle mean step: speed in that particle's direction; magnitude ~ speed.
    mean_step = steps.mean(axis=1)  # (200, 2)
    mag = np.linalg.norm(mean_step, axis=1)
    # Each component has noise SE sqrt(2D / m) ~ 0.10; average over 200 particles.
    assert abs(mag.mean() - cfg.speed) < 0.05
    # Residual around each particle's fixed velocity is pure diffusion with variance 2D.
    resid = steps - mean_step[:, None, :]
    var_expected = 2 * cfg.diffusion * (m - 1) / m  # removing the per-particle mean
    n = steps.shape[0] * m
    for axis in (0, 1):
        assert abs(resid[:, :, axis].var() - var_expected) < 5 * var_expected * np.sqrt(2 / n)


def test_directed_direction_constant_first_half_vs_second_half():
    # With diffusion on, the mean step of each half of the video should point the same way.
    cfg = SimConfig(n_particles=50, frac_directed=1.0)
    steps = np.diff(_paths(simulate_trajectories(cfg, np.random.default_rng(7)), cfg), axis=1)
    half = steps.shape[1] // 2
    a = steps[:, :half].mean(axis=1)
    b = steps[:, half:].mean(axis=1)
    cos = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    # Per-half noise ~0.14 px/frame per axis against 0.8 px/frame transport.
    assert np.median(cos) > 0.9
    assert cos.min() > 0.5


@pytest.mark.parametrize("n, frac", [(40, 0.5), (10, 0.3), (7, 0.0), (7, 1.0), (100, 0.37)])
def test_directed_fraction_is_correct(n, frac):
    cfg = SimConfig(n_particles=n, frac_directed=frac)
    truth = simulate_trajectories(cfg, np.random.default_rng(8))
    per_particle = truth.groupby("particle")["motion"].first()
    assert (per_particle == DIRECTED).sum() == int(round(frac * n))
    assert set(per_particle) <= {DIRECTED, DIFFUSIVE}


def test_diffusive_particles_have_no_drift():
    # Only directed particles get a velocity; diffusive end-to-end displacement ~ N(0, 2D*(T-1)).
    cfg = SimConfig(n_particles=300, frac_directed=0.0)
    p = _paths(simulate_trajectories(cfg, np.random.default_rng(9)), cfg)
    disp = p[:, -1] - p[:, 0]
    se = np.sqrt(2 * cfg.diffusion * (cfg.n_frames - 1) / p.shape[0])
    assert np.all(np.abs(disp.mean(axis=0)) < 5 * se)


@pytest.mark.parametrize("seed", range(5))
def test_directed_particles_stay_visible_with_defaults(seed):
    cfg = SimConfig(seed=seed)
    truth = simulate_trajectories(cfg, np.random.default_rng(seed))
    directed = truth[truth["motion"] == DIRECTED]
    assert len(directed) > 0
    assert directed["visible"].all()


def test_visible_flag_matches_image_bounds():
    # Large D so many particles wander off the image.
    cfg = SimConfig(width=40, height=40, n_particles=50, frac_directed=0.0, diffusion=3.0)
    truth = simulate_trajectories(cfg, np.random.default_rng(10))
    inside = truth["x"].between(0, cfg.width - 1) & truth["y"].between(0, cfg.height - 1)
    assert (truth["visible"] == inside).all()
    assert (~truth["visible"]).any()
    assert truth["visible"].any()


def test_impossible_directed_path_raises_value_error():
    cfg = SimConfig(n_particles=1, frac_directed=1.0, speed=10.0, diffusion=0.0)  # 590 px > 160
    with pytest.raises(ValueError):
        simulate_trajectories(cfg, np.random.default_rng(0))


def test_too_much_diffusion_for_directed_raises_value_error():
    cfg = SimConfig(width=40, height=40, n_particles=1, frac_directed=1.0, diffusion=5.0)
    with pytest.raises(ValueError):
        simulate_trajectories(cfg, np.random.default_rng(0))


def test_impossible_directed_path_is_fine_when_no_directed_particles():
    cfg = SimConfig(n_particles=5, frac_directed=0.0, speed=10.0)
    truth = simulate_trajectories(cfg, np.random.default_rng(0))
    assert len(truth) == 5 * cfg.n_frames


def test_zero_particles_gives_empty_truth():
    cfg = SimConfig(n_particles=0)
    truth = simulate_trajectories(cfg, np.random.default_rng(0))
    assert len(truth) == 0
    assert list(truth.columns) == TRUTH_COLUMNS


# ---------------------------------------------------------------- noise


def test_render_frames_dtype_and_shape():
    cfg = SimConfig(width=32, height=24, n_frames=4, n_particles=3)
    video, _ = simulate(cfg)
    assert video.dtype == np.float32
    assert video.shape == (4, 24, 32)


def test_background_only_video_is_poisson_mean_equals_variance():
    cfg = SimConfig(width=64, height=64, n_frames=20, n_particles=0, read_noise=0.0)
    video, truth = simulate(cfg)
    assert len(truth) == 0
    n = video.size  # 81920 pixels
    lam = cfg.background
    assert abs(video.mean() - lam) < 5 * np.sqrt(lam / n)  # ~0.055
    # Var of a Poisson sample variance ~ (2 lam^2 + lam) / n
    assert abs(video.var(ddof=1) - lam) < 5 * np.sqrt((2 * lam**2 + lam) / n)  # ~0.25
    # Photon counts are whole numbers and non-negative without read noise.
    assert np.all(video == np.round(video))
    assert video.min() >= 0


def test_read_noise_adds_its_variance():
    cfg = SimConfig(width=64, height=64, n_frames=20, n_particles=0, read_noise=3.0)
    video, _ = simulate(cfg)
    n = video.size
    var_expected = cfg.background + cfg.read_noise**2  # 19
    assert abs(video.mean() - cfg.background) < 5 * np.sqrt(var_expected / n)
    assert abs(video.var(ddof=1) - var_expected) < 5 * var_expected * np.sqrt(3 / n)


def test_noisy_frame_mean_matches_clean_mean_without_read_noise():
    cfg = SimConfig(n_particles=40, n_frames=20, read_noise=0.0, seed=11)
    video, truth = simulate(cfg)
    clean = render_clean(truth, cfg)
    # Poisson: SE of the whole-video mean is sqrt(mean / n).
    se = np.sqrt(clean.mean() / clean.size)
    assert abs(video.mean() - clean.mean()) < 5 * se
    # Each frame too (looser, fewer pixels).
    for f in range(cfg.n_frames):
        se_f = np.sqrt(clean[f].mean() / clean[f].size)
        assert abs(video[f].mean() - clean[f].mean()) < 5 * se_f


def test_render_frames_uses_given_rng():
    cfg = SimConfig(width=32, height=32, n_frames=3, n_particles=2)
    truth = simulate_trajectories(cfg, np.random.default_rng(0))
    a = render_frames(truth, cfg, np.random.default_rng(42))
    b = render_frames(truth, cfg, np.random.default_rng(42))
    c = render_frames(truth, cfg, np.random.default_rng(43))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


# ---------------------------------------------------------------- reproducibility


SMALL = SimConfig(width=48, height=48, n_frames=10, n_particles=6, speed=0.5, seed=123)


def test_same_seed_gives_identical_video_and_truth():
    v1, t1 = simulate(SMALL)
    v2, t2 = simulate(SMALL)
    np.testing.assert_array_equal(v1, v2)
    pd.testing.assert_frame_equal(t1, t2)


def test_different_seed_gives_different_output():
    v1, t1 = simulate(SMALL)
    v2, t2 = simulate(SimConfig(**{**SMALL.__dict__, "seed": 124}))
    assert not np.array_equal(v1, v2)
    assert not np.allclose(t1[["x", "y"]].to_numpy(), t2[["x", "y"]].to_numpy())


def test_default_config_simulates_quickly_and_consistently():
    video, truth = simulate(SimConfig())
    cfg = SimConfig()
    assert video.shape == (cfg.n_frames, cfg.height, cfg.width)
    assert len(truth) == cfg.n_particles * cfg.n_frames


# ---------------------------------------------------------------- saving


def test_save_simulation_writes_tiff_and_csv(tmp_path):
    video, truth = simulate(SMALL)
    out_dir = tmp_path / "nested" / "run"
    returned = save_simulation(video, truth, out_dir)
    assert returned == out_dir
    tif = out_dir / "video.tif"
    csv = out_dir / "truth.csv"
    assert tif.exists()
    assert csv.exists()

    loaded = tifffile.imread(tif)
    assert loaded.shape == video.shape
    assert loaded.dtype == video.dtype
    np.testing.assert_array_equal(loaded, video)

    read = pd.read_csv(csv)
    assert list(read.columns) == TRUTH_COLUMNS
    assert len(read) == len(truth)
    np.testing.assert_array_equal(read["frame"].to_numpy(), truth["frame"].to_numpy())
    np.testing.assert_array_equal(read["particle"].to_numpy(), truth["particle"].to_numpy())
    np.testing.assert_allclose(read[["x", "y"]].to_numpy(), truth[["x", "y"]].to_numpy(), rtol=1e-12)
    assert (read["motion"] == truth["motion"]).all()
    assert (read["visible"].astype(bool) == truth["visible"]).all()


def test_save_simulation_accepts_str_path_and_overwrites(tmp_path):
    video, truth = simulate(SMALL)
    save_simulation(video, truth, str(tmp_path))
    save_simulation(video * 0, truth, str(tmp_path))  # second write replaces the first
    assert np.all(tifffile.imread(tmp_path / "video.tif") == 0)
