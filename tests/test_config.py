"""Tests for SimConfig: validation of settings and the SNR -> peak photons formula."""

from __future__ import annotations

import dataclasses
import math

import pytest

from particle_tracking.config import SimConfig


def test_defaults_are_valid_and_match_dev_notes():
    cfg = SimConfig()
    assert (cfg.width, cfg.height, cfg.n_frames) == (160, 160, 60)
    assert cfg.diffusion == 0.3 and cfg.speed == 1.0  # raised from 0.8 after the T1 review


def test_config_is_frozen():
    cfg = SimConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.seed = 5  # type: ignore[misc]


def test_peak_photons_known_answer_for_defaults():
    # snr=8, B=10, r=2: S = (64 + sqrt(64^2 + 4*64*(10+4))) / 2 = (64 + sqrt(7680)) / 2
    expected = (64.0 + math.sqrt(7680.0)) / 2.0  # 75.8178...
    assert SimConfig().peak_photons == pytest.approx(expected, rel=1e-12)
    assert SimConfig().peak_photons == pytest.approx(75.8178, abs=1e-3)


@pytest.mark.parametrize("snr", [0.5, 1.0, 3.0, 8.0, 20.0])
@pytest.mark.parametrize("background, read_noise", [(0.0, 0.0), (10.0, 2.0), (100.0, 5.0)])
def test_peak_photons_solves_snr_equation(snr, background, read_noise):
    cfg = SimConfig(snr=snr, background=background, read_noise=read_noise)
    s = cfg.peak_photons
    assert s > 0
    achieved = s / math.sqrt(s + background + read_noise**2)
    assert achieved == pytest.approx(snr, rel=1e-10)


def test_peak_photons_with_no_background_or_read_noise_is_snr_squared():
    # Pure shot noise: S / sqrt(S) = snr  =>  S = snr^2.
    assert SimConfig(snr=5.0, background=0.0, read_noise=0.0).peak_photons == pytest.approx(25.0)


def test_peak_photons_increases_with_snr():
    values = [SimConfig(snr=s).peak_photons for s in (1, 2, 4, 8, 16)]
    assert values == sorted(values)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 10},  # width <= 2 * margin
        {"height": 10},
        {"width": 20, "margin": 10.0},
        {"n_frames": 1},
        {"n_frames": 0},
        {"n_particles": -1},
        {"frac_directed": -0.1},
        {"frac_directed": 1.5},
        {"diffusion": -0.01},
        {"speed": -1.0},
        {"psf_sigma": 0.0},
        {"psf_sigma": -1.0},
        {"snr": 0.0},
        {"snr": -2.0},
        {"background": -1.0},
        {"read_noise": -0.5},
    ],
)
def test_invalid_config_raises_value_error(kwargs):
    with pytest.raises(ValueError):
        SimConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_frames": 2},
        {"n_particles": 0},
        {"frac_directed": 0.0},
        {"frac_directed": 1.0},
        {"diffusion": 0.0},
        {"speed": 0.0},
        {"background": 0.0, "read_noise": 0.0},
    ],
)
def test_boundary_config_values_are_accepted(kwargs):
    SimConfig(**kwargs)


# ---------- AnalysisConfig (T2) ----------

from particle_tracking.config import AnalysisConfig  # noqa: E402


def test_analysis_defaults():
    cfg = AnalysisConfig()
    assert (cfg.psf_sigma, cfg.threshold, cfg.separation, cfg.refine_radius) == (1.3, 3.5, 2, 3)
    assert (cfg.search_range, cfg.memory, cfg.min_track_length) == (5.0, 1, 5)
    assert (cfg.min_classify_length, cfg.msd_min_lag, cfg.msd_max_lag, cfg.alpha_threshold) == (20, 2, 10, 1.5)


def test_analysis_config_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        AnalysisConfig().threshold = 3.0  # type: ignore[misc]


def test_analysis_config_holds_no_simulation_fields():
    """NFR2: the analysis settings carry nothing from the simulation (no seed, SNR or positions)."""
    names = {f.name for f in dataclasses.fields(AnalysisConfig)}
    assert names == {
        "psf_sigma", "threshold", "separation", "refine_radius",  # detection (T2)
        "search_range", "memory", "min_track_length",  # linking (T3)
        "min_classify_length", "msd_min_lag", "msd_max_lag", "alpha_threshold",  # classification (T4)
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"psf_sigma": 0.0},
        {"psf_sigma": -1.0},
        {"threshold": 0.0},
        {"threshold": -2.0},
        {"separation": 0},
        {"refine_radius": 0},
        {"refine_radius": -3},
        {"search_range": 0.0},
        {"search_range": -1.0},
        {"memory": -1},
        {"min_track_length": 0},
        {"min_classify_length": 1},
        {"msd_min_lag": 0},
        {"msd_max_lag": 2},  # not above the default min lag of 2
        {"msd_min_lag": 5, "msd_max_lag": 4},
        {"alpha_threshold": 0.0},
        {"alpha_threshold": -1.5},
    ],
)
def test_invalid_analysis_config_raises_value_error(kwargs):
    with pytest.raises(ValueError):
        AnalysisConfig(**kwargs)


def test_boundary_analysis_config_values_are_accepted():
    AnalysisConfig(psf_sigma=0.01, threshold=0.01, separation=1, refine_radius=1)
    AnalysisConfig(search_range=0.01, memory=0, min_track_length=1)
    AnalysisConfig(min_classify_length=2, msd_min_lag=1, msd_max_lag=2, alpha_threshold=0.01)
