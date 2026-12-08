"""Tests for sweep.py: the grid run, its summary table, the 90% crossing, and the command line."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from particle_tracking import sweep as sweep_module
from particle_tracking.config import SimConfig
from particle_tracking.sweep import (
    DENSITIES,
    NO_NOISE,
    SEEDS,
    SNRS,
    TUNING_SEEDS,
    accuracy_crossing,
    compare_settings,
    main,
    make_video,
    run_grid,
    run_one,
    summarise,
)

SWEEP_SOURCE = Path(sweep_module.__file__)


def _summary(acc_by_snr: dict[float, float], n: int = 40) -> pd.DataFrame:
    return pd.DataFrame({"n_particles": n, "snr": list(acc_by_snr), "accuracy_mean": list(acc_by_snr.values())})


# ---------- the 90% crossing ----------


def test_crossing_is_interpolated_in_log_snr():
    """0.95 at SNR 4 and 0.85 at SNR 1: the level 0.9 sits half way in log SNR, at SNR 2."""
    out = accuracy_crossing(_summary({NO_NOISE: 0.97, 4.0: 0.95, 1.0: 0.85}))
    assert out["snr_cross"].iloc[0] == pytest.approx(2.0)
    assert "between SNR 4 and 1" in out["note"].iloc[0]


def test_crossing_takes_the_first_drop_from_the_clean_end():
    out = accuracy_crossing(_summary({NO_NOISE: 0.97, 8.0: 0.95, 3.0: 0.85, 2.0: 0.95, 1.0: 0.5}))
    lo, hi = 3.0, 8.0
    expected = math.exp(math.log(hi) + 0.5 * (math.log(lo) - math.log(hi)))
    assert out["snr_cross"].iloc[0] == pytest.approx(expected)


def test_no_crossing_and_crossing_at_the_clean_end():
    never = accuracy_crossing(_summary({NO_NOISE: 0.97, 8.0: 0.95, 1.0: 0.91}))
    assert np.isnan(never["snr_cross"].iloc[0]) and "stays at or above 90% down to SNR 1" in never["note"].iloc[0]
    already = accuracy_crossing(_summary({NO_NOISE: 0.85, 8.0: 0.95}))
    assert np.isnan(already["snr_cross"].iloc[0]) and "already at no noise" in already["note"].iloc[0]
    first_gap = accuracy_crossing(_summary({NO_NOISE: 0.95, 8.0: 0.85}))
    assert np.isnan(first_gap["snr_cross"].iloc[0]) and "between no noise and SNR 8" in first_gap["note"].iloc[0]


def test_nothing_labelled_counts_as_below_the_level():
    out = accuracy_crossing(_summary({NO_NOISE: 0.97, 2.0: 0.93, 1.0: float("nan")}))
    assert np.isnan(out["snr_cross"].iloc[0])  # never measurably below 90%
    assert "down to SNR 2; too few tracks labelled to measure at SNR 1" in out["note"].iloc[0]


def test_exactly_90_percent_is_not_below():
    out = accuracy_crossing(_summary({NO_NOISE: 0.95, 2.0: 0.9, 1.0: 0.8}))
    assert out["snr_cross"].iloc[0] == pytest.approx(math.exp(math.log(2.0) + 0.0))  # starts at 2, t = 0


def test_crossing_per_density_and_unsorted_input():
    s = pd.concat([_summary({1.0: 0.85, NO_NOISE: 0.97, 4.0: 0.95}, n=10), _summary({NO_NOISE: 0.8, 4.0: 0.7}, n=80)])
    out = accuracy_crossing(s)
    assert out["n_particles"].tolist() == [10, 80]
    assert out["snr_cross"].iloc[0] == pytest.approx(2.0) and np.isnan(out["snr_cross"].iloc[1])


# ---------- the summary table ----------


def test_summarise_gives_mean_sd_min_max_and_count_ignoring_nan():
    rows = pd.DataFrame({
        "n_particles": [10, 10, 10, 20], "snr": [2.0, 2.0, 2.0, 2.0], "density_per_um2": [0.04, 0.04, 0.04, 0.08],
        "accuracy": [0.8, 1.0, np.nan, 0.5], "recall": [0.9, 0.7, 0.8, 0.6],
    })
    s = summarise(rows, metrics=("accuracy", "recall")).set_index("n_particles")
    assert s.loc[10, "accuracy_mean"] == pytest.approx(0.9) and s.loc[10, "accuracy_n"] == 2
    assert s.loc[10, "accuracy_min"] == 0.8 and s.loc[10, "accuracy_max"] == 1.0
    assert s.loc[10, "accuracy_sd"] == pytest.approx(np.std([0.8, 1.0], ddof=1))
    assert s.loc[10, "recall_mean"] == pytest.approx(0.8) and s.loc[10, "recall_n"] == 3
    assert s.loc[20, "accuracy_mean"] == 0.5 and np.isnan(s.loc[20, "accuracy_sd"])
    assert s.loc[10, "density_per_um2"] == 0.04


def test_summarise_orders_cleanest_video_first():
    rows = pd.DataFrame({"n_particles": [10, 10, 10], "snr": [1.0, NO_NOISE, 8.0], "density_per_um2": 0.04,
                         "recall": [0.5, 1.0, 0.9]})
    assert summarise(rows, ("recall",))["snr"].tolist() == [NO_NOISE, 8.0, 1.0]


# ---------- one run and the grid ----------


def test_the_grid_is_the_one_asked_for():
    assert SNRS == (NO_NOISE, 8.0, 5.0, 3.0, 2.0, 1.5, 1.0)
    assert DENSITIES == (10, 20, 40, 80)
    assert SEEDS == (3, 4, 5, 6, 7) and not set(SEEDS) & set(TUNING_SEEDS)


def test_no_noise_video_is_the_clean_rendering():
    sim = SimConfig(n_particles=5, n_frames=5, seed=1)
    clean, truth = make_video(sim, noisy=False)
    noisy, truth2 = make_video(sim, noisy=True)
    pd.testing.assert_frame_equal(truth, truth2)  # same paths either way
    assert np.allclose(clean.min(), sim.background)  # no grain at all
    assert not np.allclose(noisy, clean)


def test_run_one_reports_settings_and_metrics():
    row = run_one(10, NO_NOISE, 3, n_frames=30)
    assert (row["n_particles"], row["seed"], row["n_frames"]) == (10, 3, 30) and math.isinf(row["snr"])
    assert row["density_per_um2"] == pytest.approx(10 / 256)  # 16 x 16 um field
    assert row["precision"] == 1.0  # no noise: no false spots
    assert row["n_visible_particles"] <= 10  # the grader's count does not overwrite the grid's n_particles
    assert row["seconds"] > 0
    for key in ("recall", "purity", "recovered", "accuracy", "recovered_isolated", "accuracy_crowded"):
        assert key in row


def test_grid_is_deterministic_apart_from_run_time():
    a = run_grid((NO_NOISE, 2.0), (10,), (3,), n_frames=25, progress=False).drop(columns="seconds")
    b = run_grid((NO_NOISE, 2.0), (10,), (3,), n_frames=25, progress=False).drop(columns="seconds")
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 2


def test_compare_settings_runs_the_four_combinations_on_the_same_video():
    rows = compare_settings((3,), (2.0,), (10,), progress=False)
    assert sorted(zip(rows["memory"], rows["alpha_threshold"])) == [(1, 1.3), (1, 1.5), (2, 1.3), (2, 1.5)]
    assert rows["recall"].nunique() == 1  # detection is shared, so detection metrics are identical
    same_memory = rows[rows["memory"] == 1]
    assert same_memory["purity"].nunique() == 1  # the threshold changes labels only


# ---------- the command ----------


@pytest.fixture(scope="module")
def quick_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("sweep")
    code = main(["--quick", "--results-dir", str(out / "results"), "--figures-dir", str(out / "figures")])
    return code, out


def test_quick_command_writes_tables_and_figures(quick_run):
    code, out = quick_run
    assert code == 0
    rows = pd.read_csv(out / "results" / "sweep.csv")
    assert len(rows) == 4  # 2 SNRs x 2 densities x 1 seed
    assert {"n_particles", "snr", "seed", "seconds", "recall", "purity", "recovered", "accuracy"} <= set(rows.columns)
    assert np.isinf(rows["snr"]).sum() == 2  # "no noise" survives the CSV round trip as inf
    summary = pd.read_csv(out / "results" / "sweep_summary.csv")
    assert len(summary) == 4 and "accuracy_mean" in summary.columns
    assert len(pd.read_csv(out / "results" / "accuracy_crossing.csv")) == 2
    for name in ("metrics_vs_snr", "crowding", "example_tracks", "detection_failure"):
        png = out / "figures" / f"{name}.png"
        assert png.exists() and png.stat().st_size > 10_000, name


def test_quick_compare_writes_its_table(tmp_path):
    assert main(["--quick", "--compare", "--results-dir", str(tmp_path)]) == 0
    rows = pd.read_csv(tmp_path / "compare.csv")
    assert set(rows["seed_set"]) == {"tuning", "held-out"}
    assert set(rows.loc[rows["seed_set"] == "tuning", "seed"]) == {TUNING_SEEDS[0]}


# ---------- independence ----------


def test_sweep_gives_the_truth_only_to_validate():
    """In the source, the truth table is passed to evaluate() and nowhere else in the analysis chain."""
    tree = ast.parse(SWEEP_SOURCE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"detect", "link", "classify"}:
            names = {n.id for arg in node.args for n in ast.walk(arg) if isinstance(n, ast.Name)}
            names |= {n.value for arg in node.args for n in ast.walk(arg) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
            assert "truth" not in names, ast.unparse(node)


def test_main_is_guarded():
    assert 'if __name__ == "__main__":' in SWEEP_SOURCE.read_text(encoding="utf-8")


def test_accuracy_on_too_few_labelled_tracks_does_not_count():
    """SNR 1 with a mean accuracy of 1.0 from 6 labelled tracks is treated as unmeasurable."""
    s = _summary({NO_NOISE: 0.95, 1.5: 0.92, 1.0: 1.0}, n=80)
    s["accuracy_ok"] = [True, True, False]
    out = accuracy_crossing(s)
    assert np.isnan(out["snr_cross"].iloc[0]) and "too few tracks labelled" in out["note"].iloc[0]


def test_summarise_counts_labelled_tracks_against_the_minimum():
    rows = pd.DataFrame({"n_particles": [10] * 4, "snr": [2.0, 2.0, 1.0, 1.0], "density_per_um2": 0.04,
                         "accuracy": [1.0, 1.0, 1.0, np.nan], "n_graded": [15, 6, 3, 0]})
    s = summarise(rows, ("accuracy", "n_graded")).set_index("snr")
    assert s.loc[2.0, "n_graded_total"] == 21 and s.loc[2.0, "accuracy_ok"]
    assert s.loc[1.0, "n_graded_total"] == 3 and not s.loc[1.0, "accuracy_ok"]