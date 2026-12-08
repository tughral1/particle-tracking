"""Tests for validate.py: the official grader that compares analysis output with the answer key.

Every metric is checked on small hand-made cases whose answer can be worked out on paper, then
once end to end on simulated videos.
"""

from __future__ import annotations

import ast
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from particle_tracking import validate as validate_module
from particle_tracking.classify import classify
from particle_tracking.config import AnalysisConfig, SimConfig
from particle_tracking.detect import detect
from particle_tracking.link import link
from particle_tracking.simulate import simulate
from particle_tracking.validate import (
    assign_owners,
    classification_metrics,
    detection_metrics,
    evaluate,
    isolated_particles,
    label_table,
    match_frame,
    match_points,
    track_metrics,
    track_table,
)

VALIDATE_SOURCE = Path(validate_module.__file__)


# ---------- helpers: hand-made tables ----------


def _truth(rows: list[tuple]) -> pd.DataFrame:
    """Rows of (frame, particle, x, y[, motion[, visible]]); motion defaults to diffusive, visible to True."""
    full = [(r + ("diffusive", True)[len(r) - 4:]) if len(r) < 6 else r for r in rows]
    return pd.DataFrame(full, columns=["frame", "particle", "x", "y", "motion", "visible"])


def _points(rows: list[tuple]) -> pd.DataFrame:
    """Detections: rows of (frame, x, y)."""
    return pd.DataFrame(
        {"frame": np.array([r[0] for r in rows], dtype=np.int64), "x": [float(r[1]) for r in rows],
         "y": [float(r[2]) for r in rows], "mass": 100.0}
    )


def _tracks(rows: list[tuple]) -> pd.DataFrame:
    """Tracks: rows of (track, frame, x, y)."""
    return pd.DataFrame(
        {"frame": np.array([r[1] for r in rows], dtype=np.int64), "x": [float(r[2]) for r in rows],
         "y": [float(r[3]) for r in rows], "mass": 100.0, "particle": np.array([r[0] for r in rows], dtype=np.int64)}
    )


def _labels(pairs: list[tuple[int, str]]) -> pd.DataFrame:
    return pd.DataFrame({"particle": np.array([p for p, _ in pairs], dtype=np.int64), "label": [lab for _, lab in pairs]})


def _two_walkers(n_frames: int = 10) -> pd.DataFrame:
    """Torch 0 walks along y = 10 and torch 1 along y = 30, x = 10 + frame; far apart throughout."""
    rows = [(f, 0, 10.0 + f, 10.0) for f in range(n_frames)] + [(f, 1, 10.0 + f, 30.0) for f in range(n_frames)]
    return _truth(rows)


def _at(truth: pd.DataFrame, particle: int, frame: int) -> tuple[float, float]:
    row = truth[(truth["particle"] == particle) & (truth["frame"] == frame)].iloc[0]
    return float(row["x"]), float(row["y"])


# ---------- 1. the matcher ----------


def test_match_frame_prefers_more_matches_over_a_shorter_total():
    """T3 review case. Uncapped, the solver would pair T1-F0 (0.1 px) and T0-F1 (3.5 px, then
    discarded) because 3.6 < 2.9 + 2.9. Capped, both torches are matched within 3 px."""
    true_xy = np.array([[0.0, 0.0], [3.0, 0.0]])
    found_xy = np.array([[2.9, 0.0], [2.14, np.sqrt(12.25 - 2.14**2)]])
    ti, fi, d = match_frame(true_xy, found_xy, cutoff=3.0)
    assert sorted(zip(ti.tolist(), fi.tolist())) == [(0, 0), (1, 1)]
    np.testing.assert_allclose(sorted(d), [2.9, 2.9], atol=1e-3)


def test_match_frame_finds_the_optimal_pairing_where_greedy_fails():
    """Greedy (closest pair first) takes T1-F0 (1.1 px) and leaves T0 4.2 px from F1: one match.
    The optimal pairing T0-F0 (1.4), T1-F1 (1.7) matches both."""
    ti, fi, d = match_frame(np.array([[0.0, 0.0], [2.5, 0.0]]), np.array([[1.4, 0.0], [4.2, 0.0]]))
    assert list(zip(ti, fi)) == [(0, 0), (1, 1)]
    np.testing.assert_allclose(d, [1.4, 1.7])


def test_match_frame_cutoff_is_inclusive_and_never_exceeded():
    ti, _, d = match_frame(np.array([[0.0, 0.0]]), np.array([[3.0, 0.0]]), cutoff=3.0)
    assert len(ti) == 1 and d[0] == 3.0
    ti, _, _ = match_frame(np.array([[0.0, 0.0]]), np.array([[3.0001, 0.0]]), cutoff=3.0)
    assert len(ti) == 0


def test_match_frame_is_one_to_one_with_unequal_counts():
    true_xy = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]])
    ti, fi, _ = match_frame(true_xy, np.array([[0.4, 0.0]]))
    assert len(ti) == 1 and fi.tolist() == [0] and ti.tolist() == [1]  # the nearest torch gets the mark
    ti, fi, _ = match_frame(np.array([[0.4, 0.0]]), true_xy)
    assert ti.tolist() == [0] and fi.tolist() == [1]


def test_match_frame_with_nothing_to_match():
    for a, b in [(np.zeros((0, 2)), np.ones((2, 2))), (np.ones((2, 2)), np.zeros((0, 2))), (np.zeros((0, 2)), np.zeros((0, 2)))]:
        ti, fi, d = match_frame(a, b)
        assert len(ti) == len(fi) == len(d) == 0


def test_match_points_keeps_the_index_and_ignores_invisible_truth():
    truth = _truth([(0, 0, 10.0, 10.0), (0, 1, 20.0, 20.0, "diffusive", False), (1, 0, 11.0, 10.0)])
    pts = _points([(0, 10.5, 10.0), (0, 20.0, 20.0), (1, 11.0, 10.2), (2, 11.0, 10.0)])
    pts.index = [7, 3, 9, 1]
    m = match_points(truth, pts)
    assert m.index.tolist() == [7, 3, 9, 1]
    assert m["owner"].tolist() == [0, -1, 0, -1]  # invisible torch 1 and a frame with no truth
    np.testing.assert_allclose(m["error"].to_numpy(), [0.5, np.nan, 0.2, np.nan])
    assert m["owner"].dtype == np.int64


# ---------- 2. detection metrics ----------


def _detection_case():
    """Two torches over 3 frames plus an invisible third. Detections: offsets 0.3 and 0.4 px in
    frame 0, one exact hit and one false mark in frame 1, one exact hit and a mark on the invisible
    torch in frame 2 (torch 1 missed there)."""
    truth = _truth(
        [(0, 0, 10.0, 10.0), (0, 1, 30.0, 30.0), (1, 0, 11.0, 10.0), (1, 1, 31.0, 30.0),
         (2, 0, 12.0, 10.0), (2, 1, 32.0, 30.0), (2, 2, 50.0, 50.0, "directed", False)]
    )
    det = _points([(0, 10.3, 10.0), (0, 30.0, 30.4), (1, 11.0, 10.0), (1, 60.0, 60.0), (2, 12.0, 10.0), (2, 50.0, 50.0)])
    return truth, det


def test_detection_metrics_exact_on_a_hand_made_case():
    truth, det = _detection_case()
    m = detection_metrics(truth, det)
    assert (m["n_true"], m["n_detections"], m["n_matched"]) == (6, 6, 4)
    assert m["precision"] == pytest.approx(4 / 6, abs=1e-12)
    assert m["recall"] == pytest.approx(4 / 6, abs=1e-12)
    assert m["rms_error"] == pytest.approx(np.sqrt((0.3**2 + 0.4**2) / 4), abs=1e-12)  # 0.25 px


def test_detection_metrics_perfect_and_empty():
    truth, _ = _detection_case()
    exact = _points([(r.frame, r.x, r.y) for r in truth[truth["visible"]].itertuples()])
    m = detection_metrics(truth, exact)
    assert (m["precision"], m["recall"], m["rms_error"]) == (1.0, 1.0, 0.0)
    none = detection_metrics(truth, _points([]))
    assert np.isnan(none["precision"]) and none["recall"] == 0.0 and np.isnan(none["rms_error"])
    no_truth = detection_metrics(truth.assign(visible=False), exact)
    assert no_truth["precision"] == 0.0 and np.isnan(no_truth["recall"])


def test_detection_subsets_split_recall_and_error_by_crowding():
    """Torches 0 and 1 pass 5 px apart in frame 1 (crowded); torch 2 is alone (isolated)."""
    truth = _truth(
        [(0, 0, 10.0, 10.0), (0, 1, 30.0, 10.0), (0, 2, 80.0, 80.0),
         (1, 0, 18.0, 10.0), (1, 1, 23.0, 10.0), (1, 2, 81.0, 80.0)]
    )
    # torch 0 found both times; torch 1 found in frame 0 only (merged in frame 1); torch 2 found 0.6 px off once
    det = _points([(0, 10.0, 10.0), (0, 30.0, 10.0), (0, 80.6, 80.0), (1, 18.0, 10.0), (1, 81.0, 80.0)])
    iso = isolated_particles(truth)
    assert iso.tolist() == [2]
    m = detection_metrics(truth, det, isolated=iso)
    assert m["recall_isolated"] == 1.0 and m["recall_crowded"] == pytest.approx(3 / 4)
    assert m["rms_isolated"] == pytest.approx(np.sqrt(0.36 / 2))
    assert m["rms_crowded"] == 0.0


# ---------- 3. purity and identity switches ----------


def test_clean_tracks_are_pure_with_no_switches():
    truth = _two_walkers()
    tracks = _tracks([(t, f, *_at(truth, t, f)) for t in (0, 1) for f in range(10)])
    table = track_table(assign_owners(truth, tracks))
    assert table["owner"].tolist() == [0, 1]
    assert table["purity"].tolist() == [1.0, 1.0] and table["switches"].tolist() == [0, 0]
    m = track_metrics(truth, assign_owners(truth, tracks))
    assert (m["purity"], m["switches"], m["recovered"], m["one_track"], m["coverage"], m["fragments"], m["spurious"]) == (
        1.0, 0, 1.0, 1.0, 1.0, 0, 0)


def test_two_tracks_that_swap_torches_half_way():
    """Each track follows one torch for frames 0-4 and the other for 5-9: purity 0.5, one switch each,
    and neither torch is recovered (each track holds it for only half its frames)."""
    truth = _two_walkers()
    rows = [(0, f, *_at(truth, 0 if f < 5 else 1, f)) for f in range(10)] + [
        (1, f, *_at(truth, 1 if f < 5 else 0, f)) for f in range(10)]
    owned = assign_owners(truth, _tracks(rows))
    table = track_table(owned)
    assert table["purity"].tolist() == [0.5, 0.5] and table["switches"].tolist() == [1, 1]
    assert table["owner"].tolist() == [0, 0]  # a 5-5 tie goes to the smaller id
    m = track_metrics(truth, owned)
    assert (m["purity"], m["switches"], m["recovered"], m["one_track"], m["coverage"], m["fragments"]) == (
        0.5, 2, 0.0, 0.0, 0.5, 2)


def test_one_point_excursion_counts_two_switches_and_blocks_recovery():
    """Track 0 follows torch 0 but takes torch 1's spot in frame 5 (A-B-A); track 1 follows torch 1
    and misses frame 5. Torch 0 is held in 90% of its frames but by a track with a foreign point,
    so it is not recovered (G3); torch 1 is held cleanly in 90% and is recovered."""
    truth = _two_walkers()
    rows = [(0, f, *_at(truth, 1 if f == 5 else 0, f)) for f in range(10)] + [
        (1, f, *_at(truth, 1, f)) for f in range(10) if f != 5]
    owned = assign_owners(truth, _tracks(rows))
    table = track_table(owned)
    t0 = table.set_index("particle").loc[0]
    assert (t0["owner"], t0["owner_points"], t0["foreign_points"], t0["switches"]) == (0, 9, 1, 2)
    assert t0["purity"] == pytest.approx(0.9)
    m = track_metrics(truth, owned)
    assert m["recovered"] == 0.5  # torch 1 only
    assert m["one_track"] == 1.0  # the lenient T3 number counts both
    assert m["switches"] == 2 and m["fragments"] == 1  # torch 1 appears in two tracks
    assert m["purity"] == pytest.approx(18 / 19)
    assert m["coverage"] == pytest.approx(0.9)


def test_unmatched_points_are_impure_but_not_switches_and_do_not_block_recovery():
    """Frame 3 of the track is 5 px off (beyond the cut-off): one impure point, no switch."""
    truth = _two_walkers()
    rows = [(0, f, 10.0 + f, 10.0 + (5.0 if f == 3 else 0.0)) for f in range(10)]
    owned = assign_owners(truth, _tracks(rows))
    table = track_table(owned)
    assert table["matched_points"].iloc[0] == 9 and table["switches"].iloc[0] == 0
    assert table["purity"].iloc[0] == pytest.approx(0.9)
    m = track_metrics(truth[truth["particle"] == 0], owned)
    assert m["recovered"] == 1.0  # 9 of 10 frames, no foreign point


@pytest.mark.parametrize(("held", "recovered"), [(8, 1.0), (7, 0.0), (10, 1.0)])
def test_recovered_needs_80_percent_of_the_frames(held, recovered):
    truth = _two_walkers()[lambda t: t["particle"] == 0]
    rows = [(0, f, *_at(truth, 0, f)) for f in range(held)]
    m = track_metrics(truth, assign_owners(truth, _tracks(rows)))
    assert m["recovered"] == recovered and m["one_track"] == recovered
    assert m["coverage"] == pytest.approx(held / 10)


def test_recovered_counts_visible_frames_only():
    """A torch visible in 5 of 10 frames, all 5 in one track, is recovered."""
    truth = _two_walkers()[lambda t: t["particle"] == 0].copy()
    truth["visible"] = truth["frame"] < 5
    rows = [(0, f, *_at(truth, 0, f)) for f in range(5)]
    assert track_metrics(truth, assign_owners(truth, _tracks(rows)))["recovered"] == 1.0


def test_a_track_of_noise_is_spurious_and_has_no_owner():
    truth = _two_walkers()
    rows = [(0, f, *_at(truth, 0, f)) for f in range(10)] + [(1, f, 100.0, 100.0 + f) for f in range(6)]
    owned = assign_owners(truth, _tracks(rows))
    table = track_table(owned)
    assert table.set_index("particle").loc[1, "owner"] == -1
    m = track_metrics(truth, owned)
    assert m["spurious"] == 1 and m["n_tracks"] == 2
    assert m["purity"] == pytest.approx(10 / 16)
    assert m["recovered"] == 0.5  # torch 1 has no track at all


def test_track_subsets_split_purity_and_recovery():
    truth = _truth(
        [(f, 0, 10.0 + f, 10.0) for f in range(10)]
        + [(f, 1, 10.0 + f, 15.0) for f in range(10)]  # 5 px from torch 0: both crowded
        + [(f, 2, 80.0, 80.0 + f) for f in range(10)]  # alone
    )
    rows = [(0, f, *_at(truth, 0, f)) for f in range(10)] + [(1, f, *_at(truth, 2, f)) for f in range(10)]
    owned = assign_owners(truth, _tracks(rows))
    iso = isolated_particles(truth)
    m = track_metrics(truth, owned, iso)
    assert iso.tolist() == [2]
    assert m["recovered_isolated"] == 1.0 and m["recovered_crowded"] == 0.5
    assert m["purity_isolated"] == 1.0 and m["purity_crowded"] == 1.0


def test_track_metrics_with_no_tracks():
    truth = _two_walkers()
    m = track_metrics(truth, assign_owners(truth, _tracks([])))
    assert m["n_tracks"] == 0 and np.isnan(m["purity"]) and m["recovered"] == 0.0 and m["coverage"] == 0.0
    assert m["switches"] == 0 and m["fragments"] == 0 and m["spurious"] == 0


# ---------- 4. classification accuracy ----------


def _labelled_case():
    """Torch 0 directed, torch 1 diffusive, torch 2 directed; track 3 is noise.
    Labels: track 0 directed (right), track 1 directed (wrong), track 2 unclassified, track 3 diffusive."""
    truth = _truth(
        [(f, 0, 10.0 + f, 10.0, "directed", True) for f in range(10)]
        + [(f, 1, 10.0 + f, 40.0, "diffusive", True) for f in range(10)]
        + [(f, 2, 10.0 + f, 70.0, "directed", True) for f in range(10)]
    )
    rows = [(t, f, *_at(truth, t, f)) for t in (0, 1, 2) for f in range(10)] + [(3, f, 120.0, 120.0) for f in range(5)]
    labels = _labels([(0, "directed"), (1, "directed"), (2, "unclassified"), (3, "diffusive")])
    return truth, assign_owners(truth, _tracks(rows)), labels


def test_classification_accuracy_counts_only_labelled_owned_tracks():
    truth, owned, labels = _labelled_case()
    m = classification_metrics(truth, owned, labels)
    assert m["n_graded"] == 2
    assert m["accuracy"] == 0.5
    assert m["directed_correct"] == 1.0 and m["diffusive_correct"] == 0.0
    assert m["classified_tracks"] == 0.75
    assert m["classified_points"] == pytest.approx(25 / 35)


def test_label_table_marks_each_track():
    truth, owned, labels = _labelled_case()
    t = label_table(truth, owned, labels, isolated=np.array([0])).set_index("particle")
    assert t["true_motion"].tolist()[:3] == ["directed", "diffusive", "directed"]
    assert pd.isna(t["true_motion"].iloc[3])  # the noise track has no owner
    assert t["graded"].tolist() == [True, True, False, False]
    assert t["correct"].tolist() == [True, False, False, False]
    assert t["isolated"].tolist() == [True, False, False, False]


def test_classification_subsets_and_empty_cases():
    truth, owned, labels = _labelled_case()
    m = classification_metrics(truth, owned, labels, isolated=np.array([0]))
    assert m["accuracy_isolated"] == 1.0 and m["accuracy_crowded"] == 0.0
    none = classification_metrics(truth, owned, labels.assign(label="unclassified"))
    assert none["n_graded"] == 0 and np.isnan(none["accuracy"]) and none["classified_tracks"] == 0.0
    empty = classification_metrics(truth, assign_owners(truth, _tracks([])), _labels([]))
    assert empty["n_graded"] == 0 and np.isnan(empty["accuracy"]) and np.isnan(empty["classified_tracks"])


def test_labels_for_other_tracks_are_rejected():
    truth, owned, labels = _labelled_case()
    with pytest.raises(ValueError):
        classification_metrics(truth, owned, labels[labels["particle"] != 3])


# ---------- 5. isolation ----------


def test_isolation_uses_the_closest_approach_and_visible_torches_only():
    truth = _truth(
        [(0, 0, 10.0, 10.0), (0, 1, 30.0, 10.0), (1, 0, 10.0, 10.0), (1, 1, 15.9, 10.0),  # 5.9 px once
         (0, 2, 60.0, 60.0), (0, 3, 66.0, 60.0),  # exactly 6 px: still isolated
         (0, 4, 100.0, 100.0), (0, 5, 101.0, 100.0, "diffusive", False)]  # neighbour outside the picture
    )
    assert isolated_particles(truth).tolist() == [2, 3, 4]
    assert isolated_particles(truth, distance=6.5).tolist() == [4]


# ---------- 6. everything at once, and independence ----------


def test_evaluate_returns_every_metric_once():
    truth, owned, labels = _labelled_case()
    tracks = owned.drop(columns="owner")
    m = evaluate(truth, tracks[["frame", "x", "y", "mass"]], tracks, labels)
    for key in ["precision", "recall", "rms_error", "recall_isolated", "rms_crowded", "purity", "switches",
                "recovered", "recovered_isolated", "recovered_crowded", "one_track", "coverage", "accuracy",
                "accuracy_isolated", "accuracy_crowded", "classified_points", "n_particles", "n_isolated"]:
        assert key in m, key
    assert m["n_particles"] == 3 and m["n_isolated"] == 3
    assert m["accuracy"] == 0.5 and m["recall"] == 1.0 and m["precision"] == 30 / 35


def test_validate_imports_no_analysis_step():
    tree = ast.parse(VALIDATE_SOURCE.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add("." * node.level + (node.module or ""))
    assert imported <= {"__future__", "numpy", "pandas", "scipy.optimize", "scipy.spatial"}


def test_tiny_end_to_end_run_is_fast_and_accurate():
    """Architecture integration test: 5 particles, 30 frames, SNR 8, under 10 s and accuracy >= 0.9.

    One 5-track video is too small a sample for a 0.9 floor (one wrong label is 0.8: seed 9 has a
    30-frame traveller with alpha 1.48), so the floor is on five videos pooled (seeds 8-12)."""
    cfg = AnalysisConfig()
    correct = graded = 0
    for seed in range(8, 13):
        start = time.perf_counter()
        video, truth = simulate(SimConfig(n_particles=5, n_frames=30, snr=8.0, seed=seed))
        det = detect(video, cfg)
        tracks = link(det, cfg)
        m = evaluate(truth, det, tracks, classify(tracks, cfg))
        assert time.perf_counter() - start < 10.0
        assert m["recall"] >= 0.95 and m["n_graded"] >= 4
        correct += round(m["accuracy"] * m["n_graded"])
        graded += m["n_graded"]
    assert correct / graded >= 0.9


@pytest.fixture(scope="module")
def default_snr8():
    """Default video, held-out seeds 3-7, SNR 8: the official metrics per seed."""
    out = []
    for seed in [3, 4, 5, 6, 7]:
        video, truth = simulate(SimConfig(snr=8.0, seed=seed))
        det = detect(video)
        tracks = link(det)
        out.append(evaluate(truth, det, tracks, classify(tracks)))
    return pd.DataFrame(out)


def test_crowding_not_the_tracker_limits_recovery(default_snr8):
    """Isolated torches are always recovered and labelled right; crowded ones mostly are not recovered."""
    assert (default_snr8["recovered_isolated"] == 1.0).all()
    assert (default_snr8["accuracy_isolated"] == 1.0).all()
    assert (default_snr8["recall_isolated"] >= 0.99).all()
    assert default_snr8["recovered_crowded"].mean() < 0.5
    assert (default_snr8["recovered"] <= default_snr8["one_track"]).all()  # G3 is stricter than T3's number


def test_official_metrics_reproduce_the_t3_t4_numbers(default_snr8):
    """Purity, coverage and accuracy match the T3/T4 reports (seeds 3-7, SNR 8). Recall is about
    0.01 higher than T2's 0.920 because the capped matcher no longer loses close pairs."""
    mean = default_snr8.mean(numeric_only=True)
    assert mean["purity"] == pytest.approx(0.927, abs=0.001)
    assert mean["coverage"] == pytest.approx(0.773, abs=0.001)
    assert mean["accuracy"] == pytest.approx(0.977, abs=0.001)
    assert mean["one_track"] == pytest.approx(0.570, abs=0.001)
    assert 0.920 <= mean["recall"] <= 0.935
