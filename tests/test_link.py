"""Tests for link.py: joining spots into tracks, one per torch, without the answer key.

The tests build videos and truth with simulate.py and grade the tracks against the truth. Only
the tests see the truth; the linker receives the detection table alone.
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
from scipy.spatial import cKDTree

from particle_tracking import link as link_module
from particle_tracking.config import AnalysisConfig, SimConfig
from particle_tracking.detect import detect
from particle_tracking.link import drop_short_tracks, link, link_detections
from particle_tracking.simulate import render_clean, render_frames, simulate, simulate_trajectories
from particle_tracking.validate import assign_owners, isolated_particles, track_metrics

LINK_SOURCE = Path(link_module.__file__)


# ---------- grader: the official metrics in validate.py ----------


def grade_tracks(truth: pd.DataFrame, tracks: pd.DataFrame, cutoff: float = 3.0) -> dict:
    """Official track metrics (validate.track_metrics): purity, switches, recovered (G3: one
    switch-free track holds >= 80% of the particle's visible frames), one_track (T3's lenient
    version), coverage, fragments, spurious and n_tracks."""
    return track_metrics(truth, assign_owners(truth, tracks, cutoff))


def grade_isolated(truth: pd.DataFrame, tracks: pd.DataFrame) -> dict:
    """Recovered share of the isolated particles only (the linker without the crowding limit)."""
    keep = isolated_particles(truth)
    m = track_metrics(truth, assign_owners(truth, tracks), keep)
    return {"n": len(keep), "recovered": m["recovered_isolated"]}


def default_run(snr: float | None, seed: int, cfg: AnalysisConfig | None = None):
    """Default video at an SNR (None = noise-free), detected and linked. Returns (truth, tracks)."""
    sim = SimConfig(snr=snr or 8.0, seed=seed)
    rng = np.random.default_rng(seed)
    truth = simulate_trajectories(sim, rng)
    video = render_clean(truth, sim) if snr is None else render_frames(truth, sim, rng)
    cfg = cfg or AnalysisConfig()
    return truth, link(detect(video, cfg), cfg)


def _detections(points: list[tuple[int, float, float]]) -> pd.DataFrame:
    """Hand-made detection table: (frame, x, y) per row, mass 100."""
    return pd.DataFrame(
        {
            "frame": np.array([p[0] for p in points], dtype=np.int64),
            "x": [float(p[1]) for p in points],
            "y": [float(p[2]) for p in points],
            "mass": 100.0,
        }
    )


def _line(x0: float, y0: float, vx: float, vy: float, frames) -> list[tuple[int, float, float]]:
    return [(f, x0 + vx * f, y0 + vy * f) for f in frames]


# ---------- 1. noise-free tracks are linked without identity switches ----------


def _separated_truth(seed: int, n_frames: int = 30) -> tuple[pd.DataFrame, SimConfig]:
    """A 5x5 grid 25 px apart: rows 0, 2, 4 directed (+x at 1 px/frame), rows 1, 3 diffusive.

    Every particle diffuses with D = 0.3 px^2/frame (step SD 0.77 px per axis), as in the default.
    """
    cfg = SimConfig(width=170, height=140, n_frames=n_frames, n_particles=25, seed=seed)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(25):
        r, c = divmod(i, 5)
        start = np.array([15.0 + 25 * c, 20.0 + 25 * r])
        v = np.array([1.0, 0.0]) if r % 2 == 0 else np.zeros(2)
        steps = rng.normal(0, np.sqrt(2 * 0.3), size=(n_frames - 1, 2)) + v
        path = np.vstack([start, start + np.cumsum(steps, axis=0)])
        for f in range(n_frames):
            rows.append((f, i, path[f, 0], path[f, 1], "directed" if r % 2 == 0 else "diffusive", True))
    truth = pd.DataFrame(rows, columns=["frame", "particle", "x", "y", "motion", "visible"])
    return truth, cfg


@pytest.mark.parametrize("seed", [21, 22, 23])
def test_noise_free_separated_particles_link_without_switches(seed):
    truth, cfg = _separated_truth(seed)
    # the set-up really is well separated (closest pair >= 10 px in every frame)
    for _, tf in truth.groupby("frame"):
        d, _ = cKDTree(tf[["x", "y"]].to_numpy()).query(tf[["x", "y"]].to_numpy(), k=2)
        assert d[:, 1].min() >= 10
    tracks = link(detect(render_clean(truth, cfg)))
    g = grade_tracks(truth, tracks)
    assert g["n_tracks"] == 25
    assert g["purity"] == 1.0
    assert g["switches"] == 0
    assert g["fragments"] == 0
    assert g["coverage"] == 1.0  # every particle is one track over all 30 frames


def test_two_parallel_torches_keep_their_own_tracks():
    """Known answer: two torches 6 px apart moving side by side at 2 px/frame."""
    a = _line(10.0, 20.0, 2.0, 0.0, range(10))
    b = _line(10.0, 26.0, 2.0, 0.0, range(10))
    tracks = link(_detections(a + b))
    assert tracks["particle"].nunique() == 2
    for pid, tr in tracks.groupby("particle"):
        assert len(tr) == 10
        assert tr["y"].nunique() == 1  # never jumps to the other torch


def test_track_ids_are_numbered_by_first_appearance():
    late = _line(50.0, 50.0, 1.0, 0.0, range(3, 13))
    early = _line(10.0, 10.0, 1.0, 0.0, range(0, 10))
    tracks = link(_detections(late + early))
    first = tracks.groupby("particle")["frame"].min()
    assert list(first.index) == [0, 1]
    assert first.loc[0] == 0 and first.loc[1] == 3
    assert tracks["particle"].dtype == np.int64
    assert tracks.index.equals(pd.RangeIndex(len(tracks)))
    assert tracks.equals(tracks.sort_values(["particle", "frame"]).reset_index(drop=True))


def test_a_jump_larger_than_search_range_starts_a_new_track():
    pts = _line(10.0, 10.0, 1.0, 0.0, range(6)) + _line(30.0, 10.0, 1.0, 0.0, range(6, 12))
    cfg = AnalysisConfig(min_track_length=1)
    assert link(_detections(pts), cfg)["particle"].nunique() == 2
    # but a 4.9 px step is still joined
    pts = _line(10.0, 10.0, 4.9, 0.0, range(10))
    assert link(_detections(pts), cfg)["particle"].nunique() == 1


# ---------- 2. a one-frame gap is bridged ----------


def test_one_frame_gap_is_bridged():
    pts = [p for p in _line(20.0, 30.0, 1.5, 0.5, range(12)) if p[0] != 6]
    other = _line(80.0, 80.0, -1.0, 0.0, range(12))
    tracks = link(_detections(pts + other))
    assert tracks["particle"].nunique() == 2
    mover = tracks[tracks["y"] < 50]
    assert mover["particle"].nunique() == 1
    assert sorted(mover["frame"]) == [f for f in range(12) if f != 6]


def test_one_frame_gap_is_bridged_in_a_rendered_video():
    """End to end: blank one frame of one particle in the image, detect, link: still one track."""
    truth, cfg = _separated_truth(seed=24, n_frames=20)
    hidden = (truth["particle"] == 12) & (truth["frame"] == 9)
    shown = truth.assign(visible=~hidden)
    tracks = link(detect(render_clean(shown, cfg)))
    g = grade_tracks(shown, tracks)
    assert g["n_tracks"] == 25 and g["fragments"] == 0 and g["switches"] == 0


def test_gap_longer_than_memory_splits_the_track():
    pts = [p for p in _line(20.0, 30.0, 1.0, 0.0, range(12)) if p[0] not in (5, 6)]
    cfg = AnalysisConfig(memory=1, min_track_length=1)
    assert link(_detections(pts), cfg)["particle"].nunique() == 2
    # with memory 2 the same two-frame gap is bridged
    assert link(_detections(pts), AnalysisConfig(memory=2, min_track_length=1))["particle"].nunique() == 1


def test_memory_zero_breaks_at_any_gap():
    pts = [p for p in _line(20.0, 30.0, 1.0, 0.0, range(12)) if p[0] != 4]
    assert link(_detections(pts), AnalysisConfig(memory=0, min_track_length=1))["particle"].nunique() == 2


# ---------- 3. short tracks are dropped ----------


def test_short_tracks_are_dropped_and_tracks_at_the_minimum_kept():
    four = _line(10.0, 10.0, 1.0, 0.0, range(4))
    five = _line(60.0, 60.0, 1.0, 0.0, range(5))
    tracks = link(_detections(four + five), AnalysisConfig(min_track_length=5))
    assert tracks["particle"].nunique() == 1
    assert len(tracks) == 5 and tracks["x"].min() >= 60.0


def test_track_length_counts_detections_not_frame_span():
    """A track seen in frames 0, 1, 3, 4 (gap at 2) has 4 detections, so min length 5 drops it."""
    pts = [p for p in _line(10.0, 10.0, 1.0, 0.0, range(5)) if p[0] != 2]
    assert len(link(_detections(pts), AnalysisConfig(min_track_length=5))) == 0
    assert len(link(_detections(pts), AnalysisConfig(min_track_length=4))) == 4


def test_drop_short_tracks_keeps_other_columns():
    tracks = pd.DataFrame({"frame": [0, 1, 0], "x": [1.0, 2.0, 5.0], "y": [0.0, 0.0, 0.0],
                           "mass": [1.0, 2.0, 3.0], "particle": [7, 7, 8]})
    out = drop_short_tracks(tracks, 2)
    assert list(out["particle"]) == [7, 7] and list(out.columns) == list(tracks.columns)


@pytest.mark.parametrize("seed", [11, 12])
def test_noise_only_video_leaves_almost_no_tracks(seed):
    """Pure grain gives about 4 false spots per frame (T2). They flicker at random places,
    so almost none survive five frames in a row within 5 px."""
    video, _ = simulate(SimConfig(n_particles=0, seed=seed))
    det = detect(video)
    assert len(det) > 100  # the false spots really are there
    unfiltered = link(det, AnalysisConfig(min_track_length=1))
    assert unfiltered["particle"].nunique() > 50
    assert link(det)["particle"].nunique() <= 1


# ---------- 4. independence (NFR2) ----------


def test_link_module_imports_nothing_that_holds_truth():
    tree = ast.parse(LINK_SOURCE.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(("." * node.level) + (node.module or ""))
    assert imported <= {"__future__", "logging", "warnings", "collections.abc", "contextlib", "numpy", "pandas",
                        "trackpy", ".config"}


def test_link_source_never_mentions_truth_files_or_columns():
    code = LINK_SOURCE.read_text(encoding="utf-8").lower()
    for word in ["truth", "simulate", "validate", "read_csv", "motion", "visible"]:
        assert word not in code, word


def test_importing_link_does_not_load_simulation_or_validation():
    out = subprocess.run(
        [sys.executable, "-c", "import sys, particle_tracking.link; "
         "print(sorted(m for m in sys.modules if m.startswith('particle_tracking')))"],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "particle_tracking.simulate" not in out
    assert "particle_tracking.validate" not in out


def test_link_signatures_take_only_detections_and_settings():
    assert list(inspect.signature(link).parameters) == ["detections", "cfg"]
    assert list(inspect.signature(link_detections).parameters) == ["detections", "search_range", "memory"]
    assert list(inspect.signature(drop_short_tracks).parameters) == ["tracks", "min_length"]


def test_link_does_not_change_its_input_and_is_deterministic():
    video, _ = simulate(SimConfig(snr=3.0, seed=4, n_frames=20))
    det = detect(video)
    before = det.copy()
    first = link(det)
    pd.testing.assert_frame_equal(det, before)
    pd.testing.assert_frame_equal(first, link(det.copy()))


def test_link_keeps_every_detection_column_and_value():
    video, _ = simulate(SimConfig(snr=8.0, seed=4, n_frames=15))
    det = detect(video)
    tracks = link(det, AnalysisConfig(min_track_length=1))
    assert list(tracks.columns) == ["frame", "x", "y", "mass", "particle"]
    key = ["frame", "x", "y", "mass"]
    pd.testing.assert_frame_equal(
        tracks[key].sort_values(key).reset_index(drop=True), det[key].sort_values(key).reset_index(drop=True)
    )
    # one spot per track per frame
    assert not tracks.duplicated(["particle", "frame"]).any()


# ---------- 5. measured performance against truth (default video) ----------

# Seeds 3-7 are held out: the linking settings were chosen on seeds 100 and 101.
# Measured means over seeds 3-7 are in 4-test-report.md; the floors sit below the worst seed.
SEEDS = [3, 4, 5, 6, 7]


@pytest.fixture(scope="module")
def default_grades():
    out = {}
    for snr in [None, 8.0]:
        for seed in SEEDS:
            truth, tracks = default_run(snr, seed)
            out[(snr, seed)] = (grade_tracks(truth, tracks), grade_isolated(truth, tracks))
    return out


@pytest.mark.parametrize("snr", [None, 8.0])
def test_default_video_linking_meets_floors(default_grades, snr):
    for seed in SEEDS:
        g, iso = default_grades[(snr, seed)]
        assert g["purity"] >= 0.85, (seed, g)
        assert g["spurious"] <= 2, (seed, g)
        assert iso["recovered"] == 1.0, (seed, iso)  # isolated torches are always one whole track
    # official G3 "recovered" (switch-free): 0.405 / 0.385 measured; T3's lenient one_track 0.585 / 0.570
    mean_recovered = np.mean([default_grades[(snr, s)][0]["recovered"] for s in SEEDS])
    assert mean_recovered >= 0.3
    mean_one_track = np.mean([default_grades[(snr, s)][0]["one_track"] for s in SEEDS])
    assert mean_one_track >= mean_recovered + 0.1  # crowding causes switches, not only breaks


def test_noise_free_isolated_particles_have_no_switches():
    """Every identity switch on the noise-free default video involves a crowded particle."""
    for seed in SEEDS:
        truth, tracks = default_run(None, seed)
        keep = isolated_particles(truth)
        assert len(keep) >= 3
        g = grade_tracks(truth[truth["particle"].isin(keep)], tracks[_tracks_following(truth, tracks, keep)])
        assert g["switches"] == 0 and g["fragments"] == 0 and g["purity"] == 1.0


def _tracks_following(truth: pd.DataFrame, tracks: pd.DataFrame, keep: np.ndarray) -> pd.Series:
    """Rows of the tracks whose points lie within 3 px of an isolated particle in some frame."""
    vis = truth[truth["particle"].isin(keep) & truth["visible"].astype(bool)]
    near_ids: set[int] = set()
    for f, tf in vis.groupby("frame"):
        df = tracks[tracks["frame"] == f]
        if len(df) == 0:
            continue
        d, _ = cKDTree(tf[["x", "y"]].to_numpy()).query(df[["x", "y"]].to_numpy())
        near_ids.update(df["particle"].to_numpy()[d <= 3.0].tolist())
    return tracks["particle"].isin(near_ids)


def test_linking_quality_falls_at_snr_1p5():
    """At SNR 1.5 a third of the spots are missed (T2), so tracks break into pieces."""
    truth8, tr8 = default_run(8.0, 3)
    truth15, tr15 = default_run(1.5, 3)
    g8, g15 = grade_tracks(truth8, tr8), grade_tracks(truth15, tr15)
    assert g15["coverage"] < g8["coverage"]
    assert g15["fragments"] > g8["fragments"]
    assert g15["purity"] >= 0.8  # the pieces are still mostly right


# ---------- 6. failure paths ----------


def test_empty_detections_give_empty_tracks_with_columns():
    empty = detect(np.zeros((3, 20, 20)))
    assert len(empty) == 0
    tracks = link(empty)
    assert list(tracks.columns) == ["frame", "x", "y", "mass", "particle"]
    assert len(tracks) == 0
    assert tracks["particle"].dtype == np.int64


def test_single_frame_gives_tracks_of_length_one():
    det = _detections([(0, 10.0, 10.0), (0, 30.0, 30.0)])
    assert link(det, AnalysisConfig(min_track_length=1))["particle"].nunique() == 2
    assert len(link(det)) == 0  # shorter than the default minimum of 5


@pytest.mark.parametrize("missing", ["frame", "x", "y"])
def test_missing_column_raises_value_error(missing):
    det = _detections([(0, 10.0, 10.0)]).drop(columns=missing)
    with pytest.raises(ValueError):
        link(det)


def test_all_spots_dropped_gives_empty_table():
    det = _detections(_line(10.0, 10.0, 1.0, 0.0, range(3)))
    tracks = link(det)
    assert len(tracks) == 0 and "particle" in tracks.columns


# ---------- the T1 TIFF follow-up ----------


def test_short_video_is_saved_as_frames_not_colour_planes(tmp_path):
    import tifffile
    import warnings

    from particle_tracking.simulate import save_simulation

    video, truth = simulate(SimConfig(width=40, height=40, n_frames=3, n_particles=2, seed=1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_simulation(video, truth, tmp_path)
    back = tifffile.imread(tmp_path / "video.tif")
    assert back.shape == (3, 40, 40)
    np.testing.assert_array_equal(back, video)
