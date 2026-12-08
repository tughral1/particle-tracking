"""Step 3: join the spots of successive frames into tracks, one per torch.

Physical picture: from the rooftop, you see where each torch is in one photo and where the
torches are in the next. Each torch has moved only a little, so you join it to the nearest
glow in the next photo. A torch hidden for one photo can be picked up again in the photo after.
Glows that appear for only a few photos are flicker in the camera, not torches, and are dropped.

This module sees only the detection table (frame, x, y, mass). It never reads the answer key
(NFR2). The joining itself is trackpy's `link`: it pairs spots so that the total distance moved
is smallest, solving each cluster of nearby candidates together.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pandas as pd
import trackpy

from .config import AnalysisConfig

REQUIRED = ["frame", "x", "y"]


def link_detections(detections: pd.DataFrame, search_range: float, memory: int) -> pd.DataFrame:
    """Join each spot to the nearest spot in the next frame, if it moved less than `search_range` px.

    A torch that is missed for up to `memory` frames keeps its track if it reappears within
    `search_range` px of where it was last seen. Returns a copy of the table with a `particle`
    column: the track number of each spot.
    """
    _check_columns(detections)
    if len(detections) == 0:
        out = detections.copy()
        out["particle"] = pd.Series(dtype=np.int64)
        return out
    with _trackpy_silenced():
        tracks = trackpy.link(detections.copy(), search_range=search_range, memory=memory)
    return tracks.astype({"particle": np.int64})


def drop_short_tracks(tracks: pd.DataFrame, min_length: int) -> pd.DataFrame:
    """Drop tracks seen in fewer than `min_length` frames: brief flickers of noise, not torches."""
    lengths = tracks.groupby("particle")["frame"].transform("size")
    return tracks[lengths >= min_length]


def link(detections: pd.DataFrame, cfg: AnalysisConfig | None = None) -> pd.DataFrame:
    """Turn a table of spots (frame, x, y, mass) into tracks: one `particle` number per torch.

    Links frame to frame, drops short tracks, then numbers the tracks 0, 1, 2, ... in the order
    they first appear. Returns the rows sorted by track and frame. The input is not changed.
    """
    cfg = cfg or AnalysisConfig()
    tracks = link_detections(detections, cfg.search_range, cfg.memory)
    tracks = drop_short_tracks(tracks, cfg.min_track_length)
    return _renumber(tracks)


def _renumber(tracks: pd.DataFrame) -> pd.DataFrame:
    """Number tracks 0, 1, 2, ... by their first frame (then first x, y), so the ids are stable."""
    if len(tracks) == 0:
        return tracks.reset_index(drop=True)
    firsts = tracks.sort_values(["frame", "x", "y"]).groupby("particle", sort=False).head(1)
    new_id = pd.Series(np.arange(len(firsts), dtype=np.int64), index=firsts["particle"].to_numpy())
    out = tracks.copy()
    out["particle"] = new_id.loc[out["particle"].to_numpy()].to_numpy()
    return out.sort_values(["particle", "frame"]).reset_index(drop=True)


def _check_columns(detections: pd.DataFrame) -> None:
    """Fail early, with a plain message, if the table does not look like detections."""
    missing = [c for c in REQUIRED if c not in detections.columns]
    if missing:
        raise ValueError(f"detections are missing the column(s) {missing}")


@contextmanager
def _trackpy_silenced() -> Iterator[None]:
    """Hide trackpy's 'Frame N: k trajectories present' messages, then restore its log level.

    Also hides one pandas deprecation notice raised inside trackpy 0.7 (its own use of
    `sort_values(inplace=True)`); it is not about our code.
    """
    logger = logging.getLogger("trackpy")
    level = logger.level
    logger.setLevel(logging.WARNING)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The inplace keyword in DataFrame.sort_values")
            yield
    finally:
        logger.setLevel(level)
