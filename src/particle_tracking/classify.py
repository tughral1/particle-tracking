"""Step 4: tell the wanderers from the travellers, using each track's mean squared displacement.

Physical picture: for every torch, ask "after tau photos, how far has it got from where it was,
on average?" A wanderer (diffusion) drifts away slowly: its squared distance grows in
proportion to tau. A traveller (directed transport) walks steadily: its distance grows in
proportion to tau, so its squared distance grows with tau squared. Plotting the squared distance
against tau on log-log axes turns both into straight lines, and the slope (alpha) says which
kind of torch it is: about 1 for a wanderer, about 2 for a traveller.

This module sees only the track table (particle, frame, x, y). It never reads the answer key
(NFR2).

Two choices, made on the practice seeds 100-101 (see .pipeline/T4/2-design.md):
- Lag 1 is left out of the fit. Every measured position is a little off (localisation error),
  which adds the same constant to the squared distance at every lag. That constant matters most
  at lag 1, where the real movement is smallest, and it would make travellers look like
  wanderers.
- Tracks shorter than 20 detections are labelled "unclassified": a slope fitted to so few points
  is mostly noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import AnalysisConfig

DIRECTED = "directed"
DIFFUSIVE = "diffusive"
UNCLASSIFIED = "unclassified"

REQUIRED = ["particle", "frame", "x", "y"]
COLUMNS = ["particle", "n_points", "n_lags", "alpha", "D", "fit_r2", "label"]


def msd(track: pd.DataFrame, max_lag: int) -> pd.DataFrame:
    """How far one torch gets, on average, after 1, 2, ... max_lag frames (mean squared distance).

    The positions are laid out on a timeline by frame number, with a blank where the torch was
    missed. For each lag tau, the squared distance is averaged over every pair of detections that
    are exactly tau frames apart, so a bridged gap never makes a 2-frame step count as a 1-frame
    step.

    Returns one row per lag that has at least one pair: lag (frames), msd (px^2), n_pairs.
    """
    frames = track["frame"].to_numpy(dtype=np.int64)
    if len(np.unique(frames)) != len(frames):
        raise ValueError("a track has two positions in the same frame")
    start = int(frames.min()) if len(frames) else 0
    span = int(frames.max()) - start + 1 if len(frames) else 0
    x = np.full(span, np.nan)
    y = np.full(span, np.nan)
    x[frames - start] = track["x"].to_numpy(dtype=np.float64)
    y[frames - start] = track["y"].to_numpy(dtype=np.float64)

    lags, means, counts = [], [], []
    for lag in range(1, min(max_lag, span - 1) + 1):
        squared = (x[lag:] - x[:-lag]) ** 2 + (y[lag:] - y[:-lag]) ** 2
        squared = squared[~np.isnan(squared)]  # pairs where either end was missed
        if len(squared):
            lags.append(lag)
            means.append(float(squared.mean()))
            counts.append(len(squared))
    return pd.DataFrame(
        {
            "lag": np.array(lags, dtype=np.int64),
            "msd": np.array(means, dtype=np.float64),
            "n_pairs": np.array(counts, dtype=np.int64),
        }
    )


def fit_msd(lags: np.ndarray, msd_values: np.ndarray) -> tuple[float, float, float]:
    """Fit MSD = 4 D lag^alpha as a straight line on log-log axes: the slope is alpha.

    log(MSD) = log(4D) + alpha * log(lag), fitted by least squares. Returns (alpha, D, r2):
    D in px^2/frame (a true diffusion coefficient only when alpha = 1; for a traveller it is just
    the size of the curve), and r2, the share of the spread in log(MSD) the line explains (1 = a
    perfect line). Lags whose MSD is zero cannot be logged and are skipped; with fewer than two
    usable lags, every result is NaN.
    """
    lags = np.asarray(lags, dtype=np.float64)
    values = np.asarray(msd_values, dtype=np.float64)
    usable = values > 0
    if usable.sum() < 2:
        return float("nan"), float("nan"), float("nan")
    log_lag, log_msd = np.log(lags[usable]), np.log(values[usable])
    alpha, intercept = np.polyfit(log_lag, log_msd, 1)
    residual = log_msd - (alpha * log_lag + intercept)
    spread = float(((log_msd - log_msd.mean()) ** 2).sum())
    r2 = 1.0 - float((residual**2).sum()) / spread if spread > 0 else float("nan")
    return float(alpha), float(np.exp(intercept) / 4.0), r2


def classify_track(track: pd.DataFrame, cfg: AnalysisConfig) -> dict:
    """Decide whether one torch wanders (diffusive) or travels (directed), from the slope of its MSD.

    Tracks with fewer than `cfg.min_classify_length` detections are "unclassified". Otherwise the
    MSD is fitted over lags cfg.msd_min_lag .. min(cfg.msd_max_lag, n // 2), where n is the number
    of detections, and the track is directed if alpha > cfg.alpha_threshold. `n_lags` counts the
    lags in that window that have pairs (a lag with MSD exactly 0, possible only without noise, is
    counted but cannot be fitted).
    """
    n = len(track)
    result = {"n_points": n, "n_lags": 0, "alpha": np.nan, "D": np.nan, "fit_r2": np.nan, "label": UNCLASSIFIED}
    if n < cfg.min_classify_length:
        return result
    curve = msd(track, min(cfg.msd_max_lag, n // 2))
    curve = curve[curve["lag"] >= cfg.msd_min_lag]
    alpha, d, r2 = fit_msd(curve["lag"].to_numpy(), curve["msd"].to_numpy())
    result.update(n_lags=len(curve), alpha=alpha, D=d, fit_r2=r2)
    if not np.isnan(alpha):
        result["label"] = DIRECTED if alpha > cfg.alpha_threshold else DIFFUSIVE
    return result


def classify(tracks: pd.DataFrame, cfg: AnalysisConfig | None = None) -> pd.DataFrame:
    """Label every track (diffusive, directed or unclassified) and report alpha, D and the fit quality.

    Takes the table from `link()` (particle, frame, x, y; other columns are ignored). Returns one
    row per track, sorted by track number: particle, n_points, n_lags, alpha, D, fit_r2, label.
    The input is not changed.
    """
    cfg = cfg or AnalysisConfig()
    missing = [c for c in REQUIRED if c not in tracks.columns]
    if missing:
        raise ValueError(f"tracks are missing the column(s) {missing}")
    rows = []
    for particle, track in tracks.groupby("particle", sort=True):
        rows.append({"particle": particle, **classify_track(track, cfg)})
    if not rows:
        return _empty()
    out = pd.DataFrame(rows, columns=COLUMNS)
    return out.astype({"particle": np.int64, "n_points": np.int64, "n_lags": np.int64})


def _empty() -> pd.DataFrame:
    """A results table with the classification columns and no rows."""
    return pd.DataFrame(
        {
            "particle": pd.Series(dtype=np.int64),
            "n_points": pd.Series(dtype=np.int64),
            "n_lags": pd.Series(dtype=np.int64),
            "alpha": pd.Series(dtype=np.float64),
            "D": pd.Series(dtype=np.float64),
            "fit_r2": pd.Series(dtype=np.float64),
            "label": pd.Series(dtype=str),
        }
    )
