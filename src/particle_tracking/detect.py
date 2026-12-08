"""Step 2: find the glowing spots in each frame, with sub-pixel centres.

Physical picture: looking down at the dark square, you spot each torch as a fuzzy glow in the
grainy picture and point at the middle of the glow. This module sees only the images. It never
reads the answer key (NFR2).

Three steps per frame:
1. Smooth: blur with a spot-sized Gaussian so the grain averages out, then subtract the wide
   local mean so the background glow becomes zero.
2. Find peaks: keep points that are the brightest in their neighbourhood and stand clearly
   above the noise, measured in the frame itself.
3. Refine: take the brightness-weighted centre (centroid) of the raw pixels around each peak,
   re-centre the window and repeat until it stops moving.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage

from .config import AnalysisConfig

COLUMNS = ["frame", "x", "y", "mass"]


def smooth_frame(frame: np.ndarray, psf_sigma: float) -> np.ndarray:
    """Average the grain away over a spot-sized patch, then remove the background glow.

    A Gaussian blur as wide as a spot (a matched filter) keeps spots and cancels most of the
    pixel-to-pixel noise. Subtracting a wide box average (about 12 sigma across) removes the
    slowly varying background, so empty areas sit near zero.
    """
    img = frame.astype(np.float64)
    box = _box_size(psf_sigma)
    return ndimage.gaussian_filter(img, psf_sigma) - ndimage.uniform_filter(img, box)


def _box_size(psf_sigma: float) -> int:
    """Width in px of the background box: about 12 spot sigmas, always odd."""
    return 2 * int(np.ceil(6 * psf_sigma)) + 1


def pixel_noise(frame: np.ndarray) -> float:
    """Estimate the camera grain (noise SD per pixel, in photons) from the image itself.

    Neighbouring pixels share the same smooth glow, so their difference is almost pure noise
    (with SD sqrt(2) times the pixel noise). The median absolute difference, times 1.4826,
    gives that SD robustly: the few steep pixels at the edges of spots barely move a median.
    """
    img = frame.astype(np.float64)
    diffs = np.concatenate([np.diff(img, axis=0).ravel(), np.diff(img, axis=1).ravel()])
    if diffs.size == 0:
        return 0.0
    return 1.4826 * float(np.median(np.abs(diffs))) / np.sqrt(2.0)


@lru_cache(maxsize=16)
def noise_gain_map(shape: tuple[int, int], psf_sigma: float) -> np.ndarray:
    """How much grain survives `smooth_frame` at each pixel, per unit of pixel noise.

    Smoothing averages many independent noisy pixels, so the grain shrinks (to about 0.21 of
    the pixel noise for sigma = 1.3). Near the edges the filters fill in the missing outside
    pixels by mirroring the image, so the same noisy pixels are counted twice, and less grain
    cancels: about 1.4 times more noise along an edge and 2 times more in a corner. Without
    this map, half of all false spots appear in a thin band at the border.

    How: both filters work along rows and columns separately, so for each axis we build the
    matrix of weights each output pixel gives each input pixel (by filtering an identity
    matrix). For independent noise of SD 1, the variance at a pixel is the sum of its squared
    weights in the combined filter (Gaussian minus box), which splits into products of
    per-axis sums.
    """
    box = _box_size(psf_sigma)
    sums = []
    for n in shape:
        eye = np.eye(n)
        g = ndimage.gaussian_filter1d(eye, psf_sigma, axis=0)  # g[i, j]: weight of input j in output i
        u = ndimage.uniform_filter1d(eye, box, axis=0)
        sums.append(((g * g).sum(axis=1), (g * u).sum(axis=1), (u * u).sum(axis=1)))
    (gg_r, gu_r, uu_r), (gg_c, gu_c, uu_c) = sums
    variance = np.outer(gg_r, gg_c) - 2 * np.outer(gu_r, gu_c) + np.outer(uu_r, uu_c)
    gain = np.sqrt(np.clip(variance, 0.0, None))
    gain.flags.writeable = False  # cached and shared between calls
    return gain


def find_peaks(
    smoothed: np.ndarray, noise: np.ndarray | float, threshold: float, separation: int
) -> tuple[np.ndarray, np.ndarray]:
    """Find candidate spots: local brightness maxima that stand out from the noise.

    A pixel counts if it is the brightest within `separation` px (a square window) and lies
    more than `threshold` times `noise` (the SD of the smoothed grain at that pixel, an array
    or one number) above zero, which is where `smooth_frame` puts the background. A tiny floor
    on the noise (0.001 photons) stops floating-point rounding in a perfectly clean image from
    being mistaken for spots. Returns (rows, cols), brightest first.
    """
    level = threshold * np.maximum(noise, 1e-3)
    is_max = smoothed == ndimage.maximum_filter(smoothed, size=2 * separation + 1)
    rows, cols = np.nonzero(is_max & (smoothed > level))
    order = np.argsort(-smoothed[rows, cols], kind="stable")
    return rows[order], cols[order]


def refine_centre(
    frame: np.ndarray, row: int, col: int, background: float, radius: int
) -> tuple[float, float, float]:
    """Find the middle of one glow: the brightness-weighted average position of its pixels.

    Starts from the peak pixel, takes the window of +-`radius` px around the current estimate,
    weights each pixel by its photons above the background (negative values count as zero), and
    moves the window to the new centre until it shifts by less than 0.001 px. The window is cut
    at the image edge, so spots touching the edge are pulled slightly inward.

    Returns (x, y, mass): x = column and y = row in px, and mass = photons above the background
    in the final window.
    """
    height, width = frame.shape
    x, y, mass = float(col), float(row), 0.0
    for _ in range(20):
        cx, cy = int(round(x)), int(round(y))
        r0, r1 = max(cy - radius, 0), min(cy + radius + 1, height)
        c0, c1 = max(cx - radius, 0), min(cx + radius + 1, width)
        weights = np.clip(frame[r0:r1, c0:c1].astype(np.float64) - background, 0.0, None)
        total = float(weights.sum())
        if total <= 0.0:
            break
        rows, cols = np.mgrid[r0:r1, c0:c1]
        new_x = float((weights * cols).sum() / total)
        new_y = float((weights * rows).sum() / total)
        moved = max(abs(new_x - x), abs(new_y - y))
        x, y, mass = new_x, new_y, total
        if moved < 1e-3:
            break
    return x, y, mass


def locate_frame(frame: np.ndarray, cfg: AnalysisConfig) -> pd.DataFrame:
    """Find every spot in one image and return its centre (x, y) and brightness (mass)."""
    smoothed = smooth_frame(frame, cfg.psf_sigma)
    noise = pixel_noise(frame) * noise_gain_map(frame.shape, cfg.psf_sigma)
    rows, cols = find_peaks(smoothed, noise, cfg.threshold, cfg.separation)
    background = float(np.median(frame))
    kept: list[tuple[float, float, float]] = []
    for row, col in zip(rows, cols):
        x, y, mass = refine_centre(frame, int(row), int(col), background, cfg.refine_radius)
        # Two peaks of one spot (e.g. a tie between two pixels) end at the same centre: keep
        # the brighter one, which comes first.
        if all(np.hypot(x - kx, y - ky) >= cfg.separation for kx, ky, _ in kept):
            kept.append((x, y, mass))
    return pd.DataFrame(kept, columns=["x", "y", "mass"], dtype=np.float64)


def detect(video: np.ndarray, cfg: AnalysisConfig | None = None) -> pd.DataFrame:
    """Find the spots in every frame of a video of shape (frames, height, width).

    Returns one row per spot: frame, x, y (px, x = column, y = row) and mass (photons above
    the background).
    """
    cfg = cfg or AnalysisConfig()
    video = np.asarray(video)
    if video.ndim != 3:
        raise ValueError("video must have shape (frames, height, width)")
    parts = []
    for f, frame in enumerate(video):
        spots = locate_frame(frame, cfg)
        spots.insert(0, "frame", np.full(len(spots), f, dtype=np.int64))
        parts.append(spots)
    if not parts:
        return _empty()
    out = pd.concat(parts, ignore_index=True)
    return out.astype({"frame": np.int64}) if len(out) else _empty()


def detect_tiff(path: str | Path, cfg: AnalysisConfig | None = None) -> pd.DataFrame:
    """Read a TIFF video (as a microscope saves it) and find the spots. Reads nothing else."""
    video = tifffile.imread(path)
    if video.ndim == 2:  # a single-frame TIFF loads as one image
        video = video[None]
    return detect(video, cfg)


def _empty() -> pd.DataFrame:
    """A table with the detection columns and no rows."""
    return pd.DataFrame(
        {"frame": pd.Series(dtype=np.int64), **{c: pd.Series(dtype=np.float64) for c in COLUMNS[1:]}}
    )
