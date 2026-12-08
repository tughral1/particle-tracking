"""Step 1: make a fake microscope video, and keep the answer key.

Physical picture: glowing particles inside a cell, filmed from above. Some drift randomly
(diffusion); others are carried in a straight line by motor proteins (directed transport),
while still jiggling a little. The microscope blurs each particle into a fuzzy spot, and the
camera adds grain (noise).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from .config import SimConfig

DIFFUSIVE = "diffusive"
DIRECTED = "directed"


def simulate_trajectories(cfg: SimConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Invent where every particle is in every frame: the answer key.

    Each frame, every particle takes a random step of standard deviation sqrt(2*D) px per
    axis (Brownian motion with a time step of one frame). Directed particles also move
    `speed` px per frame in a fixed direction. Directed paths are placed so they stay inside
    the image, so a particle is not lost halfway across.

    Returns one row per particle per frame: frame, particle, x, y, motion, visible.
    `x` is the column and `y` the row, in px; pixel centres sit at whole numbers.
    """
    n, t = cfg.n_particles, cfg.n_frames
    # Python rounds halves to even (0.5 * 5 -> 2). Grading uses each particle's own label,
    # so being one particle off the requested share does not matter.
    n_directed = int(round(cfg.frac_directed * n))
    motion = np.array([DIRECTED] * n_directed + [DIFFUSIVE] * (n - n_directed))

    lo_x, hi_x = cfg.margin, cfg.width - 1 - cfg.margin
    lo_y, hi_y = cfg.margin, cfg.height - 1 - cfg.margin

    starts = np.empty((n, 2))
    velocities = np.zeros((n, 2))
    for i in range(n):
        if motion[i] == DIRECTED:
            starts[i], velocities[i] = _place_directed(cfg, rng, (lo_x, hi_x, lo_y, hi_y))
        else:
            starts[i] = [rng.uniform(lo_x, hi_x), rng.uniform(lo_y, hi_y)]

    step_sigma = np.sqrt(2.0 * cfg.diffusion)  # per axis, per frame
    steps = rng.normal(0.0, step_sigma, size=(n, t - 1, 2)) + velocities[:, None, :]
    paths = np.concatenate([starts[:, None, :], starts[:, None, :] + np.cumsum(steps, axis=1)], axis=1)

    frames = np.tile(np.arange(t), n)
    particles = np.repeat(np.arange(n), t)
    x = paths[:, :, 0].ravel()
    y = paths[:, :, 1].ravel()
    visible = (x >= 0) & (x <= cfg.width - 1) & (y >= 0) & (y <= cfg.height - 1)
    return pd.DataFrame(
        {
            "frame": frames,
            "particle": particles,
            "x": x,
            "y": y,
            "motion": np.repeat(motion, t),
            "visible": visible,
        }
    )


def _place_directed(
    cfg: SimConfig, rng: np.random.Generator, box: tuple[float, float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Pick a start point and direction whose path stays inside the box.

    The box is shrunk by twice the typical random wander over the whole video,
    sqrt(2 * D * n_frames) px, so the jiggle on top of the straight line rarely
    carries the particle out of the image.
    """
    slack = 2.0 * np.sqrt(2.0 * cfg.diffusion * cfg.n_frames)
    lo_x, hi_x, lo_y, hi_y = box[0] + slack, box[1] - slack, box[2] + slack, box[3] - slack
    if lo_x >= hi_x or lo_y >= hi_y:
        raise ValueError("image is too small for this much diffusion; enlarge it or lower D")
    travel = cfg.speed * (cfg.n_frames - 1)
    for _ in range(1000):
        angle = rng.uniform(0.0, 2.0 * np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)])
        start = np.array([rng.uniform(lo_x, hi_x), rng.uniform(lo_y, hi_y)])
        end = start + travel * direction
        if lo_x <= end[0] <= hi_x and lo_y <= end[1] <= hi_y:
            return start, cfg.speed * direction
    raise ValueError("directed path is longer than the image allows; lower speed or n_frames")


def render_frames(truth: pd.DataFrame, cfg: SimConfig, rng: np.random.Generator) -> np.ndarray:
    """Draw what the camera records: blurred spots, background glow, and noise.

    Each particle becomes a 2D Gaussian spot (the microscope's blur) whose peak height is
    `cfg.peak_photons` photons, on top of a flat background. (The brightest pixel holds
    86–100% of that, depending on how far the particle is from a pixel centre.) Photon counting adds
    Poisson (shot) noise; the camera electronics add Gaussian read noise.

    Returns a float32 array of shape (n_frames, height, width), in photons.
    """
    clean = render_clean(truth, cfg)
    noisy = rng.poisson(clean).astype(np.float32)
    if cfg.read_noise > 0:
        noisy += rng.normal(0.0, cfg.read_noise, size=noisy.shape).astype(np.float32)
    return noisy


def render_clean(truth: pd.DataFrame, cfg: SimConfig) -> np.ndarray:
    """Noise-free expected photons per pixel (useful for tests and figures)."""
    video = np.full((cfg.n_frames, cfg.height, cfg.width), cfg.background, dtype=np.float64)
    radius = int(np.ceil(4 * cfg.psf_sigma))  # beyond 4 sigma the spot is ~0
    two_s2 = 2.0 * cfg.psf_sigma**2
    shown = truth[truth["visible"].astype(bool)]
    for f, x, y in zip(shown["frame"].to_numpy(), shown["x"].to_numpy(), shown["y"].to_numpy()):
        cx, cy = int(round(x)), int(round(y))  # nearest pixel, so the window is symmetric
        c0, c1 = max(cx - radius, 0), min(cx + radius + 1, cfg.width)
        r0, r1 = max(cy - radius, 0), min(cy + radius + 1, cfg.height)
        cols = np.arange(c0, c1)
        rows = np.arange(r0, r1)
        spot = np.exp(-((cols[None, :] - x) ** 2 + (rows[:, None] - y) ** 2) / two_s2)
        video[f, r0:r1, c0:c1] += cfg.peak_photons * spot
    return video


def simulate(cfg: SimConfig) -> tuple[np.ndarray, pd.DataFrame]:
    """Make one video and its answer key from a config. The same seed gives the same result."""
    rng = np.random.default_rng(cfg.seed)
    truth = simulate_trajectories(cfg, rng)
    video = render_frames(truth, cfg, rng)
    return video, truth


def save_simulation(video: np.ndarray, truth: pd.DataFrame, out_dir: str | Path) -> Path:
    """Write video.tif (a TIFF stack, as microscopes save) and truth.csv into out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # minisblack: store every page as a greyscale frame (a 3- or 4-frame stack would otherwise
    # be read as the red, green and blue planes of one colour image)
    tifffile.imwrite(out / "video.tif", video, photometric="minisblack")
    truth.to_csv(out / "truth.csv", index=False)
    return out
