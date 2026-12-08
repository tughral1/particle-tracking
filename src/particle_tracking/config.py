"""All settings in one place.

Units: positions in pixels (px), time in frames. A diffusion coefficient D is in px^2/frame,
a speed v in px/frame. To read them physically, assume 100 nm per pixel and 100 ms per frame:
then the defaults are a 16 um field filmed for 6 s, a spot blur of about 130 nm, motor-driven
cargo at 1 um/s, and diffusing vesicles with D = 0.03 um^2/s.

SNR here is per pixel at the spot peak: S / sqrt(S + B + r^2). The tracking benchmark of
Chenouard et al. (2014) uses (I_o - I_b) / sqrt(I_o) = S / sqrt(S + B), with no read noise, so
our 1.5 / 3 / 8 are about 1.67 / 3.22 / 8.18 there. Dividing by the background noise alone,
S / sqrt(B + r^2), gives about 1.8 / 4.4 / 20.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SimConfig:
    """Settings for one simulated microscope video."""

    width: int = 160  # image width in px
    height: int = 160  # image height in px
    n_frames: int = 60
    n_particles: int = 40
    frac_directed: float = 0.5  # share of particles carried along a straight path
    diffusion: float = 0.3  # D in px^2/frame, used by every particle
    speed: float = 1.0  # v in px/frame, directed particles only
    psf_sigma: float = 1.3  # width of the blurred spot (Gaussian sigma) in px
    snr: float = 8.0  # signal-to-noise ratio at a spot's brightest pixel (architecture D4)
    background: float = 10.0  # background photons per pixel
    read_noise: float = 2.0  # camera read noise, standard deviation in photons
    margin: float = 5.0  # keep starting points this far from the edges, in px
    seed: int = 0

    def __post_init__(self) -> None:
        if self.width <= 2 * self.margin or self.height <= 2 * self.margin:
            raise ValueError("image is too small for the margin")
        if self.n_frames < 2 or self.n_particles < 0:
            raise ValueError("need at least 2 frames and a non-negative particle count")
        if not 0.0 <= self.frac_directed <= 1.0:
            raise ValueError("frac_directed must be between 0 and 1")
        if self.diffusion < 0 or self.speed < 0 or self.psf_sigma <= 0 or self.snr <= 0:
            raise ValueError("diffusion and speed must be >= 0; psf_sigma and snr must be > 0")
        if self.background < 0 or self.read_noise < 0:
            raise ValueError("background and read_noise must be >= 0")

    @property
    def peak_photons(self) -> float:
        """Brightest-pixel photons a spot needs to reach the requested SNR.

        SNR = S / sqrt(S + B + r^2), where S is the spot's peak photons, B the background and
        r the read noise (shot noise of signal and background, plus camera noise). Solving
        for S gives S = (snr^2 + sqrt(snr^4 + 4 snr^2 (B + r^2))) / 2.
        """
        s2 = self.snr**2
        return (s2 + math.sqrt(s2 * s2 + 4 * s2 * (self.background + self.read_noise**2))) / 2


@dataclass(frozen=True)
class AnalysisConfig:
    """Settings for the analysis steps (detection, linking, classification). Holds nothing taken from the answer key.

    `psf_sigma` is the spot width the detector assumes. In a real lab it is measured once from
    images of tiny fluorescent beads; it is a property of the microscope, not of the particles.
    The linking and classification settings were chosen on seeds 100-101, which no test uses.
    """

    # detection (T2)
    psf_sigma: float = 1.3  # assumed spot width (Gaussian sigma) in px
    threshold: float = 3.5  # a peak must rise this many noise SDs above the smoothed background (tuned on seeds 100-101)
    separation: int = 2  # px; bright points closer than this count as one spot
    refine_radius: int = 3  # px; half-width of the window used to find a spot's centre
    # linking (T3)
    search_range: float = 5.0  # px; the farthest a torch may move between frames and still be joined
    memory: int = 1  # frames a torch may vanish and still keep its track
    min_track_length: int = 5  # tracks seen in fewer frames than this are dropped as flicker
    # classification (T4)
    min_classify_length: int = 20  # tracks with fewer detections are labelled "unclassified": too short to fit
    msd_min_lag: int = 2  # frames; lag 1 is skipped because localisation error inflates it most
    msd_max_lag: int = 10  # frames; the fit uses lags msd_min_lag..min(msd_max_lag, n // 2)
    alpha_threshold: float = 1.5  # alpha above this means directed (architecture D6)

    def __post_init__(self) -> None:
        if self.psf_sigma <= 0 or self.threshold <= 0:
            raise ValueError("psf_sigma and threshold must be > 0")
        if self.separation < 1 or self.refine_radius < 1:
            raise ValueError("separation and refine_radius must be >= 1 px")
        if self.search_range <= 0:
            raise ValueError("search_range must be > 0 px")
        if self.memory < 0 or self.min_track_length < 1:
            raise ValueError("memory must be >= 0 and min_track_length >= 1")
        if self.min_classify_length < 2:
            raise ValueError("min_classify_length must be >= 2")
        if self.msd_min_lag < 1 or self.msd_max_lag <= self.msd_min_lag:
            raise ValueError("need 1 <= msd_min_lag < msd_max_lag")
        if self.alpha_threshold <= 0:
            raise ValueError("alpha_threshold must be > 0")
