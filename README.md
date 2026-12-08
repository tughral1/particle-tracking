# Particle tracking with a known answer

Single-particle tracking follows fluorescent cargo (vesicles, organelles, labelled proteins) through live-cell video to learn how it moves: drifting by diffusion or carried along cytoskeletal tracks by motor proteins. With real video there is no ground truth, so it is hard to say when a tracking result can be trusted. This project simulates microscope videos with a known answer key and measures where a standard pipeline (detect → link → classify by MSD exponent α) works and where it fails.

![Tracks coloured by predicted motion](docs/figures/example_tracks.png)

*One simulated frame (40 particles, SNR 8, 16 × 16 µm) with every track the pipeline found, coloured by its predicted label; 98% of labelled tracks match the answer key.*

## Results

Across 140 simulated videos (7 noise levels × 4 particle densities × 5 random seeds, 60 frames each), **crowding, not camera noise, limits tracking from a noise-free camera down to SNR 2.** Over that range the share of particles recovered as one track with no identity switch hardly changes with noise but falls steeply with density: 0.60–0.72 at 10 particles per field, 0.60–0.64 at 20, 0.385–0.415 at 40 and 0.165–0.205 at 80 (0.04 to 0.31 particles per µm²). Particles that never come within 600 nm of another are recovered every time (1.00 at every density) down to SNR 3, and 0.87–1.00 at SNR 2; but only 50% of particles stay that isolated at the lowest density and 9% at the highest. Classification accuracy on labelled tracks is between 0.91 and 1.00 for every density from no noise down to SNR 2 (at SNR 8: 1.000 / 0.972 / 0.977 / 0.937 for 10 / 20 / 40 / 80 particles). Below SNR 2 detection, linking and labelling fail together: at SNR 1.5 recall drops to 0.60–0.74 and almost no particle is recovered whole (0.00–0.02). Mean accuracy falls below 90% only at 40 particles, at an interpolated SNR of 1.66 (0.962 at SNR 2, 0.866 at SNR 1.5). At 10, 20 and 80 particles it is still 1.000 / 0.929 / 0.914 at SNR 1.5, but only on the tracks that survive (35, 74 and 149 labelled tracks over 5 videos, holding 34–53% of track points). At SNR 1 too few tracks are long enough to label (0–6 over 5 videos), so accuracy cannot be measured there.

All numbers are means over 5 seeds. They come from `results/sweep_summary.csv` and `results/accuracy_crossing.csv`. These generated tables are not committed; the sweep command below rebuilds them in about 1.5 minutes.

![Metrics against SNR](docs/figures/metrics_vs_snr.png)

*Seven metrics against SNR (log axis, "no noise" at the right), one line per density; line = mean of 5 videos, band = lowest to highest video; ▼ marks the 90% accuracy crossing.*

![Crowding](docs/figures/crowding.png)

*At SNR 8: fewer particles stay isolated as density rises; isolated particles are always recovered and labelled correctly, so the average is set by the crowded ones.*

![Detection failure](docs/figures/detection_failure.png)

*The same 7 × 7 µm patch at SNR 8, 1.5 and 1: true positions (circles) and detections (crosses). Below SNR 2 the spots sink into the grain.*

## Method

**Physical scale.** 1 px = 100 nm and 1 frame = 100 ms. The default field is 160 × 160 px (16 × 16 µm) filmed for 60 frames (6 s). Half the particles diffuse and half are carried.

**Simulation** (`simulate.py`). Every particle takes Gaussian steps with standard deviation σ = √(2D) px per axis per frame, with D = 0.3 px²/frame (0.03 µm²/s, typical of vesicles). Directed particles also move at 1 px/frame (1 µm/s, typical of motor-driven cargo) in a fixed random direction. Each particle is drawn as a 2D Gaussian point-spread function with σ = 1.3 px (130 nm) on a background of 10 photons per pixel. The camera adds Poisson shot noise, then Gaussian read noise (SD 2 photons). Each video comes with a truth table: frame, particle, x, y, motion type.

**Detection** (`detect.py`). Each frame is smoothed with a spot-sized Gaussian and the local background is subtracted. Local maxima more than 3.5 noise SDs above it are kept; the noise is estimated from the frame itself. Each centre is refined to sub-pixel precision by an iterated centroid.

**Linking** (`link.py`). `trackpy.link` with a 5 px search range and a memory of 1 frame. Tracks shorter than 5 frames are dropped as noise flicker.

**Classification** (`classify.py`). For each track of at least 20 detections, the time-averaged MSD is computed over lags 2–min(10, n/2). Gaps are handled by frame number. MSD(τ) = 4Dτ^α is fitted on log-log axes. Lag 1 is skipped because localisation error inflates it most. A track is labelled directed if α > 1.5, otherwise diffusive. Shorter tracks are left unclassified.

**Validation** (`validate.py`, the only module that reads the truth). In each frame, detections are matched one-to-one to true positions with the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`), within a 3 px (300 nm) cut-off. This gives precision, recall and RMS localisation error. Each track is assigned to the true particle it follows most often. *Purity* is the share of track points that belong to that particle. A particle counts as *recovered* when one track holds it for at least 80% of its frames and contains no point of any other particle. *Accuracy* is the share of labelled tracks with a true owner whose label matches that particle's true motion. Every metric is also reported separately for isolated particles (never within 6 px of another) and crowded ones.

**Sweep** (`sweep.py`). The SNR levels are no noise, 8, 5, 3, 2, 1.5 and 1. The densities are 10, 20, 40 and 80 particles per field. Each combination is run on held-out seeds 3–7. The settings were chosen only on seeds 100–101. The 90% crossing is interpolated in log SNR, and it counts only cells with at least 20 labelled tracks. That rule was added after the first full run showed accuracy 1.000 at SNR 1 based on 1–6 tracks.

### SNR convention

Our SNR is per pixel at the spot peak:

SNR = S / √(S + B + r²)

Here S is the spot's peak photons, B = 10 is the background photons per pixel and r = 2 is the read noise. The denominator is the total noise at that pixel: shot noise of spot and background plus camera noise. Other papers define SNR differently, so the same video gets different numbers:

| Our SNR | Chenouard et al. 2014, (I_o − I_b)/√I_o = S/√(S + B) | Background noise only, S/√(B + r²) |
|---|---|---|
| 1.5 | 1.67 | 1.83 |
| 3 | 3.22 | 4.44 |
| 8 | 8.18 | 20.3 |

The particle-tracking benchmark of [Chenouard et al. (2014)](https://doi.org/10.1038/nmeth.2808) leaves out read noise, so its numbers are only slightly higher than ours; its "critical" SNR 4 corresponds to about 3.8 here. Conventions that divide by the background noise alone give much higher numbers for bright spots. The values are computed from the photon counts in `config.py`.

## Limitations

- **Simulated data only.** The pipeline has not been run on a real microscope video. The simulation is the standard textbook model, not a fit to any instrument.
- **2D, simple motion.** There is no axial motion or defocus. The motion is pure Brownian diffusion or constant velocity plus diffusion, with one D for every particle and a 50/50 mix. There is no confinement, anomalous diffusion or switching between modes.
- **Fixed, known PSF.** The spot width is the same everywhere and the detector is given the true σ, as if measured from beads. There is no blinking, no photobleaching and no change in brightness.
- **Accuracy at SNR 1.5 is measured only on surviving tracks.** Only 34–53% of track points are in tracks long enough to label. Directed particles are labelled correctly only 0.671–0.821 of the time at 20–80 particles, against 0.987–1.000 for diffusive ones.
- **SNR 1 cannot be measured.** Recall is 0.248–0.275 and 0–6 tracks are labelled over 5 videos. The RMS localisation error there (about 105 nm for isolated particles) is capped by the 300 nm matching cut-off, so it understates the real error.
- **The spread across 5 seeds is wide.** At 20 particles and SNR 3, recovery ranges from 0.35 to 0.90 between videos. At 40 particles and SNR 1.5, accuracy ranges from 0.750 to 0.947. The 90% crossing (SNR 1.66) is an interpolation of means between two grid points, not a precise threshold.
- **No threshold wins everywhere.** On the tuning seeds, α > 1.5 is more accurate with no noise and at SNR 8 (0.968 vs 0.942, 0.987 vs 0.968), but α > 1.3 is better at SNR 2 and 1.5 (0.977 vs 0.957, 0.945 vs 0.922). Noise flattens travellers' MSD curves, so a lower threshold catches more of them but also calls more wanderers directed. 1.5 was kept.
- **Memory trades coverage for purity.** At SNR 1.5, a linking memory of 2 frames instead of 1 labels 59% more tracks (218 vs 137 on the tuning seeds). It costs 1.2 points of purity and 1.3 points of accuracy. At SNR 2 and above it changes purity and accuracy by less than 1 point (within the spread between seeds) and labels about the same number of tracks. Memory 1 was kept.
- **Merged spots.** Two particles closer than about 4 px (400 nm) blur into one spot that no detector here can split. This is why recall is only 0.865 at 80 particles even without noise.
- **False detections.** With any camera noise the detector marks 0.5–4 false spots per frame. Precision at SNR 8 is 0.753 with 10 particles. The 5-frame minimum track length removes these flickers before classification.
- **D is biased by localisation error.** The fitted D reads high at low SNR, so labels use α only.

## How to run

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.11 or later and the locked dependencies.

```
uv sync                                       # install dependencies
uv run pytest                                 # 282 tests, about 1-3 min
uv run python -m particle_tracking.sweep      # full sweep: 140 videos, about 1.5 min on a laptop CPU
```

The sweep writes `results/sweep.csv` (one row per video), `results/sweep_summary.csv` (mean, SD, min and max per setting) and `results/accuracy_crossing.csv`, and redraws the four figures in `docs/figures/`. All seeds are fixed, so with the versions locked in `uv.lock` the tables are reproduced exactly apart from run times. Other options:

- `--quick --results-dir results/quick --figures-dir results/quick`: a 4-video smoke test. Without the two directory options it overwrites the published tables and figures.
- `--compare`: the α-threshold and memory comparison, about 3.5 min.
- `--replot`: redraw the figures from an existing `sweep.csv`.

## Project structure

```
src/particle_tracking/
  config.py     every setting in one place (SimConfig, AnalysisConfig)
  simulate.py   trajectories and rendering: PSF, background, shot and read noise
  detect.py     per-frame spot detection with sub-pixel centres
  link.py       detections -> tracks (trackpy)
  classify.py   MSD, log-log fit, diffusive / directed / unclassified
  validate.py   Hungarian matching and all metrics (the only module that reads the truth)
  sweep.py      SNR x density x seed sweep, CSVs, 90% crossing
  plots.py      the figures in docs/figures/
tests/          pytest, one file per module, known-answer tests first
docs/           prd.md (requirements), architecture.md (design decisions), todo.md,
                AI-PIPELINE.md, learning-notes.md (plain-language notes), figures/
```

The analysis modules (`detect`, `link`, `classify`) never read the ground truth, and a test checks this. Every random step takes an explicit seeded `numpy.random.Generator`.

This was built with an AI-assisted workflow: each task went through separate plan, design, develop, test and review steps. The steps are described in `docs/AI-PIPELINE.md`. The per-task handoff files (`.pipeline/`) are kept out of the repository. The design decisions, with the numbers behind each chosen setting, are summarised in `docs/architecture.md`.

## License

MIT; see [LICENSE](LICENSE).
