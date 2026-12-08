# Architecture

## Data flow

```
config (dataclass) ──► simulate.py ──► video.tif + truth.csv
                                     │                 │
                         detect.py ◄─┘                 │   (analysis never reads truth)
                             │ detections.csv          │
                         link.py                       │
                             │ tracks.csv              │
                         classify.py                   │
                             │ track_labels.csv        │
                         validate.py ◄─────────────────┘   (only module that reads both)
                             │ one dict of metrics per video
                         sweep.py ──► results/sweep.csv, sweep_summary.csv, accuracy_crossing.csv
                             │        (SNR × particle density × seed; --compare writes compare.csv)
                         plots.py ──► docs/figures/*.png
```

## Package layout

```
src/particle_tracking/
  config.py     SimConfig and AnalysisConfig dataclasses, all defaults in one place
  simulate.py   trajectories + rendering (PSF, background, shot and read noise)
  detect.py     per-frame spot detection, sub-pixel centres
  link.py       detections → tracks (trackpy.link)
  classify.py   MSD per track, log-log fit, diffusive vs directed label
  validate.py   Hungarian matching, detection/track/classification metrics
  sweep.py      SNR × density sweep over seeds, writes CSVs and figures (python -m entry point)
  plots.py      figure helpers (frame with overlays, tracks, MSD curves, metric vs SNR)
tests/          pytest, one file per module, known-answer tests first
results/        generated tables, git-ignored; the sweep draws its figures straight into docs/figures
docs/           prd.md, architecture.md, todo.md, AI-PIPELINE.md, learning-notes.md
```

## Key decisions

| ID | Decision | Why |
|---|---|---|
| D1 | Simulate our own data | Gives an exact answer key; no downloads; fully reproducible |
| D2 | DataFrames (pandas) between steps, with columns `frame, x, y` (+ `particle`) | The same shape trackpy uses, so the steps plug together |
| D3 | Gaussian PSF with σ in pixels; photon counts → Poisson noise → plus Gaussian read noise | The standard approximation for widefield and TIRF fluorescence |
| D4 | SNR = peak signal photons / √(peak signal + background + read²) | One number to sweep that matches how microscopists talk |
| D5 | MSD fit on lags 2..min(10, len/2), and only for tracks of at least 20 detections; shorter tracks are labelled unclassified (changed in T4 from lags 1..min(10, len/4)) | Long lags have few samples and are noisy. Lag 1 carries most of the localisation-error offset (4σ²). At D = 0.3 and v = 1, a traveller's v²τ² overtakes 4Dτ only after a few lags. Chosen on seeds 100–101; evidence in `.pipeline/T4/2-design.md` |
| D6 | α threshold 1.5 for "directed" | Pure diffusion gives α ≈ 1 and pure transport α ≈ 2; 1.5 is the midpoint. Checked on seeds 100–101 (T4), accuracy at no noise / SNR 8 / 3 / 1.5: 1.3 gives 0.957 / 0.988 / 0.979 / 0.917, 1.5 gives 0.935 / 0.989 / 0.978 / 0.914, and 1.6 is clearly worse (0.882 / 0.922 / 0.865 / 0.886). Kept at the PRD default; a lower threshold may help at low SNR, where travellers' α is pulled down. T6 rechecked it over 4 densities (tuning seeds 100–101, mean over densities): 1.5 is better with no noise and at SNR 8 (0.968 vs 0.942, 0.987 vs 0.968), the two are level at SNR 5 and 3 (1.3: 0.973 / 0.981; 1.5: 0.965 / 0.980), and 1.3 is better at SNR 2 and 1.5 (0.977 vs 0.957, 0.945 vs 0.922). With no noise 1.3 wins only at 40 particles. No threshold wins everywhere, so the PRD default 1.5 stays. Linking memory 2 (vs 1) was also compared: equivalent above SNR 2; at SNR 1.5 it labels 59% more tracks for about 1 point less purity and accuracy; memory stays 1 (`.pipeline/T6/3-dev-notes.md`) |
| D7 | Every random step takes an explicit `numpy.random.Generator` | Same seed, same result, which the tests rely on |
| D8 | Hungarian matching (`scipy.optimize.linear_sum_assignment`) with a 3 px cut-off; costs above the cut-off are set prohibitively high before solving (T5) | A one-to-one match, standard in tracking benchmarks. Capping stops the solver from giving up a close pair to shorten a far pair that is discarded anyway; at SNR 3-8 it matches 1-2% more detections than the uncapped T2 test helper did |
| D9 | Official metrics live in `validate.py` (T5): precision, recall, RMS error; track owner = most common matched particle; purity pooled over track points; *recovered* = one track holds ≥ 80% of the particle's visible frames and contains no other particle's point (G3); accuracy over labelled, owned tracks; recall, RMS error, purity, recovered and accuracy split into isolated (never within 6 px of another particle) and crowded particles | One definition used by tests, sweep and README. T3's lenient "recovered" (switches allowed) is kept as `one_track` for comparison |

## Testing strategy

- **Known-answer tests:** one still spot at a known sub-pixel position; one particle moving at constant velocity has α ≈ 2; pure diffusion over many tracks has a mean α near 1 and recovers D within 10%.
- **Property tests:** with no noise, recall is 1.0; detection never reads the truth (checked by an import test).
- **Integration test:** a tiny end-to-end run (5 particles, 30 frames) finishes in under 10 s with accuracy ≥ 0.9 at high SNR.
