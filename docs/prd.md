# PRD: Particle tracking with a known answer

Version 0.3, 7 December 2026 (T5: official metric definitions in FR5 and G3). Owner: Muhammad Tughral Hussain Khan.

## 1. Purpose

Build a small, tested pipeline that does what live-cell microscopy labs do with videos of moving particles: find each particle, follow it over time, and decide how it moves. Because we generate the videos ourselves, every answer can be graded against a known truth.

The project shows a concrete, verified piece of scientific image analysis for the UTRIP 2027 application (Okada Lab first, Goda Lab second). It must be finished, documented and on GitHub by **9 December 2026**.

## 2. The problem in one picture

Fifty torches in a dark square, filmed by a cheap camera from above. Some people wander, some walk to the bus stop. From the blurry, grainy video alone, can a program tell which is which? Inside a cell the torches are fluorescent particles: some drift by diffusion, and others are carried along tracks by motor proteins (directed transport).

## 3. Users

- **The author:** must understand and explain every step in an interview.
- **A lab reviewer (Okada or Goda Lab):** skims the README and figures in under two minutes and judges whether the work is careful and correct.

## 4. Goals

| ID | Goal | Measured by |
|---|---|---|
| G1 | Simulate realistic fluorescence-microscopy videos with ground truth | Saved video plus truth table; pictures look like real single-particle data |
| G2 | Detect particles with sub-pixel accuracy | Precision, recall and localisation error (px) against the truth |
| G3 | Link detections into trajectories | Fraction of true tracks recovered without identity switches (one switch-free track covers ≥ 80% of the particle's frames; FR5) |
| G4 | Classify each track as diffusive or directed using MSD | Classification accuracy against the truth |
| G5 | Find where the pipeline breaks as noise increases | A curve of each metric against signal-to-noise ratio (SNR) |
| G6 | Make the work easy to understand | README with figures; one command reproduces every result |

## 5. Functional requirements

**FR1 Simulation.** Particles move in 2D in a W×H field over T frames. A diffusive particle takes Gaussian steps with standard deviation √(2DΔt) per axis. A directed particle moves at speed v in a fixed direction, plus the same diffusion. Each particle is drawn as a 2D Gaussian spot (the microscope's point-spread function, σ ≈ 1.3 px), on a background, with Poisson shot noise plus Gaussian camera read noise. Every setting (seed, D, v, mix, SNR, size, frames) comes from a config. The run writes the video (TIFF stack) and a ground-truth table (frame, particle id, x, y, motion type).

**FR2 Detection.** Per frame, find spots with sub-pixel centres (trackpy `locate`, or Laplacian-of-Gaussian plus centroid refinement). The detector never reads the truth.

**FR3 Linking.** Link detections across frames into tracks, allowing a short gap (memory) for missed frames. Drop tracks shorter than a set minimum length.

**FR4 Classification.** For each track, compute the time-averaged MSD for lags 1..L. Fit MSD(τ) = 4Dτ^α on log-log axes, from lag 2 (lag 1 carries most of the localisation error; architecture D5). Tracks too short to fit are labelled unclassified. Label the track directed if α exceeds a threshold (default 1.5), otherwise diffusive. Report D, α and the fit quality.

**FR5 Validation.** Match detections to truth per frame with the Hungarian algorithm within a distance cut-off (3 px; costs beyond the cut-off are never preferred). Report precision, recall and RMS localisation error. Match each track to the true particle it follows most often, then report identity purity and classification accuracy. Official definitions (`validate.py`, architecture D9):
- *Identity purity*: the share of all track points that belong to their track's most common true particle (unmatched points count as impure).
- *Recovered* (G3): a true particle is recovered when one track holds it in at least 80% of its visible frames and that track contains no point of any other particle. Unmatched points (a spot more than 3 px off) are allowed; a neighbour's point is an identity switch and is not.
- *Classification accuracy*: among tracks that have a label (not unclassified) and a true owner, the share whose label equals the owner's motion. Each track counts once.
- Recall, RMS error, purity, recovered and accuracy are also reported for *isolated* particles (never within 6 px of another) and *crowded* ones, because crowding is the main failure.

**FR6 Noise sweep.** Repeat FR1–FR5 across a range of SNR values with several seeds each. Plot every metric against SNR with the spread across seeds, and mark the SNR where accuracy drops below 90%.

**FR7 Reproducibility.** One command (`uv run python -m particle_tracking.sweep`) regenerates every figure and table from fixed seeds.

## 6. Non-functional requirements

- **NFR1 Correctness first:** every module has pytest tests, including known-answer tests (for example, a single motionless spot must be detected within 0.1 px).
- **NFR2 Independence:** analysis code must not import or read ground truth. Only `validate.py` reads both.
- **NFR3 Speed:** the full sweep runs in under 10 minutes on a laptop CPU (i5, 16 GB, no GPU).
- **NFR4 Readability:** plain functions, type hints, docstrings that explain the physics in a sentence. The author must be able to walk through every file.
- **NFR5 Honesty:** the README states the limits (simulated data, 2D only, simple motion models).

## 7. Out of scope (for now)

3D tracking, deep-learning detectors, cell segmentation, GUIs and real-time processing.

**Stretch goal:** run the pipeline on one short public microscopy video, if time allows.

## 8. Milestones

| Date | Milestone |
|---|---|
| 3 Dec | Docs, agents and environment ready |
| 4 Dec | T1 simulation |
| 5 Dec | T2 detection, T3 linking |
| 6 Dec | T4 MSD classification |
| 7 Dec | T5 validation, T6 noise sweep |
| 8 Dec | T7 README, figures, GitHub |
| 9 Dec | Buffer; CV entry added |

## 9. Risks

| Risk | Mitigation |
|---|---|
| Not finished in time | Each milestone stands alone; ship whatever passes its tests |
| The author can't explain the code | A short "what this does and why" note per task in `docs/learning-notes.md` |
| Results look too perfect | Push the sweep into noise levels where the pipeline fails, and report the failures |
