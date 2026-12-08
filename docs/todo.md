# To-do

Each task goes through the pipeline in `docs/AI-PIPELINE.md`: plan â†’ design â†’ develop â†’ test â†’ review.
Status: `[ ]` not started Â· `[~]` in progress Â· `[x]` done (tests pass and the review approved).

- [x] **T0 Setup:** uv project, dependencies, PRD, architecture, agents, CLAUDE.md
- [x] **T1 Simulation** (FR1): 88 tests pass; review APPROVE (3 Dec). Speed default raised to 1.0 px/frame after review. README must state 100 nm/px and 100 ms/frame, and the two SNR conventions
  - Done when: a config produces a TIFF stack and a truth CSV; the same seed gives an identical video; the tests check step statistics (the variance of diffusive steps â‰ˆ 2DÎ”t) and that spots render at the right positions.
- [x] **T2 Detection** (FR2): 140 tests pass; review APPROVE (5 Dec). Threshold 3.5 noise SDs; about 4 false spots per empty frame, for T3 to filter
  - Done when: a single still spot is found within 0.1 px; recall = 1.0 on a noise-free video of well-separated particles (crowded spots closer than ~4 px merge); detection does not import the truth.
- [x] **T3 Linking** (FR3): 176 tests pass; review APPROVE (7 Dec). trackpy.link, search 5 px, memory 1, min track length 5; threshold stays 3.5 (the length filter removes the false spots). Crowding (merged spots) limits linking down to SNR 3; T4 needs its own longer minimum length
  - Done when: noise-free tracks are linked with no identity switches; a one-frame gap is bridged.
- [x] **T4 MSD classification** (FR4): 228 tests pass; review APPROVE (7 Dec). Fit lags 2..min(10, n/2), tracks under 20 detections labelled unclassified, threshold 1.5. Held-out accuracy 0.97 / 0.98 / 0.97 / 0.87 at no noise / SNR 8 / 3 / 1.5; at SNR 1.5 only 41% of points are classified and 3 in 10 travellers are called wanderers
  - Done when: constant velocity gives Î± â‰ˆ 2 (Â±0.1); pure diffusion gives a mean Î± â‰ˆ 1 (Â±0.1) and D within 10%; labels follow the threshold.
- [x] **T5 Validation** (FR5): 258 tests pass; review APPROVE (7 Dec). Official metrics in `validate.py` (PRD FR5, architecture D9): capped Hungarian, recovered = one switch-free track over >= 80% of frames (G3), isolated vs crowded subsets. Default video, SNR 8: recall 0.93, purity 0.93, recovered 0.39 (isolated 1.00, crowded 0.24), accuracy 0.98
  - Done when: precision, recall, RMS error, identity purity and classification accuracy are computed and tested on hand-made cases.
- [x] **T6 Noise sweep** (FR6, FR7): 282 tests pass; review APPROVE after 3 rounds (8 Dec). `python -m particle_tracking.sweep` runs 7 SNR x 4 densities x 5 seeds in about 90 s and writes `results/sweep.csv`, a summary, the 90% crossings and 4 figures in `docs/figures/`. Crowding, not noise, limits tracking down to SNR 2 (recovered 0.62 at 20 particles, 0.18 at 80). Accuracy stays >= 0.9 down to SNR 1.5 except at 40 particles (crosses at SNR 1.66). Defaults kept: alpha 1.5, memory 1
  - Done when: one command writes `results/sweep.csv` and the figures; it runs in under 10 min.
- [x] **T7 README and figures** (G6): README.md (problem, headline results, 4 figures, method, SNR conventions, limitations, how to run) and an MIT LICENSE; every number checked against `results/sweep_summary.csv`, `accuracy_crossing.csv` and `compare.csv` by an independent review (`.pipeline/T7/5-review.md`). The SNR note in `config.py` was corrected: Chenouard et al. 2014 use (I_o − I_b)/√I_o, so our 1.5 / 3 / 8 are 1.67 / 3.22 / 8.18 there (1.8 / 4.4 / 20 is the background-only convention). **Not done: the repo is not on GitHub yet; waiting for the author to push.**
  - Done when: the README explains the problem, method and results with 3â€“4 figures and states the limits; the repo is on GitHub.
- [ ] **T8 (stretch) Real data:** run on one short public single-particle video.
