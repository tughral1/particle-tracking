# Learning notes

Plain-language notes for explaining each step in an interview. The picture used throughout: **fifty torches in a dark square, filmed from a rooftop with a cheap camera.** Some people wander; some walk to the bus stop.

## Step 1: Simulation (T1), the fake video and its answer key

**What it does.** The program invents the movement of 40 particles over 60 frames, then draws what a microscope camera would record.

- **Wanderers (diffusion).** Every frame, each particle takes a small random step. The step size follows a bell curve with spread √(2D) pixels in each direction, where D (the diffusion coefficient) says how jumpy the particle is. This is the standard model of a particle pushed about by water molecules: Brownian motion.
- **Travellers (directed transport).** Same random jiggle, plus a steady push of 1 pixel per frame in one fixed direction, like cargo carried by a motor protein along a track.
- **The blur.** A microscope cannot show a point as a point. Light spreads into a fuzzy spot shaped like a 2D bell curve (the point-spread function). We draw each particle that way.
- **The grain.** Two kinds of noise. *Shot noise*: light arrives as individual photons, so even a steady glow flickers randomly (Poisson noise). *Read noise*: the camera electronics add their own small random error.
- **Signal-to-noise ratio (SNR).** How bright a spot is compared with the grain around it. SNR 8 is easy to see, 3 is hard and 1.5 is nearly invisible. We set the brightness of the spots so the video reaches the SNR we ask for.

**Why we need it.** With real microscope video, nobody knows the true positions, so you cannot check whether your analysis is right. Our own video comes with an answer key (`truth.csv`), so every later step can be graded.

**One thing that went wrong, and the fix.** In the first version, some travellers drifted out of the picture. The program placed their straight path inside the image but forgot the random jiggle on top. The fix leaves a safety gap of twice the typical jiggle, √(2·D·frames) pixels, around the edges. We found the bug by *looking at the picture*, not just at numbers. That is why the pipeline includes visual checks.

**Numbers to remember.** With D = 0.3 px²/frame, the random steps measured a variance of 0.59 px² per axis against the 0.60 px² that theory predicts (2D). The same seed gives exactly the same video. Making one video takes about 0.25 seconds. SNR compares the spot's peak brightness with the random flicker at that pixel (shot noise of the spot and background, plus camera noise).

**What the settings mean physically.** If one pixel is 100 nm and one frame is 100 ms, the video shows a 16 µm patch of cell for 6 seconds. Cargo is carried at 1 µm/s (typical for motor proteins), the wanderers have D = 0.03 µm²/s (typical for small sacs called vesicles), and each spot is blurred to about 130 nm.

**Reviewed and tested.** 88 automated tests; the independent reviewer approved with no blocking issues. On the reviewer's advice, the transport speed was raised from 0.8 to 1.0 px/frame, because at 0.8 about 5% of travellers looked too much like wanderers.

## Step 2: Detection (T2), pointing at every torch

**What it does.** For each frame, the program looks only at the picture and marks the middle of every glowing spot, to a fraction of a pixel. It never sees the answer key.

- **Smooth.** Blur the picture with a spot-sized bell curve. Grain is random from pixel to pixel, so averaging over a patch cancels most of it, while a real spot (spread over that same patch) survives. Then subtract the average brightness of a wide area, so the background glow becomes zero.
- **Find peaks.** A torch is a point that is brighter than everything within 2 pixels and stands clearly above the grain: at least 3.5 times the grain's typical size. The program measures the grain from the picture itself (by comparing neighbouring pixels), so it does not need to be told the SNR.
- **Refine.** Take the brightness-weighted average position of the pixels around each peak (the centroid), move the window to that point, and repeat until it stops moving. This gives the centre to a fraction of a pixel.

**Why we need it.** Tracking and classification work on positions, not pictures. Every later error starts here: a missed torch breaks a track, and a badly placed one makes the motion look jumpier than it is.

**One thing that went wrong, and the fix.** At first, half of all false spots appeared in a thin strip along the edges of the image. To blur near the edge, the filter has to invent the pixels outside it, and it does that by mirroring the image. So the same grainy pixels are counted twice and cancel less: the grain after smoothing is 1.4 times larger along an edge and 2 times larger in a corner. The fix works out the exact grain level at every pixel and raises the bar to match. A test with one spot in a small image found it, because most of a small image is near an edge.

**Two honest limits.** Two torches closer than about 4 pixels blur into one glow, and no detector can split them without extra assumptions. That is why recall is about 0.93 on the crowded default video even with no noise at all. A torch cut off by the edge has its centre pulled inward by up to 0.75 pixels.

**Numbers to remember.** A still spot with no noise is found within 0.03 px; recall is 1.0 when particles are well separated. On the default video (mean of 5 seeds, matching within 3 px):

| SNR | Precision | Recall | Error, isolated particles |
|---|---|---|---|
| 8 | 0.96 | 0.92 | 0.12 px |
| 3 | 0.93 | 0.91 | 0.40 px |
| 1.5 | 0.89 | 0.67 | 0.81 px |

At SNR 8 and 3, crowding limits recall, not noise; at 1.5 a third of the torches are lost in the grain. The threshold of 3.5 was chosen on two practice videos (seeds 100 and 101) that no test uses. It accepts about 4 false spots per empty frame, in exchange for finding more torches when they are faint. Detecting one video takes about 0.35 seconds.

**Reviewed and tested.** 140 automated tests (52 new); the independent reviewer approved with no blocking issues.

## Step 3: Linking (T3), following each torch from photo to photo

**What it does.** The program takes the list of glowing spots in every frame and joins them into tracks, one per torch. It sees only the spots, never the answer key.

- **Nearest neighbour.** Between two photos a torch moves only a little (about 1 to 4 pixels here). So each spot is joined to the nearest spot in the next photo, if it is within 5 pixels. When several torches are close, the program (trackpy's `link`) picks the pairing that keeps the total distance smallest, instead of letting one torch grab its neighbour's spot.
- **Memory.** If a torch is missed in one photo (too faint, or hidden), its track waits one frame. If a spot turns up near where it was last seen, the track continues.
- **Minimum length.** A track seen in fewer than 5 frames is thrown away. Real torches last; false spots made by camera grain flicker at random places and almost never line up for 5 frames in a row.

**Why we need it.** To tell wanderers from travellers (Step 4), you need each torch's whole path, not a cloud of dots. A track that mixes two torches would mix two kinds of motion.

**One thing that went wrong.** On the default video, only about 6 in 10 torches came out as one unbroken track, even with no noise at all. The linker was not the problem: every torch that stays clear of the others (no neighbour within 6 pixels) was tracked perfectly, start to finish. The trouble is crowding. Over 60 frames, 7 or 8 of every 10 torches pass within 4 pixels of another one at some point. At that distance the two glows merge into one spot (Step 2), so for a few frames one torch has no spot of its own: its track breaks, and sometimes the two torches swap tracks. Two smarter options were tried and rejected with numbers: predicting each torch's next position from its speed made things worse, and a longer memory joined the wrong torches more often.

**Two decisions, made with evidence (on practice seeds 100 and 101, which no test uses).**
- *Keep the minimum length.* Without it, more than half of all tracks at SNR 8 are noise (about 95 of 160). With a minimum of 5 frames, none are.
- *Keep the detection threshold at 3.5, not 4.0.* Once short tracks are dropped, the extra false spots of 3.5 do no harm at SNR 8 and 3 (the results are identical). At SNR 1.5, 3.5 keeps more faint real spots, so the best track covers 34% of a torch's path against 18% with 4.0.

**Numbers to remember.** Default video, mean of 5 held-out seeds. *Purity* = share of a track's points that belong to the torch it follows most. *Recovered* = one track covers at least 80% of a torch's frames.

| SNR | Purity | Recovered as one track | Isolated torches recovered | Tracks (for 40 torches) |
|---|---|---|---|---|
| no noise | 0.93 | 0.59 | 1.00 | 55 |
| 8 | 0.93 | 0.57 | 1.00 | 56 |
| 3 | 0.93 | 0.57 | 1.00 | 57 |
| 1.5 | 0.92 | 0.02 | 0.04 | 105 |

Down to SNR 3, crowding limits linking, not noise. At SNR 1.5 a third of the spots are missed, often two in a row, so tracks break into short pieces; the pieces are still mostly right (purity 0.92). The raw identity-switch count (about 70 per video) looks large, but about three quarters of it is a merged spot flickering between the two nearby torches for one frame. Linking a video takes well under a second.

**Reviewed and tested.** 176 automated tests (36 new); the independent reviewer approved with no blocking issues. A track of 5 points is too short for Step 4's motion fit, so Step 4 will set its own, longer minimum.

## Step 4: Sorting wanderers from travellers (MSD)

**What it does.** For every track, the program decides whether the torch was wandering (diffusion) or walking somewhere (directed transport). It uses only the track, never the answer key.

- **The question it asks.** Pick a torch and a time gap, say 4 photos. Over and over along the track, measure how far the torch got in 4 photos, square that distance, and take the average. That average is the **mean squared displacement (MSD)** for a gap of 4. Do the same for gaps of 2, 3, ..., 10 photos.
- **Wanderers and travellers grow differently.** A wanderer's steps point in random directions and partly cancel, so its squared distance grows in step with the time gap: twice the gap, twice the MSD. A traveller keeps going the same way, so its distance grows with the gap and its squared distance with the gap squared: twice the gap, four times the MSD.
- **Alpha.** Plot MSD against the time gap on log-log axes, and both kinds become straight lines. The slope is called **alpha**: about 1 for a wanderer and about 2 for a traveller. A track with alpha above 1.5 is labelled directed, and otherwise diffusive. The height of the line gives **D**, how jumpy the torch is.
- **Real time gaps, not rows.** When a torch was missed for one photo, its track has a hole. The program lines the positions up by frame number, so a two-photo jump is never counted as a one-photo step.
- **Too short to judge.** A track needs at least 20 points. Shorter tracks are kept but labelled *unclassified*: a slope fitted to a handful of points is mostly luck.

**Why we need it.** This is the question the whole project asks: which torches are carried somewhere and which just drift. In a cell, that separates cargo moved by motor proteins from particles jiggled by water.

**One thing that went wrong, and the fix.** The first version fitted gaps of 1 to 10 photos, as the plan said. On the practice videos it called 1 in 8 travellers wanderers even with a noise-free camera, and more than half when the picture was very grainy (SNR 1.5). Two things were flattening the start of a traveller's curve:
- Our travellers also jiggle. Over one photo the jiggle is as big as the steady walk, and the walk only wins over longer gaps.
- Every measured position is a little off. That error adds the same small amount to the MSD at every gap, which matters most at a gap of 1, where the real movement is smallest.

The fix skips the gap of 1 and fits gaps of 2 to 10. On perfect paths with the position error measured at SNR 1.5, this kept 98% of travellers labelled correctly instead of 74%. On the real SNR 1.5 videos the tracks are also short, so 3 in 10 travellers are still missed (below). A fancier fix (fitting the error as an extra number) was tried and rejected: with so few points it bent wanderers' curves and called 13% of them travellers.

**Crowding.** When two torches pass close, a track can briefly jump to the neighbour and back. That jump looks just like position error and flattens the curve. About 4 in 10 tracks contain such a jump. Those tracks are labelled correctly 94–97% of the time, against 98% for clean tracks. Torches that never come near another are labelled correctly every time down to SNR 3.

**Numbers to remember.** Default video, mean of 5 held-out seeds. Accuracy = share of labelled tracks whose label matches the answer key.

| SNR | Accuracy | Isolated torches | Tracks long enough to label (share of points) |
|---|---|---|---|
| no noise | 0.97 | 1.00 | 75% (93%) |
| 8 | 0.98 | 1.00 | 76% (93%) |
| 3 | 0.97 | 1.00 | 74% (92%) |
| 1.5 | 0.87 | 0.89 | 21% (41%) |

At SNR 1.5 the method fails in one direction. Wanderers are still labelled correctly (98%), but 3 in 10 travellers look like wanderers, and most tracks are too short to label at all. For pure diffusion, D is recovered within 2% from perfect positions. From the video it reads 5% high on clean pictures and 87% high at SNR 1.5, because the position error looks like extra jiggle. So D is reported, but the label uses only alpha. A perfect straight-line track gives alpha = 2.000. Labelling one video takes about 0.03 seconds.

**Reviewed and tested.** 228 automated tests (52 new); the independent reviewer approved with no blocking issues. All 8 deliberately broken versions of the classifier were caught by the tests.

## Step 5: Grading against the answer key

**What it does.** The program lays the answer key over its own marks, photo by photo, and counts what it got right. This is the only part of the program that sees both the answer key and the results. Detection, tracking and labelling never see it.

- **Pairing.** In each photo, every true torch is paired with one of the program's marks, so that the total distance is as small as possible (the Hungarian algorithm). No torch and no mark is used twice, and nothing more than 3 pixels (300 nm) apart is paired.
- **Finding torches.** *Recall* is the share of true torches that got a mark. *Precision* is the share of marks that belong to a real torch. *Localisation error* is how far off the paired marks are, on average (root-mean-square, in pixels).
- **Following torches.** Each track is given to the torch it follows most often. *Purity* is the share of track points that really belong to that torch. A torch counts as *recovered* only if one track follows it for at least 80% of the video and never picks up a neighbour's point on the way (no identity switch).
- **Labelling torches.** *Accuracy* is the share of labelled tracks whose label (wanderer or traveller) matches the answer key. Tracks too short to label are left out, and the report says how many there were.
- **Lonely and crowded torches.** A torch that never comes within 6 pixels of another is *isolated*. Recall, error, purity, recovered and accuracy are also given for isolated and crowded torches separately, because crowding is the main way the pipeline fails.

**Why we need it.** Without a grader, "it seems to work" is all we can say. With it, every step has a number, and we can see exactly where and why the pipeline fails. Earlier steps each had a small grader inside their tests, written slightly differently each time. Now there is one, used everywhere.

**One thing that went wrong, and the fix.** The first graders paired marks with torches using the raw distances and threw away pairs over 3 pixels afterwards. The pairing method tries to keep the *total* distance small, so it would sometimes give a torch a mark 3.5 pixels away (later thrown away) to save a little distance elsewhere, and lose a good 2.9-pixel pair. Now any pair over 3 pixels is made hugely expensive before pairing, so a close pair is never given up for a far one. This raised measured recall by one to two points at SNR 3 and 8.

**A stricter definition.** Step 3 counted a torch as "recovered as one track" even when that track briefly jumped to a neighbour. The project's goal says "without identity switches", so the official count now requires a clean track. That lowers the number from about 0.57 to about 0.40 on the default video. The lenient number is still reported for comparison.

**Numbers to remember.** Default video (40 torches), mean of 5 held-out seeds, official grader.

| SNR | Recall | Purity | Recovered (no switch) | Recovered: isolated / crowded | Accuracy |
|---|---|---|---|---|---|
| no noise | 0.93 | 0.93 | 0.41 | 1.00 / 0.27 | 0.97 |
| 8 | 0.93 | 0.93 | 0.39 | 1.00 / 0.24 | 0.98 |
| 3 | 0.93 | 0.93 | 0.41 | 1.00 / 0.27 | 0.97 |
| 1.5 | 0.68 | 0.92 | 0.01 | 0.04 / 0.00 | 0.87 |

Every isolated torch is found, followed cleanly from start to end, and labelled right, down to SNR 3. Only about 8 of the 40 torches are isolated, though. Of the crowded ones, only a quarter come out as one clean track. Grading one video takes about 0.1 seconds.

**Reviewed and tested.** 258 automated tests (30 new), each metric checked on small hand-made cases with answers worked out on paper. All 10 deliberately broken versions of the grader were caught.
## Step 6: The noise and crowding test

**What it does.** One command (`uv run python -m particle_tracking.sweep`) films the dark square 140 times and grades every film. It uses seven camera qualities (no noise, then SNR 8, 5, 3, 2, 1.5 and 1) and four crowd sizes (10, 20, 40 or 80 torches in the same square), with five different random films for each combination. It writes one table row per film, a summary table with the average and the spread for each combination, and the figures in `docs/figures/`. It takes about a minute and a half.

- **Why two dials, not one.** The plan was to turn only the noise dial. Steps 3 and 4 showed that the real trouble on the default film was torches passing close to each other, not the grain. So the sweep also turns the crowd dial, to show which of the two is in charge.
- **Why five films each.** One film can be lucky or unlucky. The figures show the average as a line and the best and worst of the five films as a shaded band.
- **Where accuracy falls below 90%.** For each crowd size, the program finds the noise level at which the labels drop below 90% correct, as the project goal asks.

**Why we need it.** A method that works on one example proves little. A reviewer wants to know where it stops working and why. The sweep answers both questions with numbers and pictures.

**What it found.**

- **Down to SNR 2, crowding sets the limit for tracking and labelling, and noise hardly matters.** The rows for no noise, SNR 8, 5 and 3 are the same within the spread between films. One exception: whenever there is grain, the detector also marks some false spots, between half a spot and four spots per photo. There are more of them when the square is emptier, because more of the picture is bare grain. With only 10 real torches, a quarter of all spots are false even at SNR 8 (precision 0.75). After linking, the five-photo minimum track length throws these flickers away, so tracking is not hurt. The position error grows as the picture gets grainier (about 12 nm at SNR 8, 40 nm at SNR 3 and 63 nm at SNR 2, for a torch on its own), but it stays far smaller than the distance a torch moves.
- **More torches, worse results, at any noise level.** Going from 20 to 80 torches in the 16 × 16 µm square, the share of torches followed by one clean track falls from about 0.63 to 0.18, and label accuracy from about 0.98 to 0.94. Down to SNR 3, a torch that never comes near another is still followed perfectly and labelled correctly every time. With 80 torches, only 1 in 11 stays that lonely.
- **Below SNR 2 everything breaks at once.** At SNR 1.5 a third of the torches are missed in each photo, so tracks break into short pieces. Almost no torch is followed from start to end, and only a third to a half of the track points belong to a track long enough to label. At SNR 1 the program finds a quarter of the torches and can label nothing.

**One thing that went wrong, and the fix.** In the first full run, the accuracy at SNR 1 came out as 100% for 40 and 80 torches, better than at SNR 2. It was true but meaningless: in five films only one to six tracks were long enough to label, and those few happened to be right. So the program now reports accuracy only where at least 20 tracks were labelled. Otherwise it says "too few tracks to measure". The lesson: always report *how many* things a percentage is based on.

**Two settings checked, and kept.** Earlier steps asked whether two settings should change. Both were tested on the two practice films only (seeds 100 and 101), across all four crowd sizes.
- *Alpha threshold 1.3 or 1.5* (the line between wanderer and traveller). Neither wins everywhere. 1.5 makes fewer mistakes on clean pictures. 1.3 makes fewer on very grainy ones, where travellers look flatter. The project's default of 1.5 stays.
- *Memory 1 or 2* (how many missing photos a track may skip). Above SNR 2 it makes no difference. At SNR 1.5, memory 2 joins more broken pieces, so about 60% more tracks become long enough to label, but about 1 in 100 more points ends up on the wrong torch. Memory stays at 1. Memory 2 is the better choice for very faint films where labelling more matters more.

**Numbers to remember.** Mean of 5 held-out films per box. Recovered = followed by one clean track for at least 80% of the film.

| SNR | Recovered: 20 / 40 / 80 torches | Accuracy: 20 / 40 / 80 torches |
|---|---|---|
| no noise | 0.62 / 0.41 / 0.19 | 0.99 / 0.97 / 0.95 |
| 8 | 0.64 / 0.39 / 0.18 | 0.97 / 0.98 / 0.94 |
| 3 | 0.63 / 0.41 / 0.21 | 1.00 / 0.97 / 0.95 |
| 2 | 0.60 / 0.39 / 0.17 | 0.98 / 0.96 / 0.91 |
| 1.5 | 0.02 / 0.01 / 0.00 | 0.93 / 0.87 / 0.91 (on the few tracks labelled) |

With 40 torches, accuracy crosses 90% at about SNR 1.7. With 10, 20 or 80 torches it stays above 90% until there are too few tracks left to measure (below SNR 1.5).

**Reviewed and tested.** 282 automated tests (24 new); the independent reviewer approved after three rounds. Both earlier rounds caught wrong claims about the results, not bugs in the code: first a statement that one setting won where the numbers said it did not, then a wrong explanation of the false spots. All 6 deliberately broken versions of the sweep were caught by the tests.