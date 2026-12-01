# P8 C1 reach: can a teacher box the players the detector stage loses? (design, version 1, 2026-11-27)

The pre-training label audit for any detector arm (docs/research/TRAINING_PROTOCOL.md, ml-training-rigor section 2:
what a label source teaches, measured against independent truth before any training). Report only: nothing is fitted,
tuned or trained. No download in stage 1. hou_cle_2016 stays unspent and gsw_sac_2015 apart; the allow-list
{gsw_cha_2016, gsw_bkn_2015} and the P8 guards (tools.p8_common.guard, refuse_cv_test) run on every name. The held-out
list (sportvu/splits.json) is never read or scored: heldout_game 12.16.2015 PHX at GSW, heldout_arena the Cleveland
arena, heldout_era the 2013 GSW at NYK game (video 6sAFbDBBAZc). Any outside label source a later stage brings in is
screened against the same list, and against the D85 test homes (MIA, TOR, LAC, LAL), before it is used (D150 (2)).

## 1. Question and mechanism

D208 and its supplement put the detector stage, C1, at 0.693 of the no-own-box misses on all 120 windows (post hoc,
P8_recallcause_supp.md 10.6): 3,384 misses, of which C1a_other (the player's image position inside only another
player's box) 1,491, C1c (no candidate at all near the player) 1,515, C1b (a referee box near the player) 230 and
C1a_own 148. A detector arm can only lower these if its labels box such players separately. Question: on the frames
and players where r23 loses them, how many C1 misses does a teacher box, per subclass, and what would that be worth at
build level after the measured raw-to-build transfer?

Stage 1 measures the teacher already held, YOLOX-X trained on SportsMOT (MixSort; P8_teachers.md, qualified at 0.1471;
its labels "predict the bounding box of the athlete in the case of occlusion", P8_labelsource.md). Stage 2,
Iter-Deformable-DETR trained on CrowdHuman, runs only after stage 1's rule (section 7), a docs/DATA_SOURCES.md row and
a verbatim re-read of its licence sentence and CrowdHuman table (P8_labelsource.md section 7); it gets its own dated
amendment before any download.

## 2. What E1b already measured, and what is new

E1b (P8_E1B.md sections 2 and 2b) measured the held teacher's reach on all of r23's raw misses on the 5,592 E1 corpus
frames of three pool games: 31.2 percent at 0.1471, four fifths placement (r23 had a box within 5 ft), with the
transfer-adjusted perfect-imitation build ceiling -0.0199 pooled and -0.0079 on gsw_cha_2016 (gate failed, D183). It
did not split misses by cause, it used corpus frames (read the a3run way, since shown not to be the build's frames on
seek windows, P8_recallcause.md 9.7), and its reach rule was the nearest foot, which a box shared with a neighbour can
satisfy for two players. New here: the misses are D208's C1 misses on the build's own frames (build_read), split by
subclass; reach is one to one; and the cost rows sit beside it.

## 3. Upper bound (from stored records, at design time)

If a student reached every C1 miss, E1b's measured transfer fractions per game (P8_E1B.md 2b: gsw_bkn_2015 presence
0.616, placement 0.378; gsw_cha_2016 0.364 and 0.240), with D-i misses counted as presence (no box within 5 ft) and
P-i as placement (a box 2.5 to 5 ft away), give a build-level fall in missed of 0.0153 of in-frame players on
gsw_cha_2016 (774 D-i and 642 P-i C1 misses over 28,427 in-frame players, D202's record), 0.0348 on gsw_bkn_2015 (1,170
and 798 over 29,370) and 0.0252 pooled. C1 alone cannot reach E1b's 0.020-and-0.010 adoption bar on gsw_cha_2016 even at
perfect reach. So stage 1 asks whether a teacher reaches enough of C1 to close E1b's gap on that game when added to what
E1b's ceiling already counts (section 7), not whether C1 alone makes an arm.

## 4. Misses, frames and the sample

- **C1 misses.** Recomputed with tools/p8_recallsupp.py classify_window from the stored candidates (recallcause/ for
  the supplement's 46 certified windows, recallsupp/ for its 74 re-read ones), on D205's rows recomputed with the row
  gate (tools.p8_recallcause.d205_rows). Each C1 miss: game, window, frame, SportVU pid, unit (P-i or D-i), subclass.
  **Gate R0:** the counts equal the supplement's units_120_post_hoc C1 subclass counts in every unit, per game and
  pooled (P8_recallcause_supp.md 10.5); else stop.
- **Sample (fixed now).** In each of the 120 windows, the frames holding at least one C1 miss, sorted by frame index;
  if more than 8, the 8 at ranks round(linspace(0, n - 1, 8)); every C1 miss on a sampled frame is in the sample. At most
  960 frames. Shares are computed on the sample; counts are scaled to the full C1 set per window (window count over
  sampled count) before the build-level rows.
- **Frames.** Read with the build's read path (tools/p8_recallsupp.py build_read, the supplement's copy of posefoot's,
  with stage A's environment: HF_HUB_OFFLINE=1, PYTORCH_ENABLE_MPS_FALLBACK=1, the gate device from each window's build
  record). A window whose read validation fails is left out and counted. **Gate R1:** on the first sampled frame of
  every window, r23's capture (tools.p8_recallcause.Raw) equals the stored R_post exactly, so the decoded frame is the
  one the C1 classes were read on; a window that fails is left out and counted, and if more than 5 windows fail the run
  stops.

## 5. The teacher (stage 1)

tools.p8_teachers.load_runner("yolox_x_sportsmot") on CPU, unchanged: test size 800x1440, its NMS 0.7, the 0.05 floor,
boxes at or above 0.1471 used for reach (P8_teachers.md's qualified threshold), the 0.05 to 0.1471 band reported apart.
The teacher boxes players only (SportsMOT labels no referees), so no referee rule applies to it. **Gate R2 (pre-flight):**
the weights hash as recorded (yolox_x_sports_train.pth.tar, SHA-256 58547880...0ed1c, the teachers workspace's
preds/yolox_x_sportsmot.json), and on the first 20 of that record's 50 frames (CPU, 0.839 s a frame) the run's
predictions equal the stored ones at their rounding; else stop (platform or code drift).

## 6. Statistics (fixed now)

For each sampled frame: SportVU positions of all ten players (D205's row), H_truth, in-frame by sportvu.eval's margin.
Box feet are bottom centres through H_truth (as D208).
- **Reach.** A C1 miss j is reached by a box set when, in a one-to-one assignment (Hungarian on foot distance, pairs
  within sportvu.eval.MISS_FT, 2.5 ft) of the set's feet to all ten players, j is assigned a box. So a box shared with a
  neighbour counts once.
- **Floor.** The same rule on r23's own class-0 boxes at conf 0.25 after its NMS (the stored R_post plus R_low): what
  lowering r23's threshold alone gives. **Beyond the floor:** misses the teacher reaches and the floor does not.
- **Rows,** per subclass (C1a_other, C1c, C1b, C1a_own), per unit (P-i, D-i) and per game and pooled: reach share of the
  teacher at 0.1471, of the floor, and beyond the floor, each with a window-cluster bootstrap (2,000 resamples, seed 0,
  tools.p8_resetfix.resample_picks over sorted windows).
- **Cost rows, beside reach,** per sampled frame and pooled: teacher boxes with no player of all ten within
  sportvu.eval.GHOST_FT (3.0 ft), the ghost proxy; duplicates (in-frame players with two or more teacher feet within
  2.5 ft, tools.p8_resetfix.frame_extra's count); the same two for r23 at 0.40 and at the floor for comparison.
- **Transfer-adjusted C1 ceiling** of a box set S, per game: C_S = -(R_D x f_pres + R_P x f_plc) / N, where R_D and R_P
  are S's beyond-floor reached C1 misses of D-i and P-i (scaled to the full set), f_pres and f_plc E1b's per-game
  fractions (section 3) and N the game's in-frame players (D202). Pooled: the sums. No loss term (a student's lost
  finds are not measured here), so C_S is optimistic, as E1b's C_opt was.
- **Headroom** H, per game: C of the C1a_other and C1c misses that neither the floor nor the held teacher reaches, as
  if all were reached.

## 7. Decision rule (registered now)

E1b's ceiling for the held teacher's labels was -0.0199 pooled and -0.0079 on gsw_cha_2016 against the bar of -0.020
and -0.010 on every game; the gap on gsw_cha_2016 is 0.0021. E1b's reading was that a realistic student keeps about half
of a ceiling.
- **Stage 1 never adopts anything.** The held teacher's labels were already gated by E1b (D183); stage 1 sets the bar
  a new source must beat and checks that the measurement works.
- **Stage 1 to stage 2:** stage 2 (Iter-Deformable-DETR) is designed only if H is at most -0.0042 on gsw_cha_2016 (twice
  the gap, since a student keeps about half) and below 0 pooled. Else the CrowdHuman-detector stage is not run: even a
  crowd detector that boxed every remaining overlap and no-candidate miss could not close gsw_cha_2016's gap at a
  realistic transfer.
- **After stage 2 (registered now, applied then):** a training-arm design is justified only if stage 2's increment over
  the held teacher, the transfer-adjusted C1 ceiling of the misses Iter-Deformable-DETR reaches and neither the floor
  nor the held teacher does, is at most -0.0042 on gsw_cha_2016 with its window interval below -0.0021, and below 0
  pooled; and its ghost proxy per sampled frame is at most twice the held teacher's. The arm's own design then needs E1b
  section 2b's full bound for the new labels, on all misses, before any unit.
- **Kill:** if stage 1's H misses the stage 2 bar, or stage 2's increment is above -0.0021 on gsw_cha_2016 (perfect
  imitation of its C1 gains would not close the gap), the detector line stays paused under D183 for these label
  sources, and the next candidates (SHOT and E-BARD labels, P8_labelsource.md section 5) would need their own audit.
- The thresholds come from E1b's registered bar and gap; no number of this item has been seen.

## 8. Limits

- Raw reach on build frames is not a build effect; the transfer fractions are E1's, measured on corpus frames and a
  different student, and E1b found the transfer model uncertain by about 0.0035 per game in either direction (2b).
- The C1 classes are the supplement's post hoc 120-window classes; the 46 certified windows use stored candidates
  checked equal to the build read by G0 and G1 of the supplement.
- Truth bias (D202): truth frames were selected with r23's boxes, so misses on frames r23 handles badly are under-read.
- The sample caps big windows at 8 frames; the scaled counts assume a window's sampled frames stand for its others.
- The teacher boxes players only; a teacher box on a referee near a C1b miss is not separable here.

## 9. Cost and writes

One lock job ("p8 c1reach stage1", frozen CV python, CPU detector and teacher): D205's rows on 120 windows (about the
supplement's 3 minutes), the build read of 120 windows (stage A's rate, about 8 s a window, 16 minutes), R1's 120 r23
frames (about 1 minute), the teacher on at most 960 frames (P8_teachers.md: 348.5 CPU s for 400 frames, so about 14
minutes) and R2's 20 frames: about 35 minutes, cap 60. 0 Colab units. Writes: reports/research/p8_c1reach_stage1.json
(checked with find_private) and nothing else; the teacher's per-frame boxes stay in the reference root's c1reach/
folder, not committed. Manifests watched before and after (labels, label_build, truth_accept, cache, builds/r23,
recallcause/, recallsupp/, the teachers workspace); any change stops the run.

## 10. Version 1.1 (2026-11-27; the design review of 658e3a98, GO WITH CHANGES; rebased on v4-research b4262d7d; before any code)

Where this section differs from sections 1 to 9, it rules.

**10.1 Section 3, corrected.** As written, section 3 is wrong: perfect C1 reach would lower missed by 0.0153 on
gsw_cha_2016, which passes E1b's -0.010 bar, since that bound has no loss term. The quantity that matters is the reach
beyond what the held teacher's labels already give, under a union label set (the held teacher's labels plus the new
source's extra boxes). Section 3's numbers were computed at design time from stored records (the supplement's tables
and D202's in-frame counts); they are bounds, not results. "Pooled" in this design is gsw_cha_2016 plus gsw_bkn_2015,
not E1b's pooled with gsw_sac_2015.

**10.2 Stage 1 recast.** Stage 1's rule cannot fail: the headroom H of the C1a_other and C1c misses on gsw_cha_2016 is at
most -0.0142 if every one were reached (709 D-i and 607 P-i misses at f_pres 0.364 and f_plc 0.240 over 28,427 in-frame
players), 3.4 times the bar. So stage 1 is the held-teacher reference set and a measurement check, not a gate: it
measures the held teacher's reach and cost and validates the measurement (R0, R1, R2 and the positive control, 10.9). It
decides nothing by itself; stage 2 is designed after it as section 7 says, with the rule of 10.6.

**10.3 The environments (blocker).** The teacher cannot import in the frozen CV python (no loguru), and R2's record was
made in the teachers venv, kept outside the repository (Python 3.13.3, torch 2.15.0). Nothing is installed into the frozen python. One
lock job runs two processes in sequence:
- **Step A, the frozen CV python:** the guards; D205's rows with the row gate; R0; the sample; build_read on the 120
  windows with r23's capture on every sampled frame (R1, 10.8); every sampled frame written losslessly (PNG) to the
  reference root's c1reach/frames/, with its SHA-256; one inputs file (per sampled frame: the ten SportVU positions,
  in-frame flags, H_truth, the C1 misses with unit, subclass and pid, r23's stored R_post and conf 0.25 boxes, and the
  frame's SHA-256). The frames stay for stage 2.
- **Step B, the venv:** checks every frame's SHA-256 against the inputs file; R2 (section 5) on the box-truth frames of
  the teachers workspace, which are exempt from the allow-list (they include gsw_ind_2016) and admitted only after
  tools.p8_teachers' record check passes on them; then tools.p8_teachers.load_runner("yolox_x_sportsmot", ..., "cpu")
  on every sampled frame with torch.set_num_threads(4). Never cmd_run, which would overwrite the R2 record. Writes the
  teacher's boxes to c1reach/.
- **Step C, the system python, no lock:** the statistics of section 6 and 10.4 to 10.9 and the record.

**10.4 The bar and the noise floor (replaces section 7's "twice the gap").** From the review: gsw_cha_2016's window
half-width on a build-level missed row is about 0.006 (P8_E1R.md), so a C1 increment must be about -0.0041 or better to
stand out; the bar stays -0.0042, now justified by that noise floor rather than by doubling the gap. The -0.0021 line
(the gap itself) stays as the kill line.

**10.5 The transfer's uncertainty.**
- The intervals include the uncertainty of f: in each bootstrap replicate, our windows are resampled and E1's corpus
  windows are resampled within each game, and f_pres and f_plc are recomputed from E1's per-window counts, as E1b 2b
  did (tools/p8_e1b_bound.py's transfer counts, from stored files).
- A sensitivity row adds gsw_cha_2016's +0.0048 transfer-model residual (P8_E1B.md 2b) to its C.
- Registered: if the stage-2 increment's interval necessarily spans the bar given f's spread (about +-0.0045 on
  gsw_cha_2016 from f alone), the reading is "not resolvable with these truths" and the detector line stays paused.

**10.6 Stage 2's outcomes (replaces section 7's rule after stage 2; every zone has an action).**
- Increment at most -0.0042 on gsw_cha_2016, its interval below -0.0021, below 0 pooled, and the ghost proxy at most twice
  the held teacher's: a training-arm design is justified (a union label set; it needs E1b 2b's full bound on all misses,
  with a loss term if any design replaces the held teacher's labels instead of adding to them).
- The same, but the interval crosses -0.0021: "not resolvable with these truths" (10.5) when f's spread alone forces
  it; otherwise "not shown". Either way no arm; the detector line stays paused.
- Increment between -0.0042 and -0.0021: short of the noise-floor bar; no arm; paused.
- Increment above -0.0021: the CrowdHuman-detector line is closed for these sources (kill, as section 7).
- The increment passes but the ghost proxy fails: no arm on its raw boxes; a filtered-label design may be registered
  as a new item; paused meanwhile.

**10.7 The P-i mapping and its extremes.** P-i misses count as placement (f_plc) and D-i as presence (f_pres), as
registered; beside it, the two extremes (every C1 miss at f_plc; every one at f_pres) are reported.

**10.8 A court filter, and R1 everywhere.** Before the ghost proxy and the reach, both teachers' boxes are kept only
when their foot, through H_truth, lies inside the court lines plus 3 ft on every side (SportVU court coordinates, 94 by
50 ft). The teacher may box referees (its labels exclude them, but the model is not prevented from boxing them); the
cost rows report its boxes within 2.5 ft of no player separately from those near one. R1 runs on every sampled frame,
not only the first: r23's capture must equal the stored R_post on each, a frame that fails is left out and counted, and
more than 5 percent failing stops the run.

**10.9 The assignment and a positive control.** Reach uses tools.p8_one2one.assign_1to1 (Hungarian on foot distance
over all ten players, pairs beyond 2.5 ft cost 1e6, no referee boxes for the teacher): a single stage at 2.5 ft, unlike
O.two_stage, which adds a second stage at 5 ft for the leftovers. Positive control: on the same frames, the teacher's
one-to-one reach of r23's own hits (in-frame players assigned an r23 box at 0.40 by assign_1to1). Gate: at least 0.90;
else the measurement is suspect and stage 1 reports nothing (E1b found the teacher reaching 97 percent of r23's finds by
the nearest rule).

**10.10 Wording.** hou_cle_2016: no data read. The held teacher carries its own residual risk under D150 (2): it was
trained on SportsMOT, whose games cannot be identified, so a held-out game in its training set cannot be ruled out;
disclosed, as for every use of it.

**10.11 A smoke before the job.** Both environments on one seek window, gsw_cha_2016_s07_w00 (about 2 lock minutes): step
A's build read, the frames dumped with their hashes, R1 on every sampled frame; then step B's hash check, R2, the teacher
and the positive control. The 35-minute job runs only after the smoke passes and the lead's go. Cost of the frames: about
960 PNG frames of 1280 by 720, about 1.5 GB in the reference root.

**10.12 The code check of 826d5d06 (2026-11-27; GO WITH CHANGES; after the smoke, before the full run).** Where this
differs from 10.1 to 10.11, it rules.
- **The union-baseline sensitivity (replaces 10.5's residual row).** E1b's C on gsw_cha_2016 for the held teacher's
  labels is -0.0079; with the transfer model's +0.0048 residual it is -0.0031, so the gap stage 2 would face is 0.0069
  instead of 0.0021. The record reports that pair (union_baseline), and stage 2's reading (10.6) is also shown under the
  larger gap.
- **Order.** D205's rows, the classes and R0 run for every window before any frame is read.
- **Caps in code.** Step A stops past 45 minutes (checked between windows), step B past 20 minutes (checked between
  frames).
- **Watches.** Step B hashes the teachers workspace's preds/yolox_x_sportsmot.json and the weights before and after;
  any change stops it. Step A checks and records the library versions against D208's pinned set.
- **The PNG round trip.** Each written frame is read back and must equal the decoded array exactly.
- **Bootstrap.** The share intervals are stratified by scope: a game's windows within the game; pooled, within each
  game.
- **Denominators.** Windows left out by the read validation, frames failing R1, and the C1 misses on them are
  reported, with the share of C1 misses in windows that have sampled frames.
- **Corrections.** R2's box-truth frames come from the games 201206070BOS and 201602270OKC (the teachers workspace's
  frames.json), not gsw_ind_2016 as 10.3 said. tools/p8_c1reach.py e1_per_window loads the E1 corpus prediction chunks
  whole (they include gsw_sac_2015's) but uses only gsw_cha_2016 and gsw_bkn_2015 frames.
- **The smoke** (gsw_cha_2016_s07_w00, at 826d5d06; reports/research/p8_c1reach_stage1_smoke.json, its report step
  rerun with this version's code): R1 0 of 8 failed, every hash equal, R2 20 of 20 equal, positive control 58 of 59
  (0.983). Its reach numbers are one window and are not read.
- The full run: steps A and B chained under one lock command, then step C.


## 11. Stage 1 result (2026-11-28; run at e75c0152; reports/research/p8_c1reach_stage1.json)

**11.1 The run.** One lock job ("p8 c1reach stage1", 1,600 s from the lock's "done in" line, including a short wait for
another job): step A 906 s and step B 664 s (the seconds in the reference root's c1reach/inputs.json and
c1reach/teacher.json, which also hold R1's and R2's results); step C on the system python, no lock. hou_cle_2016: no
data read.
- R0 passed: the C1 recount equals the supplement's tables in every unit, per game and pooled.
- R1: 0 of 775 sampled frames failed; 0 windows undetermined; every one of the 3,384 C1 misses lies in a window
  with sampled frames (1,012 of them on the sampled frames; windows with fewer than 8 C1 frames contribute all of
  theirs, so 775 frames, not 960).
- R2: 20 of 20 box-truth frames reproduce the stored teacher predictions exactly; every frame and image hash matched;
  the teachers workspace was unchanged.
- Positive control: the held teacher reaches 4,831 of r23's 5,057 in-frame hits on the same frames, 0.955
  (gate 0.90): passed.

**11.2 Reach on the sampled C1 misses (one to one at 2.5 ft; window bootstrap, stratified by game).** Shares of the
sampled misses: the held teacher at 0.1471 (court-filtered), the floor (r23 at 0.25), beyond the floor (the teacher
reaches, the floor does not) with its interval, and the teacher with its 0.05 to 0.1471 band.

| unit | subclass | sampled misses | teacher | floor | beyond the floor [interval] | teacher with band |
|---|---|---|---|---|---|---|
| P-i | C1a_other | 137 | 0.299 | 0.022 | 0.277 [0.202, 0.356] | 0.299 |
| P-i | C1c | 268 | 0.280 | 0.015 | 0.265 [0.204, 0.330] | 0.287 |
| P-i | C1b | 11 | 0.545 | 0.091 | 0.455 [0.143, 0.800] | 0.545 |
| P-i | C1a_own | 26 | 0.192 | 0.000 | 0.192 [0.048, 0.364] | 0.192 |
| P-i | C1 | 442 | 0.287 | 0.018 | 0.269 [0.219, 0.320] | 0.292 |
| D-i | C1a_other | 263 | 0.540 | 0.061 | 0.490 [0.426, 0.556] | 0.544 |
| D-i | C1c | 236 | 0.203 | 0.038 | 0.169 [0.114, 0.231] | 0.203 |
| D-i | C1b | 45 | 0.711 | 0.089 | 0.622 [0.467, 0.761] | 0.711 |
| D-i | C1a_own | 26 | 0.154 | 0.000 | 0.154 [0.038, 0.296] | 0.154 |
| D-i | C1 | 570 | 0.396 | 0.051 | 0.353 [0.300, 0.405] | 0.398 |
| both | C1a_other | 400 | 0.458 | 0.048 | 0.417 [0.367, 0.468] | 0.460 |
| both | C1c | 504 | 0.244 | 0.026 | 0.220 [0.176, 0.268] | 0.248 |
| both | C1b | 56 | 0.679 | 0.089 | 0.589 [0.458, 0.705] | 0.679 |
| both | C1a_own | 52 | 0.173 | 0.000 | 0.173 [0.080, 0.269] | 0.173 |
| both | C1 | 1012 | 0.349 | 0.037 | 0.316 [0.276, 0.357] | 0.352 |

By game, all C1:

| game | sampled misses | teacher | floor | beyond the floor [interval] |
|---|---|---|---|---|
| gsw_cha_2016 | 457 | 0.274 | 0.031 | 0.247 [0.189, 0.310] |
| gsw_bkn_2015 | 555 | 0.411 | 0.041 | 0.373 [0.320, 0.420] |

**11.3 Transfer-adjusted C1 ceilings (beyond the floor, scaled to the full C1 counts; P-i at f_plc and D-i at f_pres,
with the two extremes; joint bootstrap of our windows and E1's, and the f-only interval).** E1's per-window counts
reproduced E1b's record on both games. Pooled is gsw_cha_2016 plus gsw_bkn_2015.

| scope | C | C, f only | C, all at f_plc | C, all at f_pres | H (C1a_other and C1c left) | H, f only |
|---|---|---|---|---|---|---|
| gsw_cha_2016 | -0.0053 [-0.0082, -0.0029] | [-0.0069, -0.0035] | -0.0039 [-0.0056, -0.0023] | -0.0059 [-0.0098, -0.0029] | -0.0086 [-0.0118, -0.0059] | [-0.0108, -0.0064] |
| gsw_bkn_2015 | -0.0157 [-0.0223, -0.0102] | [-0.0179, -0.0132] | -0.0115 [-0.0159, -0.0076] | -0.0187 [-0.0270, -0.0119] | -0.0157 [-0.0202, -0.0117] | [-0.0179, -0.0133] |
| pooled | -0.0106 [-0.0142, -0.0074] | [-0.0120, -0.0090] | -0.0077 [-0.0101, -0.0056] | -0.0124 [-0.0169, -0.0084] | -0.0123 [-0.0149, -0.0097] | [-0.0138, -0.0106] |

Union baseline (10.12): E1b's C on gsw_cha_2016 for the held teacher's labels -0.0079, with the transfer model's residual
-0.0031; the gap to the -0.010 bar 0.0021, or 0.0069 with the residual.

**11.4 Cost rows (all 775 sampled frames).**

| box set | boxes | ghost proxy (no player within 3 ft) | near no player (beyond 2.5 ft) | duplicates |
|---|---|---|---|---|
| held teacher (0.1471, court-filtered) | 7,628 | 1,402 | 1,898 | 540 |
| r23 at 0.40 | 7,053 | 1,441 | 1,879 | 397 |
| r23 floor (0.25) | 7,258 | 1,577 | 2,027 | 413 |

**11.5 Reading.**
- As registered (10.2), stage 1 decides nothing; it is the held-teacher reference set, and its measurement checks
  passed.
- The held teacher reaches 0.349 of the sampled C1 misses, 0.316 beyond what lowering r23's threshold to 0.25 gives
  (0.037). By subclass it reaches C1a_other 0.458 (D-i 0.540, P-i 0.299), 0.417 beyond the floor, and C1c 0.244.
- H, the C1a_other and C1c misses neither the floor nor the held teacher reaches, is -0.0086 on gsw_cha_2016 (interval
  [-0.0118, -0.0059]), beyond the -0.0042 bar of 10.4 even at the interval's upper end; under the larger gap of
  0.0069 its point is past that gap, but its interval's upper end (-0.0059) does not clear it. H is the ceiling of a
  source that reaches every remaining C1a_other and C1c miss: a crowd detector would need about 49 percent of exactly
  the misses the in-domain teacher fails on to make -0.0042 (0.0042 / 0.0086), and about 80 percent to make 0.0069. So a
  stage 2 design is worth writing, with that as its prior; whether a crowd detector reaches those misses is stage 2's
  question.
- The held teacher's C on gsw_cha_2016 (-0.0053) is part of what E1b's whole-label ceiling already counted, on other frames
  and by the nearest rule; it is not added to E1b's -0.0079.
- Post hoc, not tested: the teacher reaches C1b misses (a referee box near the player) at 0.679; its labels exclude
  referees, but some of those reaches may be a box on the referee assigned to the player (10.8's caveat). It draws more
  boxes and duplicates than r23 at 0.40 (7,628 against 7,053; 540 against 397) at about the same ghost proxy. The
  teacher's counts are after the court filter and r23's are not, so this comparison slightly favours the teacher.
- Limits as in section 8: raw reach, E1's transfer, post hoc classes, truth bias, the sample.

## 12. Stage 2 design draft (2026-11-28; not registered; held for Lucien's licence ruling; nothing downloaded)

A draft for the lead, to be registered by a dated amendment before any stage 2 download or number. It takes one of two
crowd detectors, chosen by that amendment:
- **S2-I, Iter-Deformable-DETR R-50 (CrowdHuman)**, if Lucien accepts the MIT grant that rests on its README sentence
  alone (no LICENSE file; P8_labelsource.md section 7; D160 puts a weights-licence question like this to him);
- **S2-C, CrowdDet RCNN EMD with RM (CrowdHuman)** otherwise: an MIT LICENSE file is present, and its weights, with no
  stated licence and trained on non-commercial data, follow the held teacher's MixSort precedent under D150 (1).

**12.1 Before any download.** A docs/DATA_SOURCES.md row with the chosen repository's licence text and CrowdHuman's
terms re-read verbatim (P8_labelsource.md section 2); the weights' URL and, after download, their SHA-256; a separate
environment outside the repository, with nothing installed into the frozen python or the teachers venv. A feasibility
probe on 5 of the stored frames, timed, comes first: Iter-Deformable-DETR's deformable attention is a CUDA op upstream,
so on this Mac it needs the pure PyTorch path, which may be slow; CrowdDet is a plain Faster R-CNN FPN. If the probe
projects more than 60 lock minutes for the 775 frames, the amendment says so and the lead decides.

**12.2 The operating point (fixed before any number).** P8_teachers.md's qualification (recall at r23's precision on
the 50 box-truth frames) failed the COCO person detectors (recall 0.035 and 0.060), which box spectators and benches
as well as players. A CrowdHuman detector boxes every person too, so that rule is likely to fail it for the same
reason, and choosing a threshold on the C1 frames is not allowed. Proposed instead: a fixed score of 0.5, with
0.3 and 0.7 reported as sensitivities, and the court filter of 10.8 before everything. The ghost proxy and the near-no-
player count carry the cost of non-player boxes.

**12.3 What runs.** The 775 stored PNG frames (hash-checked against stage 1's inputs), the same C1 misses, the same
one-to-one reach, floor, cost rows and transfer; the positive control on r23's hits at 0.90 again. The increment is the
C1 misses the crowd detector reaches that neither the floor nor the held teacher reaches; its ceiling is C of that
increment, with the joint and f-only intervals, the extremes, and the union-baseline pair (gaps 0.0021 and 0.0069).
The reading follows 10.6 with every zone's action, shown under both gaps.

**12.4 Cost.** No lock time for the frames' decode (they are stored). The crowd detector on 775 frames at the probe's
measured rate, under the lock; the report on the system python. hou_cle_2016: no data read.

## 13. Stage 2 registered: S2-C, CrowdDet (2026-11-28; the lead's ruling; before any download or number)

Where this section differs from section 12, it rules.

**13.0 The prior, first.** Stage 1's H on gsw_cha_2016 (-0.0086) is the ceiling of a source that reaches every
C1a_other and C1c miss that neither r23's floor nor the in-domain held teacher reaches. To make the -0.0042 bar, CrowdDet
would need to reach about 49 percent of exactly those misses; to make 0.0069, the gap under the transfer model's
residual, about 80 percent. They are the misses an in-domain player detector already fails on, and CrowdDet is an
out-of-domain (web images) person detector; that is the honest prior for this stage.

**13.1 The choice.** Stage 2 is S2-C, CrowdDet. Options weighed by the lead: waiting for Lucien's ruling on
Iter-Deformable-DETR's README-only grant would leave the machine idle until morning; CrowdDet has an MIT LICENSE file,
and its weights fall under the MixSort precedent of D150 (1), so it is within current rules. Iter-Deformable-DETR stays a
possible later S2-I if Lucien accepts its grant; it would then be reported beside CrowdDet as a second source, never
as a rescue of a failed S2-C.

**13.2 The source, read verbatim on 2026-11-28** (raw files fetched with curl, not a summarising fetch):
- Code: github.com/xg-chu/CrowdDet (Purkialo/CrowdDet now resolves there), default branch master; LICENSE "MIT
  License", "Copyright (c) 2020 Megvii Technology", the standard MIT grant over "this software and associated
  documentation files" (raw.githubusercontent.com/xg-chu/CrowdDet/master/LICENSE; identical bytes from the Purkialo raw
  URL and the GitHub API, spdx_id MIT). The code is cloned at the commit current at download, whose SHA is recorded.
- Weights: "RCNN EMD with RM (trained with PyTorch)", AP 0.9030, MR 0.4128, JI 0.8263, rcnn_emd_refine.pth
  (README.md's Google Drive link). Chosen over the MegEngine-converted row (0.9097, 0.4102, 0.8271) because it was
  trained by the code that will run it. The README states no licence for the weights and does not name their training
  data in words; its table is CrowdHuman's. SHA-256 recorded at download.
- Training data's terms (www.crowdhuman.org/download.html): "You will use the data only for non-commercial research and
  educational purposes." and "You will NOT distribute the above images." Use here is non-commercial research, and the
  weights are never redistributed or committed.
- The docs/DATA_SOURCES.md row is written in this commit, marked not downloaded.
- Held-out screen: CrowdHuman is web images whose games cannot be identified; a residual risk that a held-out game's
  image is among them is disclosed (D150 (2)).

**13.3 The environment.** A separate venv outside iCloud and outside the repository, with the CrowdDet code and weights
in the P8 data folder; nothing is installed into the frozen python or the teachers venv. Its Python, torch, torchvision
and OpenCV versions are recorded. CrowdDet's test path may assume CUDA; the runner maps it to the CPU through the
loader's map_location and the model's device only. Any further change to CrowdDet's code is listed in the record; a
change to its model or post-processing logic stops stage 2 for a dated amendment.

**13.4 The 5-frame probe (under the lock, before the full stage 2).** The first 5 frames of stage 1's inputs, hash-checked;
CrowdDet's own inference and post-processing (its test configuration's thresholds and set NMS, unchanged) on the CPU
with 4 threads; seconds per frame, boxes per frame, and that every frame yields boxes. Gate: the projection for the
775 frames is at most 60 lock minutes, else the lead decides. The probe's boxes are not scored.

**13.5 What runs (after the probe and the lead's go).** Stage 1's 775 stored frames and inputs (hash-checked); CrowdDet's
boxes with score at least 0.5, court-filtered (10.8); sensitivities at 0.3 and 0.7. The same statistics as stage 1:
one-to-one reach (assign_1to1), the floor, the cost rows, the positive control on r23's hits (gate 0.90). The increment
is the C1 misses CrowdDet reaches that neither the floor nor the held teacher reaches (stage 1's stored teacher boxes);
its ceiling C with the joint and f-only intervals, the extremes, and the union-baseline pair. The reading is 10.6's,
every zone with its action, shown under the gap of 0.0021 and under 0.0069. The ghost condition compares CrowdDet's
ghost proxy per sampled frame with the held teacher's on the same frames. Stage 2 runs only after stage 1's ml-review
passes, or after its fixes, if any, leave stage 1's inputs and teacher boxes unchanged.

**13.6 Cost and writes.** The probe about 2 lock minutes; the full pass at the probe's rate, cap 60; the report on the
system python. Records: reports/research/p8_c1reach_stage2_probe.json and p8_c1reach_stage2.json; CrowdDet's boxes in
the reference root's c1reach/. hou_cle_2016: no data read.

**13.7 Code note (2026-11-28; tools/p8_c1reach_s2.py written; nothing downloaded or run).**
- The clone is pinned to xg-chu/CrowdDet at e3620a6bb300256fb8b460948138839ca5dc7c5f (master on 2026-11-28, read
  through the GitHub API), and the runner refuses a clone at another commit or with local changes. The weights' SHA-256
  is a constant set by a dated amendment after the download; until then the runner refuses to start.
- The runner calls CrowdDet's own tools/inference.py get_data (reading each stored PNG) and post_process unchanged,
  with the rcnn_emd_refine test configuration as shipped: set NMS at 0.5, pred_cls_threshold 0.01, and
  visulize_threshold 0.3, so CrowdDet itself returns nothing under 0.3 and the 0.3 sensitivity is its own output floor.
  Its training boxes are CrowdHuman's full boxes (gt_boxes_name 'fbox' in that configuration). Its network uses
  torchvision's roi_align and nms only, with no compiled extension, and the shipped loader already maps to the CPU.
- The venv steps import nothing from the repository but the runner itself: the repository's top-level config.py would
  otherwise shadow CrowdDet's config module. The report step, on the system python, runs every guard.
- Under the larger gap (0.0069), the zones of 10.6 move with it: the kill line at -0.0069 and the bar 0.0021 below it,
  at -0.0090, the same distance as under the registered gap.

**13.8 The S2-C design review (2026-11-28; on 3777ec61, GO WITH CHANGES; before any download or number).** Where this
differs from 13.1 to 13.7, it rules. Its first item (the 49 and 80 percent prior) is 13.0.
- **The action follows the 0.0021 gap**; the 0.0069 gap is a sensitivity (kill at -0.0069, bar at -0.0090, the lead's
  confirmation). An increment that passes under 0.0021 but not under 0.0069 reads "passes, not robust to the transfer
  residual", and any training-arm design must carry that limit.
- **The headline increment is on C1a_other plus C1c**, the population of H and of the prior; C1b and C1a_own are
  reported apart. A registered sensitivity adds a referee mask: CrowdDet boxes at IoU 0.5 or more with r23's class-1
  (referee) boxes at 0.40 are dropped. Those boxes come from the stored candidates' "other": step A's inputs now carry
  them ("r23_ref"); for the stage 1 inputs already made, the report reads them from the same stored candidate files step
  A read and checks, frame by frame, that their R_post equals step A's.
- **The union merge rule.** A CrowdDet box joins the union only if no held-teacher box at 0.1471 has IoU 0.5 or more with
  it. The increment is the C1 misses the union reaches (one to one) and neither the floor nor the held teacher reaches.
  The ghost bar is on the union: at most twice the held teacher's ghost proxy per sampled frame (stage 1: 1,402 over
  775 frames, 1.81); the union's duplicates are reported.
- **The reading uses score 0.5 only**, applied after set NMS as upstream does; 0.3 and 0.7 are reported and cannot rescue
  a failed 0.5.
- **The port.** torch.load with weights_only=True first; if it fails, the run stops and the lead is told, with no
  fallback to weights_only=False on the pickle. load_state_dict is strict. The record holds the weights path, the
  checkpoint's keys and the use of its "state_dict" key, and the load method. The download records the file's SHA-256
  and size, both registered as constants by a dated amendment before the probe.
- **The probe's checks, besides timing:** (i) CrowdDet's one-to-one reach of r23's hits on its 5 frames, at least 0.90;
  (ii) CrowdDet's boxes per frame before and after the court filter, and its in-court ghost proxy per frame; (iii) the
  versions and the load method; (iv) the probe's boxes stored with a hash, and the full run's first 5 frames must
  reproduce them exactly, else it stops.
- **docs/DATA_SOURCES.md:** the weights' training data is "inferred" from the README's table, and D160 (Lucien treated a
  repository's MIT licence as covering its released weights) is cited beside the MixSort precedent.

**13.9 The code check of 656f88cd (2026-11-28; GO WITH CHANGES; before any download).** The venv, the clone and the
download wait for Lucien's yes; nothing of CrowdDet's is fetched until then.
- After its imports, the loader requires CrowdDet's config, network and nms_utils modules to come from the pinned
  clone's src folder, and records their paths.
- The probe passes only if every one of its frames yields boxes (13.4), besides the positive control and the timing.
- The record reports each population's loss to the scaling beside its increment: misses in windows whose sampled
  frames hold none of that population. From stage 1's inputs that is 61 of the 378 C1b and C1a_own misses, and 0 of the
  3,006 C1a_other and C1c misses.
- H is recomputed in the stage-2 record with the headline population's own scaling (H_per_population), since stage 1
  scaled all C1 subclasses together.
- Union losses are reported: C1 misses the held teacher reached that the union no longer reaches (a one-to-one
  assignment can move when boxes are added).
- Wording on 13.8's referee boxes: the frame-by-frame R_post check proves the stored candidate file is unchanged since
  step A read it; the frame's identity rests on R1.

**13.10 The download (2026-12-01; after D219, Lucien's yes; before the probe).**
- The environment: a separate venv in the P8 data folder, outside iCloud and the repository, made from the system
  Python 3.13.3 with torch 2.15.0, torchvision 0.29.2, OpenCV 5.1.0 and NumPy 2.5.5. Nothing was installed into the
  frozen python or the teachers venv.
- The code: github.com/xg-chu/CrowdDet cloned and checked out at e3620a6bb300256fb8b460948138839ca5dc7c5f, clean.
- The weights: rcnn_emd_refine.pth from the README's Google Drive file (id 1jk_b7Ws528uCfEgOesLS_iBsqXcHl2Ju),
  fetched through Drive's direct-download endpoint for that same file into a new, empty folder: 338,856,386 bytes,
  SHA-256 6642adf463e9728b7544c452f056898272a197dd2cf9fedb11eb7f4e90ed23fd, a PyTorch legacy (non-zip) pickle, not an
  HTML page. The weights are not in git.
- tools/p8_c1reach_s2.py now pins WEIGHTS_SHA and WEIGHTS_SIZE to those values; docs/DATA_SOURCES.md's row says
  downloaded, with the date, the commit and the SHA-256.

**13.11 The probe failed; S2-C stops; the post hoc diagnosis (2026-12-01; after the probe record at 18182308).**
- The probe: the positive control failed, 25 of r23's 33 in-frame hits reached (0.758 against at least 0.90). Every
  frame had boxes, the projected time was 19.1 lock minutes (1.477 s per frame), the boxes hash (e70f8003...), and the
  config, network and nms_utils modules came from the pinned clone. Record: reports/research/p8_c1reach_stage2_probe.json.
- The decision (the lead's, 2026-12-01): S2-C stops as failed at its probe. No full run, and no reach on C1 for S2-C,
  ever. An amendment shaped by this probe, such as a tighter court filter or a referee mask on the control, is refused
  as a post hoc rescue of a failed gate.
- The diagnosis, post hoc and not a gate: the one cheap measurement the lead allowed, on the 5 probe frames only, from
  the stored probe boxes (boxes_sha256 checked) and stage 1's inputs, reading no image (`tools.p8_c1reach_s2
  diagnose`, record reports/research/p8_c1reach_stage2_probe_diagnosis.json). Each of the 8 unreached r23 hits is put
  in one of the lead's classes, set by the lead in a message to the teammate before the diagnosis ran (2026-12-01,
  about 14:00 Pacific) and first recorded here: (i) no CrowdDet box at score 0.5 overlaps r23's box at IoU 0.3 or
  more; (ii) overlaps exist, every foot 3 ft or more from r23's foot; (iii) an overlap within 3 ft is assigned to
  another player. A fourth bucket, "other", catches what none of the three describes.
- Values below are rounded from the diagnosis record to the digits shown.
- The counts: (i) 0, (ii) 1, (iii) 1, other 6.
  - Other, 6: each has one CrowdDet box on the same player as r23's box (IoU 0.66 to 0.93), with a bottom edge -6.8 to
    +17.1 px from r23's, on r23's boxes, 146 to 179 px tall, and a foot 0.18 to 1.98 ft from r23's foot. All 6 were
    court-kept, and none was assigned to anyone, because each foot lands 2.53 to 3.48 ft from the player, just beyond
    the 2.5 ft gate.
  - (iii), 1: the same pattern. The box's foot is 0.92 ft from r23's (IoU 0.84, -4.6 px) but 3.3 ft from the player,
    and it went to a neighbour. It would not have reached this player had the neighbour been absent.
  - (ii), 1: the only overlaps are at IoU 0.31 and 0.50, with bottom edges -77.4 and +50.6 px and feet 13.0 and 7.4 ft
    from r23's foot, in the same order. They look like neighbours' boxes, so CrowdDet has no box of its own for this player.
- Context, counted by the diagnosis from stage 1's stored teacher boxes (no new detection): on the same 5 frames,
  the held stage 1 teacher reaches 32 of the 33 hits. All 5 probe frames are from one window (gsw_bkn_2015_s00_w00), because the probe
  took the first 5 frames of the inputs (13.4).
- The reading, post hoc on 8 cases in one window: the failure is not a domain gap. CrowdDet finds 7 of these 8
  people (not the (ii) case), with high IoU on r23's boxes. Nor is it a hidden-leg offset of full boxes, since the
  own-player bottom edges move by under 18 px. It is mostly a gate-edge effect. For 7 of the 8 (the 6 "other" plus
  the (iii)), CrowdDet's own-player foot landed 2.53 to 3.48 ft from SportVU, while r23's foot sat 2.21 to 2.45 ft
  from it for 6 of those 7 and 1.31 ft for one. So a foot moved by 0.2 to 2 ft in the wrong direction crosses the
  2.5 ft gate. A control drawn from 5 consecutive frames of one window measures that window's truth offset as much as
  the detector. None of this changes S2-C's outcome.
- The lesson, as a prior for the next design: a positive control needs frames spread over windows and games, and a
  check of how close the reference hits sit to the gate, before its bar is set. A one-to-one control at a distance
  gate fails any detector whose feet differ slightly from the reference's wherever the reference only just clears the
  gate. Whether S2-I carries a different control is for section 14, written before any S2-I number and labelled as
  shaped by this diagnosis.

## 14. Stage 2, S2-I: Iter-Deformable-DETR (registered 2026-12-01; written after 13.11)

Registration (added 2026-12-01 at the ml-review): the lead's GO for the weights download, after the code check of
b057363a (2026-12-01, about 15:02 Pacific), registered 14.1 to 14.8. 14.9 and 14.10 are dated amendments made before
the probe; 14.11 is the result. The status paragraph below is kept as written for the design review.

Status (as written for the design review): a draft for the design review. Nothing in this section is registered, cloned, downloaded or built. Every fact
about the code was read from the pinned commit's files on GitHub, with nothing run. The parts marked "shaped by the
S2-C probe diagnosis (13.11)" were written after S2-C's probe failed and after its post hoc diagnosis was read. All of
this section is written before any S2-I number. Runner: tools/p8_c1reach_s2i.py, with tests in
tests/test_p8_c1reach_s2i.py.

**14.1 What it is and how it is reported.**
- D219 (2) accepts the README's MIT statement as the licence, and the lead decided on 2026-12-01 that S2-I goes to
  design. That decision does not follow from S2-C's failure. The prior is 13.0's: to clear the bar, a new source must
  reach about 49 percent (0.0042 / 0.0086 = 48.8 percent) of the headline misses the held teacher leaves, and about
  80 percent under the 0.0069 gap. 13.11 only removes one reason to lower that prior (it found no sign of a domain
  gap); it does not raise it. (Corrected 2026-12-01 after the design review, 14.8.)
- S2-I is reported beside S2-C, never as its rescue. S2-C stays failed at its probe (13.11). Nothing here is applied
  to S2-C: its boxes are never rescored under 14.5's control, and S2-C has no reach on C1. No "best of the two" is
  chosen, and no union of S2-C with S2-I is computed.
- S2-I inherits 13.8's rules as registered: the score cut at 0.5 only, with 0.3 and 0.7 as sensitivities; the court
  filter at 3 ft; the union merge at IoU 0.5; the headline on C1a_other plus C1c, with C1b and C1a_own apart; the
  referee-mask sensitivity; the ghost bar at 2 x 1.81 per frame; and the 0.0021 gap governing, with 0.0069 as a
  sensitivity (kill -0.0021, bar -0.0042; kill -0.0069, bar -0.0090; "passes, not robust" when only the first
  passes). The report reuses tools.p8_c1reach_s2's increment_marks, increment_table, reading and bars unchanged.
- It inherits 13.9's probe checks except the positive control, which 14.5 replaces (shaped by 13.11).
- The foot stays the box bottom centre, as in stage 1 and S2-C. No foot point taken from the visible box is
  registered, and no new assignment rule either (informed by the S2-C probe diagnosis, 13.11). CrowdDet's own-player
  full boxes had bottom edges under 18 px from r23's, so the hidden-leg concern did not show. The one (iii) case was
  a gate-edge case, not an assignment fault.

**14.2 Source, weights and environment.**
- Code: github.com/zyayoung/Iter-Deformable-DETR at 15b909e267cd73fa23d6ac17ba0eb6da41a9e22d (main, the last commit,
  2022-11-04). It is cloned into the P8 data folder, outside iCloud and the repository, and checked clean before and
  after every run.
- Weights: the README's R-50 checkpoint only (Google Drive file id 1D8nzWLjZ-eHZG-0pNW0iDm5t9wNVsQSp; the README
  reports AP 0.9216, MR 0.4140, JI 0.8389 and recall 0.9635 on CrowdHuman val). The Swin-L checkpoint is not used: R-50
  matches CrowdDet's backbone and keeps CPU time down, and choosing it now avoids picking the better of two later.
  The SHA-256 and size are set by a dated amendment after the download, as in 13.10. An HTML page instead of weights
  is a failure, and no other mirror is tried.
- Model: built by the clone's own detr.build_model from testing.py's own get_args_parser, which is compiled on its
  own from the file's text so that testing.py's CUDA asserts and evaluation imports never run. Flags from
  exps/aps_test.sh: num_queries 1000, with_box_refine, aps 1, batch size 1; plus device cpu.
- No other fetch: detr/backbone.py builds the ResNet-50 with pretrained=is_main_process(). The runner sets that to
  False before the build, so torchvision builds it without ImageNet weights. Every parameter then comes from the
  strict checkpoint load. TORCH_HOME points at an empty folder that must still be empty after the build.
- Environment: a separate venv in the P8 data folder, never the frozen python or the teachers venv. Torch 2.15.0 and
  torchvision 0.29.2 as in S2-C's venv, plus NumPy, SciPy (the matcher imports it) and Pillow. Versions are recorded.
  If torchvision no longer accepts the pretrained keyword, the build fails and S2-I stops for an amendment.

**14.3 The Mac CPU, with a shim.**
The compiled MultiScaleDeformableAttention op cannot run on the Mac:
- lib/ops/setup.py raises NotImplementedError("Cuda is not availabel") (sic) without CUDA;
- its CPU source raises "Not implement on cpu";
- lib/ops/functions/ms_deform_attn_func.py imports it at module level, and every deformable attention goes through
  MSDeformAttnFunction.apply. That covers the encoder and the decoder cross-attention (MSDeformAttn). RectifiedAttn
  (detr/ra.py) uses it too, but is never built here: rectified_attention is 0 (the smoke's record).
  (Corrected 2026-12-01, 14.8.)

The same functions file holds ms_deform_attn_core_pytorch, Deformable DETR's pure PyTorch version of the same
sampling and weighting (F.grid_sample). Its authors mark it "for debug and test only", and lib/ops/test.py checks the
CUDA op against it.

The decisions (the lead's, 2026-12-01):
- the Mac CPU with a shim, 0 units;
- S2-I stops on time and never moves to Colab;
- no CUDA cross-check is possible.

The runner, not the clone, registers a stand-in MultiScaleDeformableAttention module before the import. Its forward
calls the clone's own ms_deform_attn_core_pytorch with the same tensors, dropping only the level start index and
im2col_step, which that function does not take. Its backward raises.

Checks, registered before any number:
- (a) a repository unit test on a package shaped like lib/ops, with an order-sensitive stand-in function: the shim
  routes every tensor to the right argument, and a mis-routed shim fails the check;
- (b) a probe gate in the venv: on seeded random tensors in the op's shapes, MSDeformAttnFunction.apply through the
  shim equals the clone's ms_deform_attn_core_pytorch called directly, exactly (torch.equal);
- (c) the clone is clean before and after.

The end-to-end check is 14.5's part A. A shim error would show there as a fail, never as a pass.

**14.4 Load, pre-processing, post-processing and timing.**
- Load (both exceptions accepted by the lead, narrowly; both listed in the record): torch.load(weights_only=True) with
  no fallback.
  - argparse.Namespace is allowed through torch.serialization.add_safe_globals, and only when the refusal names it.
    Regular checkpoints store "args" (main.py).
  - Then the "model" state dict, without exactly the keys ending in total_params or total_ops (the profiler keys
    testing.py ignores), is loaded with strict=True.
  - Anything else stops the run, for example another class in a stored optimizer or scheduler state. The probe's
    load is the first time this is known.
- Pre-processing: the clone's val transform, the one testing.py's datasets.coco.construct_dataset builds
  (lib/datasets/coco.py make_coco_transforms('val'), the same as lib/datasets/crowdhuman.py's), rebuilt from
  lib/datasets/transforms.py loaded by file path (corrected 2026-12-01, 14.8). That is RandomResize([800], max_size=1333), which is deterministic, plus ToTensor and Normalize with the
  ImageNet mean and standard deviation. Stage 1's 1280 x 720 frames go in at 750 x 1333.
- Post-processing: the clone's PostProcess, a sigmoid score for every query, sorted, with no NMS (the method is end to
  end). Boxes are stored at score 0.3 or more, the lowest sensitivity. The 0.5 cut governs.
- Timing: 1000 queries at 750 x 1333 through the reference kernel on 4 CPU threads may well project past the
  60-minute cap. That is a valid stop. The cap allows about 4.6 s per frame for 775 frames.

**14.5 The probe (shaped by the S2-C probe diagnosis, 13.11).**
- Sample: one frame from every window of stage 1's inputs, which is all 120 windows of both games. The windows are
  taken in sorted order, each window's frames sorted by frame number, and each pick is drawn with
  numpy.random.default_rng(20261201). The code is sample_probe_frames. The rule and seed were fixed before looking at
  which frames they pick.
  - At S2-C's probe rate of about 6.6 r23 hits per frame, 120 frames hold about 790 hits.
  - Gate: at least 150 r23 hits, else the control is under-sized and the probe fails.
  - Covering every window takes 120 frames, more than the 25 to 30 that would reach 150 hits. That is the price of
    covering every window, and the early timing stop below bounds it.
- Timing comes from the same frames. After the first 5 frames, the runner projects the 775-frame time. If that
  projection is over 60 lock minutes, it stops at once and records the timing fail. The probe itself is capped at 15
  lock minutes.
- Part A, the only control gate: of r23's in-frame hits on the sample (one to one at 2.5 ft, as 13.9 counts them),
  the share whose r23 box has a court-kept S2-I box at score 0.5 with IoU 0.5 or more. Bar: at least 0.90. A
  window-cluster bootstrap interval is reported, not gated. This tests whether the pipeline sees the people r23 sees,
  wherever the foot gate falls. At IoU 0.5 it tolerates a systematic foot offset of 1 to 2 ft, so it does not show
  that the coordinates are right for the foot gate; 14.8's foot check covers that (corrected 2026-12-01).
- Reported beside part A, none of them gates:
  - S2-I's one-to-one foot-gate reach of the same hits (13.9's measure), and whether it would pass 13.9's absolute
    0.90;
  - the held stage 1 teacher's foot-gate reach and its part A on the same frames;
  - each reference hit's margin to the 2.5 ft gate (2.5 minus r23's foot distance to the player), as quantiles and as
    the share within 0.3 ft.
- Why the foot-gate control is not the gate (13.11):
  - It is not a box-level check. It asks whether a second detector's foot lands within 2.5 ft of SportVU exactly
    where r23's did, and that fails wherever r23 only just cleared the gate.
  - S2-C's had a part B with a 0.10 margin to the teacher, chosen after seeing CrowdDet's 0.21 gap. Gating on that
    would be post hoc, so it is reported only.
  - What the foot gate measures still enters the result: reach on C1 is scored one to one at 2.5 ft, as registered.
- The other gates, unchanged from 13.9:
  - every sampled frame has boxes at the stored floor;
  - the projected time is at most 60 lock minutes;
  - the boxes are stored with a hash;
  - every module (config, misc, box_ops, the model, transformer, backbone, ra and ops files, and transforms) comes
    from the pinned clone;
  - the shim check (b) passes;
  - the clone is clean after the run;
  - the sample is complete.
- The probe passes only if every gate passes. A failed gate stops S2-I, with at most one post hoc diagnosis.

**14.6 The full run, after the lead's GO.**
- Every one of the 775 frames. The 120 sample frames must reproduce the stored probe boxes exactly, else it stops.
- The control is part A over all 775 frames, bar 0.90. A fail means nothing is read. The foot-gate control is
  reported.
- The reading, the sensitivities and the bars are 13.8's, through tools.p8_c1reach_s2. Budget: the probe takes at
  most 15 lock minutes and the full run at most 60, with 0 units.

**14.7 docs/DATA_SOURCES.md.** A row is added with this draft, marked README-only and not downloaded. It records the
Apache 2.0 headers (SenseTime, from Deformable DETR) under lib/ops and on most detr/*.py files, several of which also
carry a Facebook copyright line from DETR, and the MIT header (Microsoft) on detr/swin_transformer.py, all accepted
under D219 (2) by the lead on 2026-12-01; and CrowdHuman's non-commercial terms as in the CrowdDet row.

**14.8 Amendment after the design review (2026-12-01; shaped by the design review; before any weights download and
any S2-I number).** The design review (training-design-reviewer on f45a0a79 and 7ea91281) returned GO WITH CHANGES,
and the lead accepted every finding. Where this differs from 14.1 to 14.7, it rules. Finding 9's wording corrections
are made in place, each marked "corrected 2026-12-01".

- **Finding 1, the build smoke without weights (done; record reports/research/p8_c1reach_s2i_smoke.json).**
  - What ran: under the lock, the clone at 15b909e2, built with random weights through the runner's own path
    (build_from_clone, which load_detector calls before the weights), with no weights file and no frame read. Forward
    passes ran on a seeded random 3 x 750 x 1333 tensor.
  - The S2-I venv sits beside S2-C's in the P8 data folder: Python 3.13.3, torch 2.15.0, torchvision 0.29.2, NumPy
    2.5.5, SciPy 1.18.1, Pillow 13.0.0, and no timm. The clone stayed clean and torch_home/ stayed empty.
  - Timing: median 1.12 s per pass in the recorded run (1.27 s in the first), so about 14.5 minutes for 775 frames.
    The budget is 4.65 s per frame at the cap and 3.72 s for a GO. With random weights the aps stage keeps queries by
    score, so a trained model's time may differ; the probe measures it.
  - What it surfaced, now handled in code:
    - (a) get_args_parser uses np (2 * np.pi), which arrives through `from common import *`. The compiled parser now
      also gets `import numpy as np`, and the runner refuses if the parser's free names go beyond {argparse, np}.
    - (b) util/misc.py's version test float(torchvision.__version__[:3]) < 0.5 is True on "0.29.2", and it then
      imports torchvision.ops.misc._NewEmptyTensorOp, which no longer exists. A third narrow exception is registered:
      a placeholder for that name which raises if called (misc uses it only for empty-batch interpolation). The
      runner refuses if torchvision already has the name.
    - (c) detr/backbone.py imports detr.swin_transformer, which imports DropPath, to_2tuple and trunc_normal_ from
      timm. Swin is never built for R-50, so timm is not installed. A stub module stands in, its three names raise on
      use, and the runner checks that timm is the stub. Provenance now includes detr.swin_transformer.
    - (d) torchvision 0.29.2 still accepts pretrained=False ("equivalent to passing weights=None"), and the build
      downloaded nothing.
  - Recorded with it: config.score_thr 0.7, floor_thr 0.05, iou_thr 0.4 (finding 8; num_queries stays 1000);
    rectified_attention 0; the shim check (b) equal; and (b') below with a max difference of 2.9e-7.
- **Finding 2, a truth-aligned foot check against a false kill.**
  - Part A at IoU 0.5 tolerates a systematic foot offset of 1 to 2 ft, which would read as a kill at the 2.5 ft
    gate.
  - The check, in which neither detector is selected on its own foot: on each r23 in-frame hit that both S2-I (score 0.5) and the held teacher
    (its 0.1471) find at box level, it compares each detector's foot distance to SportVU, taking each foot from that
    detector's best-IoU court-kept box on r23's box (foot_pairs, foot_check). It runs over all 775 frames in the full
    run, and on the sample in the probe, where it is reported only.
  - Margins, set now: the check is flagged if S2-I's share within 2.5 ft is lower than the teacher's by more than
    0.05, or its median distance is larger by more than 0.3 ft.
  - If flagged, a kill or short of the bar reads "not measurable at the 2.5 ft gate; paused". The flag can block a
    kill, never create a pass (final_action).
- **Finding 3, a false pass from DETR duplicates (no NMS).**
  - A sensitivity: S2-I's boxes at score 0.5 go through greedy NMS at IoU 0.7 (a box is dropped when it overlaps a
    kept, higher-scoring box at IoU above 0.7) before the union, and 13.8's reading is recomputed.
  - A pass, either "a training-arm design is justified" or "passes, not robust to the transfer residual", that is
    not a pass under NMS reads "passes, not robust to duplicates: no arm".
  - Reported: how many headline and apart increment reaches come from an S2-I union box that overlaps, at IoU 0.5 or
    more, another union box assigned to a different player (dup_increments).
- **Finding 4, the pickle's globals.** At the weights download, scan_globals lists the checkpoint's GLOBAL and
  STACK_GLOBAL references with pickletools, which executes nothing. It covers zip checkpoints and legacy ones. The
  download amendment registers that full list as SAFE_GLOBALS before the probe. check_source refuses unless the
  file's list equals it. The load rule (14.4) is otherwise unchanged.
- **Finding 5, timing.** The GO for the full run needs a projection of at most 48 minutes (0.8 of the cap), recorded
  as go_eligible. The probe gate stays at 60. If the probe's 15-minute cap fires, the runner writes a timing-fail
  record instead of nothing.
- **Finding 6, the stop in code.** The probe refuses to run if a probe record exists: it runs once. detect refuses
  unless reports/research/p8_c1reach_s2i_probe.json exists with passes true and the same boxes_sha256 as the stored
  probe boxes.
- **Finding 7, check (b').** naive_ms_deform_attn implements multi-scale deformable attention from the CUDA kernel's
  formula, in float64 loops, sharing no code with the clone. Each location (x, y) maps to h = y * H - 0.5 and
  w = x * W - 0.5, with zero padding per corner. A probe gate compares it with the shim's output on seeded tensors
  with locations in [-0.2, 1.2], at 1e-5. A repository test checks the naive version against torch's own grid_sample,
  and against a hand-computed corner case.
- **Finding 8.** As above: config.score_thr, floor_thr and iou_thr are in every record's versions.
- **Finding 9, wording.** The transform is the one datasets.coco.construct_dataset builds; RectifiedAttn is never
  built; the DATA_SOURCES row notes the Apache 2.0 and DETR headers on detr/*.py; 14.1 takes its prior from 13.0;
  and every S2-I record carries a "beside" field naming S2-C's failed probe record.

**14.9 The download (2026-12-01; after the lead's code check of b057363a and its GO; before the probe).**
- Fix A first: scan_globals was not memo-aware for protocol 4 and above. It counted a MEMOIZE only after a string
  had been seen, so memo indices drifted. On a zipped protocol-4 pickle it misread names; for example, it read
  "OrderedDict.Counter" where the pickle holds collections.Counter. INST was not handled.
  - Now every MEMOIZE and PUT is counted, whatever it memoizes, and INST is read like GLOBAL.
  - A STACK_GLOBAL whose two operands are not plain strings stops the scan.
  - New tests use protocols 2 to 5 with memoized strings before the globals, an INST pickle, a malformed STACK_GLOBAL,
    and a torch protocol-4 checkpoint.
- The weights: the README's R-50 checkpoint (Google Drive file id 1D8nzWLjZ-eHZG-0pNW0iDm5t9wNVsQSp), fetched through
  Drive's direct-download endpoint for that same file into a new, empty folder.
  - The response: HTTP 200, application/octet-stream, served as "iter-d-detr.pth". It is a torch zip checkpoint, not
    an HTML page.
  - 153,959,023 bytes, SHA-256 6936fddb0d06677b73d54556643e955226f2c0bc2b64e30b70babc70968ff66b. The weights are not in
    git.
- The scan (pickle protocol 2, 573 archive members) finds three globals: collections.OrderedDict, torch.FloatStorage
  and torch._utils._rebuild_tensor_v2. All three are what torch's own tensor reconstruction needs. SAFE_GLOBALS is
  set to exactly that list, and check_source refuses any file whose scan differs.
- Read with torch's weights_only loader in the S2-I venv (no model built, no frame read): the checkpoint is a dict
  with the single key "model", holding 619 tensors and 39,232,256 values. There is no "args" and there are no profiler
  keys, so neither load exception of 14.4 is expected to be used. They stay as registered, and the record lists any
  that is used.
- Constants: WEIGHTS_NAME "iter-d-detr.pth", WEIGHTS_SHA and WEIGHTS_SIZE as above, and SAFE_GLOBALS. The
  DATA_SOURCES row now says downloaded, with the date, the commit, the file and the SHA-256.
- Fix B: gate_probe_passed also requires the probe report's checks.timing.go_eligible (a projection of at most 48
  minutes). The full run calls it before anything else is loaded.
- Fix C: the probe refuses if any trace of an earlier probe exists: the stored record,
  reports/research/p8_c1reach_s2i_probe.json, or that file anywhere in git history (git log --all).
- test_placeholders_raise_on_use now fakes torchvision.ops.misc when torchvision is absent, so it runs on the system
  python instead of being skipped. The smoke covered the real one in the venv.
- Wording: 14.8's foot check reads "neither detector is selected on its own foot", and the transform comment in the
  runner names datasets/coco.py.

**14.10 The load failure and a fourth narrow exception (2026-12-01; shaped by this load failure; the lead's decision;
before any S2-I number).**
- What happened: the probe's first attempt (under the lock, 3 s) stopped at load_state_dict(strict=True), before
  any frame was read. There were 0 missing keys and 12 unexpected ones. No boxes and no record were written, and the
  clone stayed clean. The key lists reached only the log, not a record. That gap against 14.4 is closed below.
- The 12 keys and their shapes. These are the same 6 tensors under two names, equal tensor for tensor, because the
  decoder shares the detector's box heads:
  - bbox_embed.5.layers.0.weight [256, 256] and .bias [256];
  - bbox_embed.5.layers.1.weight [256, 256] and .bias [256];
  - bbox_embed.5.layers.2.weight [4, 256] and .bias [4];
  - transformer.decoder.bbox_embed.5.layers.{0,1,2}.{weight,bias}, with the same shapes.
- Why the checkpoint has them: detr/deformable_detr.py:99 builds `_get_clones(self.bbox_embed, num_pred -
  transformer.decoder.aps)`. That is 6 - 1 = 5 heads (0 to 4) with the training flags in exps/aps.sh (dec_layers 6,
  with_box_refine, aps 1), which are also ours. The released checkpoint holds 6, so it was saved by code that built one
  head per decoder layer. The authors' testing.py loads with strict=False and filters only the profiler keys from its
  printout, so their reported AP 0.9216 was computed with these 12 keys ignored.
- No forward path at the pinned commit reaches head 5. From the pinned code:
  - detr/deformable_transformer.py:285 sets each decoder layer's aps to None, and :343-344 give only layers
    range(num_layers - aps, num_layers), that is layer 5 alone, a RelationNet as aps.
  - :393-395 is the decoder's per-layer refinement. It calls `self.bbox_embed[lid]` only `if layer.aps is None`, so
    for lid 0 to 4. Layer 5, the APS stage, makes no box refinement: pred_boxes keeps layer 4's boxes, which become
    reference_points (:404). Layer 5 re-scores with class_embed[5] and its RelationNet, which reads those boxes
    (:307-310).
  - :171, `self.decoder.bbox_embed[self.decoder.num_layers]`, runs only under `if self.two_stage` (:166). two_stage
    defaults to False (testing.py:39), and our flags do not set it.
  - DeformableDETR.forward (detr/deformable_detr.py:115 onward) does not index bbox_embed. The only other uses are
    at build: :100 (bbox_embed[0]), and :107 and :112 in the non-refine and two-stage branches, which are not taken.
  - A search of detr/, lib/, util/ and the top-level files for `bbox_embed[` finds only :100, :171 and :394.
- The exception: plan_load and strict_load drop exactly these 12 keys (HEAD5_KEYS), and only when the unexpected set
  is exactly those 12. Then the load is strict=True, with 0 missing keys required. Any other mismatch stops: a 13th
  unexpected key, any missing key, or only part of the 12.
- The 14.4 gap is closed. The runner writes the missing, unexpected and dropped lists into a load record
  (c1reach/iterdetr_probe_load.json for the probe) before load_state_dict can raise, on success too. The load section
  of the probe record lists the drop among its exceptions.
- Checked once under the lock without the probe ("p8 c1reach s2i key check", 2 s; built model and checkpoint keys
  only, no frame read and no detection): 0 missing, 12 unexpected, 12 dropped, ok. It ran as a one-off command,
  not in the repository, from the S2-I venv inside `python3 -m export.heavy --name "p8 c1reach s2i key check" --`:
  `python -c` calling check_source, build_from_clone, load_checkpoint and plan_load from tools.p8_c1reach_s2i at
  5a385bdb, and printing the plan's counts. The probe's committed load_record (in p8_c1reach_s2i_probe.json)
  reproduces it (0 missing, 12 unexpected, 12 dropped, ok) and supersedes it (ml-review minor 4). Neither of 14.4's other two load
  exceptions is used.
- Tests: the exact 12 are dropped and loaded strictly; a 13th unexpected key stops; a missing key stops; part of the
  12 stops; the record holds the lists in every case.
- This load failure counts as the probe infrastructure's one retry (the lead's ruling). If the next attempt stops at
  loading again, S2-I stops for good.

**14.11 Result (2026-12-01; the full run after the lead's GO at 127fd67b; record reports/research/p8_c1reach_s2i.json).**
- The run: detect once under the lock on all 775 frames, at 1.187 s per frame, and the 120 probe frames reproduced the
  stored probe boxes exactly.
  - Sources: the per-frame time comes from the stored detect record (c1reach/iterdetr.json), copied into the record's
    "detect" block by a report rerun that changed nothing else. The lock time ("p8 c1reach s2i detect", 925 lock s,
    peak 2.3 GB) and the probe's (127 lock s, peak 2.4 GB) come from the lock's terminal output. So does the report's
    19 s, from the shell's timer.
  - Commits: the probe ran from baf673fd and the full run from 127fd67b. From this point on, every venv record carries
    runner_commit, the repository's HEAD at run time (ml-review minor 5).
  - Values below are rounded from the record to the digits shown.
- The control gate, part A over all 775 frames: 4,939 of 5,057 r23 hits = 0.977, window-cluster interval
  [0.972, 0.981]. Bar 0.90: passes, so 13.8's reading is read.
- The reading, exactly as final_action gives it: **"kill: the CrowdHuman-detector line is closed for these
  sources"**.
  - 13.8's reading before the 14.8 checks is the same kill, under the 0.0021 gap and under the 0.0069 sensitivity.
  - The foot check is not flagged, so the kill stands as read.
  - Under NMS 0.7 the action is the same kill.
- The headline increment on C1a_other plus C1c, the union over the held teacher and the r23 floor:

  | Game | Point | Joint interval | f-only interval |
  |---|---|---|---|
  | gsw_cha_2016 | -0.0003 | [-0.00057, -0.00009] | [-0.00039, -0.0002] |
  | gsw_bkn_2015 | -0.00085 | [-0.00183, -0.00012] | [-0.00101, -0.00067] |
  | Pooled | -0.00058 | [-0.00108, -0.00019] | [-0.00067, -0.00047] |

  The zones, on gsw_cha_2016's point:
  - under the 0.0021 gap (kill -0.0021, bar -0.0042), -0.0003 is above the kill line: kill;
  - under 0.0069 (kill -0.0069, bar -0.0090): kill.
  - The all-placement and all-presence bounds on gsw_cha_2016 are -0.00022 and -0.00034.
- Apart, C1b plus C1a_own: gsw_cha_2016 -0.00005 [-0.00015, 0.0], gsw_bkn_2015 -0.00008 [-0.00028, 0.0], pooled
  -0.00007.
- Population loss: headline 0 of 3,006 misses lost to windows with no sampled miss; apart 61 of 378. Sampled
  increment reaches: headline 16, apart 3.
- H per population (13.9: a source reaching every headline miss the floor and teacher leave): gsw_cha_2016 -0.00868
  [-0.01183, -0.00587], gsw_bkn_2015 -0.01537, pooled -0.01208. This is the ceiling the increment is read against.
- Union losses (misses the teacher reached that the union loses): 0 in every subclass.
- The ghost bar: in-court ghost-proxy boxes per frame, held teacher 1.81, S2-I at 0.5 26.82, union 26.79, against a
  bar of 2 x 1.81. ghost_ok is false. Duplicates (in-frame players with two or more feet within 2.5 ft), totals over
  775 frames: teacher 540, S2-I 477, union 646. The kill comes first in 13.8's order, so the ghost failure does not
  set the action.
- Sensitivities, all reported only:

  | Sensitivity | gsw_cha_2016 point | Interval | Pooled | ghost_ok | Union ghosts per frame |
  |---|---|---|---|---|---|
  | Referee mask | -0.0003 | [-0.00057, -0.00009] | -0.00058 | false | 24.68 |
  | Score 0.3 | -0.00034 | n/a | -0.00064 | false | 30.90 |
  | Score 0.7 | -0.00025 | n/a | -0.00046 | false | 22.85 |
  | NMS 0.7 | -0.0003 | [-0.00057, -0.00009] | -0.00058 | false | 26.57 |

  Under NMS 0.7 the reading is the same kill. dup_increments: 0 of the 19 sampled increment reaches (headline and
  apart) come from an S2-I box overlapping another union box assigned to a different player.
- The 14.8 foot check, on 4,926 hits that both find at box level: the share within 2.5 ft is S2-I 0.923 and teacher
  0.955 (a difference of 0.032, margin 0.05). The median distance is 1.287 against 1.164 ft (a difference of 0.123,
  margin 0.3). Not flagged.
- Reported beside part A: the foot-gate one-to-one reach of r23's hits is S2-I 0.904, union 0.956 and teacher 0.955
  (13.9's absolute 0.90 would pass). The held teacher's part A is 0.995. Gate margins of r23's hits: quantiles
  10/50/90 are 0.39, 1.31 and 2.08 ft, with 0.073 within 0.3 ft. S2-I at 0.5: 178.3 boxes per frame before the court
  filter and 34.5 after.
- Beside: S2-C failed at its probe and stopped (13.11, reports/research/p8_c1reach_stage2_probe.json). S2-I is
  reported beside it, never as its rescue.
- held-out data: hou_cle_2016 unspent; gsw_sac_2015 not used.

**14.12 Post hoc counts (2026-12-01; not part of the registered reading; from the stored records, no new
detection).**
- Of the 904 sampled headline misses, the r23 floor reaches 32 and the held teacher 306; 594 remain.
- S2-I alone, at 0.5 and court-kept, reaches 188 of the 904, fewer than the teacher.
- Of the 594 the teacher and floor leave, S2-I alone reaches 40 (6.7 percent). 16 of those (2.7 percent) survive into
  the union increment. The other 24 are lost where a teacher box overlaps at IoU 0.5 or more, or in the union's one-to-one
  assignment.
- 13.0's prior put the need at about 49 percent of those misses. This is post hoc and does not change the reading.
