# P8 D2: the held teacher at inference, through the real tracker (DRAFT, 2026-12-01, post-D222; not registered)

Status: a draft for the design review (the lead's decision of 2026-12-01). Nothing here is run, and no number from it
exists. It is labelled post-D222: written after Lucien closed placement and near-camera bias as measured limits
(D222), after the CrowdHuman line was killed (D220, D221), and with D216's C known. Its reading is set below, before
any number. Report only: nothing is trained, tuned or adopted into the build.

## 1. Question

If r23's own boxes were joined at inference by the held teacher's boxes (YOLOX-X SportsMOT at 0.1471, the label set
of D183's E1b), does the build's missed row fall far enough, through the real tracker and the pinned scorer, to clear
D183's gate?

A student fine-tuned on the teacher's labels usually reaches less than the teacher itself, so this run is the
ceiling for E1b measured at build level, in place of the modelled C (D216). D209 showed that a screen run before the
tracker does not predict the build, which is why the tracker is in the loop.

## 2. What it can show, from the records

- The modelled ceiling (D216, transfer-adjusted, C1 misses only): cha -0.0053 [-0.0082, -0.0029], bkn -0.0157
  [-0.0223, -0.0102], pooled -0.0106 [-0.0142, -0.0074] (reports/research/p8_c1reach_stage1.json).
- D183's gate, which stays (the lead, 2026-12-01): a perfect-imitation build ceiling of at most -0.020 pooled and
  -0.010 on every game, on the missed row.
- At inference, no training transfer is lost, so the measured fall could exceed C. On the other side, D209 and D221
  show that added boxes raise ghosts and can move assignments.
- Expected result: a kill on gsw_cha_2016. The reason is that cha's C, even at its optimistic end (-0.0082), is above
  -0.010, and the inference union adds boxes only where r23 has none (its merge rule). The run's value is closing the
  detector line with a measurement, not a model.

## 3. The arm

- **Windows:** D209's pilot set, every 4th window of the scorable sorted list (tools.p8_nmsarm_stage1.split): 31
  windows, 14 on cha and 17 on bkn, with 10,923 processed frames (the r23 sidecars). Windows whose build read did not
  reproduce in posefoot stage A (5 of 156; 0 misaligned, D210) are left out and counted.
- **Teacher boxes:**
  - The frames are decoded the build's way (the frozen CV python, the build_read copy used in stage 1, D216).
  - The held teacher runs in the teachers venv at 0.1471, as in stage 1. Its path stays on the command line only.
  - The court filter is 3 ft (10.8).
  - Teacher boxes overlapping an r23 referee box at IoU 0.5 or more are masked, because SportsMOT's labels exclude
    referees, so a student would not learn them. The unmasked union is a sensitivity.
- **The union:**
  - The teacher boxes join r23's own output only when no r23 box overlaps them at IoU 0.5 or more (13.8's merge rule).
  - The join happens at the detector's per-frame output, after r23's own confidence cut and NMS and before the
    tracker. The exact hook in build_trajectories.py's detector wrapper is fixed at the code check.
  - Builds go to a new folder under the reference root's builds/, never builds/r23, with the fixed tracker
    (P8_TRACKER_RESET_FIX) and the CPU detector reference platform (D175), as D209's builds.
- **Scoring:** the pinned scorer (tools.p8_scorecard.score_window) on the decided truth (D202), paired by window
  against r23's stored D202 records. The rows are missed (and its detection and placement parts), ghosts per box and
  per player, one-to-one net error, duplicates per in-frame player, and team, each with a window-cluster interval
  (2,000 resamples, seed 0).

## 4. Gates before any reading

- **G0, teacher reproduction:** the decode and teacher steps rerun on stage 1's 775 frames must reproduce stage 1's
  stored teacher boxes exactly, on the same platform.
- **G1, identity:** with an empty teacher set, the injecting build must reproduce r23's stored sidecars byte for byte
  on D209's four identity windows.
- **G2, count gate:** for every pilot window, the r23 arm (no injection) must reproduce D202's per-window counts, as
  every P8 item has.
- **G3, coverage:** at most 5 percent of pilot frames are lost to decode failures; more stops the run.

## 5. The reading, set now (post-D222)

The rule reads the missed row's paired change Δ (union minus r23), per game and pooled, on the pilot windows.
- **E1b pilot licensed**, if all of these hold:
  - Δ is at most -0.010 on gsw_cha_2016 and on gsw_bkn_2015, and at most -0.020 pooled: D183's gate, unchanged.
  - Each game's interval upper end is below -0.005.
  - The one-to-one net error falls, with its pooled interval below 0. This is D209's lesson: boxes that find players
    but cost as many in ghosts do not count.
  - Ghosts per player rise by at most 0.010 pooled.

  Then E1b's pilot is designed under the protocol: a design review, a pilot gate written in advance, about 2.3 units
  (D183).
- **Kill**, if either game's Δ is above -0.010, or the net error is not shown to fall: E1b stays stopped for good. The
  teacher itself, at inference, cannot clear the gate its student would have to clear.
- **Not resolvable**, if the points pass but an interval reaches above -0.005: no pilot, and the line stays paused. No
  larger run is made to rescue it.
- Reported beside, never as gates: the detection and placement parts of Δ, the unmasked-union sensitivity, team, and
  duplicates.

## 6. Cost: the Mac CPU against Colab

- **Mac CPU (recommended).**
  - The teacher took about 0.86 s per frame in stage 1 (step B, 664 s for 775 frames, P8_c1reach.md 11.1). For 10,923
    frames that is about 2.6 lock hours.
  - Decoding the build's way: stage 1's step A took 906 s for 775 frames with seeks and an r23 recapture. Sequential
    decoding should be cheaper, but no figure is recorded, so the estimate is 1 lock hour at most, measured by a
    one-window smoke first.
  - Builds at D209's 0.44 s per frame: about 1.3 lock hours. Scoring about 11 minutes (D209).
  - In all, about 5 lock hours, 0 units, in per-game jobs of about 2.5 hours each.
  - Disk: about 16 GB of PNG frames for the pilot (stage 1's 775 PNGs average 1.48 MB, 1.15 GB in all), in the P8 data folder. The
    rules forbid deleting outside git, so the review should choose between keeping them and piping frames from the
    decoder to the teacher in one job.
- **MPS for the teacher (option).** It might cut the teacher's 2.6 hours several-fold. It would need its own parity
  gate on stage 1's 775 frames, because D218's MPS licence covers r23 only. That gate must hold before any pilot
  frame runs.
- **Colab.** A T4 would run the teacher in well under an hour (about 0.5 units, an estimate). But the frames would
  have to cross machines: 16 GB of PNGs is past what Drive and HTTP moved reliably before, and decoding on Colab is not
  the build's read path (the AV1 and section-alignment problems on record). Frame identity, which G0 and the tracker
  need, could not be guaranteed. Not recommended.
- **The order:** a one-window smoke (decode, teacher, the injected build, score), then G0 to G3, then the 31 windows.
  The run stops if a step exceeds 1.5 times its estimate.

## 7. What it does not do

It does not train, does not change the production build, and does not use hou_cle_2016 or gsw_sac_2015. It is not a
build candidate: running the teacher at inference would multiply the build's detector time, which is not proposed.
Only E1b's pilot follows from a pass.

## 8. D2-S: the stored-file bound that replaces the build run (2026-12-01; the lead's decision after the design review; registered before the tool ran)

**Why it replaces sections 3 to 6.** The design review judged D2 "not worth running as designed", and the lead
accepted that. Stored files already bound D2. Under D2's merge rule (r23 has priority at IoU 0.5), the union keeps
only part of the teacher's reaches, and the tracker can only lose finds: there is no gap interpolation, and BoT-SORT
emits a new track only from its second frame. So no build, lock, video read or new disk use is spent. Sections 3 to 6
stand as the record of the reviewed design and are not run.

**Disclosure.** The reviewer's preview numbers were known when this rule was written. They are the per-frame union
reach on D209's 31 pilot windows, before the tracker, the referee mask and foot_stab: cha 48 of 5,287 (-0.0091), bkn
-0.0153, pooled -0.0132. The rule below was written knowing them, so its outcome is not a surprise if they reproduce.
Its job is to state the answer under a fixed, checked computation, not to discover it.

**8.1 Inputs.**
- Stage 1's inputs.json and teacher.json (the reference root's c1reach/), restricted to D209's 31 pilot windows. The
  windows are computed by tools.p8_nmsarm_stage1's own split of D202's scorable windows and checked equal to D209's
  pilot record.
- r23's stored sidecars (builds/r23/<window>_frames.json) supply the per-frame H.
- r23's referee boxes come from tools.p8_c1reach_s2.referees_for (13.8).
- Posefoot stage A left 5 windows undetermined (fewer than 10 eligible frames, 0 misaligned; D210). The record names
  which of them fall in the pilot set. They are kept, because stage 1's R1 checked r23's capture on every sampled
  frame (0 of 775 failed), which is a direct check of those frames.
- Only cha and bkn are read; the code refuses every other name before any file is read.

**8.2 The union, per sampled frame.**
- Teacher boxes at 0.1471 or more.
- The court filter uses r23's own per-frame H from its sidecar, not H_truth: a box is kept when its bottom centre,
  through that H, lies inside the court lines plus 3 ft (10.8). A frame without an accepted sidecar H gets no
  teacher boxes.
- The referee mask: teacher boxes overlapping an r23 referee box at IoU 0.5 or more are dropped. The masked union is
  the headline.
- The merge: a teacher box joins only where no r23 box (r23_post) overlaps it at IoU 0.5 or more. The union is
  r23_post plus those boxes.
- Reach: a C1 miss is reached when its player gets a union box one to one at 2.5 ft over all ten players, with feet
  through H_truth as stage 1 measured them (tools.p8_c1reach.matched).

**8.3 Scale and the rule's number.**
- Per window, the sampled counts are scaled to the window's full C1 count, as D216 did (tools.p8_c1reach.scaled's
  k).
- U_g = -(scaled union-reached C1 misses) / (D202's in-frame players on the game's pilot windows), per game and
  pooled.
- This is at full transfer: every reached miss counts as one fewer miss at build level, with no E1 fraction. It is the
  raw per-frame reach, the most generous reading of the union.
- A window-cluster interval (2,000 resamples, seed 0) is reported, but the rule reads the points.

**8.4 The rule.**
- If U on cha is above -0.010, or U pooled is above -0.020 (D183's gate, on the point estimates), then:
  (Corrected 2026-12-01 after the ml-review: D183's game clause covers every game, so bkn above -0.010 also fails
  the gate. The code checks it as of 39fa46c6.)
  - D2 is answered from stored files, and no build is run;
  - E1b stays stopped under D183;
  - the detection line has no lever left from this teacher;
  - the reading is "the presence route alone, at inference, does not clear D183's gate". It is not a ceiling on a
    student, since a student replaces boxes and moves placement, which this union does not.
- Otherwise, if both points clear the gate: D2 is not answered from stored files. The lead decides whether any build
  run follows, under a reviewed design. Nothing follows automatically.
- Any failed clause of section 5's licence (the gate, the intervals, net error, ghosts) means no pilot.

**8.5 Reported beside, never as the rule:**
- the unmasked union;
- the teacher alone (court-filtered and masked, without r23);
- r23_post alone and r23's floor (r23_post plus r23_low at 0.25);
- the union's reach beyond r23_post and beyond the floor;
- the reach by subclass (C1a_other, C1c, C1b, C1a_own);
- the share of the teacher's reaches the merge keeps.

**8.6 Cost and record.** Stored files only, on the system python with no lock, in seconds. Tool
tools/p8_d2s.py, tests tests/test_p8_d2s.py, record reports/research/p8_d2s.json.

**8.7 Result (2026-12-01; tool at d9416776; record reports/research/p8_d2s.json, rerun at 39fa46c6 after the ml-review
with the bkn clause, changing only its rule block and git head).**
- Scope: this is a bound on the C1 presence reach only. It covers C1 misses, feet through H_truth, and no foot_stab.
- The run: stored files only, on the system python with no lock, in about 1 s.
  - The pilot windows reproduce D209's pilot record: 31 windows, 14 on cha and 17 on bkn, all with sampled C1 misses.
  - 233 sampled frames and 309 sampled C1 misses.
  - Every frame had an accepted sidecar H.
  - None of posefoot's 5 undetermined windows is in the pilot set.
  - Only cha and bkn were read.
- **The rule (8.4), on the masked union's points:**
  - U on cha is -0.0091 against -0.010. U on bkn is -0.0125, which passes the game clause. U pooled is -0.0113
    against -0.020.
  - cha fails by 0.0009, and its interval [-0.0144, -0.0039] spans the gate.
  - The gate fails, so the reading is **"the presence route alone, at inference, does not clear D183's gate"**. D2 is
    answered from stored files: no build is run, E1b stays stopped under D183, and the detection line has no lever
    left from this teacher.
  - This is not a ceiling on a student.

| U at full transfer | gsw_cha_2016 | gsw_bkn_2015 | pooled |
|---|---|---|---|
| union, referee-masked (the rule) | -0.0091 [-0.0144, -0.0039] | -0.0125 [-0.0196, -0.0082] | -0.0113 [-0.0156, -0.0080] |
| union, unmasked | -0.0091 | -0.0153 | -0.0132 |
| teacher alone (court-filtered, masked) | -0.0149 | -0.0277 | -0.0234 |
| union beyond r23's floor | -0.0076 | -0.0125 | -0.0108 |
| r23_post alone / floor | 0.0 / -0.0017 | 0.0 / -0.0009 | 0.0 / -0.0012 |
| in-frame players (D202, pilot windows) | 5,287 | 10,369 | 15,656 |

- The unmasked union reproduces the reviewer's preview: -0.0091, -0.0153 and -0.0132.
- cha's interval reaches -0.0144, past -0.010. The rule reads the points, as registered. Section 5's licence would also
  have needed each game's interval upper end below -0.005, and cha's is -0.0039. Either way there is no pilot.
- The merge keeps 0.54 of the teacher's sampled reaches (50 of 92).
- By subclass (scaled over the pilot windows): union against teacher alone is:
  - C1a_other: 109.6 against 195.3 of 399.3;
  - C1c: 63.2 against 166.8 of 509.2;
  - C1a_own: 4.6 against 4.6 of 27.3;
  - C1b: 0 of 28.1.
- Post hoc, not ruled (corrected 2026-12-01 after the ml-review): every reach the union loses against the teacher alone
  is a merge drop, where an r23 box overlaps the teacher's box at IoU 0.5 or more.
  - Sampled, that is 42 of 92, split 21 in C1a_other and 21 in C1c.
  - Scaled, C1c loses more (103.5) than C1a_other (85.6). The earlier wording said the loss was mostly C1a_other,
    and that was wrong.
