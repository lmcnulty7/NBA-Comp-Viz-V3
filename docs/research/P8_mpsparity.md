# P8 fixed-MPS parity, widened: can exploratory arm builds run the detector on fixed MPS? (design, version 1, 2026-11-27)

Report only. Nothing is fitted, tuned or adopted. No frozen file changes, and no default changes. The reference platform
stays as D175 set it.

No number of this item has been seen. Nothing has run, and no lock is taken before the design review.

Roadmap queue item 5 (TRACKING_LEVELS.md), from D175 (d): "widen the fixed-MPS parity check first (deferred: a cost
saver, not on the critical path; fixed MPS may serve exploratory builds, labelled)".

## 1. Question and why it matters

On the reference platform (D175) the player detector and its tracker run on CPU. Every arm build pays that rate:
- D209's 0.55 pilot built 31 windows (10,923 processed frames) in 5,131 s, about 0.47 s a frame (the reference root's
  nmsarm/build__pilot.json; P8_nmsarm.md 15.5).
- M8 measured fixed MPS (P8_MPS_CLIP_FIX=1) at 0.151 s a frame, about 3 times faster (D174 (5); P8_E1.md, M8 results).

**Question.** With the detector and tracker on fixed MPS, and everything else as on the reference platform, does a
build reproduce the reference build's scored rows closely enough for exploratory arm builds? This is asked on more
windows and both pool games. It is also asked for an arm's effect, not only for r23's level.

## 2. What is known (before any number of this item)

- **M7 (D174 (3)):**
  - On this Mac (torch 2.2.2, ultralytics 8.4.48), MPS pins the x of the most confident boxes to 720 px through the
    in-place clamp_ branch of ops.clip_boxes.
  - Forcing the out-of-place branch gives parity on the corpus measures.
  - MPS builds repeat byte for byte.
- **M8 (D174 (5)):** the fix failed its build-level rule on 1 of 10 model-windows, five gsw_bkn_2015 windows each for r23
  and E1.
  - The failing window was r23 gsw_bkn_2015_s06_w00: 17 frames whose boxes differ by up to 16 px, and stabilised feet
    by up to 102.8 px.
  - The scored missed and ghost rates on that window were still equal to 4 decimals.
  - The other nine model-windows agree within 1 px.
  - The cause is not measured. The candidates are residual raw-detection differences and the tracker on each device.
- **M8's limits, which this item addresses:**
  - one game, five windows;
  - builds before the tracker reset fix (D193);
  - an old truth;
  - only missed and ghosts compared;
  - no arm's effect compared.
- **D175** rejected adopting fixed MPS for registered builds because of M8's failure. That stays. This item can only
  license exploratory builds.
- **D179** found Colab CUDA matches neither Mac build on the court. That is a different platform and is not tested here.
  The court and gate run on the reference device in both builds here.
- **Prior (stated before any number, not a test):**
  - most windows reproduce within the sidecar's 1 px rounding, and a few differ on short runs of frames, as s06_w00 did;
  - the scored rows move little;
  - the expected reading is "identical" or "bounded" (section 6). A fail would most likely come from the tracker.

## 3. What is built and what it is compared with

- **The reference side, already stored:**
  - the reference root's builds/r23. This is the composite of r23 on the fixed tracker, detector on CPU, that D202
    scored; its window rows are in the reference root's rebaseline/score__<game>__current.json.
  - For stage 2 only: builds/nmsarm_iou055_pilot, D209's 0.55 pilot arm on CPU. Its rows are in
    reports/research/p8_nmsarm_pilot.json.
  - Nothing on the reference side is rebuilt.
- **The fixed-MPS side, new:** the same windows, built through sportvu.rebuild as the reference was. The only changes are:
  - P8_DEVICE_DETECTOR=mps;
  - P8_MPS_CLIP_FIX=1;
  - P8_TRACKER_RESET_FIX=1, as on the reference.

  Court and gate use the reference's "auto", as REFERENCE in tools/p8_resetfix.py. TRACKER_REID stays unset.

  The weights are r23 (R23_SHA). The court weights are r23's (tools.p8_frozen.court_weights("r23")). The clips are the
  reference root's label_build clips (arm_source_problem).
- **Folders:** new folders of the reference root's builds/, never builds/r23:
  - stage 1: mpsparity_r23;
  - its repeat: mpsparity_r23_repeat;
  - stage 2: mpsparity_iou055.
- **Stage 2's arm** is D209's: the NMS IoU patched to 0.55 in PlayerTracker.__init__
  (tools.p8_nmsarm_stage1.patch_iou), exactly as the CPU pilot.

## 4. Windows (fixed now)

- **The rule set:** the 31 windows of D209's pilot. These are every fourth window, by sorted index, of each game's
  scorable windows in D202's record (tools.p8_nmsarm_stage1.split). That gives 14 on gsw_cha_2016 and 17 on
  gsw_bkn_2015, 10,923 processed frames. The split is systematic and stratified by game.
  - It is chosen for a second reason: it is the window set a future pilot draws by the same split. So a result here
    applies to exactly the windows such a pilot would build.
  - Stage 2 needs it, since D209's CPU arm exists only on these windows.
- **The repeat:** gsw_bkn_2015_s00_w00, the first rule window in sorted order. It is built a second time into
  mpsparity_r23_repeat after stage 1's 31.
- **Report only, outside the rule:**
  - gsw_bkn_2015_s06_w00, M8's failing window, not among the 31. It is built and compared in stage 1 and does not enter
    the rule.
  - The smoke window (section 9).
- **Never:** hou_cle_2016, gsw_sac_2015, gsw_ind_2016, any held-out game (sportvu/splits.json, all three entries) and the
  D85 test set. The allow-list {gsw_cha_2016, gsw_bkn_2015} (tools.p8_nmsarm.allowed) and refuse_cv_test run on every
  window name, in the driver and in the build child.

## 5. Statistics (fixed now)

**Box level, per window (descriptive; it decides no outcome):**
- the same processed frame set;
- per frame, the same box count;
- every box matched one to one within 2 px on bbox and foot_stab (tools.p8_mps_fix.window_match: Hungarian on the
  largest coordinate difference; M8's tolerance, from the sidecar's whole-pixel rounding);
- the worst gap;
- byte identity of the three outputs (tools.p8_resetfix.compare_window: frames as canonical JSON without "source",
  trajectories and identity byte for byte).

Each window is classed as:
- **byte-identical:** compare_window all true;
- **score-identical:** not byte-identical, but every field of tools.p8_rebaseline.GATE_FIELDS equal to the reference
  side's;
- **different:** otherwise.

**Scored rows.** Through D202's pinned scorer (tools.p8_resetfix.score_pair on the multipool v1 truth, as the NMS
pilot), the reference side must first reproduce its stored rows on every GATE_FIELD.

The paired change between sides comes from tools.p8_rebaseline.change_rows: pooled over the 31 windows, a
2,000-resample window bootstrap, seed 0, as D209's gate. The rows are:
- missed, detection, placement;
- ghosts per box, ghosts per player;
- net error, one-to-one net error;
- duplicates per in-frame player;
- team;
- position p50 and p90;
- near-field bias;
- coverage.

**Bounds, from D209's committed pilot gate record (reports/research/p8_nmsarm_pilot_gate.json).** For each row, δ is a
quarter of the half-width of that row's interval in D209's 31-window pilot. That half-width is the noise an
exploratory pilot on these windows sees. δ is about 0.17 of a minimum detectable effect at 2.8 SD.

| row | D209 pilot half-width | δ (point bound) | 2δ (interval bound) |
| --- | --- | --- | --- |
| missed | 0.00286 | 0.00071 | 0.00143 |
| detection | 0.00182 | 0.00046 | 0.00091 |
| placement | 0.00191 | 0.00048 | 0.00096 |
| ghosts per box | 0.00200 | 0.00050 | 0.00100 |
| ghosts per player | 0.00218 | 0.00055 | 0.00109 |
| net error | 0.00377 | 0.00094 | 0.00188 |
| one-to-one net error | 0.00421 | 0.00105 | 0.00210 |
| duplicates per in-frame player | 0.00153 | 0.00038 | 0.00076 |
| team | 0.02869 | 0.00717 | 0.01435 |
| position p50 (ft) | 0.00935 | 0.00234 | 0.00468 |
| position p90 (ft) | 0.01915 | 0.00479 | 0.00958 |
| near-field bias (ft) | 0.01417 | 0.00354 | 0.00709 |
| coverage | 0 | equal | equal |

A row is **within bounds** when its pooled change is at most δ in size and its whole interval lies inside [-2δ, +2δ].
Coverage must be equal.

## 6. Rule and outcomes (registered now)

**Stage 1, r23's level (fixed MPS against the reference composite, the 31 windows):**
- **identical:** every rule window is byte-identical or score-identical.
- **bounded:** not identical, but every row is within bounds.
- **fail:** any row out of bounds.

Also, the repeat must be byte-identical to its stage 1 build. If it is not, the outcome is **fail (not repeatable)**,
whatever the rows say.

**Stage 2, an arm's effect (the 0.55 arm on fixed MPS against D209's CPU arm, the same 31 windows).** It runs only if
stage 1 is identical or bounded. Two conditions:
- (i) **The arm side reproduces:** every row of change_rows(CPU arm, MPS arm) is within bounds. With stage 1, this bounds
  the change in the arm's measured effect by at most 2δ in its point value.
- (ii) **The decision reproduces:** D209's pilot gate (P8_nmsarm.md 14.4, tools.p8_nmsarm_stage1.pilot_gate),
  recomputed with both sides on fixed MPS, gives D209's outcome, STOP.
  - The mechanism ceiling is D209's: it reads stored candidates, not either build.
  - The five gate flags are reported beside D209's.

Stage 2 **passes** when (i) and (ii) hold. Otherwise it **fails**.

**What each outcome licenses:**
- **Stage 1 identical or bounded and stage 2 passes:** fixed MPS is licensed for exploratory builds only:
  - smokes, screens and pilots of arms on r23's weights that change the detector's post-processing or a later step;
  - each such build is recorded with clip_fix true and labelled "fixed MPS, exploratory" in its record and its doc;
  - the two sides of an exploratory comparison are both on fixed MPS. The one exception is a window that stage 1 found
    byte-identical: there the stored CPU composite is the fixed-MPS baseline, byte for byte, so an MPS arm may be
    paired with it;
  - each exploratory MPS stage also rebuilds two of its arm windows on the reference platform as a spot check (the
    first and last in sorted order, about 6 lock minutes). If either window's GATE_FIELDS differ between devices, the
    stage's result is not read, and the stage is rerun on the reference platform.
- **What stays on the reference platform, whatever the outcome:**
  - every confirmation and adoption decision;
  - the reported baseline;
  - every truth label build (the truth is a platform too, D191);
  - every build of hou_cle_2016;
  - anything adopted is rebuilt and scored on the reference platform before any decision rests on it.
- **New weights:** a new detector weight file (a fine-tune) is not covered. It needs its own stage 1 under this rule
  before an MPS pilot, since M8's E1 and r23 windows differed in different places.
- **Stage 1 fails, or is not repeatable:** fixed MPS is not used for any build; D175 stands as it is.
  - The record names the failing rows and windows, and each window's class and worst box gap.
  - No further MPS work is queued unless a new, separate cause is designed for (for example the tracker's device alone).
- **Stage 1 passes and stage 2 fails:** fixed MPS reproduces r23's level but not this arm's effect or decision.
  - It is not licensed for arm builds.
  - The stage 1 result is recorded as a statement about r23's level on these windows only.

## 7. Stops (faults, not outcomes)

Any of these stops the run before a record is written. Each is retried at most twice, then reported.
- Not inside the lock, or V3_P8_ROOT not the reference root.
- tools/ or sportvu/ unclean.
- The scorecard not matching its pin.
- D202's records not from run RC.RUN_ID.
- A window outside the allow-list.
- A build of a window that is already present (never a cached window).
- A device record that lacks any of: detector mps, court and gate "auto", clip_fix true with both NOT_MACOS14 names,
  reset_fix true.
- A detector record not r23.
- A clip not the reference root's.
- Library versions other than tools.p8_resetfix.PINNED_VERSIONS.
- A processed frame set that differs from the reference side on any window. The gate runs on the same device on both
  sides, so this is a pipeline fault, not a device result.
- The reference side not reproducing D202's record (stage 1) or D209's pilot record (stage 2) on every GATE_FIELD.
- A watched folder changing during a build or a score: labels, label_build, truth_accept, cache, builds/r23,
  builds/nmsarm_iou055_pilot.
- A stage passing 1.5 times its estimate.

## 8. Limits

- Two development games from one arena and one broadcaster, 31 windows. A pass says nothing about other arenas.
- One arm kind (an NMS parameter). Arms that change the tracker, the court or the gate are not tested by stage 2, and
  the license names only the detector's post-processing and later steps. A tracker change is a later step; the spot
  check is its guard.
- The bounds are relative to D209's pilot noise. An arm whose effect is near its own bar could still flip on a
  difference inside δ. That is why stage 2 also asks that the decision reproduce, and why nothing is adopted from MPS.
- The rows are D202's development rows, with D202's limits (truth frames selected by r23's boxes).
- The cause of any difference is not separated (detector or tracker). The box-level counts locate it, but they do not
  explain it.

## 9. Cost and writes

- **Rates:**
  - fixed MPS 0.151 s a frame (M8, with its fixed overhead over about 664 frames a window);
  - the rule windows average about 352 frames, so the estimate uses 0.18 s a frame.
- **Smoke** (lock "p8 mpsparity smoke", about 4 minutes):
  - gsw_cha_2016_s05_w00, a reset window outside the 31, built once on fixed MPS into mpsparity_smoke;
  - every record and stop of section 7 is checked, then the window is scored and compared;
  - its numbers are reported and are not read.
  - The full run starts only after the smoke passes and the lead's go.
- **Stage 1** (lock "p8 mpsparity stage1"):
  - the 31 windows (10,923 frames), about 33 minutes;
  - the repeat (about 1 minute);
  - s06_w00 (436 frames, about 1 minute);
  - scoring and comparison, about 3 minutes (D209 scored 31 windows' two sides in 156 s);
  - about 38 minutes, cap 57.
- **Stage 2** (lock "p8 mpsparity stage2"), only after stage 1's outcome is identical or bounded:
  - the 31 windows at 0.55, about 33 minutes;
  - scoring and the gate, about 5 minutes;
  - about 38 minutes, cap 57.
- **Total:** about 80 lock minutes and 0 Colab units, or about 42 if stage 2 does not run. The fast suite runs first
  under the lock. One background chain runs the whole sequence, and its end is reported at once.
- **Writes:**
  - reports/research/p8_mpsparity_stage1.json, _stage2.json and _smoke.json, each checked with find_private;
  - the reference root's mpsparity/build__<stage>.json;
  - the new build folders.

  Nothing else is written.
- **Savings if licensed** (measured rates, not a forecast): about 3 times on each side an exploratory stage builds.
  For a pilot on the 31 windows whose baseline is the byte-identical stored composite, about 33 instead of 86 lock
  minutes.

## 10. Code to write after the review

- **tools/p8_mpsparity.py**, modelled on tools/p8_nmsarm_stage1.py:
  - a build child that asserts the section 3 platform, writes the device and detector records and starts the reset log;
  - patch_iou for stage 2 only;
  - commands build, score and report per stage, with section 7's stops;
  - the outcome functions of section 6 as pure functions.
- **tests/test_p8_mpsparity.py:**
  - the bounds table against the pilot gate record;
  - the outcome classes on synthetic rows: identical, bounded, out of bounds, a non-repeatable repeat, stage 2 (i) and
    (ii);
  - the allow-list and refuse_cv_test;
  - the refusal of builds/r23 and of cached windows;
  - the device record checks;
  - the frame-set stop.

## 11. Version 1.1 (2026-11-27; the design review of 1f14eaeb, GO WITH CHANGES, and the lead's choice (a); before any code)

Where this section differs from sections 1 to 10, it rules. No number of this item has been seen. The only numbers
below are the H check of 11.0, which reads stored sidecars of M8 and M6 and is not an outcome of this item.

**11.0 Evidence: the clip fix changes the court path (read-only, no lock).**
- tools/p8_mpsparity_hcheck.py; reports/research/p8_mpsparity_hcheck.json.
- Method: M8's five gsw_bkn_2015 windows (s04 to s08_w00, 3,319 frames), compared in four pairs of the P8 workspace's
  builds/. Per frame, a court grid every 2 ft is mapped into the 1280 by 720 image through each side's inverse H, and
  the pixel gap is taken over the points on the frame. "Median" is the median of the per-frame medians.

| pair | what differs | H identical | median px | p90 px | max px |
| --- | --- | --- | --- | --- | --- |
| A: m8_r23_mpsfix against e1m6_r23_detcpu | the clip fix and the detector device | 253 of 3,319 | 4.04 | 14.07 | 981.6 |
| B: r23 (registered MPS) against m8_r23_mpsfix | the clip fix only | 253 of 3,319 | 4.03 | 13.94 | 368.7 |
| C: r23 against e1m6_r23_detcpu | the detector device only | 3,319 of 3,319 | 0 | 0 | 0 |
| D: m7_r23_mps_repeat against r23 | nothing (a repeat) | 2,264 of 2,264 | 0 | 0 | 0 |

- **Reading:** the detector's device does not touch H (C), MPS repeats (D), and the whole-child clip fix changes the
  court on about 92 percent of frames (B).
- The likely path, not tested: NOT_MACOS14 also switches ops.clip_coords and the pose head's keypoint sigmoid, which
  the court models use.
- A dated correction note is added to P8_E1.md after M8's reading.

**11.1 The lead's choice (self-decided): scope the fix to the detector.**
- The candidate platform is:
  - P8_DEVICE_DETECTOR=mps;
  - P8_TRACKER_RESET_FIX=1;
  - court and gate on "auto", as REFERENCE;
  - P8_MPS_CLIP_FIX unset;
  - a scoped patch in tools/p8_mpsparity.py. It sets ultralytics.utils.ops.NOT_MACOS14 and
    ultralytics.nn.modules.head.NOT_MACOS14 to False only for the duration of each detect.tracker.PlayerTracker.update
    call, the one call site of model.track. The previous values are restored after each call, on return and on any
    exception.
- So the detector's post-processing takes the out-of-place branch, and the court and gate keep the reference path.
- The device record carries "clip_fix_scope": "PlayerTracker.update", never "clip_fix".
- Options weighed: (b) the whole-child fix, licensing the fixed court too (a second platform change, needing its own
  bounds on every H-fed row); (c) stop (it gives up a 3 times saving that (a) can still test).
- This corrects sections 2 and 3: M8's fixed builds changed the court as well (11.0). The platform this item tests,
  and could license, is the scoped one, with the court on the reference path.

**11.2 The H gate before stage 1.** The smoke window (gsw_cha_2016_s05_w00) is built on the scoped platform. Its
per-frame H must equal builds/r23's on every frame, with 0 frames differing (tools.p8_mpsparity_hcheck.window_h).
Otherwise stage 1 does not run, and the result is reported as a design change.

**11.3 Descriptives and fails, per window.**
- Per window, the H counts and gaps against the reference side are added to section 5's box-level descriptives.
- In stage 1 and stage 2, any frame whose H differs is a recorded **fail (court path)**: the platform was not the
  scoped one.
- A processed frame set that differs from the reference side's is a recorded **fail (frame set)**, not a stop.
  Section 7's stop for it is withdrawn.

**11.4 Bounds on every outcome (replaces section 6's stage 1 classes).**
- **identical:** every rule window is byte-identical or score-identical, H identical on every frame, the same frame
  sets, every row within bounds (section 5), and every repeat byte-identical.
- **bounded:** the same, except that some windows are "different".
- **fail:** any row out of bounds, a fail (court path), a fail (frame set), or a fail (not repeatable).

**11.5 Repeats (replaces section 4's single repeat).** Three windows are built a second time into mpsparity_r23_repeat
after stage 1's builds:
- gsw_bkn_2015_s00_w00;
- gsw_bkn_2015_s06_w00, M8's failing window, report only in the rule;
- the first stage 1 window in sorted order classed "different", if there is one.

Each must be byte-identical (compare_window) to its first build.

**11.6 Stage 2's rule, the arm effect bounded directly (replaces section 6's stage 2 (i)).**
- For every row of section 5, the paired arm-effect difference is DD = (MPS arm - MPS base) - (CPU arm - CPU base):
  - MPS base: mpsparity_r23;
  - MPS arm: mpsparity_iou055;
  - CPU base: builds/r23, D202's rows;
  - CPU arm: builds/nmsarm_iou055_pilot, rescored, which must equal reports/research/p8_nmsarm_pilot.json's arm rows on
    every GATE_FIELD (else a stop).
- Pooled over the 31 windows, with one 2,000-resample window bootstrap (seed 0) drawing the same windows for all four
  sides.
- **(i)** passes when every row's whole DD interval lies inside [-δ, +δ]; at δ, not 2δ.
- **(ii)** is unchanged: D209's gate recomputed on the two MPS sides gives STOP. It is nearly automatic. D209's margins
  (reports/research/p8_nmsarm_pilot_gate.json) are all larger than δ:
  - P2's: the one-to-one change -0.0017 against KILL at 0, about 1.6δ;
  - the mechanism flag's: missed -0.0065 against the 0.0038 ceiling;
  - the duplicate guard's: 0.0036 against 0.005, about 3.6δ;
  - P3 (unpowered) would need the one-to-one change to move by about 0.0019.

  So (ii) can hardly fail when (i) passes, and the weight of stage 2 is on (i).
- **The measured platform bound.** For each row, b = the larger of |lo| and |hi| of its DD interval.
- **Platform-inconclusive (registered now, for every later exploratory MPS stage).** Each gate comparison of the
  stage's decision rule is re-evaluated with its row's value moved to v - b and to v + b. If any comparison changes,
  the outcome is "platform-inconclusive": the stage reruns on the reference platform before KILL or STOP is recorded.
  A PASS never adopts from MPS in any case (section 6).

**11.7 δ against the fixed gate thresholds (D209's gate, P8_nmsarm.md 14.4).**
- KILL at 0 on one-to-one net error: δ 0.00105.
- The mechanism ceiling 0.0038 on missed: δ 0.00071, about 0.19 of it.
- DUP_MARGIN 0.005 on duplicates per in-frame player: δ 0.00038, about 0.08 of it.
- P1 at 0 on missed: δ 0.00071.
- P3 is relative (a projected half-width against 0.7 times the one-to-one change), so it is covered by 11.6's
  re-evaluation, not by a fixed margin.
- A pilot whose decision row sits within b of a threshold is the case 11.6 sends to CPU.

**11.8 The licence, revised (replaces section 6's "What each outcome licenses").**
- **The baseline:** the baseline of every exploratory MPS comparison is mpsparity_r23, on all 31 windows. The
  byte-identical CPU exception is dropped, and no MPS side is ever paired with a CPU side.
- **Platform check per stage:** each exploratory MPS stage first rebuilds one baseline window (gsw_bkn_2015_s00_w00) on
  the scoped platform into its own folder, and requires byte identity with mpsparity_r23. The stage 1 record holds
  platform.mac_ver(), the chip (sysctl machdep.cpu.brand_string) and the torch, ultralytics and opencv versions. Each
  later stage checks them and stops on any mismatch.
- **The CPU spot check (replaces section 6's).**
  - Each exploratory MPS stage rebuilds on the reference platform the two windows that contribute most, in absolute
    value, to its decision row's pooled change.
  - For a ratio row, a window's contribution is (arm count - base count) over the stage's pooled denominator. For a
    matched row, it is the window's own change.
  - For each window, the CPU arm effect (the CPU rebuild against builds/r23) must lie within δ/2 of the MPS arm effect
    in the same units. If it does not, the stage's result is not read, and the stage reruns on the reference platform.
- **Covered windows:** the 31 named in section 4 (D209's pilot windows). An exploratory stage on any other window is not
  covered.
- **Covered arms:** arms on r23's weights that change the detector's post-processing (confidence, NMS, class filters),
  tracker parameters without re-identification, or later steps.
- **Excluded arms:** any arm that adds or changes a model on the detector device:
  - new weights;
  - re-identification (TRACKER_REID);
  - image size;
  - precision (half);
  - a second detector.

  New weights still need their own stage 1, as in section 6.
- **Unchanged:** what stays on the reference platform (section 6) is unchanged.

**11.9 Break-even and the smoke re-estimate.**
- This item costs about 85 lock minutes (11.10).
- A licensed exploratory pilot on the 31 windows costs about:
  - the arm on MPS: 33 minutes;
  - the platform-check window: 1 to 2 minutes;
  - the two CPU spot-check windows: about 6 minutes;

  so about 41 minutes, against about 86 on CPU. That saves about 45 minutes, so the item breaks even after about 2 to 3
  MPS pilots, counting the reruns 11.6 may force.
- The smoke measures the scoped platform's seconds per frame. If that rate puts the break-even above 4 pilots, stage 1
  does not run, and the rate is reported.

**11.10 Cost (replaces section 9's totals).**
- Smoke, with the H gate: about 4 minutes.
- Stage 1:
  - 31 windows, about 33 minutes;
  - three repeats, about 4;
  - s06_w00, about 1;
  - scoring and H, about 4;
  - about 42 minutes, cap 63.
- Stage 2:
  - 31 windows, about 33 minutes;
  - the CPU arm rescore, about 3;
  - scoring, the DD bootstrap and the gate, about 5;
  - about 41 minutes, cap 62.
- Total about 87 lock minutes and 0 units, or about 46 if stage 2 does not run.

## 12. Version 1.2 (2026-11-27; the code check of e4efe5e9, GO WITH CHANGES; before any build)

Where this section differs from sections 1 to 11, it rules. No number of this item has been seen.

**12.1 The third repeat (replaces 11.5's third window).** The first rule window in sorted order, outside REPEAT_FIXED,
whose outputs are not all byte-identical (class "different" or "score-identical"). So it cannot duplicate s00_w00.
There is none if every other rule window is byte-identical. Code: tools.p8_mpsparity.third_repeat.

**12.2 EXTRA in the court-path fail.** gsw_bkn_2015_s06_w00 stays outside the rows. But an H difference on it is a
fail (court path), like one on a rule window.

**12.3 The spot check uses both bases.** For the spot check of 11.8:
- the MPS arm effect is the MPS arm against the MPS base;
- the CPU arm effect is the CPU rebuild against the CPU base (builds/r23);
- both are in the units of the MPS stage's pooled denominator (ratio rows) or the window's own change (matched rows).

The windows are chosen by the MPS arm effect. Matched rows are implemented, not dropped.

**12.4 Proof the detector got the fix.** Each build child writes <window>_scoped.json, moved next to the outputs with
the other files. It holds the number of PlayerTracker.update calls, the calls during which both flags were False, and
the calls after which both flags were restored.
- Every window built by this item (smoke, stage 1, repeats, stage 2 and its check window) must log at least one call,
  with all three counts equal.
- Every window must hold no box with M7b's signature: zero width (x2 - x1 under 1 px) at x = 720 (x1 within 1 px),
  P8_E1.md M7b.
- Otherwise the build stops before its record is written. The signature count is a lower bound on the fault (M7b), so
  the flag log is the main proof and the count a second one.

**12.5 Watched folders.** During the repeat and stage 2, builds/mpsparity_r23 is watched with the other folders. Any
change stops the run.

**12.6 Writes and cost (replaces section 9's write list; corrects 11.9).**
- **Records in reports/research/:**
  - p8_mpsparity_hcheck.json (11.0);
  - p8_mpsparity_smoke.json;
  - p8_mpsparity_stage1_scores.json and p8_mpsparity_stage1.json;
  - p8_mpsparity_repeat_scores.json;
  - p8_mpsparity_stage2_scores.json and p8_mpsparity_stage2.json;
  - each checked with find_private.
- **In the reference root:**
  - mpsparity/build__<stage>.json for smoke, stage1, repeat and stage2;
  - the build folders mpsparity_smoke, mpsparity_r23, mpsparity_r23_repeat, mpsparity_iou055 and
    mpsparity_check_stage2, with each window's device, detector, resetfix and scoped side files.
- Nothing else is written.
- 11.9's "about 85 lock minutes" should read about 87, as in 11.10 and tools.p8_mpsparity.ITEM_MIN.

## 13. Result (2026-11-27 local; run at b0077ee9; records in reports/research/p8_mpsparity_*.json)

Report only. Stage 1 is **bounded** and stage 2 **passes**, both by the registered rules (11.4, 11.6). Nothing is
adopted. The licence below is for exploratory builds only, as 11.8 and 12.3 set it.

**13.1 Run and cost.** The lock durations and the fast-suite counts are from the reference root's logs/mpsparity.log
(its heavy-job and END lines).
- The fast suite under the lock: 2,776 passed, 7 skipped, 65 deselected.
- Smoke: build 194 s, score 47 s.
- Stage 1:
  - build 2,016 s (1,973.8 s building 11,359 frames, 0.174 s a frame);
  - score 93 s;
  - repeat build 203 s;
  - repeat score 42 s.
- Stage 2:
  - build 2,059 s (the check window, then 10,923 frames);
  - score 187 s.
- In all, about 81 lock minutes besides the fast suite, and 0 Colab units.
- The guards held: every window passed the allow-list and refuse_cv_test. hou_cle_2016, gsw_sac_2015, gsw_ind_2016, the
  held-out games and the D85 set were not read.
- No watched folder changed, and no stage reached its cap.
- The stage records' "what" fields say "v1.1". Version 1.2 (section 12) governs this run: its code is the code that
  ran at b0077ee9.
- **Record sizes:** p8_mpsparity_stage1_scores.json (about 2.6 MB) and _stage2_scores.json (about 5.1 MB) hold each
  window's scored records in full, including the matched maps (per matched player: position error, its toward-camera
  part and the region). This is by design: the position rows and DD are recomputed from them. They hold errors, not
  frame-level positions, and tools.check_no_frame_data passed on the branch (12,828 tracked files, 0 with frame data or
  video).

**13.2 Smoke** (p8_mpsparity_smoke.json; gsw_cha_2016_s05_w00, not read for any rule):
- the H gate passed, with H identical on 1,053 of 1,053 frames;
- the same frame set;
- 0.148 s a frame, so break-even is 1.72 pilots against the bar of 4.

**13.3 Proof the detector got the fix (12.4), every window of every stage:**
- the update calls equal the calls with both flags False and the calls restored:
  - smoke 1,053;
  - stage 1 11,359;
  - the repeats 893 (272, 436 and 185);
  - stage 2 10,923, plus 272 on its check window;
- **Sources:**
  - the smoke's and the rule windows' counts are in the score records (each window's "scoped");
  - the repeat counts are in the reference root's mpsparity/build__repeat.json;
  - the check window's count is in mpsparity/build__stage2.json ("check");
- 0 boxes carry M7b's signature (0 of 90,091 in stage 1, 0 of 88,409 in stage 2).

**13.4 Stage 1: bounded** (p8_mpsparity_stage1.json, _stage1_scores.json, _repeat_scores.json).
- **Classes:** all 31 rule windows, and EXTRA, are "different", so the outcome is bounded and not identical.
  - On every window the only GATE_FIELD that differs from D202's record is matched (the per-player position errors).
    The matched player sets are equal on every window.
  - Every count field is equal on every window: missed, in_frame, nr_ghosts, nr_boxes, far, missed_1to1,
    unmatched_1to1, team, cov_acc, cov_live and duplicates.
- **Rows against δ** (pooled over the 31 windows; all within bounds):

| row | change | interval | δ |
| --- | --- | --- | --- |
| missed, detection, placement, ghosts per box, ghosts per player, net error, one-to-one net error, team, duplicates per in-frame player | 0 | [0, 0] | 0.00038 to 0.00717 |
| coverage | 0 | [0, 0] | equal |
| position p50 (ft) | 0 | [-0.00001, +0.00001] | 0.00234 |
| position p90 (ft) | 0 | [-0.00001, +0.00001] | 0.00479 |
| near-field bias (ft) | 0 | [-0.00001, +0.00001] | 0.00354 |

- **Repeats:** all three are byte-identical to their first builds: gsw_bkn_2015_s00_w00, gsw_bkn_2015_s06_w00, and
  gsw_bkn_2015_s00_w04 (12.1's third).
- **H:** identical on 11,359 of 11,359 frames of the 32 windows, with 0 differing and 0 one-side-null. There is no
  court-path fail, EXTRA included.
- **Boxes (descriptive; 2 px tolerance):**
  - 11,315 of 11,359 frames within tolerance, and 11,355 with the same box count;
  - 27 of the 32 windows have every frame within tolerance, and their worst gap is at most 1.0 px. On those windows
    the identity file is byte-identical.
  - The 44 frames out of tolerance lie on five windows. On these the identity file differs too, yet every scored
    count is equal:

| window | frames out of tolerance | frames | frames with a different box count | worst gap (px) |
| --- | --- | --- | --- | --- |
| gsw_cha_2016_s00_w00 | 12 | 435 | 0 | 25.0 |
| gsw_cha_2016_s04_w00 | 8 | 863 | 0 | 16.0 |
| gsw_cha_2016_s07_w01 | 4 | 621 | 0 | 20.6 |
| gsw_bkn_2015_s09_w00 | 3 | 361 | 0 | 15.0 |
| gsw_bkn_2015_s06_w00 (EXTRA, report only) | 17 | 436 | 4 | 102.8 |

**13.5 Stage 2: pass** (p8_mpsparity_stage2.json, _stage2_scores.json).
- **The check window:** gsw_bkn_2015_s00_w00 rebuilt into mpsparity_check_stage2 is byte-identical to mpsparity_r23
  (p8_mpsparity_stage2_scores.json, platform_check). Its platform block matched. That match is enforced by the stop
  rule (11.8) and not recorded: the run would have stopped otherwise.
- **Reproductions:** the CPU base reproduced D202's record, the CPU arm D209's pilot record, and the MPS base stage 1's
  record, each on every GATE_FIELD of every window.
- **(i) DD per row** (pooled over the 31 windows; one bootstrap for all four sides; all inside [-δ, +δ]):

| row | DD | interval | platform bound b |
| --- | --- | --- | --- |
| missed, detection, placement, ghosts per box, ghosts per player, net error, one-to-one net error, coverage, team, duplicates per in-frame player | 0 | [0, 0] | 0 |
| position p50 (ft) | -0.000002 | [-0.000008, +0.000008] | 0.000008 |
| position p90 (ft) | -0.000002 | [-0.000008, +0.00001] | 0.00001 |
| near-field bias (ft) | 0 | [-0.000009, +0.00001] | 0.00001 |

- **(ii) D209's gate on the two MPS sides:** STOP, with the same five flags as D209:
  - P1 true; P2 false; P3 false; the duplicate guard true; the mechanism flag true (by the ceiling; flag_pii false).
  - Its rows equal D209's to the recorded decimals: missed -0.00645 [-0.00916, -0.00344], one-to-one net error
    -0.00166 [-0.00586, +0.00255], duplicates +0.00364 [+0.0019, +0.00495].
  - The arm-only hits are D-i 55, P-i 69, P-ii 66 and D-iii-free 2, with 91 arm-only misses.
- **H:** identical to the CPU arm's on every frame of the 31 windows (h_ok on all 31).
- **Boxes, MPS arm against CPU arm (descriptive):** 10,896 of 10,923 frames within tolerance. The 27 frames out of
  tolerance lie on the same four rule windows as in stage 1, with a worst gap of 25.0 px.
- **All 31 windows are "different"** for the same reason as in stage 1: only matched differs.

**13.6 The interpreter (the lead's note).** The platform block of every window reads:
- mac_ver 26.6.2, chip Apple M5, machine x86_64;
- opencv 4.13.0, torch 2.2.2, ultralytics 8.4.48.

The frozen CV python is an x86_64 interpreter running under Rosetta, with MPS reached through it. The parity shown here
holds for that interpreter only. A native arm64 interpreter is a different platform and needs its own stage 1 under
this rule, as new weights do. Each later stage stops on a platform mismatch (11.8).

**13.7 What the pass licenses (11.8 with 12.3; exploratory only).**
- **The platform:** the scoped one of 11.1, in the interpreter of 13.6:
  - P8_DEVICE_DETECTOR=mps;
  - the scoped clip fix inside PlayerTracker.update;
  - P8_TRACKER_RESET_FIX=1;
  - court and gate on the reference path.
- **Stages:** smokes, screens and pilots of arms on r23's weights that change the detector's post-processing
  (confidence, NMS, class filters), tracker parameters without re-identification, or later steps.
- **Windows:** the 31 rule windows only (section 4).
- **The baseline:** mpsparity_r23 on all 31 windows. No MPS side is paired with a CPU side.
- **Records:** each exploratory MPS build is recorded with its scoped device record and labelled "fixed MPS,
  exploratory" in its record and its doc.
- **Per stage:**
  - one check window (gsw_bkn_2015_s00_w00) rebuilt and byte-identical to mpsparity_r23, with the platform block
    matched;
  - the scoped-call and signature checks of 12.4;
  - the CPU spot check of the two windows with the largest MPS arm effect on the decision row, within δ/2, against
    both bases (12.3).
- **Platform-inconclusive (11.6):** with b of 13.5, the measured bound is 0 on every count row and about 0.00001 ft on
  the position rows. So a gate comparison is sent to CPU only when its decision value sits within b of a threshold.
  b was measured on one arm kind, an NMS parameter. Tracker-parameter arms and later-step arms are guarded only by the
  spot check.
- **Excluded:** any arm that adds or changes a model on the detector device (new weights, re-identification, image
  size, precision, a second detector), and any window outside the 31.
- **Stays on the reference platform:** every confirmation and adoption decision, the reported baseline, every truth
  label build, every build of hou_cle_2016, and anything adopted.

**13.8 Post hoc, not ruled.**
- The four rule windows with box differences, and EXTRA, change no scored count. Their differences sit on frames or
  boxes the scorer either matches the same way or does not reach. This is not measured box by box.
- EXTRA reproduces M8's pattern on its fixed builds: 17 frames out of tolerance, 4 of them with a different box count.
  The court is now on the reference path (H identical). So that difference is on the detector or tracker side, not
  the court change 11.0 found.
- At these rows the platform's level and arm effects are exact on counts. The bounds of section 5 were never close to
  binding.
