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
