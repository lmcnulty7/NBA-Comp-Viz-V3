# P8 Level 1: what to seal and what to pre-register (DRAFT v2 for Lucien's sign-off, 2026-12-01; planning only)

Version 2 supersedes v1 (4934a890) after training-design-reviewer's GO WITH CHANGES and Lucien's four rulings (D227).
Nothing here is sealed, hashed as a test set or scored. Sealing and scoring are Lucien's decisions (D226). No compute
ran for this page. No candidate test file was opened or hashed, and no hou_cle_2016 data was read. Facts come from
named, committed records (names and metadata only for held-out and test games) and from the public pages cited in
section 3. Items marked **[default, Lucien to confirm]** are the lead's proposals for signing.

**Up front:** Level 1 as first written in TRACKING_LEVELS.md (every arena, game-bootstrap intervals, about 10 games in
5 or more arenas) is not met by anything that can be sealed now. What S1 can support is the narrowed claim of D227
(4): "on these broadcasts in these arenas, on accepted-truth frames", with within-game window intervals, Mac-only
scoring. "Generalizes" stays unclaimed.

## 1. Inventory

| Game | Arena | Labelled frames | Truth status | Role and spend | Seen by a tuning or decision step? | Source |
|---|---|---|---|---|---|---|
| gsw_cha_2016 | GSW | 2,923 | multipool v1, "use" | development | yes: r23 and the court model in sample (D98); every P8 arm | splits.json; D199, D202 |
| gsw_bkn_2015 (also uploaded as 5ehjglPdY2g) | GSW | 2,954 | "use" | development; the rehearsal video (section 6) | as above | splits.json; D199; P8_FEASIBILITY.md |
| gsw_sac_2015 | GSW | 2,818 | apart (check C) | development | yes (E1 folds) | D197, D201 |
| gsw_ind_2016 | GSW | 2,811 | apart since D98 | development | yes (in sample for r23) | D98, D200 |
| nyk_bos_2016, por_okc_2016 | NYK, POR | none | no truth (layout finder failed; hand layouts barred) | development videos | layout finder, identity check | D178 |
| okc_sac_2015 | OKC | none | closed (mirror vote ambiguous) | development video | truth attempts | D191 |
| nop_gsw_2015 | NOP | none | dropped (no layout) | development video | layout finder | D152, D153 |
| hou_cle_2016 | HOU | not read | fixed CPU truth "use" | **reserved for the team arm's held-back test (D203)**; not in any sealed set | scored in E1's and E1R's gates and as D202's apart row | D146, D171, D182, D199, D202, D203 |
| gsw_phx_2016; cle_gsw_2016, cle_nyk_2015, gsw_cle_xmas16; gsw_nyk_curry54 | GSW; CLE; NYK | 1,447 (phx) | V3 truth | **spent** (D71) | scored; 882 of their frames are in gate v2's training set | splits.json; STATE_AND_EXTENSIONS.md item 4 |
| **S1, the D85 broadcast test set:** 12.03.2015 OKC at MIA, 12.25.2015 NOP at MIA, 12.09.2015 SAS at TOR, 12.25.2015 LAC at LAL | MIA, MIA, TOR, Staples | not built | none built | fixed 2026-11-17 by a blind rule, unspent; P8's single held-out score (D129) | "no CV model, threshold or design choice has seen their video" (testset.json caveat); see section 8 for exposures | testset.json broadcast_cv_2015_16; D85, D129, D227 |

- The 2015-12-05 "Set A" games are dropped as a candidate: none has a usable broadcast (P8_FEASIBILITY.md line 156).
- **S1's video files.** _p8-cvtest/video already holds the 4 files (read with ls and stat; nothing opened or
  hashed):

  | File | Bytes | Modified |
  |---|---|---|
  | 12.03.2015.OKC.at.MIA.mp4 | 1,622,879,205 | 2026-11-17 03:19 |
  | 12.09.2015.SAS.at.TOR.mp4 | 1,727,023,195 | 2026-11-17 03:21 |
  | 12.25.2015.LAC.at.LAL.mp4 | 1,290,058,537 | 2026-11-17 03:22 |
  | 12.25.2015.NOP.at.MIA.mp4 | 2,045,725,215 | 2026-11-17 03:24 |

  They are hashed only at sealing.

## 2. The set

- **S1 (recommended):** the four D85 games in three arenas, scored for Level 1 rows only (D227 (1)). Their Level 2 rows
  are computed but not shown until P8's end, and that reuse of D129's set is disclosed with the result.
- **Enlargement (D227 (3)):** an identity-only pass on the other D85-class test-arena candidates, by a rule written
  before any check (docs/research/P8_level1_identity.md, a separate short design). Games it admits join S1 before
  sealing.
- **Not in any sealed set:**
  - hou_cle_2016 (reserved, D203; its existing rows are quoted only as a forecast, section 5);
  - the spent games (D71);
  - Set A (no broadcasts).

## 3. Truth, the binding risk

**Layouts are frozen only [default, Lucien to confirm].**
- The layout finder is refused for S1: tools/p8_layout_find.py's cmd_find stops unless its validation passed (line
  293), and its validation failed (D153, 3 of 8).
- Hand layouts are barred (D128, D178).
- S1 uses clock_reader.LAYOUTS as frozen, in this order: espn_saturday_480, espn_ecf_720, abc_finals16_720,
  tnt_playoffs16_720, espn_strip16_720, csn_ba16_720, espn17_720, csn_ba15_720, espn13_720, espn_wed15_720, fso15_720
  and fsse_csn15_720.
- The selection rule is the frozen layout check (tools.p8_frozen.step_layout, the same scoring as
  sportvu.prepare.do_layout):
  - each layout's plausible share over the sampled pairs is computed;
  - the top 3 at a share of 0.25 or more are kept, in order of plausible share, with ties in LAYOUTS' order;
  - consistency is computed on those 3;
  - the layout chosen is the one with the highest consistency, if that consistency is 0.25 or more; otherwise none,
    and the game has no truth.
  - On a tie in consistency, the higher plausible share wins (max takes the first in that order).
- The layout list, the order and the rule go into the manifest.

**Kill criteria (P8_truth_arenas.md section 8), applied per game in stage T:**
- before any job: the guard, refuse_cv_test or the registry status fails, so the game does not run;
- after sync: under 1,500 s of running clock mapped (check B's bar), so stop before any build;
- after direction: the frozen mirror vote does not resolve, so stop;
- during label: more than 10 percent of windows fail to build, or lock time passes 1.5 times the estimate, so stop and
  diagnose;
- after fit: checks A, B and C decide how the truth is used, and nothing is retuned.

**A zero-touch broadcaster forecast,** from public pages only, with no video touched:

| Game | Network | Source | Frozen layout that could match |
|---|---|---|---|
| 12.03.2015 OKC at MIA | TNT, national (first game of a doubleheader) | fansided.com/2015/12/03/thunder-heat-live-stream-time-tv-channel; news9.com game preview | tnt_playoffs16_720, a 2016 TNT layout. A 2015 regular-season TNT bug may differ |
| 12.25.2015 NOP at MIA | ESPN, noon ET (Christmas opener) | si.com/nba/2015/12/23/nba-christmas-day-schedule-2015; espnpressroom.com/us/press-releases/2015/12/175388/ | ESPN 2015 to 2017 layouts (espn_wed15_720, espn_strip16_720, espn17_720) |
| 12.25.2015 LAC at LAL | the Christmas night game; ESPN's press release covers the day's ESPN and ABC slate, but the network was not confirmed in the fetched text | as above; nesn.com Christmas 2015 TV guide | ESPN layouts, if ESPN |
| 12.09.2015 SAS at TOR | TSN, local Canadian | raptorsrepublic.com 2015-12-09 pre-game notes; Toronto Star preview (pressreader) | none registered: likely no truth |

- Caveats:
  - the uploads may carry a different feed from the one listed;
  - a matching network does not mean a matching bug year.
- The forecast is that MIA (2 games) and Staples could pass stage T, and TOR likely will not. If at least one MIA game
  and the Staples game pass, the 2-arena futility gate (section 4) is met. If Staples fails, it is not.
- This forecast is reasoning, not a result. Searches were run on 2026-12-01 from these public pages.

## 4. The procedure: stages, futility gate and outcome table

**Stage T (truth, every game first, D227 (2)):**
- identity;
- the frozen layout check;
- sync, with check B;
- direction (the mirror vote);
- the camera fit: multipool v1 (D199) pinned with its seeds and pools;
- acceptance A, B and C (D178's bars: A reprojection at most 10.0 px; B at least 1,000 accepted frames and 1,500 s
  mapped, complete fit; C offset stability median at most 0.54 s and share at most 0.7945 on at least 0.8 of the
  windows).

**D178's semantics, kept apart [default, Lucien to confirm]:**
- a B failure means the game is unused: no rows;
- an A or C failure means its rows are computed and reported apart, outside the per-arena verdict;
- a game passes T only with A, B and C all passing.

**The futility gate:** the r23 builds run only if at least 2 arenas have at least one game that passes T. Otherwise the
outcome is "Level 1 not shown on S1", and no build runs.

**Builds and scoring:** r23 on the CPU detector (P8_DEVICE_DETECTOR=cpu, D175), then the pinned scorer through the
sealed one-time path (section 6).

**Minimum truth share per game:** check B's bar, at least 1,000 accepted truth frames and 1,500 s mapped. A game under
it gives no rows.

**Outcome table, per criterion:**

| Criterion | Pass | Fail | Inconclusive |
|---|---|---|---|
| position p50 (at most 2.0 ft) | interval upper end at or under 2.0 | lower end over 2.0 | otherwise |
| position p90 (at most 5.0 ft) | upper end at or under 5.0 | lower end over 5.0 | otherwise |
| coverage (at least 0.50) | interval lower end at or over 0.50 | upper end under 0.50 | otherwise |

- Intervals are window-cluster bootstraps: 2,000 resamples, seed 0, over the windows of the games pooled per arena.
- Rows are shown per game, and the verdict is per arena on the arena's pooled windows.
- An arena passes if all three criteria pass, fails if any fails, and is otherwise inconclusive.
- An arena with no game that passes T reads "not measured".
- **"Level 1 met on S1"** only if every S1 arena is measured and passes. Otherwise the result is "Level 1 not shown on
  S1", with the per-arena table.
- The pooled game-bootstrap across games is reported beside, never as a verdict. With 4 games it is close to their
  range (D200).

**Printed beside each arena (selection and denominators),** with the development range from D202:
- the truth share (accepted truth frames over live wide frames);
- matched over in-frame players;
- the missed rate;
- the live-wide share.

The scorer pairs a box with a SportVU player only within 5 ft under H_truth (sportvu.bench.MATCH_FT). Position error is
measured only on those pairs, through the build's own H, so p90 is a statistic of the matched tail: a box placed far
off becomes a miss, not a large error. That is why matched over in-frame and the missed rate must be read with p90.

## 5. Power, forecast and what S1 can support

**Noise, from development records (D202, P8_level2_map.md section 1, GSW only):**
- The window SE for one game of about 75 windows is about 0.042 ft at p50 and 0.085 ft at p90 (cha's interval
  half-widths over 1.96, the wider game). It scales by the square root of 75 over the window count.
- The p90 SE grows with the level of p90 itself (a wider tail is noisier). For an arena near 5 ft, scaled by level from
  3.30 ft, it would be about 0.13 ft.
- Under the outcome table, a criterion passes with about 50 percent power when the true value sits 1.96 SE inside the
  threshold, and with about 80 percent at 2.8 SE:
  - p50: true at most about 1.92 ft gives about 50 percent, and at most about 1.88 ft about 80 percent;
  - p90 at a development-like spread: at most about 4.83 and 4.76 ft;
  - p90 near the threshold, at the level-scaled SE: about 4.75 and 4.64 ft.
- Closer to the thresholds than that, a pass is unlikely, and "inconclusive" is the expected reading.

**Forecast, quoted rows only:**
- GSW development (in-sample court model): p50 1.580, p90 3.370, coverage 0.996 (D202).
- hou_cle_2016, a new arena with an accepted truth, quoted only as a forecast as the review read it from D202's
  record: p50 1.556, p90 3.400.
- The spent CLE arena (V3, a TNT broadcast), quoted as the review read it from reports/scorecard/cle_gsw_2016__v3.json
  and cle_nyk_2015__v3.json: about 2.2 ft and 5.5 ft, with cle_gsw coverage 39.7 percent.
- **Coverage can fail in a new arena.** CLE's 39.7 percent shows that gate v2's wide-frame choice and the court
  model's acceptance can fall below 0.50 there. v1's statement that coverage would fail only on a collapse was wrong.
- The forecast for an S1 arena is between HOU's rows (a pass) and CLE's (a fail at p50 and p90, a coverage fail). It
  is unknown which. The two national-broadcast arenas resemble HOU's and CLE's situations about equally.

**Naive comparator,** reported beside: each arena's rows against the GSW development rows (1.580 and 3.370 ft) and
HOU's quoted rows. The difference is the arena effect this set can show, at its window SE.

**What S1 can support (D172, D227 (4)):**
- per arena: pass, fail or inconclusive on accepted-truth frames of these broadcasts, within-game window intervals,
  Mac-only scoring;
- nothing about other nights in the same arena, and nothing about arenas not in the set;
- no game-bootstrap per arena (one or two games per arena);
- no "every arena" power, since arena-to-arena spread cannot be estimated from development (one arena with truth).

## 6. One-time mechanics

**The orchestrator** (a new tool under tools/, written and reviewed before sealing):
- staged and resumable: seal check, then T per game, then the futility gate, then builds per game, then scoring;
- a hashed checkpoint after each stage and game (the inputs' and outputs' SHA-256), so a resumed run proves it resumes
  the same state;
- until the end it prints only progress: stage names, game counts, pass or stop at each gate, elapsed lock time. No
  value is printed.
- score_once writes a "started" ledger entry before its scorer runs (tools/research_testset.py score_once). So the
  orchestrator calls it once, in the scoring stage, with experiment "level1_s1" and the new source key. A crash after
  "started" is a procedure failure under the rule below.

**Definitions:**
- **A number seen** is any scorer row (position, coverage, missed and so on) or any truth-acceptance value (A, B or C
  values, mapped seconds, mirror vote shares). The futility gate's pass or stop is printed; the values behind it are
  not, until the end.
- **A procedure failure** is a crash, an out-of-memory stop, a power or machine loss, or a lock timeout from a hung
  process. It is never a fit or acceptance outcome. A procedure failure is resumed from the last hashed checkpoint,
  unchanged.
- Nothing is tuned, retried with new settings or rescored after any number is seen. Later experiments may score S1
  again only with that reuse disclosed **[default, Lucien to confirm]**, and each such score is its own ledger entry
  under D85's once-per-experiment rule.

**The new sealed key:**
- testset.json gains "broadcast_cv_2015_16_level1", holding the manifest of section 7, its own pins and a pins_sha256.
- research_testset's file pins are wired to the PBP root (DEFAULT_PBP_ROOT, V3_RESEARCH_PBP), so the CV source needs
  its own data-root setting and pin check. That is a tools/ change, written with tests and reviewed before sealing.

**The rehearsal (approved by the lead, 5 to 8 lock hours, 0 units, overnight once the orchestrator exists):**
- The whole path runs on the development re-upload 5ehjglPdY2g (gsw_bkn_2015) under a development key, never the
  sealed one.
- It must reproduce D202's bkn rows within tolerances written now:
  - p50 within 0.10 ft of 1.593;
  - p90 within 0.25 ft of 3.430;
  - coverage at least 0.95;
  - truth acceptance A, B and C all passing.
  The re-upload may differ in encode and offset, which is why these are not exact.
- If it misses any, the orchestrator is diagnosed and fixed before sealing, and the miss is reported.

## 7. The manifest, hashed at sealing (what Lucien signs)

1. **The set:** S1's four games, plus any admitted by the identity pass, with each game's arena.
2. **Data:**
   - each video's SHA-256, format probed as 720p avc1;
   - the SportVU archive blob hashes (committed, rechecked) and the SportVU moments files' SHA-256;
   - the play-by-play files' SHA-256.
3. **Code and models:**
   - the scorer pin (tools.p8_pin) and r23's weights (R23_SHA);
   - the court weights and gate v2's head and coefficients;
   - the truth fit version (multipool v1) with its seeds and pools;
   - the layout list, order and selection rule (section 3);
   - the identity, mirror, offset and window rules;
   - P8_DEVICE_DETECTOR=cpu;
   - the library lock: Python, torch, ultralytics, OpenCV (cv2), ffmpeg, easyocr and its weights' hashes;
   - the machine and OS (macOS version);
   - the orchestrator's commit and the ledger name "level1_s1".
4. **The test:** section 4's outcome table, minimum truth share, futility gate and selection prints; section 5's power
   statement printed with the result.
5. **The one-time rule:** section 6.
6. **Published, whatever the outcome:**
   - the per-arena table and the D227 (4) wording;
   - the disclosures of section 8;
   - the caveats: the court model is in sample on GSW, truth goes through one build's H (D181), the frozen analytics
     were fitted on S1's SportVU, gate v2's leak is on spent games, and D129's set is reused for Level 1 with its
     Level 2 rows held back.

## 8. Exposures to disclose

From P8_step0.md:
- The 4 S1 videos were probed for metadata (yt-dlp -j) 45 times, 30 of those after the commit meant to skip them.
- 5 rejected videos whose matchups include a D85 test or spent game had frames OCR'd before rejection. Their identity
  is unsettled: MIN and MIA, HOU and LAC, GSW and LAL, GSW and CLE, SAC and LAL.
- In the 2025-26 work, a TOR home game and a LAL home game were OCR'd and downloaded whole (D143 to D145), and another
  possible LAL home game was OCR'd.

External training sets: gate v2's CLIP backbone, and the court and detector lineage's outside data. Whether any of it
holds S1's broadcasts cannot be checked, and that is stated.

The rehearsal and the identity pass add their own records, which are disclosed too.

## 9. Order and budget

1. **The identity pass:** its design first (P8_level1_identity.md), then the run under the lock after the lead reads
   it.
2. **The orchestrator and the sealed-key code,** with tests and review.
3. **The rehearsal on 5ehjglPdY2g:** 5 to 8 lock hours.
4. **Lucien signs the manifest, then sealing:** hashes only.
5. **Stage T on every game:** about 2 to 3 lock hours a game, from D197's 11.7 hours for 4 truth builds, at the upper
   end.
6. **If the futility gate passes:** r23 CPU builds (about 2.5 lock hours a game, D175) and scoring.

In all, about 20 to 34 lock hours plus stage T, 0 units. Each step stops at 1.5 times its estimate.

Step 5's gate retrain is not needed for S1, because gate v2's leak is on spent games and S1's video is unseen. If
Lucien wants it anyway, it is a training run under the full protocol before sealing. Step 7, cross-arena work, has no
development arena besides GSW (hou is reserved), so it is skipped and stated.
