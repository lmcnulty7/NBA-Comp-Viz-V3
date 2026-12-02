# P8 Level 1: what to seal and what to pre-register (DRAFT v4 for Lucien's sign-off, 2026-12-01; planning only)

Version 4 supersedes v3 (c90a89a2) after the third review: E (crash mechanics) is corrected, the rehearsal runs through
score_once, hou's rows are cited from the lead's reading, and section 10 holds the reviewer's final 9 questions. v3
followed the second review; v2 is 164d778e and v1 is 4934a890.
- Nothing here is sealed, hashed as a test set or scored; sealing and scoring are Lucien's decisions (D226).
- No compute ran for this page. No candidate test file was opened or hashed, and no hou_cle_2016 data was read.
- Facts come from named, committed records (names and metadata only for held-out and test games) and from the public
  pages cited in section 3.
- **[default, Lucien to confirm]** marks the lead's proposals.
- Section 10 collects every question for Lucien.

**Up front:**
- Level 1 as first written in TRACKING_LEVELS.md (every arena, game-bootstrap intervals, about 10 games in 5 or more
  arenas) is not met by anything that can be sealed now.
- S1 supports only D227 (4)'s narrowed claim: "on these broadcasts in these arenas, on accepted-truth frames", with
  within-game window intervals, Mac-only scoring.
- **Toronto is a TSN broadcast with no registered layout (section 3).** Unless the identity pass adds a TOR game whose
  feed fits a frozen layout, "Level 1 met on S1" is close to unreachable.
- The likely best outcome is per-arena rows for MIA and Staples under "Level 1 not shown on S1".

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
| **S1, the D85 broadcast test set:** 12.03.2015 OKC at MIA, 12.25.2015 NOP at MIA, 12.09.2015 SAS at TOR, 12.25.2015 LAC at LAL | MIA, MIA, TOR, Staples | not built | none built | fixed 2026-11-17 by a blind rule, unspent; P8's single held-out score (D129) | "no CV model, threshold or design choice has seen their video" (testset.json caveat); exposures in section 8 | testset.json broadcast_cv_2015_16; D85, D129, D227 |

- The 2015-12-05 "Set A" games are dropped as a candidate: none has a usable broadcast (P8_FEASIBILITY.md line 156).
- **S1's video files.** _p8-cvtest/video holds them, read with ls and stat only:

  | File | Bytes | Modified |
  |---|---|---|
  | 12.03.2015.OKC.at.MIA.mp4 | 1,622,879,205 | 2026-11-17 03:19 |
  | 12.09.2015.SAS.at.TOR.mp4 | 1,727,023,195 | 2026-11-17 03:21 |
  | 12.25.2015.LAC.at.LAL.mp4 | 1,290,058,537 | 2026-11-17 03:22 |
  | 12.25.2015.NOP.at.MIA.mp4 | 2,045,725,215 | 2026-11-17 03:24 |

  They are hashed only at sealing.

## 2. The set

- **S1 (recommended):** the four D85 games in three arenas, scored for Level 1 rows only (D227 (1)). Their Level 2
  rows are computed and held back (section 4, G).
- **Enlargement:** the identity pass (docs/research/P8_level1_identity.md v2). It could add at most 5 games, MIA +1,
  TOR +2 and Staples +2.
  - **Result (reports/research/p8_level1_identity.json, the run-2 record of 1b81bde9 with a note and reasons added at
    335305f3):** 1 of 25 admitted, 11.22.2015 TOR at LAC for Staples, and 24 rejected.
  - One of the 24 is a development re-upload that slipped the guard and was checked in run 2. It was rejected and could
    not be admitted, and the guard now refuses it.
  - The enlarged set is 5 games in 3 arenas: MIA 2, TOR 1, Staples 2. Toronto gains nothing.
  - **Why 1 of 25:** every video was read at 1 or more moments; 1 (BV1NMss6GEVy) at only 1 moment, so it could not have confirmed. 19 of the 24 rejected read frames that matched no meeting of the listed
    teams at any moment. That is Track A's pattern, where 51 of 57 rejections matched nothing. 3 matched one meeting at
    only 1 or 2 moments, and 2 matched different meetings at different moments (identity design, section 7). Whether
    these are other seasons, other games, S1 uploads or unreadable scorebugs is not separated.
  - Admitted games can live only in the new sealed key (section 6): tests/test_research_testset.py pins the original
    broadcast_cv_2015_16 key to exactly 4 games, and that test is not changed.
- **Not in any sealed set:** hou_cle_2016 (reserved, D203; its rows are quoted only as a forecast), the spent games
  (D71), and Set A.

## 3. Truth, the binding risk

**Layouts: exactly the 12 frozen ones [default, Lucien to confirm].**
- The layout finder is refused for S1: tools/p8_layout_find.py's cmd_find stops unless its validation passed (line
  293), and its validation failed (D153, 3 of 8). Hand layouts are barred (D128, D178).
- tools.p8_frozen.step_layout calls inject_layouts() (p8_frozen.py lines 131 to 141 and 355 to 356). That adds the P8
  registry's layouts: msg15_720 and csn_nw15_720 (hand-measured, barred by D178) and auto_okc_sac_2015 (a finder
  proposal, ruled out with the finder).
- So the S1 path must not call step_layout as it stands. The orchestrator runs the same frozen scoring over exactly
  clock_reader.LAYOUTS, in this order:
  - espn_saturday_480, espn_ecf_720, abc_finals16_720, tnt_playoffs16_720, espn_strip16_720, csn_ba16_720,
  - espn17_720, csn_ba15_720, espn13_720, espn_wed15_720, fso15_720 and fsse_csn15_720.
- A test fails if any other layout is tried, and the list actually tried is written into the run's record and the
  manifest.
- **Selection,** the frozen rule:
  - each layout's plausible share over the sampled pairs is computed;
  - the top 3 at a share of 0.25 or more are kept, in order of plausible share, with ties in LAYOUTS' order;
  - consistency is computed on those;
  - the highest consistency is chosen if it is 0.25 or more; otherwise none, and the game has no truth;
  - on a consistency tie, the earlier of the top 3 wins.

**Kill criteria (P8_truth_arenas.md section 8) in the sealed run.** Every kill reads "not measured", with no
diagnosis:
- before any job: the guard, refuse_cv_test or the registry status fails;
- after sync: under 1,500 s of running clock mapped;
- after direction: the frozen mirror vote does not resolve;
- during label: more than 10 percent of windows fail to build.

The 1.5 times lock rule stops that game, which then reads "not measured". It counts as a procedure failure only when
the process hangs (section 6).

**A zero-touch broadcaster forecast,** from public pages only, with no video touched (web searches of 2026-12-01):

| Game | Network | Source | Frozen layout that could match |
|---|---|---|---|
| 12.03.2015 OKC at MIA | TNT, national (first game of a doubleheader) | fansided.com/2015/12/03/thunder-heat-live-stream-time-tv-channel; news9.com game preview | tnt_playoffs16_720 (a 2016 playoff bug; the 2015 regular-season bug may differ) |
| 12.25.2015 NOP at MIA | ESPN, noon ET | si.com/nba/2015/12/23/nba-christmas-day-schedule-2015; espnpressroom.com/us/press-releases/2015/12/175388/ | espn_wed15_720, espn_strip16_720, espn17_720 |
| 12.25.2015 LAC at LAL | the Christmas night game of the ESPN and ABC slate; network not confirmed in the fetched text | as above; nesn.com Christmas 2015 TV guide | ESPN layouts, if ESPN |
| 12.09.2015 SAS at TOR | TSN, local Canadian | raptorsrepublic.com 2015-12-09 pre-game notes; Toronto Star preview (pressreader) | none registered: likely no truth |

- The uploads may carry another feed, and a matching network does not mean a matching bug year.
- The forecast is that MIA and Staples could pass and TOR likely will not. This is reasoning, not a result.

## 4. The procedure, the futility gate and the outcome table

**A. Stage T and check C.**
- Stage T runs on every game first:
  - identity;
  - the frozen layout check (exactly the 12);
  - sync with check B's mapped-seconds bar;
  - direction (the mirror vote);
  - the label builds (these run r23 on the CPU detector, D175, as the labeller);
  - the camera fit, multipool v1 (D199), pinned with its seeds and pools;
  - acceptance A (reprojection at most 10.0 px) and B (at least 1,000 accepted truth frames and 1,500 s mapped,
    complete fit), at the bars of tools/p8_truth_accept.py's BARS (line 35).
- Check C needs the r23 rebuild (p8_truth_accept.py lines 8 to 18: the offset stability between the label build and
  the r23 rebuild), so it cannot sit in stage T. It is judged after the builds, at the same BARS: median at most 0.54
  s, share at most 0.7945, on at least 0.8 of the windows.

**The futility gate (D227 (2)):** the r23 builds run only if at least 2 arenas have a game passing identity, layout,
sync with B, the mirror vote, the fit, A and B. Otherwise the outcome is "Level 1 not shown on S1", and no build runs.

**D178's semantics [default, Lucien to confirm]:**
- a game failing B (or anything before it) is unused, with no rows;
- a game failing A, or failing C after its build, is apart: its rows are computed and reported apart, and it feeds
  no verdict, coverage included;
- a game is in use only with A, B and C passing.

**C. Outcome cells, complete.**
- **Per criterion,** on the arena's in-use games' pooled windows:

  | Criterion | Pass | Fail | Inconclusive |
  |---|---|---|---|
  | position p50 (at most 2.0 ft) | upper end at or under 2.0 | lower end over 2.0 | otherwise |
  | position p90 (at most 5.0 ft) | upper end at or under 5.0 | lower end over 5.0 | otherwise |
  | coverage (at least 0.50) | lower end at or over 0.50 | upper end under 0.50 | otherwise |

- **Per arena:**
  - passes if all three pass, fails if any fails, and is otherwise inconclusive;
  - "not measured" if it has no in-use game, which covers no game through T, a game stopped during builds, and only
    apart games.
- **A game that fails on its own rows inside an arena whose pooled verdict passes:** the pooled verdict stands, as the
  registered rule. The game's rows are shown beside it, and the arena is marked "mixed" in the publication **[default,
  Lucien to confirm]**.
- **Overall:**
  - "Level 1 met on S1" only if every S1 arena is measured and passes;
  - otherwise "Level 1 not shown on S1", including when the gate passed but only one arena is left after C (that one
    arena is scored and shown);
  - with no build, "Level 1 not shown on S1" and no rows.
- **Minimum truth share per game:** check B's bar.
- **Bootstrap and coverage interval:**
  - the pinned scorer's window bootstrap is boot_n 1000, seed 0 (tools/p8_scorecard.py CONSTANTS), and it has no
    coverage interval;
  - the arena-pooled bootstrap (2,000 resamples over the pooled windows, seed 0, 95 percent percentile intervals) and
    the coverage interval (the same window resampling of accepted live-wide seconds over live-wide seconds) are new
    decision code;
  - that code is written with tests, reviewed, and pinned in the manifest (section 7). Per-game rows keep the
    scorer's own intervals.
- **Pooled game-bootstrap:** reported beside, never a verdict. With so few games it is close to their range (D200).

**G. Selection prints and Level 2 [Lucien chooses].**
- The truth share and the live-wide share are printed beside each arena against the development range.
- The missed rate and matched over in-frame expose Level 2 rows. The options are:
  - (i) print them beside the arenas, disclosed as a partial Level 2 release;
  - (ii) hold them back with the rest of Level 2.
- Either way, the held-back Level 2 rows go to a file whose SHA-256 is written in the ledger entry, never displayed
  until P8's end.
- The scorer pairs a box with a player only within 5 ft under H_truth (sportvu.bench.MATCH_FT), and position error is
  measured on those pairs only. So p90 is a matched-tail statistic. Under option (ii), the reader of p90 cannot see the
  share of players that were matched, which is why option (i) is offered.

## 5. Power, forecast and what S1 can support

**Noise (D202, P8_level2_map.md section 1, GSW development only):**
- The window SE for one game of about 75 windows is about 0.042 ft at p50 and 0.085 ft at p90. It scales by the square
  root of 75 over the window count.
- The p90 SE grows with p90's level; near 5 ft it would be about 0.13 ft.
- Power to pass is about 50 percent when the true value sits 1.96 SE inside the threshold, and about 80 percent at
  2.8 SE:
  - p50: about 1.92 and 1.88 ft;
  - p90 at a development-like spread: about 4.83 and 4.76 ft;
  - p90 near the threshold: about 4.75 and 4.64 ft.
- Closer than that, "inconclusive" is the expected reading.

**Forecast, quoted rows only:**
- GSW development: p50 1.580, p90 3.370, coverage 0.996 (D202).
- hou_cle_2016, quoted only as a forecast: p50 1.556 [1.500, 1.620], p90 3.400 [3.280, 3.525], coverage 0.9997
  [0.9993, 1.0000]. This is from reports/research/p8_rebaseline.json, per_game hou_cle_2016__current, read by the lead
  on 2026-12-01 (not opened by the author of this page).
- The spent CLE arena with r23 and r23_cam builds (STATE_AND_EXTENSIONS.md section 2.2 lines 88 to 97, and line 217):
  - cle_nyk 2.25 / 5.46 ft (r23) and 2.17 / 5.49 (r23_cam), a FSO local broadcast (fso15_720);
  - cle_gsw 2.22 / 5.50 and 2.26 / 5.45, a TNT broadcast, with coverage 39.7 percent (below 0.50 for every build).
  - These are not the V3 scorecard rows, which v2 wrongly cited.
- **Coverage can fail in a new arena**, as cle_gsw shows.
- The forecast for an S1 arena lies between HOU's rows (a pass) and CLE's (fails at p50 and p90, and coverage failing
  on one game). It is unknown which.

**Naive comparator,** reported beside: each arena's rows against GSW development (1.580 and 3.370 ft) and HOU's quoted
rows.

**What S1 can support (D172, D227 (4)):**
- per arena: pass, fail or inconclusive on accepted-truth frames of these broadcasts, within-game window intervals, Mac
  only;
- nothing about other nights or other arenas;
- no game-bootstrap per arena;
- no "every arena" power, since arena-to-arena spread is not estimable from one development arena.

## 6. One-time mechanics

**The orchestrator** (new code under tools/, written, tested and reviewed before sealing):
- staged and resumable: seal check, T per game, the futility gate, builds per game with check C, then scoring;
- a hashed checkpoint after each stage and game;
- it prints progress only (stage names, game counts, pass or stop at the gate, elapsed lock time) until the end;
- **The whole orchestrator runs inside score_once.** Stage T and the builds read S1's video, and the door to that
  video may be opened only in tools/p8_fetch.py or inside the scorer function a module passes to score_once
  (tests/test_research_testset.py, CV_DOORS and the AST rule). So the orchestrator is that scorer function: stage T,
  the futility gate, the builds, check C and the scoring all run inside one score_once call.
- score_once writes its "started" ledger entry before the scorer runs, so "started" is written before stage T.
- The new sealed key's data root and pin check are a tools/ change with tests; files_sha256 stays wired to the PBP root
  for that source.

**Definitions:**
- **A number seen:** any scorer row or any truth-acceptance value (A, B or C values, mapped seconds, mirror vote
  shares). The gate's pass or stop is printed; its values are not, until the end.
- **A procedure failure:** a crash, an out-of-memory stop, a power or machine loss, or a hung process. It is never a fit,
  acceptance or kill outcome.

**E. A crash anywhere in the run [Lucien chooses].**
- "started" is written before stage T, and a "started" entry blocks any second score_once call (a test asserts it; no
  test is weakened). So **a crash at any point in the 20 to 77 lock hours** uses up the test: in stage T, in a build or
  in scoring.
- This Mac has crashed under load before, and the lock exists for that reason.
- The options are:
  - (i) **resume_once,** a new reviewed door function. It continues a "started" entry, across every stage (T, the
    gate, builds, C and scoring), only when the orchestrator's hashed checkpoint chain matches the sealed manifest
    and no output has been released. It comes with new tests, and the old tests stay unchanged.
  - (ii) **Accept that a crash anywhere in the run loses the test.** That is the current rule.
- v3 said that crashes before scoring could resume. That was wrong: under the door rule there is no "before scoring"
  outside score_once.

**Later use:** later experiments may score S1 again only with that reuse disclosed **[default, Lucien to confirm]**,
each as its own ledger entry under D85's once-per-experiment rule.

**F. The rehearsal (approved by the lead: 5 to 8 lock hours, 0 units)** runs through score_once itself, with a temporary
test set and ledger (score_once's testset_path and ledger_path arguments). It names the development re-upload as its
one game, so it exercises the door, the "started" entry and, if Lucien chooses (i), resume_once (by a planned
interruption and resume). No real test set or ledger is touched.
1. **Exact replay first:** the orchestrator's scoring and aggregation on gsw_bkn_2015's stored D202 artifacts must
   reproduce D202's rows bit for bit. Any difference stops the rehearsal for a fix.
2. **Pooling and coverage interval:** the new arena-pooled bootstrap and coverage interval run on bkn and cha's stored
   artifacts as a two-game "arena", checked against hand-computable tests.
3. **The whole path on 5ehjglPdY2g** (the re-upload of gsw_bkn_2015), under a development key, with tolerances written
   now:
   - p50 within 0.10 ft of 1.593;
   - p90 within 0.25 ft of 3.430;
   - coverage at least 0.95;
   - A, B and C passing.
   The record also says which layout the 12-layout check picks against the registered csn_ba16_720.
4. **If anything fails** (C included), it is diagnosed only. The bars never change.

## 7. The manifest, hashed at sealing (what Lucien signs)

1. **The set:** S1's four games plus any admitted by the identity pass, with arenas. The pass's committed candidate
   list and record (their hashes) go in too.
2. **Data:**
   - each video's SHA-256, format probed;
   - the SportVU archive blob hashes (rechecked) and the moments files' SHA-256;
   - the play-by-play files' SHA-256.
3. **Code, models and constants:**
   - the scorer pin (tools.p8_pin);
   - r23's weights (R23_SHA), the court weights, gate v2's head and coefficients;
   - models/thresholds.json;
   - the truth fit (multipool v1, seeds, pools);
   - the 12 layouts in order with the selection rule, and the test that no other is tried;
   - the identity, mirror, offset and window rules;
   - D178's BARS (p8_truth_accept.py line 35);
   - the arena-pooled bootstrap and coverage-interval code with its constants;
   - P8_DEVICE_DETECTOR=cpu;
   - the library lock: Python, torch, ultralytics, OpenCV, ffmpeg, easyocr and its weights;
   - the machine and macOS version;
   - the orchestrator's commit and the ledger name "level1_s1";
   - a full-repository clean-tree check at sealing and at each stage.
4. **The test:** section 4's outcome cells and gate, and section 5's power statement printed with the result.
5. **The one-time rule:** section 6 with Lucien's choice in E.
6. **Held back:** the Level 2 file's SHA-256, written in the ledger.
7. **Published, whatever the outcome:**
   - the per-arena table in D227 (4)'s wording;
   - the disclosures of section 8;
   - the caveats: the court model is in sample on GSW, truth goes through one build's H (D181), the analytics were
     fitted on S1's SportVU, gate v2's leak is on spent games, and D129's set is reused with Level 2 held back.

## 8. Exposures to disclose

From P8_step0.md:
- S1's 4 videos were probed for metadata 45 times, 30 of those after the commit meant to skip them.
- 5 rejected videos whose matchups include a D85 test or spent game had frames OCR'd. Their identity is unsettled: MIN
  and MIA, HOU and LAC, GSW and LAL, GSW and CLE, SAC and LAL.
- In the 2025-26 work, a TOR home game and a LAL home game were OCR'd and downloaded whole (D143 to D145), and another
  possible LAL home game was OCR'd.

Also:
- The identity pass's videos (its committed list), all read past metadata.
- External training data (gate v2's CLIP backbone, the court and detector lineage) cannot be checked for S1's
  broadcasts, and that is stated.
- Sealing (2026-12-02): the admitted game's video (11.22.2015 TOR at LAC, 5m_ztq_lhHI) was downloaded at sealing on
  2026-12-02, and the identity tie decoded its frames within 2 s of the identity pass's own three moments (2056 s,
  4113 s and 6170 s), comparing them with the stored sections (section 12). S1's videos and the admitted video were
  hashed and probed for format only.

## 9. Budget, per stage

Per game, from P8_truth_arenas.md section 6's table for new-arena games (lines 171 to 178):
- **stage T:** truth 2.9 to 5.2 lock hours (sync 0.5 to 1.5 h, direction about 0.4 to 0.5 h, label builds 1.8 to
  3.1 h, fit 0.15 h);
- **builds:** the r23 rebuild and scores, 2.0 to 3.3 lock hours.

These are not double counted. For S1's 4 games that is about 20 to 34 lock hours; with up to 9 games, about 44 to 77.
Each stage stops at 1.5 times its estimate.

Before that:
- the identity pass, 96 to 192 lock minutes;
- the orchestrator and decision code with tests and review;
- the rehearsal, 5 to 8 lock hours.

0 units throughout (D179: scoring is on the Mac). Step 5's gate retrain is not needed for S1, since its leak is on spent
games. Step 7 is skipped, since there is no development arena besides GSW (hou is reserved).

**Beside the cost (K):** Toronto's broadcast is TSN, with no registered layout. Unless the identity pass admits a TOR
game whose feed matches a frozen layout, "Level 1 met on S1" is close to unreachable. The most likely best result is
per-arena rows for MIA and Staples under "Level 1 not shown on S1". Lucien may judge the 20 to 77 hours against that.

## 10. Questions for Lucien at signing (the reviewer's final 9)

1. **The set:** S1 plus the identity pass's admitted games (at most 9 games), in a new sealed key.
2. **Layouts:** exactly the 12 frozen clock_reader layouts, with the registry's hand-measured layouts and the finder's
   proposal excluded [default].
3. **D178's semantics and "mixed" arenas:** a B fail means unused; an A or C fail means apart, outside every verdict
   and coverage; a game failing inside a passing arena leaves the pooled verdict standing and marks the arena "mixed"
   [default].
4. **Level 2 exposure (G):** (i) print the missed rate and matched over in-frame beside the arenas, or (ii) hold them
   back. The Level 2 file is hashed into the ledger either way.
5. **A crash anywhere in the run (E):** (i) a reviewed resume_once covering every stage, or (ii) the test is lost.
6. **S1's play-by-play: resolved.** The identity pass reads no S1 game's play-by-play: S1 games are left out of its
   meetings (36085ede), by the lead's decision.
7. **Later reuse of S1:** only with disclosure, each its own ledger entry [default].
8. **The budget:** about 20 to 34 lock hours for S1, or up to about 77 with the enlargement, against section 9's
   forecast that Toronto likely gives no truth.
9. **The manifest** of section 7, including the new decision code, signed as hashed at sealing.

## 11. v4.1 (2026-12-01): D230 and the build's mechanics

Dated note after the build's review (tools/p8_level1_orch.py, the review fixes on r-p8-l1orch). Sections 1 to 10 stand
as signed (D229). This note records Lucien's rulings and the review fixes that change how the run works. No
threshold, bar, interval rule or outcome cell changes.

**D230, Lucien's rulings.**
- X1 (a): a game whose stage raises the same non-kill error twice reads "not measured: error". The traceback goes to
  the sealed log only, the run continues, and the reading is disclosed with the result. A kill (section 3), a cap, a
  tree, seal, pin or file check, an out-of-memory stop or an interrupt is not such an error.
- X2 (a): stage T runs the identity pass's frozen rule for S1's four games, inside score_once: 3 moments, exactly one
  meeting (tools.p8_identity, with tools.p8_level1_identity's meetings plus the game itself), on the pinned local
  video. A fail reads unused. 11.22.2015 TOR at LAC uses its identity record, pinned by its sha256 in the key.
- The rulings are fixed in the code and recorded in the manifest. The seal check refuses a manifest that records
  other rulings.

**Preflight before score_once.** Every precondition runs before the "started" entry exists, so a failure there uses
up nothing. That covers the environment, the interpreter and its imports, the workspace outside the repository and
DATA_ROOT, the 12 layouts, the workspace paths, the CV guard on the tags, the process lock and the full seal check.
Refusals also include a key that any ledger entry already carries. Inside score_once, the scorer's first act is the
chain's genesis record.

**The seal check on every start.** It runs again at every start, fresh or resumed, and is never skipped by a
checkpoint; a failure is never checkpointed. It checks that:
- the manifest's sha256 is the key's, and its ledger name is level1_s1;
- HEAD descends from the manifest's commit;
- every tracked file hashes as pinned, except the test set, the ledger, the manifest, docs/ and PLAN.md (so the frozen
  registries are covered);
- the run is in a dedicated worktree (below);
- the models, constants, libraries, machine and play-by-play match;
- each game's SportVU archive has the git blob the manifest records.

**A dedicated worktree.** The lead adds D lines to PLAN.md and merges other branches during a run of 25 to 42 lock
hours, so the sealed run never runs from the main checkout. The run and its ledger write live in a worktree of their
own under nba-v3-worktrees. That worktree is on a detached HEAD at the manifest's commit, or at a descendant whose
changes from it are all in the allowlist. Preflight and the seal check at every start refuse anything else. The
ledger entry and the run's committed records are merged into v4-research after the release.

**min_arenas in the key.** The futility gate's arena count is pinned in the key and sealed by key_sha256. The
committed key must hold 2 (D227 (2)), and any other value is refused when the test set is loaded. Only a temporary
key whose every identity is set by hand for the rehearsal may hold 1, and the rehearsal's summary prints it.

**The release in the ledger.** Every chain record's count and head go into the ledger entry. Before anything is
printed, the release (the result's and the Level 2 file's sha256, the chain head) is written into the chain and into
the ledger entry. resume_once refuses an entry that records a release, and a chain shorter than the recorded count or
with another head at it. A torn last chain line (a write cut by a crash) ends the chain.

**Neutral tags.** The key's tags have the form lv1t1, lv1t2 and so on. Neither a tag nor a window clip named after it
is flagged by the CV guard, so the build child's own guard passes with no lift. The guard lift applies only when
score_once or resume_once runs on the committed test set and ledger, and only for the key's own games, videos and
tags. A temporary key (the rehearsal's) registers its games but lifts nothing, and may not name any CV test item.

**Development range values.** The truth share and the live-wide share are printed beside each arena against the
development range. No committed record other than p8_rebaseline.json holds those shares for D202's current truths, and
that file holds hou_cle_2016's rows, so it is not read. Instead, the rehearsal's exact replay (section 6 F (1)) of
gsw_bkn_2015 and gsw_cha_2016 records each game's shares from D202's stored artifacts. Those records are committed as
reports/research/p8_level1_rehearsal_replay_gsw_bkn_2015.json and ..._gsw_cha_2016.json, and the range is
[min, max] over the two. It exists only after both replays pass, and the manifest and the seal check require it.

**Other mechanics fixed by the review.**
- Caps count from each stage's dated start record, across a resume. A stage whose steps all finished keeps its
  outcome. Caps and kills read "not measured"; a B fail or an identity fail reads unused.
- The checkpoints of T and the builds hash the files later stages read, rechecked before those stages.
- The split runs in a scratch folder and is renamed into place.
- Resident memory is logged at every stage and section, with a procedure stop above 12 GB.
- A process lock refuses a resume while the original process lives.
- A game's own cells use the pinned scorer's window bootstrap (1,000 resamples, seed 0), as section 4 C says. Arena
  cells use the pooled bootstrap (2,000, seed 0). Every cell compares unrounded interval ends with the bars, and
  rounding is for display only.
- Disclosed with the result: the 10 percent label kill is effectively 0 percent, because the frozen fit needs every
  synced section labelled. A section still failing after its retries leaves the game without a complete fit (check B).

**Second review of the build (2026-12-01).** Changes from the re-review of f9e86459. The lead decided the lines
marked "the lead's decision".
- 2026-12-01, the lead's decision: an environment error (OSError, which includes a missing file and a full disk) is a
  procedure stop, like the file checks D230 already excludes. The entry stays "started" and resume_once continues; no
  game is spent on it.
- 2026-12-01, the lead's decision: the run never reads the Drive mount. At sealing, the contract manifest and the
  play-by-play of every game and every identity candidate are copied into the sealed root (contract/). They are pinned
  in the key and the manifest, and DATA_ROOT points at the copies during the run. A file under the real DATA_ROOT
  opened inside the scorer is a procedure stop.
- 2026-12-01, the lead's decision: when files a later stage reads no longer hash as at their checkpoint on a resume, the
  default is a recorded, reviewed redo of that game's stage. No number has been shown at that point. The files move to
  failed/, a "redo" record goes into the chain, and the stage runs again. A second change of the same stage, or a redo
  that reads another outcome, stops for review.
- The started ledger entry holds the key's key_sha256 and pins_sha256, and resume_once refuses another key. The seal
  check requires the key's games, arenas and video, moments and play-by-play pins to equal the manifest's. The
  committed key's identities are d85_selection for S1's four games and record for 11.22.2015 TOR at LAC. Identity set
  by hand is refused on any game of the committed key.
- Caps count active lock seconds only. Elapsed time is recorded at every step and section boundary and summed across a
  resume, so a crash's downtime never counts; scoring adds the builds' active seconds the same way.
- One sealed root and one workspace. The committed key runs only on level1_root() and its default workspace. A
  machine-wide marker under the sealed root, outside git, is written at "started". A fresh run refuses while it or a
  chain exists.
- Rehearsal step F (0), before F (3): the frozen identity rule on the gsw_bkn_2015 re-upload (5ehjglPdY2g) and on one
  other Track A confirmed development upload, each against its true game's candidates. Both must confirm, judged in
  code (reports/research/p8_level1_rehearsal_identity.json). The rehearsal run refuses until it passes. The identity
  rule's frames are built in a scratch folder and renamed whole.
- The run lock records the boot time and the process's start time, so a lock left by a crash or a reboot reads dead.
- Writes use F_FULLFSYNC on macOS (the chain, the records and the ledger). The ledger's checkpoint count is written
  only after the chain record is durable.
- A guard or registry refusal inside a step is a procedure stop, never an X1 error. X1 counts as "the same error" a
  repeat of the exception type and message; two different errors get a third attempt, and then X1 applies.
- A started entry whose chain holds the release, but whose ledger entry is unfinished (a crash in between), is
  finished from the pinned result file when its sha256 is the released one (research_testset.finish_released). It is
  never rescored.
- HEAD is rechecked at every stage, with the clean tree.

**Runbook for the run.** Automatic macOS, Homebrew and pip updates are off for the whole run. The run uses the frozen
CV interpreter and its pinned libraries only, and the seal check compares the libraries at every start. Preflight
warns when macOS automatic updates are on.

**Third review of the build (2026-12-01).** Changes from the third review of 7fd08376. The lead decided the lines
marked "the lead's decision".
- 2026-12-01, the lead's decision, reversing the second review's redo line: there is no redo. Before a stage's
  checkpoint hashes its files, each hashed file is made durable (F_FULLFSYNC on the file, then on its folder). That
  covers the frozen artifacts: section time maps, the layout, split and mirror records, the label builds' clips,
  sidecars, time maps and device records, the multipool seed runs and record, the truth and its labels, and the step
  done markers; after the builds, the r23 builds, the check C record and the acceptance. A later mismatch then means
  a recorded file changed after its checkpoint: corruption, tampering, or a later step rewriting it (corrected in the
  fourth review below). It writes a "corrupt" record, and every resume refuses that chain. **Disclosed: this
  is a known way to lose the test.** Why: the redo let a changed outcome through under the old gate, carried the old
  cap time, and its review would have meant reading stage T values before the release.
- 2026-12-01, the lead's decision: OSError is split in two.
  - ENOSPC, EIO, ENXIO, a missing executable and any path under the real DATA_ROOT are procedure stops (resume after a
    fix).
  - Every other OSError is recorded in the chain with its step, type, errno and message. When the same one recurs at
    the same step, across resumes included, X1 (a) applies and the game reads "not measured: error". **Disclosed with
    the result.**
- A second fresh run is refused three ways:
  - The committed run refuses while the sealed root's environment variable is set.
  - Its started marker sits at one fixed machine-wide path (_p8-level1-started.json in the
    nba-v3-worktrees folder, outside git), written right after the genesis record so a failed write is resumable. A fresh committed run
    refuses while the marker exists.
  - The seal check refuses a pinned file that is a link or resolves outside the sealed root. It also compares the
    sha256 of the resolved sealed root path with the manifest's.
- The reserved game is refused by the identity candidates and by rehearsal F (0).
- The seal check requires identity candidates for every d85_selection game. For the committed run, it also requires
  the committed F (0) and F (3) rehearsal records, each with passes true (F (3): the rehearsal run's own verdict,
  written by `rehearsal-record`).
- finish_released requires the ledger's chain head to be the released record or the record just before it.
- A layout outside the 12 is a procedure stop (a guard marker), not an X1 error.
- The identity rule's moment folder is synced after its rename.

**Fourth review of the build (2026-12-01).** Changes from the fourth review of 84d03726. The lead decided the line
marked "the lead's decision".
- Blocker fixed: stage T's done markers are its own steps' only (split, sync, direction, mirror, label), named exactly
  as tools.p8_frozen.done_path names them, with an exact tag boundary (lv1t1 never takes lv1t10's files). The rebuild
  and score markers written later are no longer part of T's files.
  - The file check compares only the files recorded at the checkpoint: each must still exist and hash the same. A
    file created later is never evidence.
  - An integration test drives RealPipeline's file bookkeeping through stage T, the builds and scoring on a scratch
    workspace, with p8_frozen's real names and no model or video. A real run is not flagged.
  - Wording corrected: a mismatch means a recorded file changed after its durable checkpoint, through corruption,
    tampering, or a later step rewriting it. No frozen step is known to rewrite one; the rehearsal's whole path
    (F (3)) runs the real steps and would show it. A mismatch still refuses every resume, as disclosed above.
- 2026-12-01, the lead's decision, replacing the third review's in-process count:
  - An OSError is never X1 within one process. A second OSError in the same process (the same signature or another),
    or a step ending on one, is a procedure stop, so a resume clears process state (open files, memory). (Fifth review,
    2026-12-01: the earlier text covered only the same signature.)
  - X1 (a) applies only when the same signature recurs at the same step in a later process, with no successful
    completion of that step in between. A successful step writes an "ok" record, which resets the count.
  - The procedure list gains EMFILE, ENFILE, ENOMEM, EAGAIN, ETIMEDOUT and EBUSY.
  - A missing program is one that subprocess failed to start and shutil.which cannot find.
- The F (3) record is tied to its run and its code. `rehearsal-record` checks the result's sha256 against the
  rehearsal chain's released record and its ledger release, and stores the rehearsal manifest's built_at_commit.
- The F (0) record stores the commit it ran at, on a clean tree.
- For the committed run, the seal check requires each record's commit to be an ancestor of the sealed manifest's
  commit, with every change between them a rehearsal record or an allowlisted path.
- A resume writes the machine-wide started marker when it is absent.

**Sealing runbook (fourth review).**
- Under the sealed root, sportvu/ (the archives and the moments parsed from them) and contract/ (the contract
  manifest and play-by-play copies, by `tools.p8_level1_manifest stage-contract`) are created as regular files, never
  links.
- The admitted game's video (11.22.2015 TOR at LAC) is copied into video/, not linked.
- The seal check refuses any pinned file that is a link or resolves outside the root.

**After the rehearsal (2026-12-02).**
- 2026-12-02, the lead's decision, chosen over a code change that would need a new F (3): the 12 GB stop reads the
  orchestrator's own RSS only, not its build children. The rehearsal measured about 1.4 GB as the largest single
  process, with the builds running one at a time. During the sealed run, a read-only logger outside the run samples the
  whole process tree's RSS and never stops the run.
- 2026-12-02: the label builds measured 0.546 s per processed frame, against the design's 0.44. This game's stage T took
  4.91 of its 7.8 cap hours, so a sealed game with about 140 or more label windows could reach the T cap and read "not
  measured". The cap is unchanged.
- 2026-12-02, sealing runbook: each sealed game's moments are parsed from its archive at sealing, as
  tools.p8_frozen.step_moments does (sportvu.fetch.parse), never copied from another workspace. (The rehearsal copied
  bkn's moments from the reference workspace; they equal a fresh parse of its archive.)

## 12. Sealing record (2026-12-02, PLAN.md D232)

Sealed on branch r-p8-l1sealed at v4-research 54f125f2. Every heavy step ran under the lock with neutral job names
("p8 l1 seal fetch", "p8 l1 seal identity tie", "p8 l1 seal build"). No S1 video, play-by-play or SportVU content was
viewed or printed; hashing, copying and parsing were the only touches.

**The sealed root.**
- Videos: S1's four (downloaded earlier by tools/p8_fetch.py), all h264 1280x720 at 30000/1001, plus the admitted
  game's whole video (5m_ztq_lhHI), downloaded once with the frozen yt-dlp and the avc1 format, through a .part file
  and a rename. The admitted video is a regular file: sha256 774050b5d7f4d93f853bb18f95094542600cf27a8ecc59a3e1a047663bf84afe,
  h264 1280x720 at 60000/1001, 493,146 frames, 8,227.354 s. The frozen builds keep 10 Hz at any frame rate
  (harvest_driver.build_stride); the rehearsal's video was 60000/1001 too.
- Archives: the five games' SportVU archives, downloaded from the public archive (sportvu.fetch.RAW_BASE). The four S1
  archives equal their committed archive_git_blob_sha1 pins. The admitted game's archive is pinned as downloaded
  (git blob 97395da1b014a4bb6379b378109b639a811c2e39); its name is 11.22.2015.TOR.at.LAC.7z and its gameid field
  0021500196.
- Moments: parsed from each game's archive with sportvu.fetch.parse and written as json.dumps(parsed), as
  step_moments does; none copied.
- Contract copies (stage-contract): the contract manifest and the play-by-play of the five games. The identity
  candidates of S1's four games are the games themselves (no other meeting of their teams passes the meetings rule).
- Archive check (2026-12-02): a read-only GitHub contents-API lookup, without downloading the file, gives the admitted
  archive's blob sha at the archive repository's commit f7d4cf2c as 97395da1b014a4bb6379b378109b639a811c2e39, equal to
  the downloaded archive's git blob.
- No game is in sportvu/splits.json's held-out lists. No pinned file is a link or lies outside the root.

**Identity tie (the lead's decision: accepted).** The identity pass's three stored 8-second sections of 5m_ztq_lhHI
against the full download, at the same moments. For section frames 0, 120, 240, 360 and 479: the best grayscale match
within 2 s of the expected time, then the full-resolution comparison. No hash is equal, because the sections were
re-encoded at the cut (--force-keyframes-at-cuts).

| Section (start s) | Frame 0 | Frame 120 | Frame 240 | Frame 360 | Frame 479 |
|---|---|---|---|---|---|
| s002056 (2056) | offset 0, MAD 2.64 | 0, 2.51 | 0, 2.66 | 0, 2.52 | 0, 3.25 |
| s004113 (4113) | offset -47, MAD 105.76 | 0, 2.51 | 0, 2.47 | 0, 2.60 | 0, 2.61 |
| s006170 (6170) | offset +107, MAD 38.76 | 0, 1.86 | 0, 2.19 | 0, 1.75 | 0, 0.66 |

(MAD: mean absolute pixel difference; offsets in frames from the expected position.) 13 of 15 frames match at offset
0 with MAD 0.66 to 3.25, re-encode noise. The two misses are the forced-keyframe first frames of two sections. The
reading that this is a cut-edge effect is **not proven**: s002056's first frame, also a forced-keyframe cut, matched at
offset 0. Frames 120 to 479 match in all three sections, so the full file is the video the identity pass read. This
acceptance reading was made after the measurement. The per-frame rows are in
docs/research/p8_level1_identity_tie.json, and a copy of the script that ran is
docs/research/p8_level1_identity_tie.py.txt.

**The key and the manifest.**
- The committed key broadcast_cv_2015_16_level1: tags lv1t1 to lv1t5 in sorted game-id order; video ids from the
  broadcast key and 5m_ztq_lhHI; identity d85_selection for S1's four and record (with the identity record's sha256)
  for the admitted game; home from each game id (MIA, MIA, TOR, LAL, LAC; home touches only step_fit's paint check,
  off for these homes, and one informational field); arena_homes the broadcast key's; min_arenas 2.
  key_sha256 9d62cc478aa87e639f527b5adf9aa74be577eda1907b728d5a8f394f692f575c, pins_sha256
  0c8982883f06590fdaa42414fcf12bab3b1fefd6385ce552098dd21292a9c645, 21 pinned files.
- The manifest reports/research/p8_level1_manifest.json, built with data by the frozen CV python at 54f125f2
  (built_at_commit): sha256 a1caf30972849b86860dd27e030f9d4fc00f296ecd7c3acb4a738044e4da4ff5.

**Disclosures added after the sealing review (2026-12-02).**
- Three failing fast tests. The sealed tree (f8f3546a) knowingly carries three tests that fail once the key is
  committed: tests/test_research_testset.py test_the_cv_test_games_are_in_no_other_source (a held-out guard: it
  requires the CV test games to appear in no other source, and the Level 1 key names S1's four),
  tests/test_p8_level1_orch.py test_the_original_key_stays_at_4_games_and_has_no_level1_source_yet (written before
  sealing: it requires the committed test set to hold no Level 1 source), and test_the_key_builder_seals_games_tags_meta_and_pins
  (its temporary test set copies the committed file, which now holds the key, so adding a key there is refused). tests/
  is not allowlisted, and changing a guard test needs Lucien's ruling (D229 (3)); the fix lands on v4-research outside
  the run worktree. The run code does not depend on them: no module under tools/ or export/ imports tests/, and the run
  executes no test.
- Identity candidates. All five candidate sets are single: S1's four at sealing (the meetings rule leaves only the game
  itself), and the admitted game's check in the identity pass (one meeting). The frozen rule therefore checks agreement
  with the named game only. A wrong video would be caught only if its scores and clocks failed to match the named
  game's play-by-play at the 3 moments, a false-match rate never measured. The only indirect evidence is the identity
  pass's 19 of 24 rejections whose frames hit no meeting at any moment.
- What the key does not say about the admitted game (the key is not edited). 11.22.2015 TOR at LAC is a SportVU
  contract game with status ok and not held out, so it is an analytics training game: the caveat "the analytics were
  fitted on these games' SportVU" applies to it as to S1. Its video, 5m_ztq_lhHI, came from the identity pass
  (docs/research/P8_level1_identity.md, D228), not from D85's channel selection.
