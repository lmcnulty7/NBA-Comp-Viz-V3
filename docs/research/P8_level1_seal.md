# P8 Level 1: what to seal and what to pre-register (DRAFT for Lucien's sign-off, 2026-12-01; planning only)

Status: a draft under D226. Nothing here is sealed, hashed as a test set or scored; sealing and scoring are Lucien's
decisions. No compute ran for this page. No candidate test file was opened or hashed, and no hou_cle_2016 data was
read. Every fact below is quoted from a named, committed record: names and metadata only for held-out and test
games.

## 1. Inventory: games with SportVU and a broadcast

| Game | Arena | Labelled frames | Truth status | Role and spend | Seen by a tuning or decision step? | Source |
|---|---|---|---|---|---|---|
| gsw_cha_2016 (01.04.2016 CHA at GSW) | GSW | 2,923 | decided truth, multipool v1, "use" | development | yes: r23 and the court model are in sample on the R1.3 games (D98), every P8 arm | splits.json; D199, D202 |
| gsw_bkn_2015 (11.14.2015 BKN at GSW) | GSW | 2,954 | decided truth, "use" | development | yes, as above | splits.json; D199, D202 |
| gsw_sac_2015 (12.28.2015 SAC at GSW) | GSW | 2,818 | apart: check C fails | development, apart | yes (E1 folds, D171) | splits.json; D197, D201 |
| gsw_ind_2016 (01.22.2016 IND at GSW) | GSW | 2,811 | apart since D98; CPU rebuild deferred | development, apart | yes (in sample for r23, D98) | splits.json; D98, D200 |
| nyk_bos_2016 (01.12.2016 BOS at NYK) | NYK | none | no camera truth (layout finder failed; hand layouts barred) | development video | layout finder and identity check | P8_step0.md; D178 |
| por_okc_2016 (01.10.2016 OKC at POR) | POR | none | no camera truth (same) | development video | as above | P8_step0.md; D178 |
| okc_sac_2015 (12.06.2015 SAC at OKC) | OKC | none | closed: mirror vote ambiguous | development video | truth attempts D178 to D191 | D191 |
| nop_gsw_2015 (10.31.2015 GSW at NOP) | NOP | none | dropped: no layout passes the frozen check | development video | layout finder | D152, D153 |
| hou_cle_2016 (01.15.2016 CLE at HOU) | HOU | not read here | fixed CPU truth accepted ("use", D199) | training class; called unspent for arm tests | yes: scored in E1's and E1R's gates (D171, D182) and as D202's apart row; never a training input on record | P8_step0.md; D146, D153, D171, D182, D199, D202 |
| gsw_phx_2016 (12.16.2015 PHX at GSW) | GSW | 1,447 | V3 scorecard truth | held-out game, **spent** (D71) | scored (1.92 / 4.98 ft); 294 of its frames are in gate v2's training set | splits.json; TRACKING_LEVELS.md; STATE_AND_EXTENSIONS.md |
| cle_gsw_2016, cle_nyk_2015, gsw_cle_xmas16 | CLE | not listed | V3 truth | held-out arena, **spent** (D71) | scored; gsw_cle_xmas16 has 289 frames in gate v2's training set | splits.json; STATE_AND_EXTENSIONS.md |
| gsw_nyk_curry54 (2013 GSW at NYK) | NYK | not listed | V3 truth | held-out era, **spent** (D71) | scored; 299 frames in gate v2's training set | splits.json; STATE_AND_EXTENSIONS.md |
| 12.03.2015 OKC at MIA; 12.25.2015 NOP at MIA | MIA | not built | none built | **D85 broadcast test set**, fixed 2026-11-17, unspent | no: "no CV model, threshold or design choice has seen their video" | testset.json broadcast_cv_2015_16; D85, D129 |
| 12.09.2015 SAS at TOR | TOR | not built | none built | D85 test set, unspent | no (as above) | as above |
| 12.25.2015 LAC at LAL | Staples Center | not built | none built | D85 test set, unspent | no (as above) | as above |

- Step 4's search (P8_step0.md) confirmed 10 full broadcasts at 720p: 9 games, gsw_bkn_2015 twice. 7 are the
  development videos above, plus nop_gsw_2015 and hou_cle_2016. Its Track A verdict was no-go: 2 new games, not a pool.
- The D85 set is already fixed by a rule that reads no result. Its video ids and SportVU archive hashes are committed
  in reports/research/testset.json, and its homes are guarded in code (refuse_cv_test).
- D129 named it P8's single held-out score.
- The record carries one caveat: the frozen analytics models were fitted on these games' SportVU. That does not touch
  the Level 1 rows, which are tracking rows.
- testset.json also holds an untouched SportVU set of ten 12.05.2015 games for the analytics lanes. Their broadcasts
  were never searched (those archives were left out of the manifest search). Using them here would spend another
  source's test set, and is listed in section 2 only as a question for Lucien.

## 2. What a sealed set could be

| Set | Games / arenas | For | Against |
|---|---|---|---|
| **S1 (recommended): the D85 set as fixed** | 4 / 3 (MIA 2, TOR 1, Staples 1) | already fixed by a blind rule; no CV step has seen the video; hashes partly committed | few arenas; one game in two arenas; truth not built, and it may fail (below) |
| S2: S1 plus hou_cle_2016 | 5 / 4 | adds HOU, whose truth exists and is accepted | hou was scored in gates that decided arms (D171, D182) and as D202's apart row: seen, not sealed. Report it beside, never inside, the sealed claim |
| S3: S1 plus searched 12.05.2015 games | up to 14 / up to 12 | more arenas | needs a new search, and spends the analytics test set; Lucien's call; no broadcast is known to exist |
| (none of the spent games) | | | barred by D71 |

The largest risk to S1 is truth, not the score:
- Camera truth needs a scorebug layout that passes the frozen automatic check.
- Hand layouts are barred (D128, D178), and the layout finder met its bar on 3 of 8 development videos (D153).
- No layout is registered for these broadcasts.
- So some S1 games may yield no truth.
- The rule (section 5) must say in advance what happens then: that game gives no position rows, and its arena reads
  "not measured", never "pass".

## 3. The test and what S1 can support

The test is TRACKING_LEVELS Level 1 step 6:
- position error at most 2.0 ft at the median and 5.0 ft at the 90th percentile, in every arena;
- coverage at least 50 percent (accepted live wide seconds over live wide seconds);
- game-bootstrap intervals.

**What the development records give** (D202, P8_level2_map.md section 1, window-cluster intervals). These are GSW
only, so they show the measurement noise and not the arena effect:

| | gsw_cha_2016 (73 windows) | gsw_bkn_2015 (83 windows) | pooled |
|---|---|---|---|
| position p50 (ft) | 1.566 [1.484, 1.649] | 1.593 [1.536, 1.664] | 1.580 |
| position p90 (ft) | 3.304 [3.150, 3.482] | 3.430 [3.293, 3.591] | 3.370 |
| coverage | | | 0.9957 [0.9902, 0.9990] |

**Minimum detectable effect, computed from those intervals:**
- The noise is one game's window SE, the interval half-width over 1.96, taking the wider game, cha: SE p50 about
  0.042 ft and p90 about 0.085 ft for about 75 windows. It scales by the square root of 75 over the game's window
  count.
- A per-arena pass needs the interval's upper end at or under the threshold. For 80 percent power, the true value
  must sit about 2.8 SE under it: p50 at most about 1.88 ft, and p90 at most about 4.76 ft.
- So the test can only call a pass for an arena whose true error is at least about 0.12 ft (p50) and 0.24 ft (p90)
  inside the threshold. Closer than that, a pass is a coin flip.
- Coverage at 0.996 on development is far from 0.50. It would fail only if the court model's acceptance collapsed in a
  new arena.

**What S1 cannot support, per D172:**
- Game-bootstrap per arena does not exist with one or two games. D200 records that under four games the game-bootstrap
  interval is just the range of the game effects. So per-arena intervals are window intervals: within-game noise only,
  and they say nothing about another night in the same arena.
- The pooled claim across S1's four games has a game interval close to their range.
- The arena-to-arena spread cannot be estimated from development records, which have one arena with truth. So no
  power statement for "every arena" in general is possible.
- The claim S1 supports is exactly: "in these three arenas, on these four games, the error is under the thresholds, by
  at least the margins above, or not". It is not "generalizes".

## 4. Before scoring, in order

1. **Step 2, Colab (settled by D179): no step.** CUDA builds do not stand in for the CPU-detector reference platform
   (D175), so scoring runs on the Mac. 0 units.
2. **hou_cle_2016's role (Lucien):** spend it as a second development arena for step 7, or keep it as an unsealed
   new-arena check reported beside S1. It cannot be both, and it cannot enter S1's claim (section 2).
3. **Step 7, cross-arena work on development games:** with development truth in GSW only, step 7 has nothing to
   tune on.
   - If hou_cle_2016 is spent as development, step 7 gets one arena; its design and arms follow the protocol and cost
     lock hours that are not estimated here.
   - Otherwise step 7 is skipped and S1 is scored as the pipeline stands, with that stated in the publication.
4. **Step 5, the gate retrain: not needed for S1, argued here.**
   - Gate v2's leak is 882 frames of three spent held-out games (STATE_AND_EXTENSIONS.md, item 4). Under D71 they are
     never scored again.
   - S1's video was never seen by any CV model (testset.json caveat).
   - Retraining would be a training run under the full protocol, for no gain on S1. Gate v2's frame selection in new
     arenas is a coverage risk, which the coverage criterion measures.
   - If Lucien prefers the retrain anyway, it needs its own design, review and pilot gate before any sealing.
5. **Sealing, then scoring once:**
   - per S1 game: download, then truth built with D178's acceptance bars A, B and C (about 3 lock hours a game, from
     D197's 11.7 hours for four games), then an r23 build on the CPU detector (about 2.5 lock hours a game, D175), then
     the pinned scorer (minutes);
   - in all, about 22 lock hours, 0 units, with the run stopped and reported if any step passes 1.5 times its estimate.

## 5. What Lucien would sign

1. **The set:** S1, the four D85 games and three arenas, as fixed in testset.json. hou_cle_2016 is reported beside it
   if kept as a check.
2. **Hashes taken at sealing, before any truth or build:**
   - each downloaded video's SHA-256 (format 720p avc1, probed);
   - the SportVU archives (blob hashes already committed, rechecked);
   - the scorer pin (tools.p8_pin);
   - r23's weights (R23_SHA), the court weights, gate v2's head;
   - the layout registry;
   - the truth-acceptance bars;
   - the commit of this test's code.
   All of it goes under a new sealed key, checked by code before scoring.
3. **The test:** per arena,
   - position p50 at most 2.0 ft and p90 at most 5.0 ft, each judged on its window-cluster interval's upper end;
   - coverage at least 0.50;
   - the pooled game-bootstrap interval reported beside;
   - the minimum detectable effects of section 3 printed with the result.
4. **The one-time rule:**
   - each game is truthed, built and scored once, through score_once, on the reference platform;
   - a game whose truth fails acceptance gives no position rows, and its arena reads "not measured";
   - nothing is tuned, retried with new settings or rescored after any S1 number exists;
   - a failure of the procedure (a crash, a timeout) may be rerun only unchanged and only before any number is shown.
5. **What is published,** whatever the outcome: the per-arena table with intervals and coverage, pass, fail or not
   measured per criterion, the section 3 statement of what the set can and cannot support, and the caveats:
   - the court model in sample on GSW;
   - truth built through one build's homography (D181);
   - the frozen analytics fitted on S1's SportVU;
   - the gate v2 leak on spent games.
