# P8 Level 1: the identity-only pass on D85-class candidates (design v2, 2026-12-01; ran 2026-12-01, see sections 5 to 7)

Under D227 (3): before sealing, an identity-only check may run on the other D85-class candidate videos in the test
arenas, to enlarge S1 by a rule written before any check. Version 2 follows the follow-up review. The code is
tools/p8_level1_identity.py (a72331a6), with tests in tests/test_p8_level1_identity.py. It ran 2026-12-01, see
sections 5 to 7.

## 1. Candidates and the committed list

- **Games:** the 78 D85-class test games of Track A (P8_step0.md: home MIA, TOR, LAC or LAL, in the SportVU window),
  of which 62 have a listing.
  - S1's own games are not candidates; their identity is checked in stage T.
  - S1's games are recognised through tools.research_testset's own refuse_test and refuse_cv_test, never named in
    tracked code.
- **Videos:** every distinct full-length video those listings name, read from the Track A search parts already in the
  P8 workspace. Left out before anything is requested:
  - S1's videos;
  - development, spent and hou_cle_2016 ids;
  - condensed listings.

  The count (count command, metadata on disk only) is 48 videos: MIA 14, TOR 13, Staples 28, where one video can be
  listed under more than one arena.
- **The listing key:** a fixed (part, source, candidate) index, being the search part's position in sorted file order,
  the source's order in the part, and the candidate's index in it. A video's key is its first listing. "Earlier-listed"
  means the smaller key.
- **Full broadcast:** at least 2,400 s (sportvu.manifest.MIN_BROADCAST_S, frozen), at least 720p, avc1.
- **The committed list:**
  - list --go makes one format probe per video (yt-dlp -j, no download) and writes
    reports/research/p8_level1_identity_candidates.json. That file holds, per video, the id, source, key, the games
    it is listed under, its teams, every meeting of its two teams (section 3), the probed duration, height and codec,
    and the format verdict, with a SHA-256 over the rows.
  - The list is committed before any section is downloaded.
  - run refuses unless that file matches its hash and is committed unchanged in git, and it checks only videos on it
    with format "ok".

## 2. What is read, and where it is kept

**Read, per listed video:**
- three 8-second sections at 25, 50 and 75 percent, with one retry 90 s later per moment;
- frames at 1 per second, with easyocr on the bottom quarter and top sixth;
- the 2015-16 play-by-play of every meeting of its two teams.

This is tools/p8_identity's D130, D135 and D138 parsing, matching, OCR worker and verdict, unchanged.

**Not read:**
- no pipeline model (no detector, court model, frame gate or tracker);
- no SportVU positions;
- no truth, no scorer and no result.

**No CV door is called,** and p8_identity's guarded check() and batch() are not used or changed (a test checks the
source).

**Storage:**
- Sections and tokens go under their own root, $V3_P8_L1ID_ROOT. The default is _p8-l1identity in the worktrees
  folder: a sibling of the sealed test root, outside DATA_ROOT, the repository and the P8 workspace.
- out_root refuses any root that contains the workspace or lies inside it.
- p8_identity's own work_dir (inside the workspace) is never used.
- Nothing there is deleted.

## 3. Uniqueness and inclusion (fixed now)

**Uniqueness (D138):** each video is checked against every meeting of its two teams in the window: training games and
non-S1 D85 games. Spent games, broken archives and S1's games are left out.
- S1's games are left out by the lead's decision (2026-12-01), so the pass reads no test-game play-by-play before
  sealing. The cost is small: a video of an S1 game would be wrongly confirmed as another meeting only if that other
  game's score matched the scorebug at all 3 moments.
- A video listed under more than one matchup (more than two teams across its listings) gets the format verdict
  "teams_ambiguous" in the list. It is not probed and is left out.
- S1's videos are recognised exactly. An id that merely starts with a home code (such as "mia_") is not dropped.

A video's game joins S1 only if all of these hold:
1. **Confirmed:** exactly one meeting matches at all 3 moments. Ambiguous and rejected videos are out.
2. **Admissible:** the unique match is a D85-arena game that is not S1's. A video confirming as a non-arena game is
   recorded as "confirmed_other_not_admitted". The "confirmed_s1_not_admitted" decision stays in the code, but it cannot
   occur now that S1 games are not candidates.
3. **SportVU:** the game's archive is in the contract manifest and not broken (a meeting already requires this).
4. **Order and cap:**
   - admissible games are taken in game-date order until an arena holds 3 games, counting S1's: MIA can gain 1, TOR 2
     and Staples 2, so at most 5;
   - the same game twice keeps the video with the smaller listing key.
5. **No other filter:** no broadcaster, layout or quality preference is applied.

A game admitted here but failing stage T later is "not measured" under the seal's rules.

## 4. Records and cost

- **Records:**
  - per video, an identity.json in its folder under the root (moments, matches, verdict, decision);
  - in the repository, the candidate list (section 1) and reports/research/p8_level1_identity.json (the list's hash,
    counts by decision, and the admitted games and videos).
  Neither holds a score or a frame.
- **Cost:**
  - list: 48 metadata probes, seconds each;
  - run: about 2 to 4 minutes a video (Track A's identity runs), so 96 to 192 lock minutes for 48, under the lock as
    "p8 level1 identity", stopping at 1.5 times the upper figure. 0 units.
- **Each admitted game later costs** truth 2.9 to 5.2 lock hours plus the r23 build and scores 2.0 to 3.3 lock hours
  (P8_truth_arenas.md section 6 table, the new-arena games). This replaces v1's "5 to 6 hours".
- **Disclosure:** every video read past metadata here is listed in the seal's section 8. The admitted games go into
  the manifest Lucien signs, and only into the new sealed key: a test pins the original broadcast_cv_2015_16 key to 4
  games.

## 5. Dated note: the cap and the second run (2026-12-01, the lead's decision)

- **The measured rate:** the run ("p8 level1 identity run") went slower than projected. The first videos took about 7
  to 9 minutes each, against the projected 2 to 4. The likely cause is that each video's OCR step starts a fresh
  easyocr worker, which reloads its model. The whole run averaged about 6.3 minutes over 24 videos.
- **The stop:** it hit its in-process cap of 150 lock minutes (9,014 lock s) after 24 of the 25 "ok" videos. As
  registered, it wrote no repository record.
- **The decision:** the record must cover all 25 videos, because admission over a partial subset could depend on
  processing order rather than date order.
- **The second run:**
  - a second run under the lock, run --go --resume, with a new cap of **120 lock minutes**, set in code
    (RESUME_CAP_S) before any further verdict is used;
  - it reuses a finished identity.json only if it is whole and belongs to its committed row (the same video, listing
    key, listed_under and rule, three moments, and a decision that recomputes the same), and redoes anything else;
  - it checks only the rest, then writes the one record over all 25, with admit_order applied once by the registered
    rule, and with "runs": 2 and the reused count.
- **Unchanged:** how a verdict is reached; only the cap and the chunking changed.
- **Disclosure:** when the lead chose this route (about 18:08), the verdicts reported to the lead were the first 2,
  both rejected, and they played no part in the choice. By the time this note was written, the author had seen all 24
  finished verdicts (23 rejected, 1 confirmed and admissible) and reported them. The route was fixed before that and is
  not changed by them.
- **The remaining video:** 5ehjglPdY2g, the gsw_bkn_2015 re-upload. It is on the committed list only because the
  development guard names the registered upload alone (a gap reported to the lead). It is a development video, not a
  test video, and it cannot be admitted, since BKN at GSW is not among its meetings.
- **Stated plainly (added 2026-12-01 at the lead's ruling):** a development re-upload slipped the guard and was checked
  in run 2. It was rejected, and it could not be admitted.

## 6. Dated note: the guard gap, the compiled record and the yield (2026-12-01, the lead's decision)

**Superseded in part:** this section's record and counts are superseded by section 7 (the run-2 record stands).

- **The cap stop:** run 1 stopped at its 150-minute cap after 24 of the 25 "ok" videos (section 5).
- **Run 2:** it had already run when this decision arrived (392 lock s). It checked the one remaining video,
  5ehjglPdY2g, and rejected it.
- **The guard gap and its fix (f4055460):**
  - refuse() named development videos only through dev_games(), which holds each game's registered upload. So
    5ehjglPdY2g, the gsw_bkn_2015 re-upload listed under a D85-arena game, reached the committed list.
  - The guard now also refuses Track A's confirmed uploads (the workspace's identity records with status confirmed,
    P8_step0.md) and P8_FEASIBILITY.md's known re-uploads. A test checks that 5ehjglPdY2g is refused.
- **The record (7eb46200, reports/research/p8_level1_identity.json):**
  - It is compiled by the record command from the stored identity.json files only, with no network and no re-run.
    It uses only files that are whole and match their committed row.
  - 5ehjglPdY2g is marked "excluded: development re-upload (guard fix, 2026-12-01)", not by its run 2 verdict. It
    could not have been admitted (BKN at GSW is not among its meetings), so admission over the other 24 equals
    admission over the full eligible set.
  - admit_order was applied once.
  - **No admission rule changed after any result was seen.** Only the cap, the chunking and this guard changed, and the
    guard can only remove a development video.
- **The result:** 1 confirmed and admitted (11.22.2015 TOR at LAC, Staples), 23 rejected, 1 excluded.
- **Why 1 of 24 is low,** from a read-only breakdown of the 23 rejections' stored moments (it changes no verdict):

  | Reason | Videos |
  |---|---|
  | frames read, but no meeting matched at any moment | 18 |
  | one meeting matched at only 1 or 2 moments | 3 |
  | different meetings matched at different moments | 2 |
  | no frames read | 0 |

  - Every video was read at 1 or more moments; 1 (BV1NMss6GEVy) at only 1 moment, so it could not have confirmed.
  - Most read frames that matched no meeting of the listed teams. That is the pattern Track A found: 51 of its 57
    rejected videos matched no candidate at any moment, and one spot check found another season (P8_step0.md).
  - S1's games are not among the meetings (section 3), so an upload of an S1 game would also land in that row.
  - Whether these videos are other seasons, other games, S1 uploads or unreadable scorebugs is not separated here.
    Separating it would mean reading more, which this pass does not do.

## 7. Dated correction: the run-2 record stands (2026-12-01, the lead's ruling; supersedes section 6's record lines)

- The lead ruled that the record of run 2 (1b81bde9) stands. The compiled record of 343d4dfc, which marked 5ehjglPdY2g
  "excluded" by the guard fix, is superseded. The guard fix is not applied retroactively, and the verdict counts stay as
  run.
- reports/research/p8_level1_identity.json is the record of 1b81bde9 with two fields added by record --as-run
  (335305f3), which recomputes the decisions and admitted games from the stored files without the exclusion and checks
  them equal to that record:
  - a plain note: "a development re-upload slipped the guard and was checked in run 2; rejected; it could not be
    admitted";
  - a read-only reason breakdown of the 24 rejections.
- **Counts as run:** 1 confirmed and admitted (11.22.2015 TOR at LAC, Staples), 24 rejected.
- **The guard fix (f4055460)** stands for any later use of this tool: dev_games, Track A's confirmed uploads and
  P8_FEASIBILITY's known re-uploads are refused, and a test checks 5ehjglPdY2g.
- **Reasons for the 24 rejections** (stored moments only; no verdict changes):

  | Reason | Videos |
  |---|---|
  | frames read, but no meeting matched at any moment | 19 |
  | one meeting matched at only 1 or 2 moments | 3 |
  | different meetings matched at different moments | 2 |
  | no frames read | 0 |

  Why 1 of 25 is low: every video was read at 1 or more moments; 1 (BV1NMss6GEVy) at only 1 moment, so it could not have confirmed. 19 read frames that matched no meeting of the listed
  teams at any moment. That is the pattern of Track A's rejections (51 of 57 matched no candidate). The causes (another
  season, another game, an S1 upload, or an unreadable scorebug) are not separated without reading more.
