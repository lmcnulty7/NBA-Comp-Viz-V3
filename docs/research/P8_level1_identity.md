# P8 Level 1: the identity-only pass on D85-class candidates (design, 2026-12-01; to be read by the lead before it runs)

Under D227 (3): before sealing, an identity-only check may run on the other D85-class candidate videos in the test
arenas, to enlarge S1 by a rule written before any check. This page is that rule. Nothing has run.

## 1. Candidates

- **Games:** the 78 D85-class test games of P8_step0.md's Track A (home MIA, TOR, LAC or LAL, in the SportVU window),
  of which 62 have a metadata hit. S1's 4 games are not candidates: their identity is checked in stage T.
- **Videos:** every distinct video those metadata hits list, read from the Track A search parts already in the P8
  workspace (metadata only), with these left out before any download:
  - S1's 4 videos;
  - any video registered to a development or spent game (tools.p8_common.guard, sportvu/splits.json);
  - condensed games;
  - anything not offered at 720p avc1 by its format listing.
- **Counted and recorded first:** the candidate count, before any section is downloaded.

## 2. What is read, and what is not

**Read, per video:**
- the format listing;
- three 8-second sections at 25, 50 and 75 percent, with one retry 90 s later per moment;
- frames at 1 per second, with easyocr on the bottom quarter and top sixth;
- the 2015-16 play-by-play of the candidate games between the video's two teams in the window.

That is tools/p8_identity.py's D130, D135 and D138 rule, unchanged.

**Not read:**
- no pipeline model (no detector, court model, frame gate or tracker);
- no SportVU positions;
- no scorer, no truth and no result of any kind.

Sections and OCR tokens stay in a new folder under the P8 workspace, never in the repository.

**The guard:**
- p8_identity's check refuses D85 games through guard by design.
- So the pass needs a narrow entry point, a new tools/ function: the same matching code, with guard replaced by a check
  that refuses spent held-out ids (splits.json) and development ids, and admits only D85-arena games.
- It is written with tests before the run. The existing guard stays in force everywhere else.

## 3. Inclusion rule (fixed now)

A candidate video's game joins S1 only if all of these hold:
1. **Identity confirmed** by the D138 rule: exactly one candidate game matches at all 3 moments, with ambiguous or
   rejected videos out.
2. **A D85 arena:** the home team is MIA, TOR, LAC or LAL (Staples Center).
3. **SportVU:** the game is in the window and its archive is in the contract manifest and not broken.
4. **The video** is a full broadcast at 720p avc1.
5. **Order and cap:**
   - Admitted games are taken in date order, until an arena holds 3 games in all, counting S1's.
   - So MIA can gain 1, and TOR and Staples 2 each: at most 5 new games.
   - The cap keeps the build budget bounded (about 5 to 6 lock hours a game in stage T and the build) and spreads games
     over arenas.
   - If two confirmed videos are the same game, the earlier-listed video is used.
6. **No other filter:**
   - no broadcaster, layout or picture-quality preference is applied, since that would be a choice made after seeing
     the video;
   - a game that passes identity but later fails stage T is simply "not measured" under the seal's rules.

## 4. Records and cost

- **Record:** one file in the P8 workspace per video (the verdict, the moments' match counts and the tokens' hash). The
  repository record is reports/research/p8_level1_identity.json, with counts and the admitted games. It holds no score
  and no video frame.
- **Cost:** about 2 to 4 minutes a video, by Track A's identity runs, under the lock as "p8 level1 identity". The
  candidate count fixes the estimate before the run starts, with a stop at 1.5 times the estimate. 0 units.
- **Disclosure:**
  - every candidate video read here is read past metadata, and the seal's section 8 lists them;
  - the admitted games go into the manifest Lucien signs;
  - rejected videos are never used for anything.
