# P8: what next on the open Level 2 lines after D222 (proposal, 2026-12-01; no compute)

D222 closes placement (a box 2.5 to 5 ft away) and near-camera bias as measured limits. It leaves open the detection
line (no box within 5 ft), the team line and ghosts. This page ranks candidate items by information per cost. Every
number comes from a D line or a record named beside it, and nothing here was computed for this page. Rows are D202's
development rows on gsw_cha_2016 and gsw_bkn_2015 (docs/research/P8_level2_map.md section 1). hou_cle_2016 stays
unspent for every item. A unit is a Colab unit (about 1.15 per T4-hour, D171).

## Where the three lines stand

| line | cha | bkn | pooled | target | source |
|---|---|---|---|---|---|
| detection (no box within 5 ft) | 0.052 | 0.065 | 0.059 | missed 0.05 (no separate target) | D202, P8_level2_map.md 1 |
| ghosts per box | 0.125 | 0.118 | 0.121 | 0.05 | D202 |
| team | 0.810 | 0.857 | 0.834 | 0.95 | D202, D214 |

## The three questions

**1. Detection: does D183's pause hold? Yes, until a ruling re-bases the gate.**
- 10.6 (P8_c1reach.md) cannot license an arm on the held teacher's labels. It rules on the increment a new source
  adds beyond the held teacher, and both increments are now closed: S2-C failed at its probe (D220), and S2-I is a
  kill at -0.0003 on cha (D221).
- An arm on the held teacher's labels alone is D183's stopped E1b. Its labels (YOLOX-X SportsMOT at 0.1471) are the
  held teacher's, and its transfer-adjusted ceiling on all missed (-0.0199 pooled, -0.0079 cha) failed D183's gate
  (-0.020 pooled, -0.010 per game).
- D216's C (cha -0.0053 [-0.0082, -0.0029], bkn -0.0157, pooled -0.0106 [-0.0142, -0.0074];
  reports/research/p8_c1reach_stage1.json) covers the C1 misses inside that same label set's ceiling, so it does
  not pass the gate that the whole failed.
- What D222 changes: with placement closed, the question becomes whether the detection row alone reaches 0.05.
  - At perfect imitation the points would land at about 0.047 (cha) and 0.049 (bkn). That is the row minus C, and an
    upper bound, since a student usually reaches less than its teacher.
  - bkn's interval reaches 0.055. And C is in missed units: 10.7 maps P-i misses to placement transfer, so not all of
    C lands in the detection row.
- The evidence it needs, in this order:
  - (a) A ruling (lead, or Lucien if it reopens a paused line) on a detection-only gate. It would be set after D216's
    numbers are known, so it is post hoc and needs a design review.
  - (b) A falsifier with no training (item D2 below).
  - (c) Only then the E1b pilot.
  Stored files have nothing left to add: even the all-presence extreme on cha (-0.0059, interval to -0.0098) does not
  change the reading.

**2. Team: the cheapest lever is colour.**
- D214: perfect per-track colour (O1) lifts 0.810 to 0.905 on cha and 0.857 to 0.898 on bkn, a gain of 0.095 and
  0.041 against a bar of 0.050. It clears on cha only.
- Splits at identity swaps add 0.042 and 0.044, but that gain is fragile (0.0299 and 0.025 at L = 2.0). Colour
  headroom is not limited by which frames are cropped (O1c 0.894 and 0.887).
- Labels come from per-window k-means (k = 2) on CIELAB jersey features, one label per canonical track
  (P8_teambound.md 2).
- On cha, 1,318 of the colour errors fall on players more than 6 ft from anyone (P8_teambound.md 10). That points to
  whole tracks clustered wrongly, not to crowding.
- A stored-file measurement can narrow this (T1): whether the colour errors concentrate in a few windows, where a
  per-window k-means split by light or court side would show, or are spread over well-cropped tracks, where the
  feature itself is the limit.

**3. Ghosts: about 0.070 of the 0.121 is tied to the closed placement row; about 0.051 is left.**
- D207: about 0.571 of P-ii boxes are scorer ghosts, about 0.577 of the pooled ghost row, so the row would be about
  0.051 without them (an oracle ceiling).
- With placement closed, no lever is recorded for that part.
- What the 0.051 consists of is not measured on the decided truth. D195 (older truth) put extras at 0.58 near a player
  (3 to 6 ft), 0.23 on frames that are not a live view and 0.07 referee-like, with no single frame rule fitting all
  games.
- Every detection lever tried so far adds ghosts: NMS 0.55 +0.0033 per player (D209); S2-I's union 26.8 in-court ghosts
  per frame against 1.81 (D221).

## Ranked items

| rank | item | question | upper bound (source) | cost | odds, with reasons | kill rule | needs Lucien |
|---|---|---|---|---|---|---|---|
| 1 | T1 colour-error structure, stored rows | Are colour errors window-level k-means failures or feature limits? | colour headroom 0.095 cha, 0.041 bkn (D214) | about 1 lock min (work_ref/teambound records; no video); 0 units | High that it reads clearly: rows hold window, track, label and team (D214's records) | none needed; it decides whether T2 is designed | no |
| 2 | G1 ghost decomposition on the decided truth | What are the 0.051 non-P-ii ghosts: duplicates, referees, non-live frames, off court, near no player? | about 0.051 per box (D207); D195's shares on older truth | about 5 lock min (D207 was 4); 0 units | High for a clear split; low that one class is large enough for a lever, since D195 found no rule fitting all games | if no class exceeds about 0.02 per box, ghosts are reported as a measured limit | no |
| 3 | D1 decision: a detection-only gate after D222 | Is a fall of about 0.005 to 0.016 in the detection row worth a training run? | C pooled -0.0106 [-0.0142, -0.0074] (D216) | none | not a measurement | declined: the detection line stays paused (D183) | yes if it reopens D183's pause; Colab sign-in after 2026-12-02 for D2 and D3 |
| 4 | T2 training-free relabel (per-game centroids, k = 3 with an other cluster, abstain threshold) | Does a rule with no training reach part of O1? | O1 0.905 and 0.898 (D214) | about 30 to 45 lock min to re-collect crops (comparable to posefoot stage A, 21 lock min, D210); 0 units | Moderate on cha if T1 finds window-level failures; low on bkn (headroom 0.041 is below the 0.050 bar); E3's learned features lowered team (D153, D154) | gain below D214's colour bar 0.050 on cha | any use of hou_cle_2016 is put to Lucien with the result; nothing here pre-commits it (corrected 2026-12-01; D203 holds it for a held-back test) |
| 5 | D2 falsifier: the held teacher at inference, unioned with r23, through the tracker | Does the teacher's own reach survive the tracker on the detection row? A student cannot beat it | C pooled -0.0106 (D216) | teacher inference on the pilot windows on Colab, about 1 unit (an estimate: no GPU rate for this teacher is recorded; D209's 31 windows), plus about 1.5 lock h of builds (D209 pilot 5,326 s) | Low to moderate: D209 showed a screen before the tracker does not predict the build, and more boxes added ghosts | detection fall above the gate D1 sets, or ghosts above twice baseline: E1b stays stopped for good | only via D1 |
| 6 | D3 E1b pilot on the held teacher's union labels | Does a fine-tuned r23 move the detection row? | below D2's measured fall | about 2.3 units (D183) | about 1 in 3 at best (D183's estimate for the larger target) | the pilot gate written before it runs; never scaled up to rescue a failure | via D1 |
| 7 | G2 a ghost lever, the class G1 finds largest | | that class's share | unknown until G1 | depends on G1 | its own design | no |
| 8 | T3 splits at identity swaps | Can a colour-consistency split recover swap errors? | 0.042 and 0.044, fragile (D214) | needs T2's features | Low: fragile by D214's own rule, so it licenses no arm alone | as D214 9.6 | no |

## Recommendation

Run T1 and G1 first. Both use stored files, cost about 6 lock minutes together and 0 units, and each decides whether
a lever exists on its line. Put D1 to the lead, or to Lucien, now, since it needs no compute. D2 and D3 wait for that
ruling and for Colab. The detection line's best case, the held teacher imitated perfectly, only just reaches 0.05 at
its points, and every route to it costs units and adds ghosts.
