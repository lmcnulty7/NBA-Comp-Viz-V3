"""tools/p8_t2s.py: T2-S, stage 0 of T2, a stored-record ceiling (docs/research/P8_t2.md section 10, registered at
8398e7a0 before this tool). Report only; D214's stored team-bound records on the system python; no lock, no video.

    python3 -m tools.p8_t2s run      -> reports/research/p8_t2s.json

T_all counts every matched team row, abstained tracks' rows as wrong. The ceiling at K relabels every canonical track
with K or fewer crop rows (labelled or abstained) to its true majority team and leaves every other track as built.
Only gsw_cha_2016 (the rule) and gsw_bkn_2015 (report only) are read.
"""

from __future__ import annotations

import argparse
import json

P8_NO_GAMES = False
WHO = "tools.p8_t2s"
CHA, BKN = "gsw_cha_2016", "gsw_bkn_2015"
GAMES = (CHA, BKN)
K_RULE, K_BESIDE = 3, 7
KILL = 0.025                                      # D214's one-game MDE (section 10.2)
EVERY = 10 ** 9                                   # "every track": the O1_with_abstained gate


def allowed(game: str) -> None:
    from tools.p8_common import guard
    from tools.research_testset import refuse_cv_test
    if game not in GAMES:
        raise SystemExit(f"{WHO}: {game} is not in this item {GAMES}")
    refuse_cv_test([game], WHO)
    guard([game], WHO)


def window_t_all(rows: list, K: int | None) -> tuple:
    """One window -> (correct rows, all rows) of T_all. K None: the build's labels as they are. K: every canonical
    track with K or fewer crop rows takes its true majority team (the label the current mapping already sends there,
    or a new label), every other track keeps its build label; abstained rows of other tracks count as wrong."""
    from tools.p8_teambound import correct, majority_map, track_majority
    if not rows:
        return 0, 0
    lab = [r for r in rows if r["label"] is not None]
    cur_map = majority_map([(r["cid"], r["label"], r["team"]) for r in lab]) if lab else {}
    label_of = {}
    if K is not None:
        by_c = {}
        for r in rows:
            by_c.setdefault(r["cid"], []).append(r)
        inverse = {}
        for lb, t in sorted(cur_map.items(), key=lambda kv: str(kv[0])):
            inverse.setdefault(t, lb)
        for c, rr in by_c.items():
            if sum(1 for x in rr if x["crop"]) <= K:
                t = track_majority([x["team"] for x in rr])
                label_of[c] = inverse.get(t, f"oracle:{t}")
    new = [(r["cid"], label_of.get(r["cid"], r["label"]), r["team"]) for r in rows]
    scored = [x for x in new if x[1] is not None]
    ok = sum(correct(scored)) if scored else 0
    return int(ok), len(rows)


def game_t_all(rec: dict, K: int | None) -> float:
    ok = n = 0
    for s in sorted(rec["windows"]):
        a, b = window_t_all(rec["windows"][s]["rows"], K)
        ok += a; n += b
    return ok / n if n else None


def strata(rec: dict) -> dict:
    """Report only: tracks, colour-wrong tracks and their rows by crop-row bin (labelled tracks under the window
    mapping; abstained tracks counted apart)."""
    from tools.p8_teambound import majority_map, track_majority
    bins = (("0-1", 0, 1), ("2-3", 2, 3), ("4-7", 4, 7), ("8+", 8, 10 ** 9))
    out = {b: {"tracks": 0, "colour_wrong_tracks": 0, "colour_wrong_rows": 0, "abstained_tracks": 0,
               "abstained_rows": 0} for b, _, _ in bins}
    for w in rec["windows"].values():
        rows = w["rows"]
        lab = [r for r in rows if r["label"] is not None]
        m = majority_map([(r["cid"], r["label"], r["team"]) for r in lab]) if lab else {}
        by_c = {}
        for r in rows:
            by_c.setdefault(r["cid"], []).append(r)
        for c, rr in by_c.items():
            k = sum(1 for x in rr if x["crop"])
            b = next(name for name, lo, hi in bins if lo <= k <= hi)
            out[b]["tracks"] += 1
            if rr[0]["label"] is None:
                out[b]["abstained_tracks"] += 1; out[b]["abstained_rows"] += len(rr)
            elif m[rr[0]["label"]] != track_majority([x["team"] for x in rr]):
                out[b]["colour_wrong_tracks"] += 1
                out[b]["colour_wrong_rows"] += sum(1 for x in rr if m[x["label"]] != x["team"])
    return out


def cmd_run(args) -> dict:
    from tools import p8_rebaseline as RB
    from tools import p8_teambound as TB
    from tools.p8_common import REPO, atomic_write
    from export.schemas import find_private
    r = RB.roots()
    want = json.loads(TB.RECORD.read_text())
    out = {"what": "P8 T2-S: stage 0 of T2, the stored-record ceiling (docs/research/P8_t2.md section 10); report only",
           "git": git_head(), "games": {}}
    for g in GAMES:
        allowed(g)
        rec = json.loads((r["ref"] / "teambound" / f"{g}.json").read_text())
        cur = game_t_all(rec, None)
        every = game_t_all(rec, EVERY)
        ref = want["per_game"][g]["accuracy"]["O1_with_abstained_report_only"]
        if abs(every - ref) > 1e-12:                 # 10.1's gate
            raise SystemExit(f"{WHO}: {g}: relabelling every track gives {every}, not D214's {ref}")
        tab = TB.game_tables(rec)
        lab_rows = tab["n"]
        all_rows = sum(len(w["rows"]) for w in rec["windows"].values())
        if abs(cur - tab["acc"]["current"] * lab_rows / all_rows) > 1e-12:
            raise SystemExit(f"{WHO}: {g}: the current T_all does not reproduce D214's current row")
        c3, c7 = game_t_all(rec, K_RULE), game_t_all(rec, K_BESIDE)
        out["games"][g] = {"rows_all": all_rows, "rows_labelled": lab_rows, "T_all_current": cur,
                           "ceiling_K3": c3, "gain_K3": c3 - cur, "ceiling_K7": c7, "gain_K7": c7 - cur,
                           "ceiling_every_track": every, "strata": strata(rec)}
    g3 = out["games"][CHA]["gain_K3"]
    out["rule"] = {"gain_K3_cha": g3, "kill": KILL, "runs_T2": g3 >= KILL,
                   "reading": ("T2 does not run: T1's crop-limited reading is not actionable; even a perfect relabel of "
                               "every track with 3 or fewer crop rows stays under the kill line, so the colour line on "
                               "cha has no training-free crop lever (the crop-density mechanism cannot reach the bar)")
                   if g3 < KILL else ("the K = 3 ceiling reaches the kill line: the lead decides whether section 3's "
                                       "run follows, under a reviewed design")}
    text = json.dumps(out, indent=1)
    if find_private(text):
        raise SystemExit(f"{WHO}: the record holds private data")
    atomic_write(REPO / "reports" / "research" / "p8_t2s.json", text)
    print(json.dumps({g: {k: v for k, v in x.items() if k != "strata"} for g, x in out["games"].items()} |
                     {"rule": out["rule"]}, indent=1))
    return out


def git_head() -> dict:
    """ml-review minor 4: the repository commit the run came from, and whether tools/ was clean."""
    import subprocess
    from tools.p8_common import REPO
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "tools"], cwd=REPO, capture_output=True,
                           text=True).stdout.strip()
    return {"head": head, "tools_clean": not dirty}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog=WHO)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run")
    cmd_run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
