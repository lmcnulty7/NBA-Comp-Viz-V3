"""tools/p8_level1_identity.py: the identity-only pass on D85-class candidates (docs/research/P8_level1_identity.md,
D227 (3)). The narrow entry point: it admits only D85-arena games and refuses spent, development, hou_cle_2016 and S1
ids. It reads no tracking position, truth or score: only video metadata, three short scorebug sections per video,
easyocr tokens and the 2015-16 play-by-play of the candidate games, through tools.p8_identity's own functions.

    python3 -m tools.p8_level1_identity count                 metadata only (the Track A search parts); no request
    python3 -m tools.p8_level1_identity run                   inside the lock ("p8 level1 identity"), after the GO

Sections go to their own new folder under the sealed test area (<test root>/level1_identity/), which is never deleted.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path

P8_NO_GAMES = False
WHO = "tools.p8_level1_identity"
D85_HOMES = ("MIA", "TOR", "LAC", "LAL")
ARENA_OF = {"MIA": "MIA", "TOR": "TOR", "LAC": "Staples", "LAL": "Staples"}
S1_GAMES = ("12.03.2015.OKC.at.MIA", "12.25.2015.NOP.at.MIA", "12.09.2015.SAS.at.TOR", "12.25.2015.LAC.at.LAL")
HOU_IDS = ("01.15.2016.CLE.at.HOU", "XDdGwBq0KB8", "hou_cle_2016")      # reserved (D203), never read here
CAP_PER_ARENA = 3                                                   # 3.5: S1's games count
S1_PER_ARENA = {"MIA": 2, "TOR": 1, "Staples": 1}
MIN_PER_VIDEO, MAX_PER_VIDEO = 2.0, 4.0                             # minutes, Track A's identity runs (section 4)


def home_of(game: str) -> str:
    return game.rsplit(".at.", 1)[1].upper()


def refuse(items: list) -> None:
    """The narrow guard (section 2): spent held-out items, development games and videos, hou_cle_2016 and S1's games
    and videos are refused; the D85 test-arena guard is the one guard not applied here."""
    from analytics.eval import is_heldout_game
    from tools.p8_common import dev_games
    s1_videos = set(s1_video_ids())
    dev = dev_games()
    dev_ids = {str(x) for g in dev.values() for x in (g.get("sportvu"), g.get("video_id")) if x} | set(dev)
    for i in map(str, items):
        if is_heldout_game(i):
            raise SystemExit(f"{WHO}: spent held-out item {i}")
        if any(d and d in i for d in dev_ids):
            raise SystemExit(f"{WHO}: development item {i}")
        if any(h.lower() in i.lower() for h in HOU_IDS):
            raise SystemExit(f"{WHO}: hou_cle_2016 item {i} is reserved (D203)")
        if i in S1_GAMES or i in s1_videos:
            raise SystemExit(f"{WHO}: S1 item {i}; its identity is checked in stage T")


def admits(game: str) -> bool:
    """Only D85-arena games: home MIA, TOR, LAC or LAL, and not one of S1's."""
    return home_of(game) in D85_HOMES and game not in S1_GAMES


def s1_video_ids() -> list:
    from tools.research_testset import _load, BROADCAST_CV
    return list(_load()["sources"][BROADCAST_CV]["video_ids"].values())


def parts_dir() -> Path:
    from tools.p8_common import p8_root
    return p8_root() / "search" / "parts"


def out_dir() -> Path:
    """<test root>/level1_identity: a new folder of the sealed test area, outside the P8 workspace."""
    from tools.p8_fetch import cv_test_dir
    return cv_test_dir().parent / "level1_identity"


def candidates(parts: list) -> dict:
    """From the Track A search parts of D85-class games: distinct full-length candidate videos -> {video: {source,
    listed_under: [games], teams}}; S1's videos and refused ids are left out and counted."""
    vids, left = {}, {"s1_video": 0, "refused": 0, "condensed": 0, "not_admitted_game": 0}
    s1v = set(s1_video_ids())
    for p in parts:
        if p.get("class") != "d85_test":
            continue
        if not admits(p["game"]):
            left["not_admitted_game"] += 1
            continue
        for source, s in p.get("sources", {}).items():
            for c in s.get("candidate_ids", []):
                vid = c["id"]
                if c.get("length") != "full":
                    left["condensed"] += 1
                    continue
                if vid in s1v:
                    left["s1_video"] += 1
                    continue
                try:
                    refuse([vid])
                except SystemExit:
                    left["refused"] += 1
                    continue
                e = vids.setdefault(vid, {"source": source, "listed_under": [], "teams": set()})
                e["listed_under"].append(p["game"])
                e["teams"] |= {p["away"], p["home"]}
    for e in vids.values():
        e["teams"] = sorted(e["teams"])
    return {"videos": vids, "left_out": left}


def candidate_games(teams: list, contract: dict) -> list:
    """Every D85-class game between the video's two teams in the window, either order, admitted and not refused."""
    a, b = teams[0], teams[-1]
    out = []
    for name, g in contract.items():
        if g.get("status") != "ok" or {g.get("away"), g.get("home")} != {a, b}:
            continue
        if not admits(name):
            continue
        try:
            refuse([name])
        except SystemExit:
            continue
        out.append(name)
    return sorted(out)


def projection(n_videos: int) -> dict:
    return {"videos": n_videos, "minutes_low": round(n_videos * MIN_PER_VIDEO, 1),
            "minutes_high": round(n_videos * MAX_PER_VIDEO, 1)}


def cmd_count(args) -> dict:
    """Metadata only: the Track A search parts already in the P8 workspace. No network request, no download."""
    parts = [json.loads(p.read_text()) for p in sorted(parts_dir().glob("*.json"))]
    c = candidates(parts)
    by_arena = {}
    for vid, e in c["videos"].items():
        for gname in e["listed_under"]:
            by_arena.setdefault(ARENA_OF[home_of(gname)], set()).add(vid)
    out = {"what": "P8 Level 1 identity pass: the candidate count (metadata only, before any download)",
           "date": dt.date.today().isoformat(), "d85_parts": sum(1 for p in parts if p.get("class") == "d85_test"),
           "d85_parts_with_a_listing": sum(1 for p in parts if p.get("class") == "d85_test" and
                                           any(s.get("candidate_ids") for s in p.get("sources", {}).values())),
           "candidate_videos": len(c["videos"]), "left_out": c["left_out"],
           "videos_by_arena": {a: len(v) for a, v in sorted(by_arena.items())},
           "projection": projection(len(c["videos"]))}
    print(json.dumps(out, indent=1))
    return out


def admit_order(confirmed: list) -> list:
    """3.5: confirmed games in date order, until each arena holds CAP_PER_ARENA games counting S1's; the same game
    twice keeps the earlier-listed video. confirmed: [(game, video)] in listing order."""
    def date_key(g):
        m, d, y = g.split(".")[:3]
        return (int(y), int(m), int(d))
    seen, held, out = set(), dict(S1_PER_ARENA), []
    for game, vid in sorted(confirmed, key=lambda gv: date_key(gv[0])):
        if game in seen:
            continue
        seen.add(game)
        a = ARENA_OF[home_of(game)]
        if held.get(a, 0) < CAP_PER_ARENA:
            held[a] = held.get(a, 0) + 1
            out.append((game, vid))
    return out


def format_ok(meta: dict) -> bool:
    """1.4: a full broadcast at 720p avc1 by its format listing."""
    return not meta.get("error") and (meta.get("height") or 0) >= 720 and str(meta.get("vcodec") or "").startswith("avc1")


def check_video(source: str, vid: str, duration: float, cands: list, folder: Path) -> dict:
    """tools.p8_identity.check's rule (D130, D135, D138) with the narrow guard and the sections in folder."""
    from tools import p8_identity as I
    from tools.p8_scorebug import pbp
    refuse([vid, *cands])
    bad = [g for g in cands if not admits(g)]
    if bad:
        raise SystemExit(f"{WHO}: {bad[0]} is not a D85-arena candidate")
    events = {g: pbp(g) for g in cands}
    saved = I.work_dir
    I.work_dir = lambda src, v: (folder / f"{src}_{v}").resolve()
    try:
        d = I.work_dir(source, vid)
        d.mkdir(parents=True, exist_ok=True)
        sections = []
        for frac in I.MOMENTS:
            start = int(frac * duration)
            for st in (start, start + I.RETRY_SHIFT_S):
                sec = I.download_section(source, vid, st)
                if sec is None:
                    continue
                sections.append({"moment": frac, "start": st, "frames": I.frames_of(sec)})
                break
        tokens = I.run_ocr(d) if sections else {}
        moments = []
        for frac in I.MOMENTS:
            secs = [x for x in sections if x["moment"] == frac]
            frames = [I.parse_tokens(tokens.get(f.name, [])) for x in secs for f in x["frames"]]
            hits = I.moment_games(frames, events)
            if not hits and secs:
                s2 = I.download_section(source, vid, secs[0]["start"] + I.RETRY_SHIFT_S)
                if s2 is not None:
                    fr = I.frames_of(s2)
                    tok2 = I.run_ocr(d)
                    frames = [I.parse_tokens(tok2.get(f.name, [])) for f in fr]
                    hits = I.moment_games(frames, events)
            moments.append({"moment": frac, "games": hits, "frames": len(frames)})
        v = I.verdict([m["games"] for m in moments], cands)
        if not any(m["frames"] for m in moments):
            v = {"status": "not_downloaded", "game": None}
        rec = {"source": source, "video_id": vid, "duration": duration, "candidates": cands, "moments": moments, **v,
               "rule": "PLAN.md D130, D135, D138 (tools.p8_identity) with the narrow guard of P8_level1_identity.md",
               "date": dt.date.today().isoformat()}
        from tools.p8_common import atomic_write
        atomic_write(d / "identity.json", json.dumps(rec, indent=1))
        return rec
    finally:
        I.work_dir = saved


def cmd_run(args) -> dict:                                              # pragma: no cover (network; after the GO)
    import time
    from tools import p8_identity as I
    from tools import p8_search as SR
    from tools.p8_common import REPO, atomic_write
    from export.schemas import find_private
    if not args.go:
        raise SystemExit(f"{WHO}: run waits for the lead's GO on the design review's verdict (pass --go)")
    if os.environ.get("V3_HEAVY_HELD") is None:
        raise SystemExit(f"{WHO}: run inside the heavy-job lock")
    folder = out_dir()
    folder.mkdir(parents=True, exist_ok=True)
    parts = [json.loads(p.read_text()) for p in sorted(parts_dir().glob("*.json"))]
    c = candidates(parts)
    est = projection(len(c["videos"]))["minutes_high"] * 60
    contract = SR.contract_games()
    t0, recs, confirmed = time.time(), {}, []
    for vid, e in sorted(c["videos"].items()):
        if time.time() - t0 > 1.5 * est:
            raise SystemExit(f"{WHO}: past 1.5 times the estimate; stopped")
        meta = SR.probe(e["source"], vid)
        if not format_ok(meta):
            recs[vid] = {"status": "format", "height": meta.get("height"), "vcodec": meta.get("vcodec")}
            continue
        cands = candidate_games(e["teams"], contract)
        if not cands:
            recs[vid] = {"status": "no_candidate"}
            continue
        r = check_video(e["source"], vid, float(meta["duration"]), cands, folder)
        recs[vid] = {k: r.get(k) for k in ("status", "game")}
        if r.get("status") == "confirmed":
            confirmed.append((r["game"], vid))
    admitted = admit_order(confirmed)
    out = {"what": "P8 Level 1 identity pass (docs/research/P8_level1_identity.md); identity only, no position, truth "
                   "or score", "date": dt.date.today().isoformat(), "candidate_videos": len(c["videos"]),
           "left_out": c["left_out"], "verdicts": {k: sum(1 for r in recs.values() if r["status"] == k)
                                                   for k in sorted({r["status"] for r in recs.values()})},
           "confirmed": sorted(confirmed), "admitted": admitted, "cap_per_arena": CAP_PER_ARENA,
           "seconds": round(time.time() - t0, 1)}
    text = json.dumps(out, indent=1)
    if find_private(text):
        raise SystemExit(f"{WHO}: the record holds private data")
    atomic_write(REPO / "reports" / "research" / "p8_level1_identity.json", text)
    atomic_write(folder / "videos.json", json.dumps(recs, indent=1))
    print(json.dumps({k: out[k] for k in ("candidate_videos", "verdicts", "admitted")}, indent=1))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog=WHO)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("count")
    r = sub.add_parser("run")
    r.add_argument("--go", action="store_true", help="only after the lead's GO")
    a = ap.parse_args(argv)
    cmd_count(a) if a.cmd == "count" else cmd_run(a)


if __name__ == "__main__":
    main()
