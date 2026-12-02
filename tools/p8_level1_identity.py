"""tools/p8_level1_identity.py: the identity-only pass on D85-class candidates (docs/research/P8_level1_identity.md,
D227 (3)). The narrow entry point: it admits only D85-arena games that are not S1's, and refuses spent, development
and hou_cle_2016 ids. S1's games and videos are recognised through tools.research_testset's own checks (refuse_test
and refuse_cv_test), never named here. It reads no tracking position, truth or score: only video metadata, three
short scorebug sections per video, easyocr tokens and the 2015-16 play-by-play of every meeting of the video's two
teams. It never calls a CV door, and tools.p8_identity's guarded check() and batch() are not used or changed.

    python3 -m tools.p8_level1_identity count     the Track A search parts only (metadata already on disk)
    python3 -m tools.p8_level1_identity list --go one format probe per candidate (no download) -> the candidate list,
                                                  committed with its hash before any section is downloaded
    python3 -m tools.p8_level1_identity run --go  inside the lock ("p8 level1 identity"), only videos on the
                                                  committed list

Sections and tokens go to their own root, a sibling of the sealed test root and outside the P8 workspace:
$V3_P8_L1ID_ROOT, default <home>/Developer/nba-v3-worktrees/_p8-l1identity. Nothing there is ever deleted.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
from pathlib import Path

WHO = "tools.p8_level1_identity"
P8_NO_GAMES = False
D85_HOMES = ("MIA", "TOR", "LAC", "LAL")
ARENA_OF = {"MIA": "MIA", "TOR": "TOR", "LAC": "Staples", "LAL": "Staples"}
HOU_IDS = ("01.15.2016.CLE.at.HOU", "XDdGwBq0KB8", "hou_cle_2016")      # reserved (D203), refused here
KNOWN_REUPLOADS = ("5ehjglPdY2g",)      # P8_FEASIBILITY.md: a re-upload of gsw_bkn_2015 (guard fix, 2026-12-01)
CAP_PER_ARENA = 3                                                   # S1's games count (the design's 3.5)
S1_PER_ARENA = {"MIA": 2, "TOR": 1, "Staples": 1}                   # counts only; S1's ids are never named
FULL_MIN_S = 2400                                                   # sportvu.manifest.MIN_BROADCAST_S, frozen
MIN_PER_VIDEO, MAX_PER_VIDEO = 2.0, 4.0                             # minutes, Track A's identity runs
LIST_FILE = "p8_level1_identity_candidates.json"
RULE = "PLAN.md D130, D135, D138 (tools.p8_identity) with P8_level1_identity.md's guard and inclusion rule"
RESUME_CAP_S = 120 * 60                                            # the second run's cap, set before any verdict is used


def home_of(game: str) -> str:
    return game.rsplit(".at.", 1)[1].upper()


def is_s1_game(game: str) -> bool:
    """True when the game is one of S1's, by research_testset.refuse_test on the broadcast CV source (exact ids)."""
    from tools import research_testset as R
    try:
        R.refuse_test([game], WHO, source=R.BROADCAST_CV)
    except SystemExit:
        return True
    return False


def is_s1_video(vid: str) -> bool:
    """True only when the id is exactly one of S1's videos. refuse_test (exact game ids) cannot hold a video id, so the
    video is recognised by refuse_cv_test on the id behind a one-letter prefix: the prefix defeats the home-code tag
    rule (an id that merely starts "mia_" is not S1's), a YouTube or Bilibili id holds no ".at." arena token, and a test
    video id is found inside the prefixed id only when the id is that video."""
    from tools import research_testset as R
    vid = str(vid)
    try:
        R.refuse_test([vid], WHO, source=R.BROADCAST_CV)
    except SystemExit:
        return True
    if ".at." in vid:
        return False
    try:
        R.refuse_cv_test(["x" + vid], WHO)
    except SystemExit:
        return True
    return False


def track_a_confirmed_videos() -> set:
    """Videos Track A's identity check confirmed as a game (P8_step0.md; the workspace's identity records). All are
    training-class development or new-arena uploads, re-uploads included."""
    from tools.p8_common import p8_root
    out = set()
    for f in sorted((p8_root() / "identity").glob("*/identity.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if d.get("status") == "confirmed" and d.get("video_id"):
            out.add(str(d["video_id"]))
    return out


def dev_upload_ids() -> set:
    """Guard fix (2026-12-01): development game ids and every known development upload, not only the registered one:
    dev_games(), Track A's confirmed uploads and P8_FEASIBILITY.md's known re-uploads."""
    from tools.p8_common import dev_games
    dev = dev_games()
    return ({str(x) for g in dev.values() for x in (g.get("sportvu"), g.get("video_id")) if x} | set(dev)
            | track_a_confirmed_videos() | set(KNOWN_REUPLOADS))


def refuse(items: list) -> None:
    """The narrow guard for video ids and listing games: spent held-out items, development games and every known
    development upload, hou_cle_2016 and S1's videos are refused."""
    from analytics.eval import is_heldout_game
    dev_ids = dev_upload_ids()
    for i in map(str, items):
        if is_heldout_game(i):
            raise SystemExit(f"{WHO}: spent held-out item {i}")
        if any(d and d in i for d in dev_ids):
            raise SystemExit(f"{WHO}: development item {i}")
        if any(h.lower() in i.lower() for h in HOU_IDS):
            raise SystemExit(f"{WHO}: hou_cle_2016 item {i} is reserved (D203)")
        if ".at." not in i and is_s1_video(i):
            raise SystemExit(f"{WHO}: an S1 video; its identity is checked in stage T")


def admits(game: str) -> bool:
    """A confirmed game is admitted only if it is a D85-arena game (home MIA, TOR, LAC or LAL) and not S1's."""
    return home_of(game) in D85_HOMES and not is_s1_game(game)


def out_root() -> Path:
    """Sections and tokens: a root of their own, outside DATA_ROOT, the repository and the P8 workspace."""
    from tools.p8_common import check_outside, p8_root
    root = check_outside(Path(os.environ.get("V3_P8_L1ID_ROOT") or
                              Path.home() / "Developer" / "nba-v3-worktrees" / "_p8-l1identity"))
    work = p8_root().resolve()
    if root == work or work in root.parents or root in work.parents:
        raise SystemExit(f"{WHO}: {root} and the P8 workspace must not contain each other")
    return root


def parts_dir() -> Path:
    from tools.p8_common import p8_root
    return p8_root() / "search" / "parts"


def candidates(parts: list) -> dict:
    """Track A's search parts of D85-class games -> distinct candidate videos {video: {source, listed_under, teams,
    key}}. key is the fixed listing order (the part's index in sorted file order, the source's order in the part, the
    candidate's index); a video's key is its first listing. Parts of S1 games, S1 videos, refused ids and condensed
    listings are left out and counted."""
    vids, left = {}, {"s1_video": 0, "refused": 0, "condensed": 0, "s1_or_non_arena_game": 0}
    for pi, p in enumerate(parts):
        if p.get("class") != "d85_test":
            continue
        if not admits(p["game"]):
            left["s1_or_non_arena_game"] += 1
            continue
        for si, (source, s) in enumerate(p.get("sources", {}).items()):
            for ci, c in enumerate(s.get("candidate_ids", [])):
                vid = c["id"]
                if c.get("length") != "full":
                    left["condensed"] += 1
                    continue
                if is_s1_video(vid):
                    left["s1_video"] += 1
                    continue
                try:
                    refuse([vid])
                except SystemExit:
                    left["refused"] += 1
                    continue
                e = vids.setdefault(vid, {"source": source, "listed_under": [], "teams": set(), "key": (pi, si, ci)})
                e["listed_under"].append(p["game"])
                e["teams"] |= {p["away"], p["home"]}
    for e in vids.values():
        e["teams"] = sorted(e["teams"])
        e["key"] = list(e["key"])
    return {"videos": vids, "left_out": left}


def meetings(teams: list, contract: dict) -> list:
    """D138's uniqueness: every meeting of the two teams in the window, in either order (training and non-S1 D85
    games), with spent games, broken archives, S1's games and the reserved game left out, so the pass reads no test or
    reserved game's data before sealing (the lead, 2026-12-01). A video must name exactly two teams."""
    from analytics.eval import is_heldout_game
    if len(teams) != 2:
        raise SystemExit(f"{WHO}: a video must name exactly two teams, not {teams}")
    a, b = teams
    return sorted(n for n, g in contract.items() if g.get("status") == "ok" and {g.get("away"), g.get("home")} == {a, b}
                  and not is_heldout_game(n) and not is_s1_game(n) and not is_reserved(n))


def is_reserved(name: str) -> bool:
    """The reserved game (hou_cle_2016, D203), by the guard's own HOU_IDS; none of its files is read."""
    return any(h.lower() in str(name).lower() for h in HOU_IDS)


def format_verdict(meta: dict) -> str:
    """ok, or why not: a full broadcast is at least FULL_MIN_S long, at least 720p, avc1."""
    if meta.get("error"):
        return "probe_error"
    if (meta.get("duration") or 0) < FULL_MIN_S:
        return "short"
    if (meta.get("height") or 0) < 720:
        return "low_res"
    if not str(meta.get("vcodec") or "").startswith("avc1"):
        return "not_avc1"
    return "ok"


def list_hash(rows: list) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def projection(n_videos: int) -> dict:
    return {"videos": n_videos, "minutes_low": round(n_videos * MIN_PER_VIDEO, 1),
            "minutes_high": round(n_videos * MAX_PER_VIDEO, 1)}


def cmd_count(args) -> dict:
    parts = [json.loads(p.read_text()) for p in sorted(parts_dir().glob("*.json"))]
    c = candidates(parts)
    by_arena = {}
    for vid, e in c["videos"].items():
        for gname in e["listed_under"]:
            by_arena.setdefault(ARENA_OF[home_of(gname)], set()).add(vid)
    out = {"candidate_videos": len(c["videos"]), "left_out": c["left_out"],
           "videos_by_arena": {a: len(v) for a, v in sorted(by_arena.items())}, "projection": projection(len(c["videos"]))}
    print(json.dumps(out, indent=1))
    return out


def cmd_list(args) -> dict:                                             # pragma: no cover (network metadata)
    """One format probe per candidate (yt-dlp -j, no download) -> the candidate list, written to reports/research for
    commit before any section is downloaded."""
    from tools import p8_search as SR
    from tools.p8_common import REPO, atomic_write
    from export.schemas import find_private
    if not args.go:
        raise SystemExit(f"{WHO}: list waits for the lead's GO (pass --go)")
    parts = [json.loads(p.read_text()) for p in sorted(parts_dir().glob("*.json"))]
    c = candidates(parts)
    contract = SR.contract_games()
    rows = []
    for vid, e in sorted(c["videos"].items(), key=lambda kv: kv[1]["key"]):
        row = {"video": vid, "source": e["source"], "key": e["key"], "listed_under": e["listed_under"],
               "teams": e["teams"]}
        if len(e["teams"]) != 2:                     # listings under different matchups: left out, not probed
            rows.append({**row, "meetings": [], "duration": None, "height": None, "vcodec": None,
                         "format": "teams_ambiguous"})
            continue
        meta = SR.probe(e["source"], vid)
        rows.append({**row, "meetings": meetings(e["teams"], contract), "duration": meta.get("duration"),
                     "height": meta.get("height"), "vcodec": meta.get("vcodec"), "format": format_verdict(meta)})
    out = {"what": "P8 Level 1 identity pass: the candidate list, committed before any section download",
           "date": dt.date.today().isoformat(), "rows": rows, "left_out": c["left_out"], "sha256": list_hash(rows)}
    text = json.dumps(out, indent=1)
    if find_private(text):
        raise SystemExit(f"{WHO}: the list holds private data")
    atomic_write(REPO / "reports" / "research" / LIST_FILE, text)
    print(json.dumps({"rows": len(rows), "by_verdict": {k: sum(r["format"] == k for r in rows)
                                                       for k in sorted({r["format"] for r in rows})},
                      "sha256": out["sha256"]}))
    return out


def committed_list() -> dict:
    """The candidate list, only if its hash holds and it is committed unchanged in git."""
    from tools.p8_common import REPO
    p = REPO / "reports" / "research" / LIST_FILE
    rel = str(p.relative_to(REPO))
    lst = json.loads(p.read_text())
    if list_hash(lst["rows"]) != lst["sha256"]:
        raise SystemExit(f"{WHO}: the candidate list does not match its hash")
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=REPO, capture_output=True).returncode == 0
    dirty = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=REPO, capture_output=True,
                           text=True).stdout.strip()
    if not tracked or dirty:
        raise SystemExit(f"{WHO}: the candidate list is not committed unchanged")
    return lst


def download_section(source: str, vid: str, start: int, d: Path) -> Path | None:
    """tools.p8_identity.download_section's command, into the folder d (the pass's own root)."""
    from harvest_driver import YTDLP_FMT, ytdlp_pot_args
    from sportvu.manifest import YTDLP
    from tools.p8_identity import SECTION_S, video_url
    out = d / ("s%06d.mp4" % start)
    if out.exists():
        return out
    fmt = YTDLP_FMT if source == "youtube" else "bv*[height<=720]+ba/b[height<=720]"
    extra = ytdlp_pot_args() if source == "youtube" else []
    cmd = [YTDLP, "--no-update", "-q", "--no-warnings", "--js-runtimes", "node", *extra,
           "-f", fmt, "--download-sections", "*%d-%d" % (start, start + SECTION_S), "--force-keyframes-at-cuts",
           "--merge-output-format", "mp4", "-o", str(d / ("s%06d.part.%%(ext)s" % start)), video_url(source, vid)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    part = d / ("s%06d.part.mp4" % start)
    if r.returncode != 0 or not part.exists():
        return None
    os.replace(part, out)
    return out


def decide(verdict: dict) -> str:
    """D138 then the inclusion rule: admitted only when the unique match is a non-S1 D85-arena game."""
    if verdict.get("status") != "confirmed":
        return verdict.get("status") or "rejected"
    g = verdict["game"]
    if is_s1_game(g):
        return "confirmed_s1_not_admitted"
    if home_of(g) not in D85_HOMES:
        return "confirmed_other_not_admitted"
    return "confirmed_admissible"


def check_video(row: dict, folder: Path) -> dict:
    """D130, D135 and D138 (tools.p8_identity's parsing, matching, OCR worker and verdict, unchanged) on one listed
    video, with the narrow guard."""
    from tools import p8_identity as I
    from tools.p8_common import atomic_write
    from tools.p8_scorebug import pbp
    refuse([row["video"]])
    cands = list(row["meetings"])
    events = {g: pbp(g) for g in cands}
    d = (folder / f"{row['source']}_{row['video']}").resolve()
    d.mkdir(parents=True, exist_ok=True)
    sections = []
    for frac in I.MOMENTS:
        start = int(frac * row["duration"])
        for st in (start, start + I.RETRY_SHIFT_S):
            sec = download_section(row["source"], row["video"], st, d)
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
            s2 = download_section(row["source"], row["video"], secs[0]["start"] + I.RETRY_SHIFT_S, d)
            if s2 is not None:
                fr = I.frames_of(s2)
                tok2 = I.run_ocr(d)
                frames = [I.parse_tokens(tok2.get(f.name, [])) for f in fr]
                hits = I.moment_games(frames, events)
        moments.append({"moment": frac, "games": hits, "frames": len(frames)})
    v = I.verdict([m["games"] for m in moments], cands)
    if not any(m["frames"] for m in moments):
        v = {"status": "not_downloaded", "game": None}
    rec = {**{k: row[k] for k in ("video", "source", "key", "listed_under")}, "meetings": cands, "moments": moments,
           **v, "decision": decide(v), "date": dt.date.today().isoformat(),
           "rule": RULE}
    atomic_write(d / "identity.json", json.dumps(rec, indent=1))
    return rec


def admit_order(admissible: list) -> list:
    """Inclusion rule 5: admissible (game, video, key) in game-date order, until each arena holds CAP_PER_ARENA games
    counting S1's; the same game twice keeps the video with the earlier listing key."""
    def date_key(g):
        m, dd, y = g.split(".")[:3]
        return (int(y), int(m), int(dd))
    best = {}
    for game, vid, key in admissible:
        if game not in best or list(key) < list(best[game][1]):
            best[game] = (vid, key)
    held, out = dict(S1_PER_ARENA), []
    for game in sorted(best, key=date_key):
        a = ARENA_OF[home_of(game)]
        if held.get(a, 0) < CAP_PER_ARENA:
            held[a] = held.get(a, 0) + 1
            out.append((game, best[game][0]))
    return out


def reusable(rec, row: dict) -> bool:
    """A finished identity.json is reused only if it is whole and belongs to the committed row: the same video, key,
    listed_under and rule, three moments, a status and a decision. Anything else is redone."""
    if not isinstance(rec, dict):
        return False
    same = (rec.get("video") == row["video"] and list(rec.get("key") or []) == list(row["key"])
            and rec.get("listed_under") == row["listed_under"] and rec.get("rule") == RULE)
    whole = (len(rec.get("moments") or []) == 3 and bool(rec.get("status")) and bool(rec.get("decision"))
             and rec.get("decision") == decide(rec))
    return same and whole


def load_finished(row: dict, folder: Path):
    p = folder / f"{row['source']}_{row['video']}" / "identity.json"
    try:
        rec = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    return rec if reusable(rec, row) else None


GUARD_FIX_NOTE = "excluded: development re-upload (guard fix, 2026-12-01)"


def rejection_reason(rec: dict) -> str:
    """Read-only description of a rejected video's stored moments; it changes no verdict and no rule."""
    ms = rec.get("moments") or []
    if not any(m.get("frames") for m in ms):
        return "no_frames_read"
    hit = [m for m in ms if m.get("games")]
    if not hit:
        return "frames_but_no_meeting_hit"
    games = {g for m in hit for g in m["games"]}
    if len(games) > 1:
        return "different_meetings_at_different_moments"
    return "one_meeting_hit_at_only_1_or_2_moments"


def compile_record(rows: list, folder: Path, exclude_refused: bool = True) -> dict:
    """The record over every ok row of the committed list, from stored identity.json files only (no network, no
    re-run): a row whose video the guard now refuses is excluded; any other row needs a whole matching file."""
    per, recs = {}, []
    for row in rows:
        if exclude_refused:
            try:
                refuse([row["video"]])
            except SystemExit:
                per[row["video"]] = GUARD_FIX_NOTE
                continue
        rec = load_finished(row, folder)
        if rec is None:
            raise SystemExit(f"{WHO}: no whole stored identity.json for a listed video; nothing is compiled")
        per[row["video"]] = rec["decision"]
        recs.append(rec)
    admitted = admit_order([(r["game"], r["video"], r["key"]) for r in recs
                            if r["decision"] == "confirmed_admissible"])
    reasons = {}
    for r in recs:
        if r["decision"] == "rejected":
            k = rejection_reason(r)
            reasons[k] = reasons.get(k, 0) + 1
    decisions = {}
    for v in per.values():
        decisions[v] = decisions.get(v, 0) + 1
    return {"rows": len(rows), "decisions": dict(sorted(decisions.items())), "admitted": admitted,
            "rejection_reasons_read_only": dict(sorted(reasons.items())), "per_video": per}


AS_RUN_NOTE = ("a development re-upload (5ehjglPdY2g, the gsw_bkn_2015 re-upload) slipped the guard and was checked in "
               "run 2; rejected; it could not be admitted (BKN at GSW is not among its meetings, which exclude S1). The "
               "guard fix of 2026-12-01 now refuses it; it is not applied retroactively, so the verdict counts stay as run")


def cmd_record(args) -> dict:
    """Compile the repository record from the stored identity.json files (the lead, 2026-12-01). With --as-run, the
    record of run 2 (the commit given by --base) stands as run: its decisions and admitted games are recomputed from the
    stored files without the guard's exclusion and must equal it; only the note and a read-only reason field are
    added."""
    import subprocess as sp
    from tools.p8_common import REPO, atomic_write
    from export.schemas import find_private
    lst = committed_list()
    rows = [r for r in lst["rows"] if r["format"] == "ok"]
    if args.as_run:
        rel = "reports/research/p8_level1_identity.json"
        base = json.loads(sp.run(["git", "show", f"{args.base}:{rel}"], cwd=REPO, capture_output=True, text=True,
                                 check=True).stdout)
        rec = compile_record(rows, out_root(), exclude_refused=False)
        if rec["decisions"] != base["decisions"] or [list(a) for a in rec["admitted"]] != base["admitted"]:
            raise SystemExit(f"{WHO}: the stored files do not reproduce the record at {args.base}")
        out = {**base, "note": AS_RUN_NOTE, "rejection_reasons_read_only": rec["rejection_reasons_read_only"],
               "annotated": f"note and read-only reasons added to the record of {args.base}; nothing else changed"}
        text = json.dumps(out, indent=1)
        if find_private(text):
            raise SystemExit(f"{WHO}: the record holds private data")
        atomic_write(REPO / rel, text)
        print(json.dumps({k: out[k] for k in ("decisions", "admitted", "rejection_reasons_read_only")}, indent=1))
        return out
    rec = compile_record(rows, out_root())
    out = {"what": "P8 Level 1 identity pass (docs/research/P8_level1_identity.md); identity only, no position, truth "
                   "or score; compiled from the stored identity.json files, no network and no re-run",
           "date": dt.date.today().isoformat(), "list_sha256": lst["sha256"], **rec, "cap_per_arena": CAP_PER_ARENA,
           "runs": "run 1 (cap at 24), run 2 (the remaining video), then this compilation"}
    text = json.dumps(out, indent=1)
    if find_private(text):
        raise SystemExit(f"{WHO}: the record holds private data")
    atomic_write(REPO / "reports" / "research" / "p8_level1_identity.json", text)
    print(json.dumps({k: out[k] for k in ("rows", "decisions", "admitted", "rejection_reasons_read_only")}, indent=1))
    return out


def cmd_run(args) -> dict:                                              # pragma: no cover (network; after the GO)
    import time
    from tools.p8_common import REPO, atomic_write
    from export.schemas import find_private
    if not args.go:
        raise SystemExit(f"{WHO}: run waits for the lead's GO on the design review's verdict (pass --go)")
    if os.environ.get("V3_HEAVY_HELD") is None:
        raise SystemExit(f"{WHO}: run inside the heavy-job lock")
    lst = committed_list()
    rows = [r for r in lst["rows"] if r["format"] == "ok"]
    folder = out_root()
    folder.mkdir(parents=True, exist_ok=True)
    cap = RESUME_CAP_S if args.resume else 1.5 * projection(len(rows))["minutes_high"] * 60
    t0, recs, reused = time.time(), [], 0
    for row in rows:
        old = load_finished(row, folder) if args.resume else None
        if old is not None:
            recs.append(old)
            reused += 1
            continue
        if time.time() - t0 > cap:
            raise SystemExit(f"{WHO}: past the {cap / 60:.0f}-minute cap; stopped")
        recs.append(check_video(row, folder))
    admissible = [(r["game"], r["video"], r["key"]) for r in recs if r["decision"] == "confirmed_admissible"]
    admitted = admit_order(admissible)
    out = {"what": "P8 Level 1 identity pass (docs/research/P8_level1_identity.md); identity only, no position, truth "
                   "or score", "date": dt.date.today().isoformat(), "list_sha256": lst["sha256"],
           "videos_checked": len(recs), "decisions": {k: sum(r["decision"] == k for r in recs)
                                                      for k in sorted({r["decision"] for r in recs})},
           "admitted": admitted, "cap_per_arena": CAP_PER_ARENA, "seconds": round(time.time() - t0, 1),
           "runs": 2 if args.resume else 1, "resumed": reused, "checked_this_run": len(recs) - reused}
    text = json.dumps(out, indent=1)
    if find_private(text):
        raise SystemExit(f"{WHO}: the record holds private data")
    atomic_write(REPO / "reports" / "research" / "p8_level1_identity.json", text)
    print(json.dumps({k: out[k] for k in ("videos_checked", "decisions", "admitted")}, indent=1))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog=WHO)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("count")
    rc = sub.add_parser("record")
    rc.add_argument("--as-run", action="store_true", help="keep the run record of --base, add the note and reasons")
    rc.add_argument("--base", default="1b81bde9")
    sub.add_parser("list").add_argument("--go", action="store_true", help="only after the lead's GO")
    r = sub.add_parser("run")
    r.add_argument("--go", action="store_true", help="only after the lead's GO")
    r.add_argument("--resume", action="store_true", help="reuse whole identity.json files of committed rows; 120 min cap")
    a = ap.parse_args(argv)
    {"count": cmd_count, "list": cmd_list, "run": cmd_run, "record": cmd_record}[a.cmd](a)


if __name__ == "__main__":
    main()
