"""tools/p8_t1g1.py: T1 and G1 after D222 (docs/research/P8_t1g1.md). Report only; stored files and the decided truth.

    python3 -m tools.p8_t1g1 t1                         inside the lock ("p8 t1"): -> reports/research/p8_t1.json
    <frozen CV python> -m tools.p8_t1g1 g1collect GAME  inside the lock ("p8 g1 GAME"), V3_P8_ROOT = work_ref
    python3 -m tools.p8_t1g1 g1report                   -> reports/research/p8_g1.json

T1 reads D214's stored team-bound records through tools.p8_teambound.window_oracles. G1 reads what D207's collect read
(the r23 build's sidecars, the decided truth, the scorecard caches, D205's two-stage assignment) and classifies every
non-referee scorer ghost. Only the two allowed games are read: allowed() refuses every other name, held-out
ones included, before any file is read.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

P8_NO_GAMES = False
WHO = "tools.p8_t1g1"
CHA, BKN = "gsw_cha_2016", "gsw_bkn_2015"
GAMES = (CHA, BKN)
FAILED_E = 0.20                                   # T1: a failed window
WINDOW_SHARE, CROP_RATIO = 0.5, 0.5               # T1 readout
MISS_FT, GHOST_FT, DUP_FT, NEAR_FT = 2.5, 3.0, 6.0, 6.0
COURT_X, COURT_Y, COURT_MARGIN = 94.0, 50.0, 2.0
ZOOM_Q, WIDE_Q, CUT_S = 90, 10, 1.0
REF_LIKE_IOU = 0.1
LEVER_SHARE, LEVER_LOW = 0.02, 0.01
BOOT_N, SEED = 2000, 0
CLASSES = ("P", "A", "B", "C", "D", "E", "F")


def allowed(game: str) -> None:
    from tools.research_testset import refuse_cv_test
    from tools.p8_common import guard
    if game not in GAMES:
        raise SystemExit(f"{WHO}: {game} is not in this item {GAMES}")
    refuse_cv_test([game], WHO)
    guard([game], WHO)


# ── T1 (pure parts) ────────────────────────────────────────────────────────────────────────────────────────────────
def window_colour(rows: list, oracles: dict) -> dict:
    """One window: colour errors c_w = O1's correct minus current's correct, n_w, and per labelled track
    (colour_wrong, crop rows)."""
    from tools.p8_teambound import majority_map, track_majority
    lab = [r for r in rows if r["label"] is not None]
    if not lab:
        return {"n": 0, "c": 0, "tracks": []}
    cur_map = majority_map([(r["cid"], r["label"], r["team"]) for r in lab])
    by_c = {}
    for r in lab:
        by_c.setdefault(r["cid"], []).append(r)
    tracks = []
    for c, rr in sorted(by_c.items()):
        wrong = cur_map[rr[0]["label"]] != track_majority([x["team"] for x in rr])
        tracks.append({"wrong": bool(wrong), "crops": sum(1 for x in rr if x["crop"]), "rows": len(rr)})
    return {"n": len(lab), "c": int(sum(oracles["O1"]) - sum(oracles["current"])), "tracks": tracks}


def t1_readout(windows: list) -> dict:
    """windows: [{n, c, tracks}] of one game -> M1, M2 and the readout (P8_t1g1.md T1)."""
    pos = sum(w["c"] for w in windows if w["c"] > 0)
    failed = [w for w in windows if w["n"] and w["c"] / w["n"] >= FAILED_E]
    m1 = sum(w["c"] for w in failed) / pos if pos else None
    by_c = sorted((w["c"] for w in windows if w["c"] > 0), reverse=True)
    k = max(1, int(round(0.1 * len(windows))))
    top10 = sum(by_c[:k]) / pos if pos else None
    wrong = [t["crops"] for w in windows for t in w["tracks"] if t["wrong"]]
    right = [t["crops"] for w in windows for t in w["tracks"] if not t["wrong"]]
    m2 = (float(np.median(wrong)) / float(np.median(right))) if wrong and right and np.median(right) > 0 else None
    if m1 is not None and m1 >= WINDOW_SHARE:
        reading = "window-level"
    elif m2 is not None and m2 <= CROP_RATIO:
        reading = "crop-limited"
    else:
        reading = "feature-limited"
    return {"colour_errors": pos, "failed_windows": len(failed), "windows": len(windows), "M1_share_in_failed": m1,
            "top10pct_share": top10, "M2_crop_ratio": m2, "wrong_tracks": len(wrong), "right_tracks": len(right),
            "median_crops_wrong": float(np.median(wrong)) if wrong else None,
            "median_crops_right": float(np.median(right)) if right else None, "reading": reading}


def cmd_t1(args) -> dict:
    from tools import p8_rebaseline as RB
    from tools import p8_teambound as TB
    from tools.p8_common import REPO, atomic_write
    from export.schemas import find_private
    if os.environ.get("V3_HEAVY_HELD") is None:
        raise SystemExit(f"{WHO}: run inside the heavy-job lock")
    r = RB.roots()
    want = json.loads(TB.RECORD.read_text())
    out = {"what": "P8 T1: the structure of the team row's colour errors (docs/research/P8_t1g1.md); report only",
           "git": git_head(), "games": {}}
    for g in GAMES:
        allowed(g)
        rec = json.loads((r["ref"] / "teambound" / f"{g}.json").read_text())
        tab = TB.game_tables(rec)
        for k in ("current", "O1"):                  # the gate: D214's record, exactly
            mine, rec_v = tab["acc"][k], reference_acc(want, g, k)
            if rec_v is None or abs(mine - rec_v) > 1e-12:
                raise SystemExit(f"{WHO}: {g} {k} {mine} does not reproduce D214's {rec_v}")
        wins = [window_colour(rec["windows"][s]["rows"], tab["per_window"][s]) for s in sorted(rec["windows"])
                if tab["per_window"][s]["n"]]
        out["games"][g] = {"current": tab["acc"]["current"], "O1": tab["acc"]["O1"], **t1_readout(wins)}
    text = json.dumps(out, indent=1)
    if find_private(text):
        raise SystemExit(f"{WHO}: the record holds private data")
    atomic_write(REPO / "reports" / "research" / "p8_t1.json", text)
    print(json.dumps({g: {k: v for k, v in x.items() if k not in ("current", "O1")} for g, x in out["games"].items()},
                     indent=1))
    return out


def reference_acc(want: dict, game: str, key: str):
    """D214's record value of one oracle on one game (its per-game accuracy table)."""
    for path in (("per_game", game, "accuracy", key),):
        v = want
        for p in path:
            v = v.get(p) if isinstance(v, dict) else None
        if isinstance(v, (int, float)):
            return float(v)
    return None


# ── G1 (pure parts) ────────────────────────────────────────────────────────────────────────────────────────────────
def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def off_court(pt) -> bool:
    x, y = float(pt[0]), float(pt[1])
    return x < -COURT_MARGIN or x > COURT_X + COURT_MARGIN or y < -COURT_MARGIN or y > COURT_Y + COURT_MARGIN


def ghost_flags(k: int, ft, sv, nonref, pii_boxes: set, bbox, refs_f: list) -> dict:
    """One non-referee ghost box k on one frame (frame-level A flags are added in the report)."""
    ft = np.asarray(ft, np.float64).reshape(-1, 2)
    sv = np.asarray(sv, np.float64).reshape(-1, 2)
    d = np.hypot(*(sv - ft[k]).T)
    j = int(np.argmin(d))
    others = [b for b in nonref if b != k]
    dup = bool(d[j] <= DUP_FT and others and np.hypot(*(ft[others] - sv[j]).T).min() <= MISS_FT)
    return {"P": k in pii_boxes, "B": off_court(ft[k]), "C": any(iou(bbox, rr[:4]) >= REF_LIKE_IOU for rr in refs_f),
            "D": dup, "near_ft": float(d[j])}


def classify(fl: dict) -> str:
    """P8_t1g1.md G1: the first class that applies."""
    if fl["P"]:
        return "P"
    if fl.get("a1") or fl.get("a2") or fl.get("a3"):
        return "A"
    if fl["B"]:
        return "B"
    if fl["C"]:
        return "C"
    if fl["D"]:
        return "D"
    return "E" if fl["near_ft"] <= NEAR_FT else "F"


def watch_files(game: str, stems: list, r: dict) -> list:
    """ml-review fix (2026-12-01): the protection watch covers this game's own window files only, as D214 did
    (P8_teambound.md 9.12 (5)), so no file of any other game is hashed."""
    from tools import p8_rebaseline as RB
    allowed(game)
    bad = [s for s in stems if not s.startswith(game + "_")]
    if bad:
        raise SystemExit(f"{WHO}: windows not of {game}: {bad[:3]}")
    files = []
    for s in sorted(stems):
        files += sorted((r["ref"] / "builds" / "r23").glob(f"{s}_*"))
        files += sorted((r["ref"] / "label_build").glob(f"{s}*"))
        files += [r["ref"] / "cache" / "scorecard" / f"{s}.json",
                  RB.truths(r)[game]["current"] / "labels" / game / f"{s}.jsonl"]
    files += [r["ms"] / "truth_accept" / f"{game}.json", r["ref"] / "truth_accept" / f"{game}.json"]
    return files


def watch(game: str, stems: list, r: dict) -> dict:
    from tools import p8_rebaseline as RB
    return {str(p.relative_to(p.anchor)): RB.sha256(p) if p.exists() else "absent" for p in watch_files(game, stems, r)}


def git_head() -> dict:
    from tools.p8_common import REPO
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "tools", "sportvu"], cwd=REPO, capture_output=True,
                           text=True).stdout.strip()
    return {"head": head, "tools_and_sportvu_clean": not dirty}


def g1collect(game: str) -> dict:
    import cv2
    from sportvu import bench as B
    from sportvu.eval import FRAME_MARGIN_PX
    from sportvu.sync import MIRRORS, apply_mirror
    from tools import p8_frozen as F
    from tools import p8_one2one as O
    from tools import p8_pin
    from tools import p8_rebaseline as RB
    from tools import p8_scorecard as S
    from tools.p8_common import atomic_write, guard
    from tools.p8_e1_score import window_stats
    from tools.p8_placecause import cache_gaps
    from tools.research_testset import refuse_cv_test
    allowed(game)
    if os.environ.get("V3_HEAVY_HELD") is None:
        raise SystemExit(f"{WHO}: run inside the heavy-job lock")
    r = RB.roots()
    if Path(os.environ.get("V3_P8_ROOT", "")).expanduser().resolve() != r["ref"].resolve():
        raise SystemExit(f"{WHO}: V3_P8_ROOT must be the reference root")
    head = git_head()
    if not head["tools_and_sportvu_clean"]:
        raise SystemExit(f"{WHO}: tools/ or sportvu/ has uncommitted changes")
    pinned, now = RB.read_json(p8_pin.PIN_FILE), p8_pin.current()
    if any(now[k] != pinned.get(k) for k in now):
        raise SystemExit(f"{WHO}: the scorecard does not match its pin")
    g = F.game_of(game)
    tags = [game, g["sportvu"], g["video_id"]]
    refuse_cv_test(tags, WHO)
    guard(tags, WHO)
    score = RB.read_json(r["ref"] / "rebaseline" / f"score__{game}__current.json")
    root = RB.truths(r)[game]["current"]
    t0 = time.time()
    P = F.install_paths()
    S.load_fixed_constants()
    refs = B.References()
    mirror = F.mirror_of(P, game)
    fx, fy = MIRRORS[mirror]
    mom = S.Moments(json.loads((P["sportvu"] / f"{g['sportvu']}_moments.json").read_text())["moments"])
    events = S.pbp_events(g["sportvu"])
    comp = P["builds"] / "r23"
    P_t = {**P, "labels": root / "labels"}
    wins = sorted((w for w in F.label_windows(P, game) if (comp / f"{w['window']}_frames.json").exists()),
                  key=lambda w: w["window"])
    stems = [w["window"] for w in wins]
    refuse_cv_test(stems, WHO)
    guard(stems, WHO)
    if sorted(score["windows"]) != stems:
        raise SystemExit(f"{WHO}: {game}: the windows differ from D202's score record")
    watched = watch(game, stems, r)                  # ml-review fix: this game's window files only
    frames_out, ghosts_out = [], []
    for wi, w in enumerate(wins):
        s = w["window"]
        for key, p in (("sidecar", comp / f"{s}_frames.json"), ("timemap", P_t["label_build"] / f"{s}_timemap.json"),
                       ("labels", P_t["labels"] / game / f"{s}.jsonl")):
            want = (score.get("hashes") or {}).get(s, {}).get(key)
            if want is None or RB.sha256(p) != want:
                raise SystemExit(f"{WHO}: {s} {key} differs from D202's record")
        why = cache_gaps(P_t, game, w, comp, mom, mirror)
        if why:
            raise SystemExit(f"{WHO}: {s}: the scorecard cache lacks {why}")
        full = S.score_window(P_t, game, w, comp, "camera", mom, mirror, refs, events)
        if "skipped" in full[0]:
            raise SystemExit(f"{WHO}: {s} skipped: {full[0]['skipped']}")
        st = window_stats(full[0])
        scored = {int(o["f"]) for o in full[1]}
        side = json.loads((comp / f"{s}_frames.json").read_text())
        srow = {int(x["frame"]): x for x in side["frames"]}
        sidecar_cls = any("cls" in b for x in srow.values() for b in x["boxes"])
        ident = json.loads((comp / f"{s}_identity.json").read_text()) if (comp / f"{s}_identity.json").exists() else {}
        idmap = {int(k): int(v) for k, v in ident.get("idmap", {}).items()}
        cache = json.loads((P_t["cache"] / "scorecard" / f"{s}.json").read_text())
        refd = {int(k): v for k, v in cache.get("referees", {}).items()}
        wide = {int(k): float(v) for k, v in cache.get("wide", {}).items()}
        cf = sorted(int(k) for k in cache.get("corr", {}))
        cuts = S.cuts_from_corr(cf, [cache["corr"][str(f)] for f in cf])
        tm = json.loads((P_t["label_build"] / f"{s}_timemap.json").read_text())
        fps = float(tm["fps"])
        cap = cv2.VideoCapture(str(P_t["label_build"] / f"{s}.mp4")); W, H = int(cap.get(3)), int(cap.get(4)); cap.release()
        truth, _ = S.truth_rows(P_t, game, w, "camera", mom.index, mirror)
        nb = ng = 0
        for row in truth:
            f = int(row["frame"])
            x = srow.get(f)
            if x is None or f not in scored:
                continue
            d = mom.index.q[row["q"]]
            sv = np.asarray(apply_mirror(d["xy"][row["moment"]], fx, fy), np.float64)
            Ht = np.asarray(row["H_truth"], np.float64).reshape(3, 3)
            px = cv2.perspectiveTransform(sv.astype(np.float32).reshape(-1, 1, 2), np.linalg.inv(Ht)).reshape(-1, 2)
            m = FRAME_MARGIN_PX
            inside = (px[:, 0] > m) & (px[:, 0] < W - m) & (px[:, 1] > m) & (px[:, 1] < H - m)
            boxes = x["boxes"]
            feet = np.array([b["foot_stab"] for b in boxes], np.float32).reshape(-1, 1, 2)
            ft = cv2.perspectiveTransform(feet, Ht).reshape(-1, 2).astype(np.float64) if len(feet) else np.zeros((0, 2))
            is_ref = np.array([(b.get("cls") in ("referee", B.REFEREE_CLASS)) if sidecar_cls else
                               any(B._iou(b["bbox"], dd[:4]) >= B.REF_IOU for dd in refd.get(f, []))
                               for b in boxes], bool)
            nonref = [int(b) for b in np.where(~is_ref)[0]]
            dmin = np.sqrt(((ft[:, None, :] - sv[None, :, :]) ** 2).sum(-1)).min(1) if len(ft) else np.zeros(0)
            ghosts = [k for k in nonref if dmin[k] > GHOST_FT]
            nb += len(nonref); ng += len(ghosts)
            cls = O.frame_classes(ft, sv, inside, is_ref)
            main, _ = O.two_stage(ft, sv, range(len(sv)), nonref, O._assign_all)
            pii = {main[j][0] for j, rec in cls.items() if rec["class"] == "P-ii" and j in main and main[j][2] == "B"}
            frames_out.append({"wi": wi, "f": f, "camera_f": row.get("camera_f"), "wide": wide.get(f),
                               "cut_before": any(0 <= (f - c) / fps <= CUT_S for c in cuts),
                               "nonref": len(nonref), "ghosts": len(ghosts)})
            for k in ghosts:
                fl = ghost_flags(k, ft, sv, nonref, pii, boxes[k]["bbox"], refd.get(f, []))
                tid = boxes[k].get("tid")
                ghosts_out.append({"wi": wi, "f": f, **fl,
                                   "cid": None if tid is None else idmap.get(int(tid), int(tid))})
        want = score["windows"][s]
        if (nb, ng) != (want.get("nr_boxes"), want.get("nr_ghosts")) or (nb, ng) != (st["nr_boxes"], st["nr_ghosts"]):
            raise SystemExit(f"{WHO}: D202 gate failed on {s}: mine {(nb, ng)}, D202 "
                             f"{(want.get('nr_boxes'), want.get('nr_ghosts'))}")
    after = watch(game, stems, r)
    out = {"game": game, "design": "docs/research/P8_t1g1.md", "git": head, "windows": len(stems),
           "watch": {"files": len(watched), "scope": "this game's window files and truth_accept records"},
           "gate": {"passes": True, "fields": ["nr_boxes", "nr_ghosts"]}, "frames": frames_out, "ghosts": ghosts_out,
           "manifest_unchanged": after == watched, "seconds": round(time.time() - t0, 1)}
    d = r["ref"] / "t1g1"
    d.mkdir(exist_ok=True)
    atomic_write(d / f"{game}.json", json.dumps(out))
    print(json.dumps({k: out[k] for k in ("game", "windows", "gate", "manifest_unchanged", "seconds")}))
    if after != watched:
        raise SystemExit(f"{WHO}: protected files changed")
    return out


def add_frame_flags(frames: list, ghosts: list) -> None:
    """A per game: a1 camera_f in the top decile of scored frames, a2 wide in the bottom decile, a3 a cut before."""
    cf = [x["camera_f"] for x in frames if x["camera_f"] is not None]
    wd = [x["wide"] for x in frames if x["wide"] is not None]
    hi = float(np.percentile(cf, ZOOM_Q)) if cf else None
    lo = float(np.percentile(wd, WIDE_Q)) if wd else None
    fl = {}
    for x in frames:
        a1 = hi is not None and x["camera_f"] is not None and x["camera_f"] >= hi
        a2 = lo is not None and x["wide"] is not None and x["wide"] <= lo
        fl[(x["wi"], x["f"])] = {"a1": bool(a1), "a2": bool(a2), "a3": bool(x["cut_before"])}
        x["A"] = bool(a1 or a2 or x["cut_before"])
    for gst in ghosts:
        gst.update(fl[(gst["wi"], gst["f"])])


def shares(frames: list, ghosts: list, n_w: int, seed: int = SEED) -> dict:
    """Per class: ghosts of that class per non-referee box, with a window-cluster bootstrap interval."""
    nb = np.zeros(n_w)
    for x in frames:
        nb[x["wi"]] += x["nonref"]
    cnt = {c: np.zeros(n_w) for c in CLASSES}
    for gst in ghosts:
        cnt[classify(gst)][gst["wi"]] += 1
    rng = np.random.default_rng(seed)
    picks = [rng.integers(0, n_w, n_w) for _ in range(BOOT_N)]
    out = {}
    for c in CLASSES:
        v = [cnt[c][p].sum() / nb[p].sum() for p in picks if nb[p].sum()]
        out[c] = {"count": int(cnt[c].sum()), "per_box": float(cnt[c].sum() / nb.sum()) if nb.sum() else None,
                  "interval": [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if v else None}
    out["all"] = {"count": len(ghosts), "boxes": int(nb.sum()), "per_box": len(ghosts) / nb.sum() if nb.sum() else None}
    return out


def lever_candidates(sh: dict) -> list:
    return [c for c in CLASSES if c != "P" and sh[c]["per_box"] is not None and sh[c]["per_box"] >= LEVER_SHARE
            and sh[c]["interval"] and sh[c]["interval"][0] >= LEVER_LOW]


def g1report(args) -> dict:
    from tools import p8_rebaseline as RB
    from tools.p8_common import REPO, atomic_write
    from export.schemas import find_private
    r = RB.roots()
    out = {"what": "P8 G1: ghosts beyond the placement row (docs/research/P8_t1g1.md); report only", "games": {}}
    allf, allg, off = [], [], 0
    for g in GAMES:
        allowed(g)
        rec = json.loads((r["ref"] / "t1g1" / f"{g}.json").read_text())
        if not rec["gate"]["passes"] or not rec["manifest_unchanged"]:
            raise SystemExit(f"{WHO}: {g}'s collect did not pass its gate")
        add_frame_flags(rec["frames"], rec["ghosts"])
        sh = shares(rec["frames"], rec["ghosts"], rec["windows"])
        hits_on_A = sum(x["nonref"] - x["ghosts"] for x in rec["frames"] if x["A"])
        hits = sum(x["nonref"] - x["ghosts"] for x in rec["frames"])
        persist = {}
        for gst in rec["ghosts"]:
            persist[(gst["wi"], gst["cid"])] = persist.get((gst["wi"], gst["cid"]), 0) + 1
        pv = [persist[(gst["wi"], gst["cid"])] for gst in rec["ghosts"] if gst["cid"] is not None]
        subs = {}
        for gst in rec["ghosts"]:
            if classify(gst) == "A":
                key = "+".join(k for k in ("a1", "a2", "a3") if gst[k])
                subs[key] = subs.get(key, 0) + 1
        out["games"][g] = {"shares": sh, "P_share_of_ghosts": sh["P"]["count"] / max(1, sh["all"]["count"]),
                           "A_subflags": dict(sorted(subs.items())), "collect_seconds": rec["seconds"],
                           "watch_files": (rec.get("watch") or {}).get("files"),
                           "A_collateral_share_of_non_ghost_boxes": hits_on_A / hits if hits else None,
                           "ghost_track_frames_quantiles_10_50_90": [float(q) for q in np.quantile(pv, [0.1, 0.5, 0.9])]
                           if pv else None, "git": rec["git"], "seconds": rec["seconds"]}
        for x in rec["frames"]:
            allf.append({**x, "wi": x["wi"] + off})
        for gst in rec["ghosts"]:
            allg.append({**gst, "wi": gst["wi"] + off})
        off += rec["windows"]
    pooled = shares(allf, allg, off)
    out["pooled"] = {"shares": pooled, "P_share_of_ghosts": pooled["P"]["count"] / max(1, pooled["all"]["count"]),
                     "D207_compare": 0.577, "lever_candidates": lever_candidates(pooled)}
    out["reading"] = ("lever candidates: " + ", ".join(out["pooled"]["lever_candidates"])) if \
        out["pooled"]["lever_candidates"] else "no class qualifies: the ghost row beyond placement is a measured limit"
    text = json.dumps(out, indent=1)
    if find_private(text):
        raise SystemExit(f"{WHO}: the record holds private data")
    atomic_write(REPO / "reports" / "research" / "p8_g1.json", text)
    print(json.dumps({"pooled": {c: pooled[c] for c in CLASSES + ("all",)}, "reading": out["reading"]}, indent=1))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog=WHO)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("t1")
    c = sub.add_parser("g1collect")
    c.add_argument("game")
    sub.add_parser("g1report")
    a = ap.parse_args(argv)
    if a.cmd == "t1":
        cmd_t1(a)
    elif a.cmd == "g1collect":
        g1collect(a.game)
    else:
        g1report(a)


if __name__ == "__main__":
    main()
