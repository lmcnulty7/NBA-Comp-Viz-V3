"""tools/p8_d2s.py: D2-S, the stored-file bound that replaces D2's build run (docs/research/P8_d2_falsifier.md section
8, registered at bc7d8bb0 before this tool). Report only; stored files on the system python; no lock, no video, no new
disk use.

    python3 -m tools.p8_d2s run      -> reports/research/p8_d2s.json

Per sampled stage 1 frame in D209's 31 pilot windows: the union of r23_post and the held teacher's boxes (at 0.1471,
court-filtered through r23's own sidecar H, referee-masked, joining only where no r23 box overlaps at IoU 0.5), the C1
misses it reaches one to one at 2.5 ft (feet through H_truth), scaled to the windows' full C1 counts and divided by
D202's in-frame players on the pilot windows (full transfer). Only gsw_cha_2016 and gsw_bkn_2015 are read.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

P8_NO_GAMES = False
WHO = "tools.p8_d2s"
GAMES = ("gsw_cha_2016", "gsw_bkn_2015")
MERGE_IOU = 0.5
REF_IOU = 0.5
GATE_GAME, GATE_POOLED = -0.010, -0.020          # D183's gate, on the point estimates (section 8.4)
UNDETERMINED = ("gsw_cha_2016_s01_w05", "gsw_cha_2016_s03_w02", "gsw_cha_2016_s06_w02", "gsw_cha_2016_s07_w06",
                "gsw_bkn_2015_s00_w05")          # posefoot stage A, fewer than 10 eligible frames (D210)
BOOT_N, SEED = 2000, 0
KINDS = ("union", "union_unmasked", "teacher_alone", "r23_post", "floor", "union_beyond_post", "union_beyond_floor")


def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def teacher_kept(teacher: list, H_side, referees: list, mask: bool) -> list:
    """8.2: teacher boxes at TEACHER_CONF or more, court-filtered through r23's sidecar H (none without one), then
    (when mask) without those overlapping an r23 referee box at REF_IOU or more."""
    from tools import p8_c1reach as C
    from tools.p8_recallcause import feet_of
    if H_side is None:
        return []
    tb = [b for b in teacher if b[4] >= C.TEACHER_CONF]
    if not tb:
        return []
    keep = C.court_keep(feet_of(tb, np.asarray(H_side, np.float64).reshape(3, 3)))
    tb = [b for b, k in zip(tb, keep) if k]
    if mask:
        tb = [b for b in tb if not any(iou(b, r) >= REF_IOU for r in referees)]
    return tb


def merge(r23_post: list, tb: list) -> tuple:
    """8.2: r23 has priority; a teacher box joins only where no r23 box overlaps it at MERGE_IOU or more.
    -> (union, joined teacher boxes)."""
    joined = [t for t in tb if not any(iou(t, r) >= MERGE_IOU for r in r23_post)]
    return list(r23_post) + joined, joined


def frame_marks(frame: dict, teacher: list, H_side, referees: list) -> list:
    """Per C1 miss of one sampled frame: which box sets reach it (one to one at 2.5 ft, feet through H_truth)."""
    from tools import p8_c1reach as C
    from tools.p8_recallcause import feet_of
    sv = np.asarray(frame["sv"], np.float64)
    Ht = np.asarray(frame["Ht"], np.float64)
    post = frame["r23_post"]
    floor = post + [b for b in frame["r23_low"] if b[4] >= C.FLOOR_CONF]
    tm, tu = teacher_kept(teacher, H_side, referees, True), teacher_kept(teacher, H_side, referees, False)
    um, _ = merge(post, tm)
    uu, _ = merge(post, tu)
    sets = {k: C.matched(feet_of(b, Ht), sv) if b else set() for k, b in
            (("union", um), ("union_unmasked", uu), ("teacher_alone", tm), ("r23_post", post), ("floor", floor))}
    out = []
    for m in frame["c1"]:
        j = m["player"]
        d = {k: j in s for k, s in sets.items()}
        d["union_beyond_post"] = d["union"] and not d["r23_post"]
        d["union_beyond_floor"] = d["union"] and not d["floor"]
        out.append({"subclass": m["subclass"], "unit": m["unit"], **d})
    return out


def scale(marks_by_window: dict, per_window: dict) -> dict:
    """Per window: scaled counts per kind (k = the window's full C1 count / its sampled misses, as D216)."""
    out = {}
    for s, marks in marks_by_window.items():
        k = per_window[s]["n"] / len(marks) if marks else 0.0
        out[s] = {kind: k * sum(m[kind] for m in marks) for kind in KINDS}
        out[s]["n_c1"] = k * len(marks)
        out[s]["by_subclass"] = {}
        for m in marks:
            b = out[s]["by_subclass"].setdefault(m["subclass"], {"n": 0.0, "union": 0.0, "teacher_alone": 0.0})
            b["n"] += k; b["union"] += k * m["union"]; b["teacher_alone"] += k * m["teacher_alone"]
    return out


def bound(scaled_w: dict, n_in_w: dict, games: tuple = GAMES) -> dict:
    """U per kind: -(scaled reached) / in-frame players, per game and pooled, with a window-cluster interval."""
    out = {}
    for g in games + ("pooled",):
        ws = sorted(s for s in scaled_w if g == "pooled" or s.startswith(g + "_"))
        n = sum(n_in_w[s] for s in ws)
        rng = np.random.default_rng(SEED)
        picks = [rng.integers(0, len(ws), len(ws)) for _ in range(BOOT_N)] if ws else []
        out[g] = {"windows": len(ws), "in_frame": n}
        for kind in KINDS:
            num = np.array([scaled_w[s][kind] for s in ws])
            den = np.array([n_in_w[s] for s in ws], float)
            v = [-num[p].sum() / den[p].sum() for p in picks if den[p].sum()]
            out[g][kind] = {"U": -num.sum() / n if n else None,
                            "interval": [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if v else None}
    return out


def rule(b: dict) -> dict:
    """8.4, on the masked union's points."""
    cha, pooled = b["gsw_cha_2016"]["union"]["U"], b["pooled"]["union"]["U"]
    bkn = b["gsw_bkn_2015"]["union"]["U"] if "gsw_bkn_2015" in b else None
    fails = cha > GATE_GAME or (bkn is not None and bkn > GATE_GAME) or pooled > GATE_POOLED   # every game (D183)
    return {"cha": cha, "bkn": bkn, "pooled": pooled, "gate": {"game": GATE_GAME, "pooled": GATE_POOLED},
            "fails_gate": bool(fails),
            "reading": ("the presence route alone, at inference, does not clear D183's gate: D2 is answered from stored "
                        "files, no build is run, E1b stays stopped under D183, and the detection line has no lever left "
                        "from this teacher") if fails else
                       ("not answered from stored files: the lead decides whether any build run follows, under a "
                        "reviewed design; nothing follows automatically")}


def pilot_windows() -> list:
    from tools import p8_nmsarm_stage1 as N
    from tools import p8_rebaseline as RB
    from tools.p8_common import REPO
    r = RB.roots()
    d202 = {g: RB.read_json(r["ref"] / "rebaseline" / f"score__{g}__current.json") for g in GAMES}
    out = N.stage_windows("pilot", d202)
    rec = json.loads((REPO / "reports" / "research" / "p8_nmsarm_pilot.json").read_text())
    if sorted(out) != sorted(rec["windows"]):
        raise SystemExit(f"{WHO}: the pilot windows differ from D209's pilot record")
    return sorted(out), d202


def cmd_run(args) -> dict:
    from sportvu import bench as B
    from tools import p8_c1reach as C
    from tools import p8_c1reach_s2 as S2
    from tools import p8_rebaseline as RB
    from tools.p8_common import REPO, atomic_write
    from tools.research_testset import refuse_cv_test
    from export.schemas import find_private
    C.allowed(list(GAMES))
    wins, d202 = pilot_windows()
    refuse_cv_test(wins, WHO)
    C.allowed(wins)
    r = RB.roots()
    out_d = r["ref"] / "c1reach"
    inp = json.loads((out_d / "inputs.json").read_text())
    tea = json.loads((out_d / "teacher.json").read_text())
    if tea["inputs_head"] != inp["head"]:
        raise SystemExit(f"{WHO}: the teacher's record does not belong to stage 1's inputs")
    frames = [x for x in inp["frames"] if x["window"] in set(wins)]
    sub = {**inp, "frames": frames}
    refs = S2.referees_for(sub, r["ref"])
    side = {}
    marks = {s: [] for s in wins if s in inp["per_window"]}
    no_h = 0
    for x in frames:
        s, f = x["window"], int(x["frame"])
        if s not in side:
            rows = json.loads((r["ref"] / "builds" / "r23" / f"{s}_frames.json").read_text())["frames"]
            side[s] = {int(rr["frame"]): rr for rr in rows}
        row = side[s].get(f)
        H_side = row["H"] if row is not None and B.accepted(row) and row.get("H") is not None else None
        no_h += H_side is None
        key = f"{s}/{f}"
        marks[s] += frame_marks(x, tea["boxes"][key], H_side, refs[key])
    marks = {s: m for s, m in marks.items() if m}
    sc = scale(marks, inp["per_window"])
    n_in = {s: d202[s.rsplit("_s", 1)[0]]["windows"][s]["in_frame"] for s in sc}
    b = bound(sc, n_in)
    sampled = {k: sum(m[k] for mm in marks.values() for m in mm) for k in KINDS}
    sampled["misses"] = sum(len(mm) for mm in marks.values())
    kept = sum(m["teacher_alone"] and m["union"] for mm in marks.values() for m in mm)   # 8.5: reaches the merge keeps
    by_sub = {}
    for s in sc:
        for c, v in sc[s]["by_subclass"].items():
            acc = by_sub.setdefault(c, {"n": 0.0, "union": 0.0, "teacher_alone": 0.0})
            for k_ in acc:
                acc[k_] += v[k_]
    out = {"what": "P8 D2-S: the stored-file bound replacing D2's build run (docs/research/P8_d2_falsifier.md "
                   "section 8); report only",
           "git": git_head(), "pilot_windows": len(wins), "pilot_windows_with_sampled_c1": len(sc),
           "undetermined_in_pilot": sorted(set(UNDETERMINED) & set(wins)), "frames": len(frames),
           "frames_without_sidecar_H": no_h, "sampled": sampled,
           "kept_share_of_teacher_reaches": kept / sampled["teacher_alone"] if sampled["teacher_alone"] else None,
           "by_subclass_scaled": {c: {k_: round(v_, 3) for k_, v_ in v.items()} for c, v in sorted(by_sub.items())},
           "bound": b, "rule": rule(b)}
    text = json.dumps(out, indent=1)
    if find_private(text):
        raise SystemExit(f"{WHO}: the record holds private data")
    atomic_write(REPO / "reports" / "research" / "p8_d2s.json", text)
    print(json.dumps({"rule": out["rule"], "sampled": sampled, "undetermined_in_pilot": out["undetermined_in_pilot"],
                      "frames_without_sidecar_H": no_h}, indent=1))
    return out


def git_head() -> dict:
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
    a = ap.parse_args(argv)
    cmd_run(a)


if __name__ == "__main__":
    main()
