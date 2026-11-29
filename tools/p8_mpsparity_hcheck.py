"""tools/p8_mpsparity_hcheck.py: report-only helper for docs/research/P8_mpsparity.md section 0 (version 1.1). It compares
the per-frame court homography H of stored build sidecars, two folders at a time, and is also the H equality check of
tools/p8_mpsparity's gates. Read-only: it reads sidecars and writes one record; no model, no lock (a few JSON files).

    python3 -m tools.p8_mpsparity_hcheck        -> reports/research/p8_mpsparity_hcheck.json

The gap of one frame: a court grid every 2 ft (94 by 50 ft, SportVU court coordinates centred on the court) is mapped
into the image through each side's inverse H; points that land inside the 1280 by 720 frame (in front of the camera)
under the second side are kept; the frame's gap is the median and the max of the pixel distances. Frames whose H is
equal on both sides count as identical with gap 0.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

WHO = "tools.p8_mpsparity_hcheck"
W_PX, H_PX = 1280, 720
GAME = "gsw_bkn_2015"
M8_WINDOWS = tuple(f"gsw_bkn_2015_s0{k}_w00" for k in (4, 5, 6, 7, 8))
PAIRS = {   # name -> (folder a, folder b, what differs), all in the P8 workspace's builds/
    "A_m8fix_vs_m6detcpu": ("m8_r23_mpsfix", "e1m6_r23_detcpu", "the clip fix and the detector device"),
    "B_registered_vs_m8fix": ("r23", "m8_r23_mpsfix", "the clip fix only (detector, court and gate on MPS both)"),
    "C_registered_vs_m6detcpu": ("r23", "e1m6_r23_detcpu", "the detector device only (no clip fix either side)"),
    "D_m7repeat_vs_registered": ("m7_r23_mps_repeat", "r23", "nothing (an MPS repeat)"),
}
_cx, _cy = np.meshgrid(np.arange(-47, 47.1, 2.0), np.arange(-25, 25.1, 2.0))
COURT = np.stack([_cx.ravel(), _cy.ravel(), np.ones(_cx.size)])


def _image(H) -> tuple:
    q = np.linalg.inv(np.asarray(H, np.float64).reshape(3, 3)) @ COURT
    return q[:2] / q[2], q[2]


def frame_gap(Ha, Hb) -> dict | None:
    """One frame's H gap in pixels -> {identical, median_px, max_px}; None when no court point is on the frame, or
    when exactly one side has no H (reported apart as one_side_null)."""
    if Ha is None and Hb is None:
        return {"identical": True, "median_px": 0.0, "max_px": 0.0}
    if Ha is None or Hb is None:
        return None
    if list(Ha) == list(Hb):
        return {"identical": True, "median_px": 0.0, "max_px": 0.0}
    pb, zb = _image(Hb)
    pa, za = _image(Ha)
    on = (zb > 0) & (za > 0) & (pb[0] >= 0) & (pb[0] < W_PX) & (pb[1] >= 0) & (pb[1] < H_PX)
    if not on.any():
        return {"identical": False, "median_px": None, "max_px": None}
    d = np.hypot(*(pa[:, on] - pb[:, on]))
    return {"identical": False, "median_px": float(np.median(d)), "max_px": float(d.max())}


def frame_gaps(side_a: dict, side_b: dict) -> tuple:
    """Two sidecars of one window -> (counts, per-frame medians, per-frame maxima) over the frames both processed."""
    a = {int(f["frame"]): f.get("H") for f in side_a["frames"]}
    b = {int(f["frame"]): f.get("H") for f in side_b["frames"]}
    common = sorted(a.keys() & b.keys())
    ident = nul = 0
    med, mx = [], []
    for k in common:
        g = frame_gap(a[k], b[k])
        if g is None:
            nul += 1
            continue
        ident += g["identical"]
        if g["median_px"] is not None:
            med.append(g["median_px"])
            mx.append(g["max_px"])
    counts = {"frames_a": len(a), "frames_b": len(b), "frames_common": len(common), "H_identical": ident,
              "frames_differing": len(common) - ident, "one_side_null": nul}
    return counts, med, mx


def summary(counts: dict, med: list, mx: list) -> dict:
    """Counts plus the median, p90 (over per-frame medians) and max of the per-frame gaps."""
    return {**counts, "median_px": round(float(np.median(med)), 3) if med else None,
            "p90_px": round(float(np.percentile(med, 90)), 3) if med else None,
            "max_px": round(float(np.max(mx)), 2) if mx else None}


def window_h(side_a: dict, side_b: dict) -> dict:
    return summary(*frame_gaps(side_a, side_b))


def cmd_report() -> dict:
    from export.schemas import find_private
    from tools.p8_common import REPO, atomic_write, guard
    from tools.p8_rebaseline import roots
    from tools.research_testset import refuse_cv_test
    refuse_cv_test([GAME, *M8_WINDOWS], WHO)
    guard([GAME], WHO)
    builds = roots()["ws"] / "builds"
    out = {"what": "docs/research/P8_mpsparity.md section 0 (version 1.1): per-frame court H of stored sidecars, "
                   "M8's five gsw_bkn_2015 windows; report only, read-only",
           "frame_px": [W_PX, H_PX], "court_grid_ft": 2.0, "pairs": {}}
    for name, (fa, fb, what) in PAIRS.items():
        rows, all_med, all_max, tot = {}, [], [], {}
        for w in M8_WINDOWS:
            pa, pb = builds / fa / f"{w}_frames.json", builds / fb / f"{w}_frames.json"
            if not (pa.exists() and pb.exists()):
                rows[w] = None
                continue
            c, med, mx = frame_gaps(json.loads(pa.read_text()), json.loads(pb.read_text()))
            rows[w] = summary(c, med, mx)
            all_med += med
            all_max += mx
            for k in ("frames_common", "H_identical", "frames_differing", "one_side_null"):
                tot[k] = tot.get(k, 0) + c[k]
        out["pairs"][name] = {"a": fa, "b": fb, "differs": what, "windows": rows,
                              "pooled": summary(tot, all_med, all_max)}
    text = json.dumps(out, indent=1)
    if find_private(text):
        raise SystemExit(f"{WHO}: the record holds private data")
    atomic_write(REPO / "reports" / "research" / "p8_mpsparity_hcheck.json", text)
    for name, v in out["pairs"].items():
        print(name, v["pooled"])
    return out


if __name__ == "__main__":
    cmd_report()
