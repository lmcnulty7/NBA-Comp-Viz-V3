"""tools/p8_mpsparity.py: fixed-MPS parity, widened (docs/research/P8_mpsparity.md versions 1 and 1.1). Report only:
nothing is fitted, tuned or adopted; builds go to new folders of the reference root's builds/, never builds/r23.

    <frozen CV python> -m tools.p8_mpsparity build --stage smoke|stage1|repeat|stage2    inside the lock
    <frozen CV python> -m tools.p8_mpsparity score --stage smoke|stage1|repeat|stage2    inside the lock
    python3 -m tools.p8_mpsparity report --stage stage1|stage2                           system python, no model
    (child: python -m tools.p8_mpsparity child build_trajectories.py ..., run by the build subprocess only)

The platform (11.1): P8_DEVICE_DETECTOR=mps, P8_TRACKER_RESET_FIX=1, court and gate "auto", P8_MPS_CLIP_FIX unset, and
the scoped clip fix: NOT_MACOS14 is False only inside detect.tracker.PlayerTracker.update and restored after each call.

Records: <reference root>/mpsparity/build__<stage>.json; reports/research/p8_mpsparity_<stage>_scores.json (scores and
descriptives, written by score); reports/research/p8_mpsparity_<stage>.json (the outcome, written by report; for the
smoke, by score).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

WHO = "tools.p8_mpsparity"
BUILD_SCRIPT = "build_trajectories.py"
ENV = "P8_MPSPARITY_DETECTOR"              # the r23 weights path; set only by cmd_build
IOU_ENV = "P8_MPSPARITY_IOU"               # stage 2 only
ARM_IOU = 0.55
PLATFORM = {"detector": "mps", "court": "auto", "gate": "auto"}
SCOPE = "PlayerTracker.update"
SMOKE = "gsw_cha_2016_s05_w00"
EXTRA = "gsw_bkn_2015_s06_w00"             # M8's failing window: report only, outside the rule
REPEAT_FIXED = ("gsw_bkn_2015_s00_w00", EXTRA)
CHECK_WINDOW = "gsw_bkn_2015_s00_w00"      # 11.8: the platform check window of a later stage
FOLDERS = {"smoke": "mpsparity_smoke", "stage1": "mpsparity_r23", "repeat": "mpsparity_r23_repeat",
           "stage2": "mpsparity_iou055", "stage2_check": "mpsparity_check_stage2"}
CPU_ARM = "nmsarm_iou055_pilot"
REFUSED = ("r23", "r23_nofix", "nmsarm_iou045_identity", "nmsarm_iou055_control", CPU_ARM)
STAGE_IOU = {"smoke": None, "stage1": None, "repeat": None, "stage2": ARM_IOU, "stage2_check": None}
N_RULE = 31
SEC_PER_FRAME = 0.18
CAP_FACTOR = 1.5
SCORE_EST_S = {"smoke": 120, "stage1": 240, "repeat": 60, "stage2": 480}
BOOT_N, BOOT_SEED = 2000, 0
CPU_PILOT_S, MPS_EXTRA_MIN, BREAK_EVEN_MAX = 5131.0, 8.0, 4.0   # 11.9
ITEM_MIN = 87.0
RATIO_ROWS = ("missed", "detection", "placement", "ghosts_per_box", "ghosts_per_player", "net_error",
              "net_error_1to1", "coverage")
MATCHED = {"position_p50_ft": "position_p50_ft", "position_p90_ft": "position_p90_ft",
           "nearfield_bias_ft": "nearfield_bias_ft", "team": "team_accuracy"}
DUP = "duplicates_per_in_frame"
ROWS = RATIO_ROWS + tuple(MATCHED) + (DUP,)


# ── the scoped clip fix ────────────────────────────────────────────────────────────────────────────────────────────
def flag_modules() -> list:
    import ultralytics.nn.modules.head as head
    import ultralytics.utils.ops as ops
    for m in (ops, head):
        if not hasattr(m, "NOT_MACOS14"):
            raise SystemExit(f"{WHO}: {m.__name__} has no NOT_MACOS14; the scoped fix does not fit this ultralytics")
    return [ops, head]


SCOPED_LOG = {"update_calls": 0, "flag_false_calls": 0, "restored_calls": 0}


def scoped_clip_fix(tracker_cls=None, mods=None, log=None) -> list:
    """11.1: wrap PlayerTracker.update so the named modules' NOT_MACOS14 is False during the call only; the previous
    values come back after every call, on return and on any exception -> the names set. 12.4: every call is counted in
    log (SCOPED_LOG by default): calls, calls during which every flag was False, calls after which every flag was
    restored."""
    log = SCOPED_LOG if log is None else log
    if tracker_cls is None:
        import detect.tracker as DT
        tracker_cls = DT.PlayerTracker
    mods = flag_modules() if mods is None else mods
    update = tracker_cls.update

    def scoped_update(self, *a, **k):
        saved = [(m, m.NOT_MACOS14) for m in mods]
        log["update_calls"] += 1
        try:
            for m in mods:
                m.NOT_MACOS14 = False
            log["flag_false_calls"] += all(m.NOT_MACOS14 is False for m in mods)
            return update(self, *a, **k)
        finally:
            for m, v in saved:
                m.NOT_MACOS14 = v
            log["restored_calls"] += all(m.NOT_MACOS14 == v for m, v in saved)
    tracker_cls.update = scoped_update
    return [f"{m.__name__}.NOT_MACOS14" for m in mods]


# ── pure ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def deltas(gate_rec: dict) -> dict:
    """Section 5: δ per row = a quarter of the half-width of D209's pilot interval for that row."""
    rows = dict(gate_rec["rows"])
    rows[DUP] = gate_rec["duplicates_per_in_frame"]
    out = {}
    for k in ROWS:
        lo, hi = rows[k]["interval"]
        out[k] = (hi - lo) / 8.0
    return out


def within(row: str, change, interval, delta: float, factor: float = 2.0) -> bool:
    """Section 5 (and 11.6 with factor 1): |change| <= δ and the interval inside [-factor δ, +factor δ]; coverage must
    be equal (change 0)."""
    if change is None or interval is None:
        return False
    if row == "coverage":
        return change == 0 and interval[0] == 0 and interval[1] == 0
    return abs(change) <= delta and -factor * delta <= interval[0] and interval[1] <= factor * delta


def collapse_counts(side: dict) -> dict:
    """12.4: M7b's signature (P8_E1.md M7b; tools/p8_device_parity.collapse_counts): zero-width boxes at x = 720."""
    c = {"boxes": 0, "zero_width_at_720": 0}
    for r in side["frames"]:
        for b in r["boxes"]:
            x1, _, x2, _ = b["bbox"]
            c["boxes"] += 1
            c["zero_width_at_720"] += (x2 - x1) < 1 and abs(x1 - 720) < 1
    return c


def fix_problems(scoped: dict | None, collapse: dict) -> list:
    """12.4: the detector got the scoped fix: the side file exists, every update call ran with the flag False and was
    restored, and no box carries M7b's signature."""
    bad = []
    if not scoped or scoped.get("update_calls", 0) <= 0:
        bad.append("no scoped update calls logged")
    elif not (scoped["flag_false_calls"] == scoped["restored_calls"] == scoped["update_calls"]):
        bad.append(f"scoped log {scoped}")
    if collapse["zero_width_at_720"] > 0:
        bad.append(f"{collapse['zero_width_at_720']} boxes carry the M7 collapse signature")
    return bad


def third_repeat(windows: dict, rule: list) -> list:
    """12.1: the first rule window, in sorted order and outside REPEAT_FIXED, whose outputs are not all byte-identical
    (class "different" or "score-identical")."""
    return [s for s in sorted(rule) if s not in REPEAT_FIXED and s != EXTRA
            and (windows.get(s) or {}).get("class") in ("different", "score-identical")][:1]


def window_class(byte_identical: dict, fields_differing: list) -> str:
    if all(byte_identical.values()):
        return "byte-identical"
    return "score-identical" if not fields_differing else "different"


def stage1_outcome(classes: dict, rows_ok: dict, h_ok: dict, frames_ok: dict, repeats_ok: dict) -> dict:
    """11.4: identical, bounded or fail, with the reasons."""
    why = []
    if not all(frames_ok.values()):
        why.append("fail (frame set)")
    if not all(h_ok.values()):
        why.append("fail (court path)")
    if not repeats_ok or not all(repeats_ok.values()):
        why.append("fail (not repeatable)")
    out_rows = [k for k, v in rows_ok.items() if not v]
    if out_rows:
        why.append("fail (rows out of bounds: " + ", ".join(out_rows) + ")")
    if why:
        return {"outcome": "fail", "reasons": why}
    if all(c in ("byte-identical", "score-identical") for c in classes.values()):
        return {"outcome": "identical", "reasons": []}
    return {"outcome": "bounded", "reasons": []}


def _ratio(w: dict, row: str) -> tuple:
    from tools.p8_rebaseline import RATIOS, num
    if row == DUP:
        return w["duplicates"], w["in_frame"]
    keys, den = RATIOS[row]
    return num(w, keys), w[den]


def dd_rows(cpu_base: list, cpu_arm: list, mps_base: list, mps_arm: list, n_boot: int = BOOT_N,
            seed: int = BOOT_SEED) -> dict:
    """11.6: DD = (MPS arm - MPS base) - (CPU arm - CPU base) per row, pooled over the paired windows (lists sorted
    alike), with one window bootstrap drawing the same windows for all four sides."""
    from tools.p8_e1_score import diffs
    from tools.p8_resetfix import resample_picks
    n = len(cpu_base)
    if not (len(cpu_arm) == len(mps_base) == len(mps_arm) == n):
        raise SystemExit(f"{WHO}: the four sides do not pair")
    picks = resample_picks(n, n_boot, seed) if n >= 2 else None
    out = {}
    for row in RATIO_ROWS + (DUP,):
        s = [np.array([_ratio(w, row) for w in side], float) for side in (cpu_base, cpu_arm, mps_base, mps_arm)]

        def dd_of(idx):
            r = [x[idx, 0].sum() / x[idx, 1].sum() if x[idx, 1].sum() else np.nan for x in s]
            return (r[3] - r[2]) - (r[1] - r[0])
        pt = dd_of(np.arange(n))
        iv = None
        if picks is not None:
            v = np.array([dd_of(p) for p in picks])
            v = v[~np.isnan(v)]
            iv = [round(float(np.percentile(v, 2.5)), 6), round(float(np.percentile(v, 97.5)), 6)] if len(v) else None
        out[row] = {"dd": None if np.isnan(pt) else float(pt), "interval": iv}
    pc = [{"r23": a, "new": b} for a, b in zip(cpu_base, cpu_arm)]
    pm = [{"r23": a, "new": b} for a, b in zip(mps_base, mps_arm)]

    def dd_matched(idx):
        dc, dm = diffs([pc[i] for i in idx]), diffs([pm[i] for i in idx])
        return {k: (None if dc[r] is None or dm[r] is None else dm[r] - dc[r]) for k, r in MATCHED.items()}
    pt = dd_matched(range(n))
    acc = {k: [] for k in MATCHED}
    if picks is not None:
        for p in picks:
            for k, v in dd_matched(p).items():
                if v is not None:
                    acc[k].append(v)
    for k in MATCHED:
        iv = [round(float(np.percentile(acc[k], 2.5)), 6), round(float(np.percentile(acc[k], 97.5)), 6)] \
            if acc[k] else None
        out[k] = {"dd": pt[k], "interval": iv}
    return out


def stage2_outcome(dd: dict, dlt: dict, gate_outcome: str) -> dict:
    """11.6: (i) every row's DD interval inside [-δ, +δ] (coverage: 0); (ii) D209's gate on the MPS sides is STOP."""
    i_rows = {k: within(k, v["dd"], v["interval"], dlt[k], factor=1.0) for k, v in dd.items()}
    ii = gate_outcome == "STOP"
    ok = all(i_rows.values()) and ii
    return {"outcome": "pass" if ok else "fail", "i_rows": i_rows, "ii_gate_outcome": gate_outcome, "ii": ii}


def platform_bound(dd: dict) -> dict:
    """11.6: b per row = the larger of |lo| and |hi| of its DD interval."""
    return {k: (None if v["interval"] is None else max(abs(v["interval"][0]), abs(v["interval"][1])))
            for k, v in dd.items()}


def inconclusive(comparisons: list) -> bool:
    """11.6: each (value, b, test) gate comparison re-evaluated at value - b and value + b; True if any changes."""
    for v, b, test in comparisons:
        base = test(v)
        if test(v - b) != base or test(v + b) != base:
            return True
    return False


def _effect(base: dict, arm: dict, row: str, window: str, den: float) -> float:
    """One window's arm effect in the row's units: for a ratio row, (arm count - base count) over the stage's pooled
    denominator; for a matched row, the window's own change (tools.p8_e1_score.diffs on that window alone)."""
    if row in MATCHED:
        from tools.p8_e1_score import diffs
        v = diffs([{"r23": base[window], "new": arm[window]}])[MATCHED[row]]
        return 0.0 if v is None else float(v)
    return (_ratio(arm[window], row)[0] - _ratio(base[window], row)[0]) / den


def _den(base: dict, row: str) -> float:
    return 1.0 if row in MATCHED else float(sum(_ratio(base[s], row)[1] for s in base))


def spot_windows(mps_base: dict, mps_arm: dict, row: str, k: int = 2) -> list:
    """11.8: the k windows whose MPS arm effect is largest in absolute value (window -> record dicts)."""
    den = _den(mps_base, row)
    eff = {s: _effect(mps_base, mps_arm, row, s, den) for s in mps_base}
    return sorted(eff, key=lambda s: (-abs(eff[s]), s))[:k]


def spot_ok(cpu_base: dict, mps_base: dict, cpu_arm: dict, mps_arm: dict, row: str, window: str,
            delta: float) -> bool:
    """11.8 with 12.3: the CPU arm effect (CPU arm against the CPU base) on one window within δ/2 of the MPS arm effect
    (MPS arm against the MPS base), both in the units of the MPS stage's pooled denominator."""
    den = _den(mps_base, row)
    e_m = _effect(mps_base, mps_arm, row, window, den)
    e_c = _effect(cpu_base, cpu_arm, row, window, den)
    return abs(e_m - e_c) <= delta / 2.0


def break_even(sec_per_frame: float, frames: int) -> float:
    """11.9: pilots to repay the item at the smoke's rate (CPU pilot seconds from D209's build record)."""
    mps_min = sec_per_frame * frames / 60.0 + MPS_EXTRA_MIN
    saving = CPU_PILOT_S / 60.0 - mps_min
    return float("inf") if saving <= 0 else ITEM_MIN / saving


def record_problems(dev: dict | None, det: dict | None, iou) -> list:
    """One window's device and detector records against 11.1."""
    from tools.p8_resetfix import PINNED_VERSIONS, R23_SHA
    bad = []
    if dev is None or dev.get("requested") != PLATFORM or (dev.get("resolved") or {}).get("detector") != "mps":
        bad.append("device record is not the scoped platform with the detector on mps")
    if dev is not None and "clip_fix" in dev:
        bad.append("built with the whole-child clip fix")
    if dev is None or dev.get("clip_fix_scope") != SCOPE or len(dev.get("clip_fix_scoped_names") or []) != 2:
        bad.append("device record does not carry the scoped clip fix")
    if dev is None or dev.get("reset_fix") is not True:
        bad.append("device record does not carry reset_fix")
    if dev is None or dev.get("detector_iou") != iou:
        bad.append(f"device record does not carry detector_iou {iou}")
    if dev is None or (dev.get("platform") or {}).get("versions") != PINNED_VERSIONS:
        bad.append("library versions are not the pinned ones")
    if det is None or det.get("sha256") != R23_SHA or det.get("model") != "r23":
        bad.append("detector record is not r23")
    return bad


def platform_mismatch(a: dict | None, b: dict | None) -> list:
    """11.8: the platform fields that differ between two device records' platform blocks."""
    if not a or not b:
        return ["platform record missing"]
    return [k for k in ("mac_ver", "machine", "chip", "versions") if a.get(k) != b.get(k)]


# ── guards, paths, records ─────────────────────────────────────────────────────────────────────────────────────────
def allowed(names) -> list:
    from tools.p8_nmsarm import allowed as allow
    from tools.research_testset import refuse_cv_test
    names = [str(n) for n in names]
    refuse_cv_test(names, WHO)
    return allow(names, WHO)


def folder(stage: str) -> str:
    name = FOLDERS[stage]
    if name in REFUSED or not name.startswith("mpsparity_"):
        raise SystemExit(f"{WHO}: refusing to build into {name}")
    return name


def reports() -> Path:
    from tools.p8_common import REPO
    return REPO / "reports" / "research"


def rec_path(stage: str, kind: str = "") -> Path:
    return reports() / f"p8_mpsparity_{stage}{kind}.json"


def _read(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _write(p: Path, out: dict) -> None:
    from export.schemas import find_private
    from tools.p8_common import atomic_write
    text = json.dumps(out, indent=1)
    if find_private(text):
        raise SystemExit(f"{WHO}: the record holds private data")
    atomic_write(p, text)


def platform_info() -> dict:
    import platform
    import subprocess
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    import cv2
    import torch
    import ultralytics
    return {"mac_ver": platform.mac_ver()[0], "machine": platform.machine(), "chip": chip,
            "versions": {"opencv": cv2.__version__, "torch": torch.__version__.split("+")[0],
                         "ultralytics": ultralytics.__version__}}


def rule_windows(d202: dict) -> list:
    """Section 4: D209's 31 pilot windows, recomputed by its split and checked against its record."""
    from tools import p8_nmsarm_stage1 as N1
    out = []
    for g in ("gsw_cha_2016", "gsw_bkn_2015"):
        out += N1.split(N1.scorable(d202[g]["windows"]))[0]
    pil = _read(reports() / "p8_nmsarm_pilot.json") or {}
    if len(out) != N_RULE or sorted(out) != sorted(pil.get("windows", {})):
        raise SystemExit(f"{WHO}: the rule windows are not D209's 31 pilot windows")
    return sorted(out)


def stage_problems(stage: str, head: str) -> list:
    """The order: smoke passed, then stage 1, then its repeats, then stage 1's outcome before stage 2; each record from
    this head."""
    why = []
    need = {"smoke": [], "stage1": [("smoke", "")], "repeat": [("stage1", "_scores")],
            "stage2": [("smoke", ""), ("stage1", "")]}[stage]
    for s, kind in need:
        rec = _read(rec_path(s, kind))
        if not rec or rec.get("head") != head:
            why.append(f"{s}{kind} has no record from this head")
        elif s == "smoke" and not rec.get("passed"):
            why.append("the smoke did not pass")
        elif s == "stage1" and kind == "" and rec.get("outcome") not in ("identical", "bounded"):
            why.append("stage 1's outcome is not identical or bounded")
    return why


def stage_windows(stage: str, d202: dict, head: str) -> list:
    if stage == "smoke":
        return [SMOKE]
    if stage == "stage1":
        return rule_windows(d202) + [EXTRA]
    if stage == "repeat":
        sc = _read(rec_path("stage1", "_scores"))
        return list(REPEAT_FIXED) + third_repeat(sc["windows"], [s for s in sc["windows"] if s != EXTRA])
    if stage == "stage2":
        return rule_windows(d202)
    raise SystemExit(f"{WHO}: unknown stage {stage}")


# ── child (frozen CV python, inside the build subprocess) ──────────────────────────────────────────────────────────
def rewrite(cmd, env=None):
    env = os.environ if env is None else env
    if env.get(ENV) and isinstance(cmd, (list, tuple)) and len(cmd) > 1 and cmd[1] == BUILD_SCRIPT:
        return [cmd[0], "-m", "tools.p8_mpsparity", "child", *cmd[1:]]
    return cmd


def iou_from_env(env=None):
    env = os.environ if env is None else env
    v = env.get(IOU_ENV)
    if not v:
        return None
    if v != str(ARM_IOU):
        raise SystemExit(f"{WHO}: {IOU_ENV} must be {ARM_IOU} or unset, not {v!r}")
    return ARM_IOU


def child(argv: list) -> int:
    import runpy
    import sys
    from tools import p8_device as D
    from tools.p8_resetfix import sha256_file, start_reset_log
    if not argv or argv[0] != BUILD_SCRIPT:
        raise SystemExit(f"{WHO}: usage: python -m {WHO} child {BUILD_SCRIPT} <its arguments>")
    src = argv[argv.index("--source") + 1] if "--source" in argv else ""
    allowed([Path(src).stem])
    req = D.requested()
    if req != PLATFORM or D.clip_fix_requested() or not D.reset_fix_requested():
        raise SystemExit(f"{WHO}: the platform is P8_DEVICE_DETECTOR=mps with P8_TRACKER_RESET_FIX=1 and "
                         "P8_MPS_CLIP_FIX unset")
    if os.environ.get("TRACKER_REID") is not None:
        raise SystemExit(f"{WHO}: TRACKER_REID must be unset")
    t = iou_from_env()
    resolved = D.apply(req)
    names = scoped_clip_fix()
    dev = {**D.device_record(req, resolved), "clip_fix_scope": SCOPE, "clip_fix_scoped_names": names,
           "detector_iou": t, "platform": platform_info()}
    if t is not None:
        from tools.p8_nmsarm_stage1 import patch_iou
        dev["iou_patched"] = patch_iou(t)
    weights = Path(os.environ[ENV])
    import config
    config.PLAYER_DETECTOR_WEIGHTS = weights
    config.TRACKING_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(src).stem
    for suffix, rec in (("device", dev), ("detector", {"weights": weights.name, "sha256": sha256_file(weights),
                                                        "model": "r23", "seed": 0})):
        part = config.TRACKING_DIR / f"{stem}_{suffix}.json.part"
        part.write_text(json.dumps(rec))
        os.replace(part, config.TRACKING_DIR / f"{stem}_{suffix}.json")
    start_reset_log(config.TRACKING_DIR / f"{stem}_resetfix.json")
    script = Path(config.PROJECT_ROOT) / BUILD_SCRIPT
    sys.argv = [str(script), *argv[1:]]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:                                  # 12.4: the scoped calls, moved next to the outputs with the other files
        part = config.TRACKING_DIR / f"{stem}_scoped.json.part"
        part.write_text(json.dumps(dict(SCOPED_LOG)))
        os.replace(part, config.TRACKING_DIR / f"{stem}_scoped.json")
    return 0


class _Proxy:
    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def run(self, cmd, *a, **k):
        return self._real.run(rewrite(cmd), *a, **k)


# ── commands (frozen CV python, inside the lock) ───────────────────────────────────────────────────────────────────
def watched(r: dict, stage: str = "") -> dict:
    from tools import p8_rebaseline as RB
    out = {k: RB.manifest(r[k], ("labels", "label_build", "truth_accept", "cache")) for k in ("ref", "ms")} | \
        {"builds_r23": RB.manifest(r["ref"], ("builds/r23",)), "builds_cpu_arm": RB.manifest(r["ref"], (f"builds/{CPU_ARM}",))}
    if stage in ("repeat", "stage2"):         # 12.5
        out["builds_mpsparity_r23"] = RB.manifest(r["ref"], (f"builds/{FOLDERS['stage1']}",))
    return out


def _build_into(P, r, todo: list, out: Path, iou, est: float, res: dict) -> None:
    from sportvu.autolabel import gate_args
    from tools import p8_frozen as F
    from tools.p8_resetfix import arm_source_problem
    wins = {w["window"]: w for g in ("gsw_cha_2016", "gsw_bkn_2015") for w in F.label_windows(P, g)}
    t_start = time.time()

    def cap():
        if time.time() - t_start > CAP_FACTOR * est:
            raise SystemExit(f"{WHO}: the build passed {CAP_FACTOR} times its estimate; stopped for re-estimate")
    out.mkdir(parents=True, exist_ok=True)
    for s in todo:
        cap()
        if (out / f"{s}_frames.json").exists():
            raise SystemExit(f"{WHO}: {s} is already built in {out.name}; never reuse a cached window")
        t0 = time.time()
        for attempt in (1, 2, 3):
            cap()
            rr = F.safe_build(P, wins[s], P["label_build"] / f"{s}.mp4", out, extra_args=gate_args())
            if rr["ok"]:
                break
        else:
            raise SystemExit(f"{WHO}: build of {s} failed three times: {rr.get('tail')}")
        if rr.get("cached"):
            raise SystemExit(f"{WHO}: {s} came back cached; refused")
        bad = record_problems(_read(out / f"{s}_device.json"), _read(out / f"{s}_detector.json"), iou)
        side = _read(out / f"{s}_frames.json") or {"frames": []}
        why_src = arm_source_problem(side, s, r["ref"], r["ws"])
        if why_src:
            bad.append(why_src)
        scoped, collapse = _read(out / f"{s}_scoped.json"), collapse_counts(side)
        bad += fix_problems(scoped, collapse)            # 12.4: the detector got the fix
        if rr.get("empty") or bad:
            raise SystemExit(f"{WHO}: {s}: {bad or 'every frame gate-rejected'}")
        res["windows"][s] = {"attempts": attempt, "seconds": round(time.time() - t0, 1),
                             "frames": len(side["frames"]), "scoped": scoped, "collapse": collapse}


def cmd_build(args) -> dict:
    from sportvu import rebuild
    from tools import p8_frozen as F
    from tools import p8_nmsarm_stage1 as N1
    from tools.p8_common import atomic_write, main_checkout
    from tools.p8_resetfix import R23_SHA, sha256_file
    stage = args.stage
    r, head, d202 = N1._common()
    why = stage_problems(stage, head)
    if why:
        raise SystemExit(f"{WHO}: stage {stage} may not build: {why}")
    before = watched(r, stage)
    todo = allowed(stage_windows(stage, d202, head))
    for k in ("P8_DEVICE", "P8_DEVICE_COURT", "P8_DEVICE_GATE", "P8_MPS_CLIP_FIX", "TRACKER_REID", IOU_ENV):
        os.environ.pop(k, None)
    os.environ["P8_DEVICE_DETECTOR"] = "mps"
    os.environ["P8_TRACKER_RESET_FIX"] = "1"
    if STAGE_IOU[stage] is not None:
        os.environ[IOU_ENV] = str(STAGE_IOU[stage])
    weights = (main_checkout() / "models" / "player_detector.pt").resolve()
    if sha256_file(weights) != R23_SHA:
        raise SystemExit(f"{WHO}: the production detector is not r23")
    P = F.install_paths()
    if P["builds"].resolve() != (r["ref"] / "builds").resolve():
        raise SystemExit(f"{WHO}: builds are not the reference root's")
    rebuild.subprocess = _Proxy(rebuild.subprocess)
    os.environ[ENV] = str(weights)
    os.environ["COURT_GRID_WEIGHTS"] = str(F.court_weights("r23"))
    comp = P["builds"] / "r23"
    res = {"stage": stage, "head": head, "folder": folder(stage), "windows": {}}
    t0 = time.time()
    if stage == "stage2":                     # 11.8: the platform check window first, at r23's own settings
        os.environ.pop(IOU_ENV, None)
        chk = {"windows": {}}
        _build_into(P, r, [CHECK_WINDOW], P["builds"] / folder("stage2_check"), None,
                    SEC_PER_FRAME * len(_read(comp / f"{CHECK_WINDOW}_frames.json")["frames"]) + 120, chk)
        res["check"] = chk["windows"]
        os.environ[IOU_ENV] = str(ARM_IOU)
    est = SEC_PER_FRAME * sum(len(_read(comp / f"{s}_frames.json")["frames"]) for s in todo) + 60
    res["estimate_s"] = round(est)
    _build_into(P, r, todo, P["builds"] / folder(stage), STAGE_IOU[stage], est, res)
    res["seconds"] = round(time.time() - t0, 1)
    if watched(r, stage) != before:
        raise SystemExit(f"{WHO}: a watched folder changed during the build; nothing is recorded")
    d = r["ref"] / "mpsparity"
    d.mkdir(exist_ok=True)
    atomic_write(d / f"build__{stage}.json", json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("stage", "folder", "seconds", "estimate_s")}))
    return res


def mechanism_counts(P_t, g, w, base_dir, arm_dir, ctx, d202w, hashes, raw, comp) -> dict:
    """D209's pilot mechanism counts (tools.p8_nmsarm_stage1.cmd_score, pilot branch) for one window, with the classes
    from D205's rows on the reference composite (11.6: the ceiling is D209's, read from its record)."""
    from tools import p8_nmsarm as N0
    from tools import p8_one2one as O
    from tools import p8_recallcause as RC
    from tools import p8_scorecard as S
    from tools.p8_nmsarm_stage1 import arm_only
    full_b = S.score_window(P_t, g, w, base_dir, "camera", ctx["mom"], ctx["mirror"], ctx["refs"], ctx["events"])
    full_a = S.score_window(P_t, g, w, arm_dir, "camera", ctx["mom"], ctx["mirror"], ctx["refs"], ctx["events"])
    hits, losses = arm_only(full_b[1], full_a[1])
    rows = RC.d205_rows(g, P_t, w, comp, ctx, d202w, hashes)
    cls = {(x["frame"], x["pid"]): x for x in rows}
    c2_hits = 0
    for k in hits:
        x = cls.get(k)
        if x is None or x["rec"]["class"] not in RC.UNIVERSE or str(k[0]) not in raw:
            continue
        v = raw[str(k[0])]
        pre, post = v["pre"], v["post"]
        pf, qf = RC.feet_of(pre, x["Ht"]), RC.feet_of(post, x["Ht"])
        supp = RC.suppressors(pre, post, list(range(len(pre))), N0.post_ids_of(pre, post))
        main, _ = O.two_stage(qf, x["sv"], range(len(x["sv"])), range(len(post)), O._assign_all)
        if main.get(x["player"]) is None and N0.c2_candidates(x["player"], x["sv"], pf, qf, supp):
            c2_hits += 1
    lab = lambda k: (cls.get(k) or {"rec": {"class": "unclassed"}})["rec"]["class"]
    by = lambda ks: {c: sum(1 for k in ks if lab(k) == c) for c in sorted({lab(k) for k in ks})}
    return {"arm_only_hits": len(hits), "arm_only_misses": len(losses), "hits_by_class": by(hits),
            "misses_by_class": by(losses), "c2_hits_on_stored_frames": c2_hits}


def cmd_score(args) -> dict:
    from sportvu import bench as B
    from sportvu.sync import MIRRORS
    from tools import p8_frozen as F
    from tools import p8_nmsarm_stage1 as N1
    from tools import p8_pin
    from tools import p8_rebaseline as RB
    from tools import p8_recallcause as RC
    from tools import p8_scorecard as S
    from tools.p8_common import guard
    from tools.p8_mps_fix import window_match
    from tools.p8_mpsparity_hcheck import window_h
    from tools.p8_placecause import cache_gaps
    from tools.p8_resetfix import compare_window, score_pair
    stage = args.stage
    r, head, d202 = N1._common()
    build = _read(r["ref"] / "mpsparity" / f"build__{stage}.json")
    if not build or build.get("head") != head:
        raise SystemExit(f"{WHO}: stage {stage}'s build record is missing or from another head")
    pinned, now = RC.read_json(p8_pin.PIN_FILE), p8_pin.current()
    if [k for k in now if now[k] != pinned.get(k)]:
        raise SystemExit(f"{WHO}: the scorecard does not match its pin")
    todo = allowed(stage_windows(stage, d202, head))
    if sorted(build["windows"]) != sorted(todo):
        raise SystemExit(f"{WHO}: the build record's windows are not the stage's")
    before = watched(r, stage)
    t0 = time.time()
    P = F.install_paths()
    comp, mine = P["builds"] / "r23", P["builds"] / folder(stage)
    out = {"stage": stage, "head": head, "windows": {}}

    def cap():
        if time.time() - t0 > CAP_FACTOR * SCORE_EST_S[stage]:
            raise SystemExit(f"{WHO}: scoring {stage} passed {CAP_FACTOR} times its estimate; stopped for re-estimate")
    # 11.8: every window's platform equals the smoke's (stage 1 and its repeats) or stage 1's (stage 2)
    ref_platform = None
    if stage in ("stage1", "repeat"):
        ref_platform = (_read(P["builds"] / folder("smoke") / f"{SMOKE}_device.json") or {}).get("platform")
    elif stage == "stage2":
        ref_platform = (_read(P["builds"] / folder("stage1") / f"{CHECK_WINDOW}_device.json") or {}).get("platform")

    def platform_stop(s, dev):
        mis = platform_mismatch((dev or {}).get("platform"), ref_platform) if stage != "smoke" else []
        if mis:
            raise SystemExit(f"{WHO}: {s}: the platform differs from the earlier stage's in {mis}")
    if stage == "repeat":                     # 11.5: byte identity of each repeat with its first build
        for s in todo:
            cap()
            dev = _read(mine / f"{s}_device.json")
            bad = record_problems(dev, _read(mine / f"{s}_detector.json"), None)
            if bad:
                raise SystemExit(f"{WHO}: {s}: {bad}")
            platform_stop(s, dev)
            cw = compare_window(P["builds"] / folder("stage1"), mine, s)
            out["windows"][s] = {"byte_identical": cw["byte_identical"], "repeat_ok": all(cw["byte_identical"].values())}
        out["seconds"] = round(time.time() - t0, 1)
        if watched(r, stage) != before:
            raise SystemExit(f"{WHO}: a watched folder changed during scoring; nothing is recorded")
        _write(rec_path("repeat", "_scores"), out)
        print(json.dumps({"stage": stage, "repeats_ok": all(v["repeat_ok"] for v in out["windows"].values())}))
        return out
    S.load_fixed_constants()
    refs = B.References()
    raw_d = RC.raw_dir(r["ref"])
    pilot = _read(reports() / "p8_nmsarm_pilot.json")
    s1 = _read(rec_path("stage1", "_scores")) if stage == "stage2" else None
    if stage == "stage2":
        if not s1 or s1.get("head") != head:
            raise SystemExit(f"{WHO}: stage 1's scores are missing or from another head")
        chk = P["builds"] / folder("stage2_check")
        cw = compare_window(P["builds"] / folder("stage1"), chk, CHECK_WINDOW)
        out["platform_check"] = {"window": CHECK_WINDOW, "byte_identical": cw["byte_identical"]}
        mis = platform_mismatch((_read(chk / f"{CHECK_WINDOW}_device.json") or {}).get("platform"),
                                (_read(P["builds"] / folder("stage1") / f"{CHECK_WINDOW}_device.json") or {}).get("platform"))
        if not all(cw["byte_identical"].values()) or mis:
            raise SystemExit(f"{WHO}: the platform check failed: {cw['byte_identical']} {mis}")
    for g in ("gsw_cha_2016", "gsw_bkn_2015"):
        mineg = [s for s in todo if s.startswith(g + "_")]
        if not mineg:
            continue
        gd = F.game_of(g)
        guard([gd["sportvu"], gd["video_id"]], WHO)
        mirror = F.mirror_of(P, g)
        mom = S.Moments(RC.read_json(P["sportvu"] / f"{gd['sportvu']}_moments.json")["moments"])
        ctx = {"mom": mom, "mirror": mirror, "refs": refs, "events": S.pbp_events(gd["sportvu"]),
               "fx": MIRRORS[mirror][0], "fy": MIRRORS[mirror][1]}
        P_t = {**P, "labels": RB.truths(r)[g]["current"] / "labels"}
        wins = {w["window"]: w for w in F.label_windows(P, g)}
        for s in mineg:
            cap()
            w = wins[s]
            dev = _read(mine / f"{s}_device.json")
            bad = record_problems(dev, _read(mine / f"{s}_detector.json"), STAGE_IOU[stage])
            if bad:
                raise SystemExit(f"{WHO}: {s}: {bad}")
            platform_stop(s, dev)
            ref_dir = comp if stage != "stage2" else P["builds"] / CPU_ARM
            side_r, side_m = _read(ref_dir / f"{s}_frames.json"), _read(mine / f"{s}_frames.json")
            rec = {"platform": dev.get("platform"), "h": window_h(side_m, side_r), "boxes": window_match(side_m, side_r),
                   "scoped": _read(mine / f"{s}_scoped.json"), "collapse": collapse_counts(side_m)}
            rec["frames_same"] = [int(x["frame"]) for x in side_r["frames"]] == [int(x["frame"]) for x in side_m["frames"]]
            rec["h_ok"] = rec["h"]["frames_differing"] == 0 and rec["h"]["one_side_null"] == 0
            cw = compare_window(ref_dir, mine, s)
            rec["byte_identical"] = cw["byte_identical"]
            if not rec["frames_same"]:
                rec["class"] = "different"
                out["windows"][s] = rec
                continue
            for dd in (ref_dir, mine) + ((P["builds"] / folder("stage1"), comp) if stage == "stage2" else ()):
                gap = cache_gaps(P_t, g, w, dd, mom, mirror)
                if gap:
                    raise SystemExit(f"{WHO}: {s}: the scorecard cache lacks {gap}")
            if stage == "stage2":
                b1 = P["builds"] / folder("stage1")
                cpu = score_pair(P_t, g, w, {"r23": comp, "new": ref_dir},
                                 {"r23": _read(comp / f"{s}_frames.json"), "new": side_r}, ctx)
                mps = score_pair(P_t, g, w, {"r23": b1, "new": mine},
                                 {"r23": _read(b1 / f"{s}_frames.json"), "new": side_m}, ctx)
                if N1.same_fields(cpu["r23"], d202[g]["windows"][s]):
                    raise SystemExit(f"{WHO}: {s}: the CPU base differs from D202's record")
                if N1.same_fields(cpu["new"], pilot["windows"][s]["arm"]):
                    raise SystemExit(f"{WHO}: {s}: the CPU arm differs from D209's pilot record")
                if N1.same_fields(mps["r23"], s1["windows"][s]["mps"]):
                    raise SystemExit(f"{WHO}: {s}: the MPS base differs from stage 1's record")
                raw = _read(raw_d / f"{s}.json") if (raw_d / f"{s}.json").exists() else {}
                rec.update({k: json.loads(json.dumps(v)) for k, v in
                            (("cpu_base", cpu["r23"]), ("cpu_arm", cpu["new"]), ("mps_base", mps["r23"]),
                             ("mps_arm", mps["new"]))})
                rec["fields_differing"] = N1.same_fields(mps["new"], cpu["new"])
                rec["class"] = window_class(cw["byte_identical"], rec["fields_differing"])
                rec["mechanism"] = mechanism_counts(P_t, g, w, b1, mine, ctx, d202[g]["windows"][s],
                                                    (d202[g].get("hashes") or {}).get(s, {}), raw, comp)
            else:
                pair = score_pair(P_t, g, w, {"r23": comp, "new": mine}, {"r23": side_r, "new": side_m}, ctx)
                if N1.same_fields(pair["r23"], d202[g]["windows"][s]):
                    raise SystemExit(f"{WHO}: {s}: the reference side differs from D202's record")
                rec["cpu"], rec["mps"] = json.loads(json.dumps(pair["r23"])), json.loads(json.dumps(pair["new"]))
                rec["fields_differing"] = N1.same_fields(pair["new"], d202[g]["windows"][s])
                rec["class"] = window_class(cw["byte_identical"], rec["fields_differing"])
            out["windows"][s] = rec
    out["seconds"] = round(time.time() - t0, 1)
    if watched(r, stage) != before:
        raise SystemExit(f"{WHO}: a watched folder changed during scoring; nothing is recorded")
    if stage == "smoke":                      # 11.2 and 11.9: the H gate, the records and the rate
        v = out["windows"][SMOKE]
        b = _read(r["ref"] / "mpsparity" / "build__smoke.json")["windows"][SMOKE]
        rate = b["seconds"] / b["frames"]
        be = break_even(rate, sum(len(_read(comp / f"{s}_frames.json")["frames"]) for s in rule_windows(d202)))
        out.update({"h_gate": v["h_ok"] and v["frames_same"], "sec_per_frame": round(rate, 4),
                    "break_even_pilots": round(be, 2), "break_even_ok": be <= BREAK_EVEN_MAX})
        out["passed"] = out["h_gate"] and out["break_even_ok"]
        _write(rec_path("smoke"), out)
    else:
        _write(rec_path(stage, "_scores"), out)
    print(json.dumps({"stage": stage, "windows": len(out["windows"]), "seconds": out["seconds"],
                      "passed": out.get("passed")}))
    return out


# ── report (system python) ─────────────────────────────────────────────────────────────────────────────────────────
def cmd_report(args) -> dict:
    import subprocess
    from tools.p8_common import REPO
    from tools.p8_nmsarm_stage1 import pilot_gate
    from tools.p8_rebaseline import change_rows
    from tools.p8_resetfix import ratio_interval, resample_picks
    stage = args.stage
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    sc = _read(rec_path(stage, "_scores"))
    if not sc or sc.get("head") != head:
        raise SystemExit(f"{WHO}: no {stage} scores from this head")
    dlt = deltas(_read(REPO / "reports" / "research" / "p8_nmsarm_pilot_gate.json"))
    pil = _read(REPO / "reports" / "research" / "p8_nmsarm_pilot.json")
    rule = sorted(pil["windows"])
    allowed(rule)
    ws = sc["windows"]
    if sorted(s for s in ws if s != EXTRA) != rule:
        raise SystemExit(f"{WHO}: the scored windows are not the 31 rule windows")
    out = {"what": f"docs/research/P8_mpsparity.md v1.1, {stage}; report only", "head": head, "deltas": dlt}
    frames_ok = {s: ws[s]["frames_same"] for s in rule}
    h_ok = {s: ws[s]["h_ok"] for s in rule + ([EXTRA] if EXTRA in ws else [])}     # 12.2: EXTRA counts here
    out["classes"] = {s: ws[s]["class"] for s in ws}
    out["descriptives"] = {s: {"h": ws[s]["h"], "boxes": ws[s]["boxes"], "byte_identical": ws[s]["byte_identical"]}
                           for s in ws}
    if not all(frames_ok.values()):
        out.update({"outcome": "fail", "reasons": ["fail (frame set)"], "frames_ok": frames_ok})
        _write(rec_path(stage), out)
        print(json.dumps({"stage": stage, "outcome": "fail", "reasons": out["reasons"]}))
        return out
    if stage == "stage1":
        rep = _read(rec_path("repeat", "_scores"))
        if not rep or rep.get("head") != head:
            raise SystemExit(f"{WHO}: no repeat scores from this head")
        prev, curr = [ws[s]["cpu"] for s in rule], [ws[s]["mps"] for s in rule]
        rows = change_rows(prev, curr, BOOT_N, BOOT_SEED)
        picks = resample_picks(len(prev), BOOT_N, BOOT_SEED)
        bn, bd = [w["duplicates"] for w in prev], [w["in_frame"] for w in prev]
        nn, nd = [w["duplicates"] for w in curr], [w["in_frame"] for w in curr]
        rows[DUP] = {"change": sum(nn) / sum(nd) - sum(bn) / sum(bd), "interval": ratio_interval(picks, bn, bd, nn, nd)}
        rows_ok = {k: within(k, rows[k]["change"], rows[k]["interval"], dlt[k]) for k in ROWS}
        repeats_ok = {s: v["repeat_ok"] for s, v in rep["windows"].items()}
        res = stage1_outcome({s: ws[s]["class"] for s in rule}, rows_ok, h_ok, frames_ok, repeats_ok)
        out.update({"rows": rows, "rows_ok": rows_ok, "h_ok": h_ok, "repeats": repeats_ok, **res,
                    "report_only": {EXTRA: {"class": ws[EXTRA]["class"], "h": ws[EXTRA]["h"]}} if EXTRA in ws else {}})
    else:
        sides = {k: [ws[s][k] for s in rule] for k in ("cpu_base", "cpu_arm", "mps_base", "mps_arm")}
        dd = dd_rows(sides["cpu_base"], sides["cpu_arm"], sides["mps_base"], sides["mps_arm"], BOOT_N, BOOT_SEED)
        hits = {}
        for s in rule:
            for c, n in ws[s]["mechanism"]["hits_by_class"].items():
                hits[c] = hits.get(c, 0) + n
        mech = {"arm_only_hits_by_class": hits, "ceiling": pil["mechanism_ceiling"]["ceiling"],
                "ceiling_counts": pil["mechanism_ceiling"],
                "arm_only_misses": sum(ws[s]["mechanism"]["arm_only_misses"] for s in rule),
                "c2_hits_on_stored_frames": sum(ws[s]["mechanism"]["c2_hits_on_stored_frames"] for s in rule)}
        gate = pilot_gate(sides["mps_base"], sides["mps_arm"], mech)
        res = stage2_outcome(dd, dlt, gate["outcome"])
        if not all(h_ok.values()):
            res = {**res, "outcome": "fail", "reasons": ["fail (court path)"]}
        out.update({"dd": dd, "platform_bound": platform_bound(dd), "gate_mps": gate,
                    "gate_d209": _read(REPO / "reports" / "research" / "p8_nmsarm_pilot_gate.json")["gates"],
                    "h_ok": h_ok, **res})
    _write(rec_path(stage), out)
    print(json.dumps({"stage": stage, "outcome": out["outcome"], "reasons": out.get("reasons")}))
    return out


def main(argv=None) -> None:
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "child":
        raise SystemExit(child(argv[1:]))
    ap = argparse.ArgumentParser(prog=WHO)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "score"):
        p = sub.add_parser(name)
        p.add_argument("--stage", required=True, choices=("smoke", "stage1", "repeat", "stage2"))
    p = sub.add_parser("report")
    p.add_argument("--stage", required=True, choices=("stage1", "stage2"))
    a = ap.parse_args(argv)
    {"build": cmd_build, "score": cmd_score, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
