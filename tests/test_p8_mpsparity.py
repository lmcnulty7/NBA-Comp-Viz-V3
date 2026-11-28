"""tools.p8_mpsparity and tools.p8_mpsparity_hcheck (docs/research/P8_mpsparity.md v1.1): the scoped clip fix (set
only inside PlayerTracker.update, restored after every call and on exceptions), the bounds, the outcomes, DD, the
platform-inconclusive rule, the spot check, the break-even, the records, the guards and the H gap."""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from tools import p8_mpsparity as M
from tools import p8_mpsparity_hcheck as HC

REPO = Path(__file__).resolve().parents[1]


# ── the scoped clip fix ───────────────────────────────────────────────────────────────────────────────────────────
def _mods():
    return [types.SimpleNamespace(__name__="fake.ops", NOT_MACOS14=True),
            types.SimpleNamespace(__name__="fake.head", NOT_MACOS14=True)]


def test_scoped_fix_sets_inside_and_restores_after():
    mods = _mods()
    seen = []

    class T:
        def update(self, x):
            seen.append([m.NOT_MACOS14 for m in mods])
            return x + 1
    log = {"update_calls": 0, "flag_false_calls": 0, "restored_calls": 0}
    names = M.scoped_clip_fix(T, mods, log)
    assert names == ["fake.ops.NOT_MACOS14", "fake.head.NOT_MACOS14"]
    assert [m.NOT_MACOS14 for m in mods] == [True, True]
    assert T().update(1) == 2 and seen == [[False, False]]
    assert [m.NOT_MACOS14 for m in mods] == [True, True]
    T().update(2)
    assert seen[-1] == [False, False] and [m.NOT_MACOS14 for m in mods] == [True, True]
    assert log == {"update_calls": 2, "flag_false_calls": 2, "restored_calls": 2}


def test_scoped_fix_restores_on_exception_and_keeps_prior_values():
    mods = _mods()
    mods[1].NOT_MACOS14 = False                      # a prior value other than True comes back as it was

    class T:
        def update(self):
            assert [m.NOT_MACOS14 for m in mods] == [False, False]
            raise ValueError("boom")
    log = {"update_calls": 0, "flag_false_calls": 0, "restored_calls": 0}
    M.scoped_clip_fix(T, mods, log)
    with pytest.raises(ValueError):
        T().update()
    assert [m.NOT_MACOS14 for m in mods] == [True, False]
    assert log == {"update_calls": 1, "flag_false_calls": 1, "restored_calls": 1}


class _FakeModel:
    def __init__(self, w):
        self.predictor, self.flags = None, []

    def track(self, bgr, **k):
        self.flags.append(list(_FakeModel.mods_state()))
        self.predictor = object()
        return []


@pytest.fixture
def tracker_cls(monkeypatch):
    import detect.tracker as DT
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeModel))
    for name in ("__init__", "reset", "update"):
        monkeypatch.setattr(DT.PlayerTracker, name, getattr(DT.PlayerTracker, name))
    return DT.PlayerTracker


def test_scoped_fix_on_the_real_tracker_reaches_model_track(tracker_cls):
    mods = _mods()
    _FakeModel.mods_state = staticmethod(lambda: [m.NOT_MACOS14 for m in mods])
    M.scoped_clip_fix(tracker_cls, mods, {"update_calls": 0, "flag_false_calls": 0, "restored_calls": 0})
    t = tracker_cls(weights="w.pt", device="cpu")
    t.update(np.zeros((4, 4, 3), np.uint8), 0, 0.0)
    t.reset()
    t.update(np.zeros((4, 4, 3), np.uint8), 1, 0.1)
    assert t.model.flags == [[False, False], [False, False]]
    assert [m.NOT_MACOS14 for m in mods] == [True, True]


# ── bounds and outcomes ───────────────────────────────────────────────────────────────────────────────────────────
def test_deltas_from_the_pilot_gate_record():
    gate = json.loads((REPO / "reports" / "research" / "p8_nmsarm_pilot_gate.json").read_text())
    d = M.deltas(gate)
    assert set(d) == set(M.ROWS)
    assert d["missed"] == pytest.approx(0.000715, abs=2e-6)
    assert d["net_error_1to1"] == pytest.approx(0.0010525, abs=2e-6)
    assert d[M.DUP] == pytest.approx(0.0003813, abs=2e-6)
    assert d["coverage"] == 0


def test_within():
    assert M.within("missed", 0.0005, [-0.001, 0.0012], 0.0007)
    assert not M.within("missed", 0.0008, [0.0, 0.001], 0.0007)
    assert not M.within("missed", 0.0, [-0.0015, 0.0], 0.0007)
    assert M.within("missed", 0.0, [-0.0007, 0.0007], 0.0007, factor=1.0)
    assert not M.within("missed", 0.0, [-0.0008, 0.0], 0.0007, factor=1.0)
    assert M.within("coverage", 0.0, [0.0, 0.0], 0.0) and not M.within("coverage", 1e-6, [0.0, 1e-6], 0.0)
    assert not M.within("missed", None, None, 1.0)


def test_window_class():
    assert M.window_class({"frames": True, "identity": True}, []) == "byte-identical"
    assert M.window_class({"frames": False, "identity": True}, []) == "score-identical"
    assert M.window_class({"frames": False, "identity": True}, ["missed"]) == "different"


def test_stage1_outcome():
    ok = {"a": True, "b": True}
    rows = {"missed": True, "team": True}
    assert M.stage1_outcome({"a": "byte-identical", "b": "score-identical"}, rows, ok, ok, ok)["outcome"] == "identical"
    assert M.stage1_outcome({"a": "byte-identical", "b": "different"}, rows, ok, ok, ok)["outcome"] == "bounded"
    r = M.stage1_outcome({"a": "byte-identical", "b": "byte-identical"}, {"missed": False, "team": True}, ok, ok, ok)
    assert r["outcome"] == "fail" and "missed" in r["reasons"][0]
    assert M.stage1_outcome({"a": "byte-identical"}, rows, {"a": False}, ok, ok)["reasons"] == ["fail (court path)"]
    assert M.stage1_outcome({"a": "byte-identical"}, rows, ok, {"a": False}, ok)["reasons"] == ["fail (frame set)"]
    assert M.stage1_outcome({"a": "byte-identical"}, rows, ok, ok, {"x": False})["reasons"] == ["fail (not repeatable)"]
    assert M.stage1_outcome({"a": "byte-identical"}, rows, ok, ok, {})["outcome"] == "fail"


def _win(missed, in_frame=100, ghosts=10, boxes=90, err=1.0, team_major=8, seed=0):
    rng = np.random.default_rng(seed)
    matched = {str(i): [float(err + 0.1 * rng.random()), 0.5, "near"] for i in range(20)}
    return {"missed": missed, "in_frame": in_frame, "nr_ghosts": ghosts, "nr_boxes": boxes, "far": missed // 3,
            "unmatched_1to1": missed + ghosts, "cov_acc": 10, "cov_live": 10, "duplicates": 2,
            "matched": matched, "team": {"n": 10, "majority": team_major}}


def test_dd_zero_when_mps_equals_cpu_and_signed_otherwise():
    base = [_win(20 + i, seed=i) for i in range(6)]
    arm = [_win(18 + i, seed=i) for i in range(6)]
    dd = M.dd_rows(base, arm, base, arm, n_boot=200, seed=0)
    assert set(dd) == set(M.ROWS)
    for k, v in dd.items():
        assert v["dd"] == pytest.approx(0.0, abs=1e-12) and v["interval"] == [0.0, 0.0], k
    arm_mps = [_win(19 + i, seed=i) for i in range(6)]          # the arm effect is one miss per window smaller on MPS
    dd = M.dd_rows(base, arm, base, arm_mps, n_boot=200, seed=0)
    assert dd["missed"]["dd"] == pytest.approx(6 / 600)
    assert dd["missed"]["interval"][0] > 0
    with pytest.raises(SystemExit):
        M.dd_rows(base, arm, base[:5], arm)


def test_stage2_outcome_and_platform_bound():
    dlt = {k: 0.001 for k in M.ROWS}
    dlt["coverage"] = 0.0
    dd = {k: {"dd": 0.0, "interval": [-0.0005, 0.0009]} for k in M.ROWS}
    dd["coverage"] = {"dd": 0.0, "interval": [0.0, 0.0]}
    assert M.stage2_outcome(dd, dlt, "STOP")["outcome"] == "pass"
    assert M.stage2_outcome(dd, dlt, "KILL")["outcome"] == "fail"
    dd["missed"] = {"dd": 0.0, "interval": [-0.0011, 0.0]}
    r = M.stage2_outcome(dd, dlt, "STOP")
    assert r["outcome"] == "fail" and r["i_rows"]["missed"] is False
    b = M.platform_bound(dd)
    assert b["missed"] == pytest.approx(0.0011) and b["team"] == pytest.approx(0.0009)


def test_inconclusive():
    kill = lambda v: v >= 0                          # P2: KILL when the one-to-one change is at least 0
    assert not M.inconclusive([(-0.0017, 0.001, kill)])
    assert M.inconclusive([(-0.0017, 0.002, kill)])
    assert M.inconclusive([(-0.0065, 0.0001, lambda v: -v > 0.0038), (-0.0017, 0.002, kill)])


def test_spot_windows_and_spot_ok_with_both_bases():
    mps_base = {"w1": _win(20), "w2": _win(20), "w3": _win(20)}
    mps_arm = {"w1": _win(19), "w2": _win(10), "w3": _win(16)}
    assert M.spot_windows(mps_base, mps_arm, "missed") == ["w2", "w3"]
    cpu_base = {"w1": _win(21), "w2": _win(22), "w3": _win(20)}       # the CPU base differs from the MPS base
    cpu_arm = {"w1": _win(20), "w2": _win(12), "w3": _win(17)}        # same effect as MPS on w1, w2; one less on w3
    assert M.spot_ok(cpu_base, mps_base, cpu_arm, mps_arm, "missed", "w2", 0.001)
    assert not M.spot_ok(cpu_base, mps_base, cpu_arm, mps_arm, "missed", "w3", 0.001)   # 1 over 300 > δ/2
    assert M.spot_ok(cpu_base, mps_base, cpu_arm, mps_arm, "missed", "w3", 0.01)
    # comparing CPU arm against the MPS base would be wrong: on w2 that would read 12 - 20 = -8 against -10
    assert not M.spot_ok(mps_base, mps_base, cpu_arm, mps_arm, "missed", "w2", 0.001)


def test_spot_on_a_matched_row():
    mps_base = {"w1": _win(20, err=1.0), "w2": _win(20, err=1.0)}
    mps_arm = {"w1": _win(20, err=1.0), "w2": _win(20, err=1.3)}
    assert M.spot_windows(mps_base, mps_arm, "position_p50_ft", k=1) == ["w2"]
    cpu_base = {"w1": _win(20, err=2.0), "w2": _win(20, err=2.0)}
    cpu_arm = {"w1": _win(20, err=2.0), "w2": _win(20, err=2.3)}
    assert M.spot_ok(cpu_base, mps_base, cpu_arm, mps_arm, "position_p50_ft", "w2", 0.01)
    cpu_arm["w2"] = _win(20, err=2.0)
    assert not M.spot_ok(cpu_base, mps_base, cpu_arm, mps_arm, "position_p50_ft", "w2", 0.01)


def test_third_repeat_never_duplicates_the_fixed_ones():
    rule = ["gsw_bkn_2015_s00_w00", "gsw_bkn_2015_s00_w04", "gsw_bkn_2015_s01_w00", "gsw_cha_2016_s00_w00"]
    ws = {"gsw_bkn_2015_s00_w00": {"class": "different"}, "gsw_bkn_2015_s00_w04": {"class": "byte-identical"},
          "gsw_bkn_2015_s01_w00": {"class": "score-identical"}, "gsw_cha_2016_s00_w00": {"class": "different"},
          M.EXTRA: {"class": "different"}}
    assert M.third_repeat(ws, rule) == ["gsw_bkn_2015_s01_w00"]
    ws["gsw_bkn_2015_s01_w00"] = {"class": "byte-identical"}
    assert M.third_repeat(ws, rule) == ["gsw_cha_2016_s00_w00"]
    assert M.third_repeat({s: {"class": "byte-identical"} for s in rule}, rule) == []


def test_collapse_counts_and_fix_problems():
    side = {"frames": [{"boxes": [{"bbox": [720.2, 100, 720.6, 300]}, {"bbox": [100, 100, 150, 300]}]},
                       {"boxes": [{"bbox": [500, 100, 500.5, 300]}]}]}
    c = M.collapse_counts(side)
    assert c == {"boxes": 3, "zero_width_at_720": 1}
    ok = {"update_calls": 5, "flag_false_calls": 5, "restored_calls": 5}
    assert M.fix_problems(ok, {"boxes": 3, "zero_width_at_720": 0}) == []
    assert M.fix_problems(ok, c)
    assert M.fix_problems(None, {"boxes": 0, "zero_width_at_720": 0})
    assert M.fix_problems({"update_calls": 0, "flag_false_calls": 0, "restored_calls": 0}, {"zero_width_at_720": 0})
    assert M.fix_problems({"update_calls": 5, "flag_false_calls": 4, "restored_calls": 5}, {"zero_width_at_720": 0})


def test_break_even():
    be = M.break_even(0.151, 10923)
    assert be == pytest.approx(M.ITEM_MIN / (M.CPU_PILOT_S / 60 - (0.151 * 10923 / 60 + M.MPS_EXTRA_MIN)))
    assert be < M.BREAK_EVEN_MAX
    assert M.break_even(0.5, 10923) == float("inf")


# ── records, platform, guards ─────────────────────────────────────────────────────────────────────────────────────
def _dev(**k):
    from tools.p8_resetfix import PINNED_VERSIONS
    d = {"requested": dict(M.PLATFORM), "resolved": {"detector": "mps", "court": "mps", "gate": "mps"},
         "clip_fix_scope": M.SCOPE, "clip_fix_scoped_names": ["a", "b"], "reset_fix": True, "detector_iou": None,
         "platform": {"mac_ver": "26.6.2", "machine": "arm64", "chip": "Apple M", "versions": dict(PINNED_VERSIONS)}}
    d.update(k)
    return d


def test_record_problems():
    from tools.p8_resetfix import R23_SHA
    det = {"sha256": R23_SHA, "model": "r23"}
    assert M.record_problems(_dev(), det, None) == []
    assert M.record_problems(_dev(detector_iou=0.55), det, 0.55) == []
    assert M.record_problems(_dev(clip_fix=True), det, None)
    assert M.record_problems(_dev(requested={"detector": "cpu", "court": "auto", "gate": "auto"}), det, None)
    assert M.record_problems(_dev(clip_fix_scope=None), det, None)
    assert M.record_problems(_dev(reset_fix=None), det, None)
    assert M.record_problems(_dev(), det, 0.55)
    assert M.record_problems(_dev(platform={"versions": {"torch": "2.3.0"}}), det, None)
    assert M.record_problems(_dev(), {"sha256": "x", "model": "r23"}, None)
    assert M.record_problems(None, None, None)


def test_platform_mismatch():
    a = _dev()["platform"]
    assert M.platform_mismatch(a, dict(a)) == []
    assert M.platform_mismatch(a, {**a, "mac_ver": "26.7"}) == ["mac_ver"]
    assert M.platform_mismatch(a, None) == ["platform record missing"]


def test_allow_list_and_held_out_refused():
    assert M.allowed(["gsw_cha_2016_s05_w00", "gsw_bkn_2015_s06_w00"])
    for bad in ("hou_cle_2016_s00_w00", "gsw_sac_2015_s00_w00", "gsw_ind_2016_s00_w00"):
        with pytest.raises(SystemExit):
            M.allowed([bad])


def test_folders(monkeypatch):
    for st in M.FOLDERS:
        assert M.folder(st).startswith("mpsparity_")
    monkeypatch.setitem(M.FOLDERS, "stage1", "r23")
    with pytest.raises(SystemExit):
        M.folder("stage1")
    monkeypatch.setitem(M.FOLDERS, "stage1", M.CPU_ARM)
    with pytest.raises(SystemExit):
        M.folder("stage1")


def test_rewrite_and_iou_env():
    cmd = ["python", "build_trajectories.py", "--source", "a.mp4"]
    assert M.rewrite(cmd, {}) == cmd
    assert M.rewrite(cmd, {M.ENV: "w.pt"})[:4] == ["python", "-m", "tools.p8_mpsparity", "child"]
    assert M.rewrite(["python", "x.py"], {M.ENV: "w.pt"}) == ["python", "x.py"]
    assert M.iou_from_env({}) is None and M.iou_from_env({M.IOU_ENV: "0.55"}) == 0.55
    with pytest.raises(SystemExit):
        M.iou_from_env({M.IOU_ENV: "0.45"})


@pytest.mark.parametrize("env", [
    {"P8_DEVICE_DETECTOR": "mps", "P8_TRACKER_RESET_FIX": "1", "P8_MPS_CLIP_FIX": "1"},
    {"P8_DEVICE_DETECTOR": "cpu", "P8_TRACKER_RESET_FIX": "1"},
    {"P8_DEVICE_DETECTOR": "mps"},
    {"P8_DEVICE_DETECTOR": "mps", "P8_TRACKER_RESET_FIX": "1", "P8_DEVICE_COURT": "cpu"},
    {"P8_DEVICE_DETECTOR": "mps", "P8_TRACKER_RESET_FIX": "1", "TRACKER_REID": "1"},
])
def test_child_refuses_other_platforms(monkeypatch, env):
    for k in ("P8_DEVICE", "P8_DEVICE_DETECTOR", "P8_DEVICE_COURT", "P8_DEVICE_GATE", "P8_MPS_CLIP_FIX",
              "P8_TRACKER_RESET_FIX", "TRACKER_REID"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(SystemExit):
        M.child([M.BUILD_SCRIPT, "--source", "x/gsw_cha_2016_s05_w00.mp4"])


def test_child_refuses_held_out_sources(monkeypatch):
    monkeypatch.setenv("P8_DEVICE_DETECTOR", "mps")
    monkeypatch.setenv("P8_TRACKER_RESET_FIX", "1")
    with pytest.raises(SystemExit):
        M.child([M.BUILD_SCRIPT, "--source", "x/hou_cle_2016_s00_w00.mp4"])


def test_stage_order(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "reports", lambda: tmp_path)
    assert M.stage_problems("smoke", "h") == []
    assert M.stage_problems("stage1", "h")
    (tmp_path / "p8_mpsparity_smoke.json").write_text(json.dumps({"head": "h", "passed": False}))
    assert M.stage_problems("stage1", "h") == ["the smoke did not pass"]
    (tmp_path / "p8_mpsparity_smoke.json").write_text(json.dumps({"head": "h", "passed": True}))
    assert M.stage_problems("stage1", "h") == [] and M.stage_problems("stage1", "other")
    assert M.stage_problems("repeat", "h")
    (tmp_path / "p8_mpsparity_stage1_scores.json").write_text(json.dumps({"head": "h", "windows": {}}))
    assert M.stage_problems("repeat", "h") == []
    (tmp_path / "p8_mpsparity_stage1.json").write_text(json.dumps({"head": "h", "outcome": "fail"}))
    assert M.stage_problems("stage2", "h") == ["stage 1's outcome is not identical or bounded"]
    (tmp_path / "p8_mpsparity_stage1.json").write_text(json.dumps({"head": "h", "outcome": "bounded"}))
    assert M.stage_problems("stage2", "h") == []


def test_repeat_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "reports", lambda: tmp_path)
    ws = {"gsw_bkn_2015_s00_w00": {"class": "byte-identical"}, "gsw_cha_2016_s03_w00": {"class": "different"},
          "gsw_cha_2016_s01_w03": {"class": "different"}, M.EXTRA: {"class": "different"}}
    (tmp_path / "p8_mpsparity_stage1_scores.json").write_text(json.dumps({"head": "h", "windows": ws}))
    assert M.stage_windows("repeat", {}, "h") == ["gsw_bkn_2015_s00_w00", M.EXTRA, "gsw_cha_2016_s01_w03"]


def test_rule_windows_are_d209s_pilot():
    pil = json.loads((REPO / "reports" / "research" / "p8_nmsarm_pilot.json").read_text())
    assert len(pil["windows"]) == M.N_RULE and M.EXTRA not in pil["windows"] and M.SMOKE not in pil["windows"]
    assert M.CHECK_WINDOW in pil["windows"]


# ── the H gap ────────────────────────────────────────────────────────────────────────────────────────────────────
H0 = [0.0427912873193019, 0.07280422724265236, -34.20708321652583, -0.011165033745783702, 0.19615664816258985,
      -44.69612277555936, 3.81509961019446e-06, 0.0014771594801414214, 0.6304230657075176]


def test_frame_gap():
    assert HC.frame_gap(H0, list(H0)) == {"identical": True, "median_px": 0.0, "max_px": 0.0}
    assert HC.frame_gap(None, None)["identical"] and HC.frame_gap(H0, None) is None
    shifted = list(H0)
    shifted[2] += 0.5                                # half a foot along x in court space
    g = HC.frame_gap(shifted, H0)
    assert not g["identical"] and g["median_px"] > 0 and g["max_px"] >= g["median_px"]


def test_window_h():
    a = {"frames": [{"frame": 0, "H": H0}, {"frame": 3, "H": H0}, {"frame": 6, "H": None}]}
    b = {"frames": [{"frame": 0, "H": H0}, {"frame": 3, "H": [x * 1.0 for x in H0[:2]] + [H0[2] + 1] + H0[3:]},
                    {"frame": 6, "H": H0}]}
    w = HC.window_h(a, b)
    assert w["frames_common"] == 3 and w["H_identical"] == 1 and w["one_side_null"] == 1
    assert w["frames_differing"] == 2 and w["median_px"] > 0
    assert HC.window_h(a, a)["frames_differing"] == 0


def test_hcheck_record():
    rec = json.loads((REPO / "reports" / "research" / "p8_mpsparity_hcheck.json").read_text())
    p = rec["pairs"]
    assert p["B_registered_vs_m8fix"]["pooled"]["H_identical"] == 253
    assert p["C_registered_vs_m6detcpu"]["pooled"]["frames_differing"] == 0
    assert p["D_m7repeat_vs_registered"]["pooled"]["frames_differing"] == 0
