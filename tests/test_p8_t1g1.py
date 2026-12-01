"""tools/p8_t1g1.py (docs/research/P8_t1g1.md): T1's readout and G1's classes."""

import ast
import inspect

import numpy as np
import pytest

from tools import p8_t1g1 as T


def _w(n, c, tracks):
    return {"n": n, "c": c, "tracks": [{"wrong": w, "crops": k, "rows": 1} for w, k in tracks]}


def test_t1_window_level_first():
    wins = [_w(100, 30, [(True, 20), (False, 20)]), _w(100, 5, [(True, 20), (False, 20)])] + \
           [_w(100, 0, [(False, 20)]) for _ in range(8)]
    r = T.t1_readout(wins)
    assert r["failed_windows"] == 1 and r["M1_share_in_failed"] == pytest.approx(30 / 35)
    assert r["reading"] == "window-level" and r["top10pct_share"] == pytest.approx(30 / 35)


def test_t1_crop_then_feature():
    spread = [_w(100, 5, [(True, 4), (False, 20), (False, 20)]) for _ in range(10)]
    assert T.t1_readout(spread)["reading"] == "crop-limited"            # 4 / 20 = 0.2
    spread2 = [_w(100, 5, [(True, 18), (False, 20)]) for _ in range(10)]
    r = T.t1_readout(spread2)
    assert r["reading"] == "feature-limited" and r["M2_crop_ratio"] == pytest.approx(0.9)


def test_window_colour_uses_teambound_rules():
    rows = [{"cid": 1, "label": 0, "team": 10, "crop": True}, {"cid": 1, "label": 0, "team": 10, "crop": False},
            {"cid": 2, "label": 0, "team": 20, "crop": True}, {"cid": 3, "label": 1, "team": 20, "crop": True},
            {"cid": 4, "label": None, "team": 20, "crop": True}]
    o = {"current": [True, True, False, True], "O1": [True, True, True, True]}
    w = T.window_colour(rows, o)
    assert w["n"] == 4 and w["c"] == 1
    assert [t["wrong"] for t in w["tracks"]] == [False, True, False]   # label 0 maps to team 10; track 2 is 20
    assert [t["crops"] for t in w["tracks"]] == [1, 1, 1]


def test_g1_flags_and_class_order():
    sv = np.array([[10.0, 10.0], [30.0, 30.0]] + [[60.0 + 3 * k, 45.0] for k in range(8)])
    ft = np.array([[10.5, 10.0], [14.0, 10.0], [30.0, 34.0], [40.0, 20.0], [-5.0, 20.0]])
    nonref = [0, 1, 2, 3, 4]
    f1 = T.ghost_flags(1, ft, sv, nonref, set(), [0, 0, 1, 1], [])
    assert f1["D"] and T.classify(f1) == "D"                              # player 0 already has box 0 at 0.5 ft
    f2 = T.ghost_flags(2, ft, sv, nonref, set(), [0, 0, 1, 1], [])
    assert not f2["D"] and T.classify(f2) == "E"                          # 4 ft from player 1, who has no box
    f3 = T.ghost_flags(3, ft, sv, nonref, set(), [0, 0, 1, 1], [])
    assert T.classify(f3) == "F"
    f4 = T.ghost_flags(4, ft, sv, nonref, set(), [0, 0, 1, 1], [])
    assert f4["B"] and T.classify(f4) == "B"                              # 5 ft outside the court
    f5 = T.ghost_flags(3, ft, sv, nonref, set(), [0, 0, 10, 10], [[0, 0, 10, 10, 0.9]])
    assert T.classify(f5) == "C"
    f6 = T.ghost_flags(2, ft, sv, nonref, {2}, [0, 0, 1, 1], [])
    assert T.classify(f6) == "P"
    assert T.classify({**f4, "a3": True}) == "A" and T.classify({**f6, "a1": True}) == "P"


def test_frame_flags_shares_and_levers():
    frames = [{"wi": i % 4, "f": i, "camera_f": float(i), "wide": 0.5 + i / 100, "cut_before": i == 3,
               "nonref": 10, "ghosts": 1} for i in range(40)]
    ghosts = [{"wi": x["wi"], "f": x["f"], "P": False, "B": False, "C": False, "D": False, "near_ft": 4.0}
              for x in frames]
    T.add_frame_flags(frames, ghosts)
    a = [g_ for g_ in ghosts if T.classify(g_) == "A"]
    assert {g_["f"] for g_ in a} == {0, 1, 2, 3, 36, 37, 38, 39}         # a2 bottom decile, a1 top decile, a3
    sh = T.shares(frames, ghosts, 4)
    assert sh["all"]["per_box"] == pytest.approx(0.1) and sh["A"]["per_box"] == pytest.approx(8 / 400)
    assert sh["E"]["per_box"] == pytest.approx(32 / 400)
    assert T.lever_candidates(sh) == [c for c in ("A", "E") if sh[c]["interval"][0] >= 0.01]


def test_scope_and_writes():
    src = inspect.getsource(T)
    assert "hou_cle" not in src and "gsw_sac" not in src
    with pytest.raises(SystemExit):
        T.allowed("gsw_sac_2015")
    tree = ast.parse(src)
    a = [ast.unparse(n.args[0]) for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "atomic_write"]
    assert a == ["REPO / 'reports' / 'research' / 'p8_t1.json'", "d / f'{game}.json'",
                 "REPO / 'reports' / 'research' / 'p8_g1.json'"]


def test_allowed_refuses_held_out_names():
    for name in ("hou_cle_2016", "12.16.2015.PHX.at.GSW", "gsw_sac_2015"):
        with pytest.raises(SystemExit):
            T.allowed(name)
    T.allowed("gsw_cha_2016")


def test_reference_acc_reads_d214s_record():
    rec = {"per_game": {"gsw_cha_2016": {"accuracy": {"current": 0.81, "O1": 0.905}}}}
    assert T.reference_acc(rec, "gsw_cha_2016", "O1") == 0.905
    assert T.reference_acc(rec, "gsw_bkn_2015", "O1") is None


def test_watch_holds_no_other_games_files(tmp_path, monkeypatch):
    from tools import p8_rebaseline as RB
    ref, ms = tmp_path / "ref", tmp_path / "ms"
    other = "hou" + "_cle_2016"
    for root in (ref, ms):
        (root / "builds" / "r23").mkdir(parents=True)
        (root / "label_build").mkdir()
        (root / "cache" / "scorecard").mkdir(parents=True)
        (root / "truth_accept").mkdir()
        (root / "labels" / "gsw_cha_2016").mkdir(parents=True)
    for s in ("gsw_cha_2016_s00_w00", f"{other}_s00_w00"):
        (ref / "builds" / "r23" / f"{s}_frames.json").write_text("{}")
        (ref / "label_build" / f"{s}.mp4").write_text("x")
        (ref / "cache" / "scorecard" / f"{s}.json").write_text("{}")
    r = {"ref": ref, "ms": ms, "ws": tmp_path / "ws"}
    monkeypatch.setattr(RB, "truths", lambda rr: {"gsw_cha_2016": {"current": ms}})
    files = T.watch_files("gsw_cha_2016", ["gsw_cha_2016_s00_w00"], r)
    assert files and not any(other in str(p) for p in files)
    assert any(p.name == "gsw_cha_2016_s00_w00_frames.json" for p in files)
    with pytest.raises(SystemExit):
        T.watch_files("gsw_cha_2016", [f"{other}_s00_w00"], r)
    w = T.watch("gsw_cha_2016", ["gsw_cha_2016_s00_w00"], r)
    assert not any(other in k for k in w)
    src = inspect.getsource(T)
    assert "RB.manifest" not in src                                     # the unscoped manifest is gone
