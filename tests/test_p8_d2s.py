"""tools/p8_d2s.py (P8_d2_falsifier.md section 8): the merge, the filters, the scale and the rule."""

import inspect

import numpy as np
import pytest

from tools import p8_d2s as D


def _box(x, y, s=0.9):
    return [x - 1.0, y - 6.0, x + 1.0, y, s, 0]


def test_merge_gives_r23_priority():
    post = [_box(10, 10)]
    tb = [_box(10.2, 10, 0.5), _box(20, 20, 0.5)]
    u, joined = D.merge(post, tb)
    assert joined == [tb[1]] and u == post + [tb[1]]


def test_teacher_kept_needs_sidecar_h_court_and_mask():
    H = np.eye(3).tolist()
    tb = [_box(10, 10, 0.5), _box(10, 60, 0.5), _box(30, 30, 0.1), _box(40, 20, 0.5)]
    assert D.teacher_kept(tb, None, [], True) == []                      # no sidecar H: no teacher boxes
    kept = D.teacher_kept(tb, H, [], True)
    assert kept == [tb[0], tb[3]]                                       # off court (y 60) and below 0.1471 dropped
    assert D.teacher_kept(tb, H, [_box(40, 20)], True) == [tb[0]]       # referee-masked
    assert D.teacher_kept(tb, H, [_box(40, 20)], False) == [tb[0], tb[3]]


def test_frame_marks_reach_and_beyond():
    sv = [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]] + [[60.0 + 3 * k, 45.0] for k in range(7)]
    fr = {"sv": sv, "Ht": np.eye(3).tolist(), "r23_post": [_box(10, 10)], "r23_low": [_box(30, 30, 0.3)],
          "c1": [{"player": 0, "subclass": "C1c", "unit": "D-i"}, {"player": 1, "subclass": "C1a_other", "unit": "P-i"},
                 {"player": 2, "subclass": "C1c", "unit": "D-i"}]}
    teacher = [_box(20, 20, 0.5), _box(30.2, 30, 0.5), _box(10.1, 10, 0.5)]
    m = D.frame_marks(fr, teacher, np.eye(3).tolist(), [])
    assert [x["union"] for x in m] == [True, True, True]
    assert [x["union_beyond_post"] for x in m] == [False, True, True]
    assert [x["union_beyond_floor"] for x in m] == [False, True, False]  # player 2 is the floor's
    assert [x["teacher_alone"] for x in m] == [True, True, True]
    m2 = D.frame_marks(fr, teacher, None, [])                            # no sidecar H: r23 only
    assert [x["union"] for x in m2] == [True, False, False]


def test_scale_bound_and_rule():
    marks = {"gsw_cha_2016_s00_w00": [{"subclass": "C1c", "unit": "D-i", **{k: k == "union" for k in D.KINDS}},
                                      {"subclass": "C1c", "unit": "D-i", **{k: False for k in D.KINDS}}],
             "gsw_bkn_2015_s00_w00": [{"subclass": "C1c", "unit": "D-i", **{k: True for k in D.KINDS}}]}
    per_window = {"gsw_cha_2016_s00_w00": {"n": 10}, "gsw_bkn_2015_s00_w00": {"n": 4}}
    sc = D.scale(marks, per_window)
    assert sc["gsw_cha_2016_s00_w00"]["union"] == 5.0 and sc["gsw_bkn_2015_s00_w00"]["union"] == 4.0
    b = D.bound(sc, {"gsw_cha_2016_s00_w00": 1000, "gsw_bkn_2015_s00_w00": 100})
    assert b["gsw_cha_2016"]["union"]["U"] == pytest.approx(-0.005)
    assert b["pooled"]["union"]["U"] == pytest.approx(-9 / 1100)
    r = D.rule(b)
    assert r["fails_gate"] and r["reading"].startswith("the presence route alone, at inference")
    b2 = {"gsw_cha_2016": {"union": {"U": -0.011}}, "gsw_bkn_2015": {"union": {"U": -0.012}},
          "pooled": {"union": {"U": -0.021}}}
    assert not D.rule(b2)["fails_gate"]
    b4 = {"gsw_cha_2016": {"union": {"U": -0.011}}, "gsw_bkn_2015": {"union": {"U": -0.009}},
          "pooled": {"union": {"U": -0.021}}}
    assert D.rule(b4)["fails_gate"]                                     # every game, bkn too (D183)
    b3 = {"gsw_cha_2016": {"union": {"U": -0.011}}, "pooled": {"union": {"U": -0.019}}}
    assert D.rule(b3)["fails_gate"]


def test_scope():
    src = inspect.getsource(D)
    assert "hou_cle" not in src and "gsw_sac" not in src
    assert D.GATE_GAME == -0.010 and D.GATE_POOLED == -0.020
