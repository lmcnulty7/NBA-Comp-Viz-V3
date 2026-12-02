"""tools/p8_t2s.py (P8_t2.md section 10): the T_all ceiling of relabelling thin tracks."""

import inspect

import pytest

from tools import p8_t2s as T


def _rows(cid, label, teams, crops):
    return [{"cid": cid, "label": label, "team": t, "crop": i < crops} for i, t in enumerate(teams)]


def _window():
    # label 0 maps to team 10, label 1 to team 20
    return (_rows(1, 0, [10] * 6, 6) + _rows(2, 1, [20] * 6, 6)      # thick, right
            + _rows(3, 0, [20] * 3, 1)                                # thin, colour-wrong
            + _rows(4, None, [20] * 2, 2)                             # thin, abstained
            + _rows(5, 1, [10] * 5, 5))                               # thick, colour-wrong


def test_current_and_ceilings():
    w = _window()
    assert T.window_t_all(w, None) == (12, 22)                         # tracks 3, 4, 5 wrong (abstained counts wrong)
    assert T.window_t_all(w, 3) == (17, 22)                            # tracks 3 and 4 fixed
    assert T.window_t_all(w, 5) == (22, 22)                            # track 5 too
    assert T.window_t_all(w, T.EVERY) == (22, 22)


def test_new_label_when_no_label_maps_to_the_team():
    w = _rows(1, 0, [10] * 4, 4) + _rows(2, 0, [10] * 3, 3) + _rows(3, None, [20] * 2, 2)
    assert T.window_t_all(w, None) == (7, 9)
    assert T.window_t_all(w, 2) == (9, 9)                              # track 3 gets a new label for team 20


def test_game_level_and_rule_constants():
    rec = {"windows": {"a": {"rows": _window()}, "b": {"rows": []}}}
    assert T.game_t_all(rec, None) == pytest.approx(12 / 22)
    assert T.K_RULE == 3 and T.K_BESIDE == 7 and T.KILL == 0.025
    s = T.strata(rec)
    assert s["0-1"]["colour_wrong_tracks"] == 1 and s["2-3"]["abstained_tracks"] == 1
    assert s["4-7"]["colour_wrong_rows"] == 5


def test_scope():
    src = inspect.getsource(T)
    assert "hou_cle" not in src and "gsw_sac" not in src
    with pytest.raises(SystemExit):
        T.allowed("12.16.2015.PHX.at.GSW")
