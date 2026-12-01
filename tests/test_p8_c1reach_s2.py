"""tools.p8_c1reach_s2: the zones of 10.6 under both gaps, the increment, its reach form, and the venv boundary."""

import ast
import inspect

import numpy as np

from tools import p8_c1reach_s2 as S2


def test_bars():
    assert S2.bars(0.0021) == {"kill": -0.0021, "bar": -0.0042}
    b = S2.bars(0.0069)
    assert abs(b["kill"] + 0.0069) < 1e-12 and abs(b["bar"] + 0.0090) < 1e-12


def test_outcome_zones():
    o = lambda p, iv, fiv, pooled=-0.001, ghost=True, gap=0.0021: S2.outcome(p, iv, fiv, pooled, ghost, gap)
    assert o(-0.001, [-0.003, 0.001], None).startswith("kill")
    assert o(-0.003, [-0.005, -0.001], None).startswith("short of the bar")
    assert o(-0.005, [-0.008, -0.001], [-0.006, -0.0015]).startswith("not resolvable")
    assert o(-0.005, [-0.008, -0.001], [-0.006, -0.004]).startswith("not shown")
    assert o(-0.005, [-0.008, -0.003], None, pooled=0.001).startswith("not shown (pooled)")
    assert o(-0.005, [-0.008, -0.003], None, ghost=False).startswith("ghost failure")
    assert o(-0.005, [-0.008, -0.003], None).startswith("a training-arm design is justified")
    assert o(-0.005, [-0.008, -0.003], None, gap=0.0069).startswith("kill")      # under the larger gap


def _box(x, y, s=0.9):
    return [x - 1.0, y - 6.0, x + 1.0, y, s, 0]


def test_increment_marks_union():
    sv = np.array([[10.0, 10.0], [12.0, 10.0], [20.0, 20.0]] + [[60.0 + 3 * k, 40.0] for k in range(7)])
    fr = {"sv": sv.tolist(), "Ht": np.eye(3).tolist(), "inside": [True] * 10,
          "r23_post": [_box(10.1, 10.0)], "r23_low": [],
          "c1": [{"player": 1, "pid": 7, "unit": "D-i", "subclass": "C1a_other"},
                 {"player": 2, "pid": 8, "unit": "P-i", "subclass": "C1c"}]}
    teacher = [_box(10.1, 10.0), _box(12.1, 10.0)]                      # the teacher reaches player 1
    crowd = [[*_box(10.1, 10.0)[:4], 0.9, "person"], [*_box(12.2, 10.0)[:4], 0.8, "person"],
             [*_box(20.1, 20.0)[:4], 0.6, "person"], [*_box(20.3, 20.1)[:4], 0.4, "person"]]
    st = S2.increment_marks(fr, teacher, crowd, 0.5)
    m = {x["player"]: x for x in st["misses"]}
    assert m[1]["union"] and not m[1]["increment"]                      # the held teacher reaches it already
    assert m[2]["union"] and m[2]["increment"]                          # only the merged CrowdDet box reaches it
    assert (st["hits"], st["hits_reached_crowd"], st["hits_reached_union"]) == (1, 1, 1)
    assert st["cost"]["crowd"]["boxes"] == 3 and st["cost"]["union"]["boxes"] == 3   # two CrowdDet boxes merged away
    masked = S2.increment_marks(fr, teacher, crowd, 0.5, referees=[[19.1, 14.0, 21.1, 20.0, 0.9, 1]])
    assert not {x["player"]: x for x in masked["misses"]}[2]["increment"]  # the referee mask drops it
    r = S2.as_reach(st["misses"], S2.HEADLINE)
    assert [x["teacher"] for x in r] == [False, True] and not any(x["floor"] for x in r)
    assert S2.as_reach(st["misses"], S2.APART) == []


def test_union_and_mask():
    t = [[0, 0, 10, 20, 0.9, "player"]]
    c = [[0.5, 0, 10.5, 20, 0.8, "person"], [30, 0, 40, 20, 0.7, "person"]]
    assert S2.union_boxes(t, c) == t + [c[1]]
    assert S2.referee_mask(c, [[30, 0, 40, 19, 0.5, 1]]) == [c[0]]


def test_reading_follows_the_registered_gap():
    inc = {"point": -0.005, "interval": [-0.008, -0.003], "f_only_interval": [-0.006, -0.004]}
    r = S2.reading(inc, -0.001, True, 0.0021)
    assert r["action"].startswith("passes, not robust to the transfer residual")
    assert r["under gap 0.0021"].startswith("a training-arm design") and r["sensitivity, gap 0.0069"].startswith("kill")
    strong = {"point": -0.011, "interval": [-0.014, -0.0095], "f_only_interval": [-0.012, -0.0093]}
    assert S2.reading(strong, -0.002, True, 0.0021)["action"].startswith("a training-arm design is justified")


def test_load_is_weights_only_and_strict():
    src = inspect.getsource(S2.load_detector)
    calls = [n for n in ast.walk(ast.parse(src.strip().replace("\n    ", "\n") if False else src))
             if isinstance(n, ast.Call) and ast.unparse(n.func) == "torch.load"]
    assert calls and all(any(k.arg == "weights_only" and ast.unparse(k.value) == "True" for k in c.keywords)
                         for c in calls)
    assert "strict=True" in src and "except Exception" in src


def test_venv_steps_import_nothing_from_the_repository():
    for fn in (S2.check_source, S2.load_detector, S2._venv_common, S2.cmd_run):
        src = inspect.getsource(fn)
        assert "from tools" not in src and "import tools" not in src, fn.__name__
    assert S2.WEIGHTS_SHA is None or len(S2.WEIGHTS_SHA) == 64


def test_writes():
    src = inspect.getsource(S2)
    tree = ast.parse(src)
    w = [ast.unparse(n.args[0]) for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "write_atomic"]
    a = [ast.unparse(n.args[0]) for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "atomic_write"]
    assert w == ["out_d / ('crowddet_probe.json' if probe else 'crowddet.json')"]
    assert a == ["REPO / 'reports' / 'research' / name"] * 2                # the report and the 13.11 diagnosis
    assert "gsw_sac" not in src and "hou_cle" not in src


def test_increment_table_losses_and_h():
    sv = np.array([[10.0, 10.0], [12.0, 10.0], [20.0, 20.0]] + [[60.0 + 3 * k, 40.0] for k in range(7)])
    fr = {"window": "gsw_cha_2016_s00_w00", "frame": 6, "sv": sv.tolist(), "Ht": np.eye(3).tolist(),
          "inside": [True] * 10, "r23_post": [_box(10.1, 10.0)], "r23_low": [],
          "c1": [{"player": 1, "pid": 7, "unit": "D-i", "subclass": "C1a_other"},
                 {"player": 2, "pid": 8, "unit": "P-i", "subclass": "C1c"}]}
    inp = {"frames": [fr], "per_window": {
        "gsw_cha_2016_s00_w00": {"game": "gsw_cha_2016", "n": 2, "by": {"D-i|C1a_other": 1, "P-i|C1c": 1}},
        "gsw_bkn_2015_s00_w00": {"game": "gsw_bkn_2015", "n": 3, "by": {"D-i|C1b": 3}}}}
    tea = {"boxes": {"gsw_cha_2016_s00_w00/6": [_box(10.1, 10.0), _box(12.1, 10.0)]}}
    crowd = {"boxes": {"gsw_cha_2016_s00_w00/6": [[*_box(20.1, 20.0)[:4], 0.6, "person"]]}}
    f = {"gsw_cha_2016": {"f_pres": 0.5, "f_plc": 0.25}, "gsw_bkn_2015": {"f_pres": 0.6, "f_plc": 0.4}}
    t = S2.increment_table(inp, tea, crowd, 0.5, None, None, None, f, {"gsw_cha_2016": 1000, "gsw_bkn_2015": 1000},
                           False)
    assert t["population_loss"]["apart"] == {"lost": 3, "of": 3}          # bkn's C1b has no sampled frame
    assert t["population_loss"]["headline"] == {"lost": 0, "of": 2}
    assert t["headline_increment"]["gsw_cha_2016"]["point"] == -0.00025   # player 2 (P-i) at f_plc
    assert t["H_per_population"]["gsw_cha_2016"]["point"] == -0.00025     # player 2 was unreached before CrowdDet
    assert sum(t["union_losses_sampled"].values()) == 0


def test_classify_unreached_13_11():
    sv = [[10.0, 10.0], [11.8, 10.0], [30.0, 30.0], [40.0, 30.0], [50.0, 49.0]] + [[60.0 + 3 * k, 45.0] for k in range(5)]
    fr = {"sv": sv, "Ht": np.eye(3).tolist(), "inside": [True] * 10,
          "r23_post": [[7.0, 4.0, 13.0, 10.0, 0.9, 0], _box(30.0, 30.0), _box(40.0, 30.0), _box(50.0, 51.0),
                       _box(60.0, 45.0)]}
    crowd = [[8.5, 4.0, 14.5, 10.0, 0.9, "p"],          # overlaps player 0's box, but its foot goes to player 1: (iii)
             [*_box(30.0, 30.0)[:4], 0.4, "p"],         # below the score: player 2 has no overlap, (i)
             [39.0, 24.0, 41.0, 34.0, 0.8, "p"],        # player 3: overlaps, foot 4 ft lower, (ii)
             [49.0, 47.5, 51.0, 53.5, 0.8, "p"],        # player 4: within 3 ft, but off the court plus 3 ft, other
             [*_box(60.0, 45.0)[:4], 0.9, "p"]]         # player 5: reached, not listed
    rows = {r["player"]: r for r in S2.classify_unreached(fr, crowd, 0.5)}
    assert {j: r["class"] for j, r in rows.items()} == {0: "iii", 2: "i", 3: "ii", 4: "other"}
    assert rows[0]["overlaps"][0]["assigned_to"] == 1 and rows[0]["overlaps"][0]["iou"] == 0.6
    assert rows[3]["overlaps"][0]["bottom_offset_px"] == 4.0 and rows[3]["overlaps"][0]["foot_from_r23_ft"] == 4.0
    assert rows[4]["why"] == "removed by the court filter" and not rows[4]["overlaps"][0]["court_kept"]
    st = S2.increment_marks({**fr, "r23_low": [], "c1": []}, [], crowd, 0.5)
    assert st["hits"] - st["hits_reached_crowd"] == len(rows)


def test_probe_and_diagnosis_compute_no_c1_reach():
    for fn in (S2.cmd_report, S2.cmd_diagnose):
        src = inspect.getsource(fn)
        assert 'xc = {**x, "c1": [], "r23_low": []}' in src, fn.__name__
    diag = inspect.getsource(S2.cmd_diagnose)
    assert "increment_marks(x," not in diag and "frame_stats(x," not in diag and "classify_unreached(x," not in diag
