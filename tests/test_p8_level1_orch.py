"""Tests of the Level 1 build (PLAN.md D229; docs/research/P8_level1_seal.md v4 sections 4, 6 and 7): the sealed key,
its data root and pin check, the guard lift (committed key only), preflight, resume_once and the ledger's chain and
release records, the 12-layout path, the decision code, the orchestrator (with a fake pipeline and the real
pipeline's pure parts) and the manifest. Every test uses temporary test sets, ledgers and files; no S1 or
admitted-game video, play-by-play or SportVU file is opened, and no hou_cle_2016 file is read."""

import ast
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path

import pytest

from tools import p8_level1_decide as D
from tools import p8_level1_layouts as L
from tools import p8_level1_orch as O
from tools import research_testset as R

REPO = Path(__file__).resolve().parents[1]
FAKE_HOMES = {"arena_x": ["QXA"], "arena_y": ["QYA"], "arena_z": ["QZA", "QZB"]}
FAKE_GAMES = ["11.01.2015.QAA.at.QXA", "11.02.2015.QAB.at.QXA", "11.03.2015.QAC.at.QYA", "11.04.2015.QAD.at.QZA",
              "11.05.2015.QAE.at.QZB"]


# ── helpers ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def win(err=1.0, n=5, in_frame=10, cov=(9, 10), missed=0, errs=None):
    """A window_stats-like record: n matched players at error err (or the errors errs), the counts every row reads."""
    errs = errs if errs is not None else [err] * n
    return {"missed": missed, "far": 0, "in_frame": in_frame, "nr_ghosts": 0, "nr_boxes": 10, "unmatched_1to1": 0,
            "cov_acc": cov[0], "cov_live": cov[1], "duplicates": 0, "team": {"n": 0, "majority": 0},
            "matched": {f"p{i}": [e, 0.0, "near"] for i, e in enumerate(errs)}}


def extra(i=0):
    return {"window": f"w{i}", "truth_frames": 10, "testable": 5, "live_s": 20.0, "live_wide_s": 10.0}


def make_key(games=FAKE_GAMES, homes=FAKE_HOMES, manifest="m" * 64, identity="d85_selection", min_arenas=2):
    tags = {g: f"lv1t{i}" for i, g in enumerate(sorted(games))}
    return {"games": sorted(games), "tags": tags, "arena_homes": homes, "manifest_sha256": manifest,
            "min_arenas": min_arenas,
            "video_ids": {g: f"vid{i}" for i, g in enumerate(sorted(games))},
            "games_meta": {t: {"sportvu": g, "video_id": f"vid{i}", "identity": identity}
                           for i, (g, t) in enumerate(sorted(tags.items()))}}


class FakePipe:
    """Scripted stage outcomes per tag: stop (a step raising StageStop), error (a step raising RuntimeError every
    time), oom (a step raising MemoryError once: a procedure failure), A, B, C ("use", "apart", "unused"), err (the
    windows' error), wins (the windows), score_stop (scoring raising StageStop). files: {(tag, stage): hashes}."""

    def __init__(self, plan=None, seal_ok=True, files=None):
        self.plan, self.calls, self.seal_ok, self.oomed = plan or {}, [], seal_ok, set()
        self.filemap = files or {}
        self.over = lambda: False

    def _step(self, name, tag):
        self.calls.append((name, tag))
        p = self.plan.get(tag, {})
        if p.get("oom") == name and (name, tag) not in self.oomed:
            self.oomed.add((name, tag))
            raise MemoryError("a procedure failure")
        if p.get("error") == name:
            raise RuntimeError("a non-kill error 1.234")
        if p.get("varying") == name:
            raise RuntimeError(f"a varying error {len(self.calls)}")
        if p.get("guard") == name:
            raise SystemExit("tools.p8_frozen: 1 broadcast CV test item(s) reached development code")
        if p.get("oserror") == name:
            raise p.get("oserror_exc") or PermissionError(13, "Permission denied", "/sealed/work/x.json")
        if p.get("layout_guard") == name:
            raise SystemExit("tools.p8_level1_layouts: x is not one of the 12 frozen layouts")
        if p.get("stop") == name:
            raise O.StageStop(f"{name} stopped")
        if p.get("cap_in") == name:
            raise O.StageStop(f"cap: {name} passed 1.5 times the estimate")
        return {}

    def tree_clean(self):
        return None

    def seal_check(self):
        self.calls.append(("seal", None))
        return {"ok": self.seal_ok, "problems": [] if self.seal_ok else ["models.x"]}

    def files(self, tag, stage, sync=False):
        if sync:
            self.calls.append(("durable", tag, stage))
        return dict(self.filemap.get((tag, stage), {}))

    def hash_files(self, rels):
        merged = {k: v for d in self.filemap.values() for k, v in d.items()}
        return {r: merged.get(r) for r in rels}

    def __getattr__(self, name):
        if name in O.STEPS_T + O.STEPS_B and name not in ("accept_ab", "check_c", "layout"):
            return lambda tag: self._step(name, tag)
        raise AttributeError(name)

    def layout(self, tag):
        self._step("layout", tag)
        return {"chosen": "espn17_720", "tried": list(L.LAYOUTS12)}

    def accept_ab(self, tag):
        self._step("accept_ab", tag)
        p = self.plan.get(tag, {})
        return {"A": {"pass": p.get("A", True)}, "B": {"pass": p.get("B", True)}}

    def check_c(self, tag):
        self._step("check_c", tag)
        return {"use": self.plan.get(tag, {}).get("C", "use")}

    def score(self, tag):
        self._step("score", tag)
        p = self.plan.get(tag, {})
        if p.get("score_stop"):
            raise O.StageStop("the truth's label windows are not the scored windows")
        if "wins" in p:
            return p["wins"], [extra(i) for i in range(len(p["wins"]))]
        return [win(p.get("err", 1.0)) for _ in range(4)], [extra(i) for i in range(4)]


def run(tmp_path, plan=None, resume=False, pipe=None, clock=None, key=None, hooks=None):
    lines = []
    pipe = pipe or FakePipe(plan)
    r = O.Run(key or make_key(), pipe, tmp_path / "level1", resume=resume, say=lines.append, hooks=hooks,
              **({"clock": clock} if clock else {}))
    return r.go(), pipe, lines


# ── decision code (section 4 C): hand-computable ────────────────────────────────────────────────────────────────────
def test_cells_follow_the_outcome_table_at_the_boundaries():
    c = D.cell
    assert c("position_p50_ft", {"interval": [1.0, 2.0]}) == "pass"
    assert c("position_p50_ft", {"interval": [2.0, 2.5]}) == "inconclusive"
    assert c("position_p50_ft", {"interval": [2.01, 2.5]}) == "fail"
    assert c("position_p90_ft", {"interval": [4.0, 5.0]}) == "pass"
    assert c("position_p90_ft", {"interval": [5.0001, 6.0]}) == "fail"
    assert c("coverage", {"interval": [0.5, 0.9]}) == "pass"
    assert c("coverage", {"interval": [0.3, 0.49]}) == "fail"
    assert c("coverage", {"interval": [0.4, 0.6]}) == "inconclusive"
    assert c("coverage", {"interval": None}) == "inconclusive"
    assert D.combine({"a": "pass", "b": "pass"}) == "pass"
    assert D.combine({"a": "pass", "b": "inconclusive"}) == "inconclusive"
    assert D.combine({"a": "inconclusive", "b": "fail"}) == "fail"


def test_two_windows_give_the_hand_computed_pooled_values_and_intervals():
    # windows A (5 pairs at 1 ft, coverage 2/10, 5 of 10 matched) and B (10 pairs at 3 ft, coverage 8/10, 10 of 10):
    # the resamples are AA, AB and BB, each with probability at least 1/4, so the 2.5 and 97.5 percentiles are the
    # AA and BB values
    a, b = win(1.0, n=5, cov=(2, 10)), win(3.0, n=10, cov=(8, 10))
    r = D.rows([a, b])
    assert r["position_p50_ft"]["value"] == 3.0 and r["position_p50_ft"]["interval"] == [1.0, 3.0]
    assert r["coverage"]["value"] == pytest.approx(0.5) and r["coverage"]["interval"] == [0.2, 0.8]
    assert r["matched_share"]["value"] == pytest.approx(0.75) and r["matched_share"]["interval"] == [0.5, 1.0]
    assert D.l1_intervals([a, b])["position_p50_ft"] == [1.0, 3.0]
    assert D.cells_of([a, b]) == {"position_p50_ft": "inconclusive", "position_p90_ft": "pass",
                                  "coverage": "inconclusive"}


def test_identical_windows_give_degenerate_intervals_and_a_pass():
    r = D.rows([win(1.0)] * 3)
    assert r["position_p50_ft"] == {"value": 1.0, "interval": [1.0, 1.0]}
    assert r["coverage"]["interval"] == [0.9, 0.9] and r["matched_share"]["interval"] == [0.5, 0.5]
    assert D.combine(D.cells_of([win(1.0)] * 3)) == "pass"


def varied():
    return [win(errs=[1.0 + 0.1 * i + 0.013 * k for k in range(3 + i % 3)], cov=(5 + i % 4, 10)) for i in range(7)]


def test_the_pooled_bootstrap_is_the_pinned_aggregation_and_its_unrounded_intervals_round_to_it():
    from tools.p8_rebaseline import unit_rows
    wins = varied()
    assert (D.POOL_BOOT_N, D.POOL_SEED) == (2000, 0)
    pinned = unit_rows(wins, 2000, 0)
    mine = D.rows(wins)
    assert {k: mine[k] for k in pinned} == pinned
    iv = D.l1_intervals(wins, "pooled")
    for k in D.LEVEL1_ROWS:
        assert [round(x, 5) for x in iv[k]] == pinned[k]["interval"], k


def test_a_games_own_intervals_are_the_pinned_scorers_window_bootstrap_unrounded():
    from tools import p8_scorecard as S
    wins = varied()
    iv = D.l1_intervals(wins, "scorer")
    m_by_w = {i: [{"err": m[0]} for m in w["matched"].values()] for i, w in enumerate(wins)}
    errs = lambda pooled: [m["err"] for m in pooled]
    for k, q in (("position_p50_ft", 50), ("position_p90_ft", 90)):
        assert [round(x, 3) for x in iv[k]] == S.boot_windows(m_by_w, lambda p, q=q: S.pct(errs(p), q)), k
    assert (S.BOOT_N, S.BOOT_SEED) == (1000, 0)


def test_cells_compare_unrounded_interval_ends_and_round_only_for_display():
    wins = [win(2.000004)] * 3                       # rounds to 2.0 at 5 places, but is over the 2.0 ft bar
    shown = D.rows(wins)["position_p50_ft"]["interval"]
    assert shown == [2.0, 2.0] and D.cell("position_p50_ft", {"interval": shown}) == "pass"
    assert D.cells_of(wins)["position_p50_ft"] == "fail"
    assert D.display_rows(wins, "scorer")["position_p50_ft"]["interval"] == [2.0, 2.0]
    assert D.cells_of(wins, "scorer")["position_p50_ft"] == "fail"


def test_rows_split_into_level1_printed_level2_and_held_back():
    l1, shown, hidden = D.split_rows(D.rows([win(), win(2.0)]))
    assert set(l1) == {"position_p50_ft", "position_p90_ft", "coverage"}
    assert set(shown) == {"missed", "matched_share"}
    assert not (set(hidden) & (set(l1) | set(shown))) and {"detection", "ghosts_per_box", "counts"} <= set(hidden)


def test_arena_verdicts_not_measured_mixed_and_overall():
    assert D.arena_verdict({})["verdict"] == "not measured"
    v = D.arena_verdict({"good": [win(1.0)] * 20, "bad": [win(3.0)] * 2})
    assert v["verdict"] == "pass" and v["mixed"] is True
    assert D.combine(v["per_game"]["bad"]["cells"]) == "fail"
    assert v["per_game"]["bad"]["level1"]["position_p50_ft"]["method"] == "scorer"
    one = D.arena_verdict({"good": [win(1.0)] * 3})
    assert one["verdict"] == "pass" and one["mixed"] is False
    arenas = {"a": one, "b": one}
    assert D.overall(arenas, ["a", "b"], True) == D.MET
    assert D.overall(arenas, ["a", "b", "c"], True) == D.NOT_SHOWN
    assert D.overall({"a": one, "b": {"verdict": "not measured"}}, ["a", "b"], True) == D.NOT_SHOWN
    assert D.overall(arenas, ["a", "b"], False) == D.NOT_SHOWN


def test_an_arena_with_zero_or_one_window_is_inconclusive_not_a_crash():
    for wins in ([], [win()]):
        v = D.arena_verdict({"g": wins})
        assert v["verdict"] == "inconclusive", len(wins)
        assert all(c == "inconclusive" for c in v["cells"].values())
    assert D.rows([])["matched_share"]["value"] is None


def test_selection_shares_and_the_report_only_game_bootstrap():
    s = D.selection_shares([extra(), {**extra(), "testable": 10, "live_wide_s": 20.0}])
    assert s["truth_share"] == pytest.approx(0.75) and s["live_wide_share"] == pytest.approx(0.75)
    assert D.game_bootstrap({"one": [win()]}) is None
    gb = D.game_bootstrap({"a": [win(1.0)], "b": [win(3.0)]})
    assert gb["report_only"] and gb["interval"]["position_p50_ft"] == [1.0, 3.0]


# ── the 12-layout path (section 3) ──────────────────────────────────────────────────────────────────────────────────
def frozen_clock_reader():
    spec = importlib.util.spec_from_file_location("clock_reader_fresh", REPO / "clock_reader.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_12_layouts_are_clock_readers_frozen_registry_in_order_and_the_rule_constants_agree():
    assert tuple(frozen_clock_reader().LAYOUTS) == L.LAYOUTS12 and len(L.LAYOUTS12) == 12
    from sportvu import prepare
    assert (L.MIN_LAYOUT_SHARE, L.CONSISTENCY_TOP) == (prepare.MIN_LAYOUT_SHARE, prepare.CONSISTENCY_TOP)
    L.check_registry(L.LAYOUTS12)
    with pytest.raises(SystemExit):
        L.check_registry(L.LAYOUTS12 + ("msg15_720",))
    with pytest.raises(SystemExit):
        L.check_registry(L.LAYOUTS12[:-1])


def fake_reader(good: dict):
    """read(layout, frame) for frames (i, k): a layout in good reads period 1 and a running clock (k = 0 first frame,
    1 a second later) on the first good[layout] share of the frames; others read nothing."""
    calls = []

    def read(lay, fr):
        calls.append(lay)
        i, k = fr
        if i < good.get(lay, 0.0) * 10:
            return 1, 600 - i * 10 - k, ""
        return None, None, ""
    return read, calls


def pairs():
    return [((i, 0), (i, 1)) for i in range(10)]


def test_choose_tries_exactly_the_12_layouts_in_order_and_no_other():
    read, calls = fake_reader({"espn17_720": 1.0})
    rec = L.choose(pairs(), read)
    assert rec["tried"] == list(L.LAYOUTS12) and set(calls) == set(L.LAYOUTS12)
    assert rec["chosen"] == "espn17_720" and rec["layouts"] == list(L.LAYOUTS12)


def test_choose_follows_the_frozen_selection_rule():
    read, _ = fake_reader({})
    assert L.choose(pairs(), read)["chosen"] is None                      # nothing plausible: no layout, no truth
    read, _ = fake_reader({"fso15_720": 0.2})
    assert L.choose(pairs(), read)["chosen"] is None                      # under 0.25 plausible
    read, _ = fake_reader({"espn13_720": 0.5, "csn_ba15_720": 0.5})       # a consistency tie: the earlier of the top
    assert L.choose(pairs(), read)["chosen"] == "csn_ba15_720"
    read, _ = fake_reader({"espn13_720": 0.6, "csn_ba15_720": 0.5, "espn17_720": 0.4, "fso15_720": 0.3})
    rec = L.choose(pairs(), read)
    assert list(rec["consistent_share"]) == ["espn13_720", "csn_ba15_720", "espn17_720"]    # the top 3 only
    assert rec["chosen"] == "espn13_720"


def calls_named(path: Path, names: tuple) -> list:
    tree = ast.parse(path.read_text())
    return [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call)
            and getattr(n.func, "attr", getattr(n.func, "id", None)) in names]


def test_the_level1_path_never_calls_step_layout_or_inject_layouts():
    for rel in ("tools/p8_level1_orch.py", "tools/p8_level1_layouts.py", "tools/p8_level1_decide.py"):
        assert calls_named(REPO / rel, ("step_layout", "inject_layouts")) == [], rel


# ── the sealed key, its data root and pin check (section 6) ─────────────────────────────────────────────────────────
def s1_pair_in_one_arena():
    """Two committed S1 game ids with the same home (read from the committed test set's names, nothing else)."""
    games = R._load()["sources"][R.BROADCAST_CV]["games"]
    by_home = {}
    for g in games:
        by_home.setdefault(g.split(".")[-1], []).append(g)
    return next((sorted(v)[:2] for v in by_home.values() if len(v) >= 2), None)


def temp_testset(tmp_path, key_src=None, name="testset.json"):
    data = json.loads((REPO / "reports" / "research" / "testset.json").read_text())
    data["sources"].pop(R.LEVEL1, None)            # the sealed key is not copied: a builder test writes a first key
    if key_src is not None:
        data["sources"][R.LEVEL1] = key_src
    p = tmp_path / name
    p.write_text(json.dumps(data, indent=2))
    return p


def built_key(tmp_path, games, homes, identity="d85_selection", manifest="a" * 64, min_arenas=2):
    root = tmp_path / "root"
    files = []
    for rel in [f for g in games for f in R.level1_files(g)] + [R.LEVEL1_CONTRACT_MANIFEST]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(hashlib.sha256(rel.encode()).digest())
        files.append(rel)
    meta = {g: {"tag": f"lv1t{i}", "video_id": f"vidx{i}", "identity": identity} for i, g in enumerate(sorted(games))}
    if identity == "record":
        for m in meta.values():
            m["identity_record_sha256"] = "r" * 64
    return R.build_level1_key(meta, homes, root, files, manifest, min_arenas), root


def test_the_original_key_stays_at_4_games_and_the_level1_source_is_sealed():
    data = R._load()
    assert len(data["sources"][R.BROADCAST_CV]["games"]) == 4
    assert R.LEVEL1 in data["sources"] and R.LEVEL1 != R.BROADCAST_CV
    assert data["sources"][R.LEVEL1]["min_arenas"] == 2


def test_the_key_builder_seals_games_tags_meta_and_pins(tmp_path):
    src, root = built_key(tmp_path, FAKE_GAMES, FAKE_HOMES)
    ts = temp_testset(tmp_path)
    R.add_level1_key(src, ts)
    data = R._load(ts)
    assert data["sources"][R.LEVEL1]["games"] == sorted(FAKE_GAMES)
    assert R.file_pins(R.LEVEL1, ts) == src["files_sha256"] and len(src["files_sha256"]) == 5 * 4 + 1
    assert data["sources"][R.BROADCAST_CV] == R._load()["sources"][R.BROADCAST_CV]
    with pytest.raises(SystemExit):
        R.add_level1_key(src, ts)                                       # written once
    for edit in (lambda s: s["games_meta"][s["tags"][FAKE_GAMES[0]]].update(identity="no"),
                 lambda s: s.update(manifest_sha256="b" * 64),
                 lambda s: s["tags"].update({FAKE_GAMES[0]: "other"})):
        bad = json.loads(ts.read_text())
        edit(bad["sources"][R.LEVEL1])
        p = tmp_path / "bad.json"
        p.write_text(json.dumps(bad))
        with pytest.raises(SystemExit):
            R._load(p)
    with pytest.raises(SystemExit):                                     # a game outside the key's arenas
        built_key(tmp_path / "o", FAKE_GAMES, {"arena_x": ["QXA"]})


def test_key_validation_tags_identity_layout_and_file_coverage(tmp_path):
    src, _ = built_key(tmp_path, FAKE_GAMES[:1], {"arena_x": ["QXA"]})
    assert R.level1_problem(src) is None
    t = src["tags"][FAKE_GAMES[0]]

    def problem(edit, cv=None):
        s = json.loads(json.dumps(src))
        edit(s)
        s["key_sha256"] = R.level1_seal_hash(s)
        return R.level1_problem(s, cv)
    assert "tag" in problem(lambda s: (s["tags"].update({FAKE_GAMES[0]: "mia_x"}),
                                       s.update(games_meta={"mia_x": s["games_meta"][t]})))
    assert "identity" in problem(lambda s: s["games_meta"][t].pop("identity"))
    assert "identity" in problem(lambda s: s["games_meta"][t].update(identity="confirmed"))
    assert "sha256" in problem(lambda s: s["games_meta"][t].update(identity="record"))
    assert "layout" in problem(lambda s: s["games_meta"][t].update(layout="espn17_720"))
    assert "cover" in problem(lambda s: s["files_sha256"].pop(f"sportvu/{FAKE_GAMES[0]}.7z"))
    cv = {"games": ["01.01.2016.AAA.at.QQQ"], "video_ids": {"01.01.2016.AAA.at.QQQ": t}, "arena_homes": {"a": ["QQQ"]}}
    assert "neutral" in problem(lambda s: None, cv)


def test_sealed_tags_are_neutral_so_the_build_childs_guard_passes_without_the_lift(tmp_path):
    """tools/p8_device.py's child build runs refuse_cv_test on the clip path with no lift: a key's tags and the window
    clips named after them must pass it as they are."""
    src, _ = built_key(tmp_path, FAKE_GAMES, FAKE_HOMES)
    assert R.sealed_active() is None
    for t in src["tags"].values():
        assert R.refuse_cv_test([t, f"x/{t}_s03_w07.mp4", f"{t}_s12"], "child") == 3
    assert R.level1_problem(src, R._load()["sources"][R.BROADCAST_CV]) is None


def test_a_temporary_key_may_not_name_a_cv_test_item(tmp_path):
    games = R._load()["sources"][R.BROADCAST_CV]["games"]
    home = games[0].split(".")[-1]
    src, _ = built_key(tmp_path, [games[0]], {"arena": [home]})
    with pytest.raises(SystemExit, match="CV test"):
        R.add_level1_key(src, temp_testset(tmp_path))


def test_the_committed_test_set_is_written_only_at_sealing(tmp_path):
    src, _ = built_key(tmp_path, FAKE_GAMES, FAKE_HOMES)
    before = R.TESTSET_FILE.read_bytes()
    with pytest.raises(SystemExit, match="sealing"):
        R.add_level1_key(src, R.TESTSET_FILE)
    assert R.TESTSET_FILE.read_bytes() == before


def test_the_level1_data_root_defaults_to_the_sealed_root_and_pins_are_checked(tmp_path, monkeypatch):
    src, root = built_key(tmp_path, FAKE_GAMES[:2], {"arena_x": ["QXA"]})
    ts = temp_testset(tmp_path, src)
    monkeypatch.setattr(R, "level1_root", lambda: root)
    assert R._checked_root(R.LEVEL1, None, ts) == root
    (root / f"video/{FAKE_GAMES[0]}.mp4").write_bytes(b"changed")
    with pytest.raises(SystemExit):
        R._checked_root(R.LEVEL1, None, ts)
    led = tmp_path / "ledger.json"
    with pytest.raises(SystemExit):                                     # refused before any entry is written
        R.score_once("x", R.LEVEL1, lambda games: {}, testset_path=ts, ledger_path=led)
    assert not led.exists()


def test_the_guard_lifts_only_on_the_committed_key_and_ledger_and_only_for_the_keys_own_items(tmp_path, monkeypatch):
    pair = s1_pair_in_one_arena()
    if pair is None:
        pytest.skip("no two S1 games share an arena")
    mine, other = pair
    home = mine.split(".")[-1]
    src, root = built_key(tmp_path, [mine], {"arena": [home]})
    seen = {}

    def scorer(games):
        from tools import p8_frozen as F
        import clock_reader
        seen["lifted"] = R._LIFT
        if not R._LIFT:
            with pytest.raises(SystemExit):
                R.refuse_cv_test([mine], "test")
            return {"lifted": False}
        R.refuse_cv_test([mine, f"x/{mine}/y", src["tags"][mine], src["video_ids"][mine]], "test")
        for bad in ([other], [f".at.{home}"], [f"{home.lower()}_tag_2015"]):
            with pytest.raises(SystemExit):
                R.refuse_cv_test(bad, "test")
        with pytest.raises(SystemExit):
            R.refuse_cv_test(["ok"], "test", homes=[home])
        before = list(clock_reader.LAYOUTS)
        with O.sealed_frozen():
            seen["tags"] = set(F.games())
            F.inject_layouts()
            seen["layouts_same"] = list(clock_reader.LAYOUTS) == before
        seen["restored"] = F.games.__module__ == "tools.p8_frozen" and before == list(clock_reader.LAYOUTS)
        return {"lifted": True}
    # a temporary test set and ledger passed as arguments: the key's games register, nothing is lifted
    ts = temp_testset(tmp_path, src, "temp.json")
    R.score_once("guard-temp", R.LEVEL1, scorer, testset_path=ts, ledger_path=tmp_path / "temp_ledger.json",
                 data_root=root)
    assert seen["lifted"] is False
    # the committed test set and ledger (monkeypatched to temporary copies): lifted for the key's own items only
    committed = temp_testset(tmp_path, src, "committed.json")
    monkeypatch.setattr(R, "TESTSET_FILE", committed)
    monkeypatch.setattr(R, "LEDGER_FILE", tmp_path / "committed_ledger.json")
    R.score_once("guard-committed", R.LEVEL1, scorer, data_root=root)
    assert seen["lifted"] is True and src["tags"][mine] in seen["tags"]
    assert seen["layouts_same"] and seen["restored"]
    with pytest.raises(SystemExit):
        R.refuse_cv_test([mine], "test")                                # lifted no longer
    from tools import p8_frozen as F
    assert src["tags"][mine] not in F.games()
    with pytest.raises(SystemExit):
        with O.sealed_frozen():
            pass


# ── preflight, resume_once and the ledger's records (E (i)) ─────────────────────────────────────────────────────────
def door_setup(tmp_path, manifest="a" * 64):
    src, root = built_key(tmp_path, FAKE_GAMES, FAKE_HOMES, manifest=manifest)
    return src, root, temp_testset(tmp_path, src), tmp_path / "ledger.json", tmp_path / "work"


def fake_scorer(work, pipe, resume, events=None):
    def scorer(games):
        key = R.sealed_active()
        assert key is not None and sorted(games) == key["games"]
        hooks = O.ledger_hooks()
        if events is not None:
            hooks.release = lambda rel, f=hooks.release: (events.append("release"), f(rel))
        return O.Run(key, pipe, work / "level1", resume=resume,
                     say=(lambda s: events.append("say")) if events is not None else (lambda s: None),
                     hooks=hooks).go()
    return scorer


def test_preflight_runs_every_refusal_and_the_check_before_any_entry(tmp_path):
    src, root, ts, led, work = door_setup(tmp_path)

    def bad(key):
        raise SystemExit("the seal check fails")
    with pytest.raises(SystemExit, match="seal check"):
        R.preflight(O.EXPERIMENT, R.LEVEL1, bad, ts, led, root)
    assert not led.exists()
    seen = []
    R.preflight(O.EXPERIMENT, R.LEVEL1, lambda key: seen.append(key["sha256"]), ts, led, root)
    assert seen == [src["sha256"]] and not led.exists()
    led.write_text(json.dumps([{"experiment": "another", "source": R.LEVEL1, "sha256": src["sha256"],
                                "status": "scored"}]))
    with pytest.raises(SystemExit, match="already carries this key"):
        R.preflight(O.EXPERIMENT, R.LEVEL1, lambda key: None, ts, led, root)
    with pytest.raises(SystemExit, match="already carries this key"):
        R.score_once(O.EXPERIMENT, R.LEVEL1, lambda g: {}, ts, led, root)


def test_a_crash_leaves_the_entry_started_and_resume_once_finishes_it_without_redoing_stages(tmp_path):
    src, root, ts, led, work = door_setup(tmp_path)
    g3 = sorted(FAKE_GAMES)[2]
    pipe = FakePipe({src["tags"][g3]: {"oom": "rebuild"}})
    with pytest.raises(MemoryError):
        R.score_once(O.EXPERIMENT, R.LEVEL1, fake_scorer(work, pipe, False), ts, led, root)
    entry = json.loads(led.read_text())[0]
    chain = work / "level1" / "chain.jsonl"
    assert entry["status"] == "started" and entry["chain"]["n"] == len(R.read_chain(chain))
    assert entry["chain"]["head"] == R.read_chain(chain)[-1]["hash"]
    with pytest.raises(SystemExit):                                     # score_once never runs twice
        R.score_once(O.EXPERIMENT, R.LEVEL1, fake_scorer(work, FakePipe(), False), ts, led, root)
    first = list(pipe.calls)
    pipe.calls.clear()
    events = []
    summary = R.resume_once(O.EXPERIMENT, R.LEVEL1, fake_scorer(work, pipe, True, events=events), chain, ts, led, root)
    entry = json.loads(led.read_text())[0]
    assert entry["status"] == "scored" and entry["resumed"] == 1 and entry["summary"]["outcome"] == D.MET
    assert ("seal", None) in pipe.calls                                 # the seal check runs on every start
    assert not [c for c in pipe.calls if c[0] in O.STEPS_T]
    assert [c for c in first if c[0] == "rebuild"] and ("rebuild", src["tags"][g3]) in pipe.calls
    l2 = (work / "level1" / "level2_held_back.json").read_bytes()
    assert entry["summary"]["level2_sha256"] == hashlib.sha256(l2).hexdigest()              # G: the hash is in the ledger
    assert entry["release"]["level2_sha256"] == entry["summary"]["level2_sha256"]
    assert entry["release"]["chain_head"] == R.read_chain(chain)[-1]["hash"]
    assert events.index("release") < len(events) - 1 and events[-1] == "say"                # released, then printed
    assert "detection" not in json.dumps(entry["summary"]) and "missed" in json.dumps(entry["summary"])
    clean, _, _ = run(tmp_path / "clean", key=src)
    assert {k: summary[k] for k in ("outcome", "arenas", "games", "level2_sha256")} == \
        {k: clean[k] for k in ("outcome", "arenas", "games", "level2_sha256")}
    with pytest.raises(SystemExit):                                     # released: never resumed again
        R.resume_once(O.EXPERIMENT, R.LEVEL1, fake_scorer(work, FakePipe(), True), chain, ts, led, root)


def started(tmp_path, game_index=0, stage="label"):
    src, root, ts, led, work = door_setup(tmp_path)
    pipe = FakePipe({src["tags"][sorted(FAKE_GAMES)[game_index]]: {"oom": stage}})
    with pytest.raises(MemoryError):
        R.score_once(O.EXPERIMENT, R.LEVEL1, fake_scorer(work, pipe, False), ts, led, root)
    return src, root, ts, led, work


def resume_refused(work, ts, led, root, match=None):
    with pytest.raises(SystemExit, match=match):
        R.resume_once(O.EXPERIMENT, R.LEVEL1, fake_scorer(work, FakePipe(), True), work / "level1" / "chain.jsonl",
                      ts, led, root)


def test_resume_once_refuses_without_a_started_entry_or_on_another_source(tmp_path):
    src, root, ts, led, work = door_setup(tmp_path)
    resume_refused(work, ts, led, root)
    with pytest.raises(SystemExit):
        R.resume_once(O.EXPERIMENT, R.BROADCAST_CV, lambda g: {}, work / "c.jsonl", ts, led, root)


def test_resume_once_refuses_a_broken_chain_a_foreign_manifest_a_release_or_changed_pins(tmp_path):
    src, root, ts, led, work = started(tmp_path, 1)
    chain = work / "level1" / "chain.jsonl"
    text = chain.read_text()
    lines = text.splitlines()
    rec = json.loads(lines[2])
    rec["body"]["edited"] = True                                         # an edited checkpoint
    chain.write_text("\n".join(lines[:2] + [json.dumps(rec)] + lines[3:]) + "\n")
    resume_refused(work, ts, led, root)
    g0 = json.loads(lines[0])
    g0["prev"] = "genesis:" + "b" * 64
    g0["hash"] = R.chain_hash(g0["prev"], g0["body"])
    chain.write_text(json.dumps(g0) + "\n")
    resume_refused(work, ts, led, root)
    chain.write_text(text)
    last = json.loads(lines[-1])["hash"]
    body = {"kind": "released"}
    chain.write_text(text + json.dumps({"prev": last, "body": body, "hash": R.chain_hash(last, body)}) + "\n")
    resume_refused(work, ts, led, root)
    chain.write_text("\n".join(lines[:-1]) + "\n")                       # truncated below the ledger's count
    resume_refused(work, ts, led, root, "shorter")
    chain.write_text(text)
    (root / f"video/{FAKE_GAMES[0]}.mp4").write_bytes(b"changed")
    resume_refused(work, ts, led, root)
    assert json.loads(led.read_text())[0]["status"] == "started"


def test_resume_once_refuses_an_entry_whose_release_is_recorded(tmp_path):
    src, root, ts, led, work = started(tmp_path)
    entries = json.loads(led.read_text())
    entries[0]["release"] = {"level2_sha256": "x"}
    led.write_text(json.dumps(entries))
    resume_refused(work, ts, led, root, "release")


def test_a_torn_last_chain_line_ends_the_chain_and_the_resume_rewrites_it(tmp_path):
    src, root, ts, led, work = started(tmp_path, 2, "fit")
    chain = work / "level1" / "chain.jsonl"
    n = len(R.read_chain(chain))
    with open(chain, "a") as f:
        f.write('{"prev": "abc", "bo')                                  # a write cut by the crash
    assert len(R.read_chain(chain)) == n
    summary = R.resume_once(O.EXPERIMENT, R.LEVEL1, fake_scorer(work, FakePipe(), True), chain, ts, led, root)
    assert summary["outcome"] == D.MET and all(json.loads(ln) for ln in chain.read_text().splitlines())
    lines = chain.read_text().splitlines()
    lines.insert(1, "not json")
    chain.write_text("\n".join(lines) + "\n")
    with pytest.raises(SystemExit):                                     # a torn line inside the chain is a break
        R.read_chain(chain)


# ── the orchestrator (sections 4 and 6) ─────────────────────────────────────────────────────────────────────────────
PROGRESS = re.compile(r"^\[tools\.p8_level1_orch\] (seal check|stage T: game \d+ of \d+|futility gate: (pass|stop)|"
                      r"builds and check C: game \d+ of \d+|scoring: game \d+ of \d+|decision) \(lock [\d.]+ h\)$")


def test_a_clean_run_meets_level1_prints_progress_only_and_holds_level2_back(tmp_path):
    summary, pipe, lines = run(tmp_path)
    assert summary["outcome"] == D.MET
    assert summary["gate"] == {"passes": True, "arenas": sorted(FAKE_HOMES), "min_arenas": 2}
    assert all(PROGRESS.match(ln) for ln in lines[:-1]) and json.loads(lines[-1])["outcome"] == D.MET
    out = tmp_path / "level1"
    l2 = (out / "level2_held_back.json").read_bytes()
    assert summary["level2_sha256"] == hashlib.sha256(l2).hexdigest()
    held = json.loads(l2)["rows"]
    assert set(held) == set(FAKE_HOMES) and "detection" in held["arena_x"]["pooled"]
    for a, v in summary["arenas"].items():
        assert set(v["printed_level2"]) == {"missed", "matched_share"} and "hidden_level2" not in v
        assert "detection" not in json.dumps(v) and v["selection"]["truth_share"] == pytest.approx(0.5)
        assert "development_range" in v["selection"]
    recs = R.read_chain(out / "chain.jsonl")
    assert recs[-1]["body"]["kind"] == "released" and recs[-1]["hash"] == summary["chain_head"]
    kinds = [r["body"]["kind"] for r in recs]
    assert kinds[:2] == ["genesis", "seal"] and "start" not in kinds and kinds.count("tick") >= 5 * len(O.STEPS_T)
    assert len([r for r in recs if r["body"].get("stage") == "T" and r["body"]["kind"] == "stage"]) == 5
    for g in summary["games"].values():
        assert g["layouts_tried"] == list(L.LAYOUTS12) and g["layout"] == "espn17_720"
    assert O.LABEL_KILL_NOTE in summary["disclosures"]


def test_progress_counts_run_over_every_game_so_they_reveal_no_pass_counts(tmp_path):
    key = make_key()
    plan = {key["tags"][g]: {"B": False} for g in sorted(FAKE_GAMES)[:2]}
    _, _, lines = run(tmp_path, plan)
    for stage in ("stage T", "builds and check C", "scoring"):
        assert len([ln for ln in lines if f"] {stage}: game" in ln]) == 5, stage


def test_the_futility_gate_stops_with_fewer_than_2_arenas_and_no_build_runs(tmp_path):
    key = make_key()
    plan = {key["tags"][g]: {"stop": "sync"} for g in FAKE_GAMES if not g.endswith("QXA")}
    summary, pipe, lines = run(tmp_path, plan)
    assert summary["gate"] == {"passes": False, "arenas": ["arena_x"], "min_arenas": 2}
    assert summary["outcome"] == D.NOT_SHOWN
    assert not [c for c in pipe.calls if c[0] in O.STEPS_B + ("score",)]
    assert all(v["verdict"] == "not measured" for v in summary["arenas"].values())
    assert {g["status"] for t, g in summary["games"].items() if g["arena"] != "arena_x"} == {"not measured"}
    assert any(ln.startswith("[tools.p8_level1_orch] futility gate: stop") for ln in lines)


def test_b_fails_unused_a_or_c_fails_apart_and_apart_games_feed_no_verdict(tmp_path):
    key = make_key()
    g = sorted(FAKE_GAMES)
    t = key["tags"]
    plan = {t[g[0]]: {"B": False}, t[g[1]]: {"A": False, "err": 9.0}, t[g[2]]: {"C": "apart", "err": 9.0},
            t[g[3]]: {"C": "unused"}}
    summary, pipe, _ = run(tmp_path, plan)
    st = {k: v["status"] for k, v in summary["games"].items()}
    assert st == {t[g[0]]: "unused", t[g[1]]: "apart", t[g[2]]: "apart", t[g[3]]: "unused", t[g[4]]: "use"}
    assert ("rebuild", t[g[0]]) not in pipe.calls and ("rebuild", t[g[1]]) in pipe.calls
    assert set(summary["apart"]) == {t[g[1]], t[g[2]]}
    assert summary["arenas"]["arena_x"]["verdict"] == "not measured"          # its only games are unused and apart
    assert summary["arenas"]["arena_y"]["verdict"] == "not measured"
    assert summary["arenas"]["arena_z"]["verdict"] == "pass" and summary["outcome"] == D.NOT_SHOWN


def test_a_failing_game_in_a_passing_arena_marks_it_mixed(tmp_path):
    key = make_key()
    bad = key["tags"]["11.05.2015.QAE.at.QZB"]
    plan = {bad: {"wins": [win(3.0)] * 2}, key["tags"]["11.04.2015.QAD.at.QZA"]: {"wins": [win(1.0)] * 20}}
    summary, _, _ = run(tmp_path, plan, key=key)
    z = summary["arenas"]["arena_z"]
    assert z["verdict"] == "pass" and z["mixed"] is True


def test_caps_between_steps_inside_a_step_and_after_a_finished_stage(tmp_path):
    key = make_key()
    g = sorted(FAKE_GAMES)
    slow, inner, late = key["tags"][g[0]], key["tags"][g[1]], key["tags"][g[2]]
    t = {"now": 0.0}

    class Slow(FakePipe):
        def label(self, tag):
            self._step("label", tag)
            if tag == slow:
                t["now"] += O.T_CAP_S + 1
            return {}

        def accept_ab(self, tag):
            out = super().accept_ab(tag)
            if tag == late:                                             # the cap passes during the last step
                t["now"] += O.T_CAP_S + 1
            return out
    pipe = Slow({inner: {"cap_in": "sync"}})
    summary, pipe, _ = run(tmp_path, pipe=pipe, clock=lambda: t["now"], key=key)
    gs = summary["games"]
    assert gs[slow]["status"] == "not measured" and gs[slow]["reason"].startswith("cap")
    assert ("fit", slow) not in pipe.calls
    assert gs[inner]["status"] == "not measured" and "cap" in gs[inner]["reason"]
    assert gs[late]["status"] == "use"                                  # T finished: its A and B result stands


def test_the_cap_counts_active_lock_seconds_summed_across_a_resume_and_never_the_downtime(tmp_path):
    key = make_key()
    tag = key["tags"][sorted(FAKE_GAMES)[0]]
    t = {"now": 0.0}

    class Slow(FakePipe):
        def label(self, tag_):
            self._step("label", tag_)
            if tag_ == tag:
                t["now"] += 0.6 * O.T_CAP_S                            # 0.6 of the cap, once per process
            return {}
    pipe = Slow({tag: {"oom": "fit"}})
    with pytest.raises(MemoryError):
        run(tmp_path / "sum", pipe=pipe, clock=lambda: t["now"], key=key)
    t["now"] += 10 * O.T_CAP_S                                         # downtime: never counted
    summary, _, _ = run(tmp_path / "sum", pipe=pipe, clock=lambda: t["now"], key=key, resume=True)
    g = summary["games"][tag]
    assert g["status"] == "not measured" and g["reason"].startswith("cap")   # 0.6 before + 0.6 after the crash
    t["now"] = 0.0
    pipe = FakePipe({tag: {"oom": "fit"}})
    with pytest.raises(MemoryError):
        run(tmp_path / "down", pipe=pipe, clock=lambda: t["now"], key=key)
    t["now"] += 10 * O.T_CAP_S
    summary, _, _ = run(tmp_path / "down", pipe=pipe, clock=lambda: t["now"], key=key, resume=True)
    assert summary["games"][tag]["status"] == "use"                    # downtime alone never caps


def test_ruling_x1_a_an_error_twice_drops_the_game_and_the_run_goes_on_disclosed(tmp_path):
    assert O.RULINGS == {"X1": "a", "X2": "a"}
    key = make_key()
    tag = key["tags"][sorted(FAKE_GAMES)[0]]
    summary, pipe, lines = run(tmp_path, {tag: {"error": "label"}})
    assert summary["games"][tag]["status"] == "not measured: error"
    assert pipe.calls.count(("label", tag)) == 2 and summary["outcome"] == D.MET    # the same error twice
    varied, vpipe, _ = run(tmp_path / "v", {tag: {"varying": "label"}})
    assert vpipe.calls.count(("label", tag)) == O.MAX_ATTEMPTS == 3              # different errors: a third try
    assert varied["games"][tag]["status"] == "not measured: error"
    log = (tmp_path / "logs" / "level1_errors.log").read_text()
    assert "1.234" in log and not any("1.234" in ln for ln in lines)   # the traceback goes to the sealed log only
    assert O.ERROR_NOTE in summary["disclosures"] and summary["rulings"] == O.RULINGS
    clean = run(tmp_path / "clean")[0]
    assert O.ERROR_NOTE not in clean["disclosures"]


def test_a_stage_stop_during_scoring_reads_not_measured_and_the_run_goes_on(tmp_path):
    key = make_key()
    tag = key["tags"][sorted(FAKE_GAMES)[0]]
    summary, _, _ = run(tmp_path, {tag: {"score_stop": True}})
    assert summary["games"][tag]["status"] == "not measured" and "score" in summary["games"][tag]["reason"]
    assert summary["arenas"]["arena_x"]["games"] == [key["tags"][sorted(FAKE_GAMES)[1]]]


def test_a_record_that_no_longer_matches_its_checkpoint_stops_the_decision(tmp_path):
    key = make_key()
    t1 = key["tags"][sorted(FAKE_GAMES)[1]]
    pipe = FakePipe({t1: {"oom": "score"}})
    with pytest.raises(MemoryError):
        run(tmp_path, pipe=pipe, key=key)
    rec = tmp_path / "level1" / "records" / f"windows__{key['tags'][sorted(FAKE_GAMES)[0]]}.json"
    rec.write_text(rec.read_text().replace("1.0", "1.5"))
    with pytest.raises(O.ProcedureStop, match="does not match"):
        run(tmp_path, pipe=pipe, key=key, resume=True)


def test_files_changed_after_a_durable_checkpoint_refuse_every_resume(tmp_path):
    key = make_key()
    t0 = key["tags"][sorted(FAKE_GAMES)[0]]
    pipe = FakePipe({t0: {"oom": "rebuild"}}, files={(t0, "T"): {"labels/x.json": "1"}})
    with pytest.raises(MemoryError):
        run(tmp_path, pipe=pipe, key=key)
    assert ("durable", t0, "T") in pipe.calls                             # synced before the checkpoint hashed it
    pipe.filemap[(t0, "T")] = {"labels/x.json": "2"}
    with pytest.raises(O.ProcedureStop, match="cannot resume"):
        run(tmp_path, pipe=pipe, key=key, resume=True)
    recs = R.read_chain(tmp_path / "level1" / "chain.jsonl")
    assert recs[-1]["body"]["kind"] == "corrupt"
    pipe.filemap[(t0, "T")] = {"labels/x.json": "1"}
    with pytest.raises(O.ProcedureStop, match="cannot resume"):        # refused for good, files restored or not
        run(tmp_path, pipe=pipe, key=key, resume=True)
    for name in ("quarantine", "verify", "UPSTREAM"):
        assert not hasattr(O.Run, name) and not hasattr(O.RealPipeline, name) and not hasattr(O, name)


def test_guard_and_layout_exits_and_environment_errors_are_procedure_stops(tmp_path):
    import errno
    key = make_key()
    tag = key["tags"][sorted(FAKE_GAMES)[0]]
    with pytest.raises(O.ProcedureStop, match="guard"):
        run(tmp_path / "g", {tag: {"guard": "sync"}})
    with pytest.raises(O.ProcedureStop, match="guard"):
        run(tmp_path / "l", {tag: {"layout_guard": "layout"}})
    for i, exc in enumerate((OSError(errno.ENOSPC, "No space left on device", "/sealed/work/x"),
                             OSError(errno.EIO, "Input/output error"), OSError(errno.ENXIO, "Device not configured"),
                             OSError(errno.EMFILE, "Too many open files"))):
        with pytest.raises(O.ProcedureStop, match="environment error"):
            run(tmp_path / f"e{i}", {tag: {"oserror": "sync", "oserror_exc": exc}})


def test_an_oserror_failing_its_retry_in_one_process_stops_and_x1_needs_a_later_process(tmp_path):
    key = make_key()
    tag = key["tags"][sorted(FAKE_GAMES)[0]]
    pipe = FakePipe({tag: {"oserror": "sync"}})
    with pytest.raises(O.ProcedureStop, match="after an OSError in this process"):   # a resume clears it
        run(tmp_path / "a", pipe=pipe, key=key)
    assert pipe.calls.count(("sync", tag)) == 2
    kinds = [r["body"] for r in R.read_chain(tmp_path / "a" / "level1" / "chain.jsonl") if r["body"]["kind"] == "oserror"]
    assert len(kinds) == 2 and kinds[0]["errno"] == 13 and kinds[0]["type"] == "PermissionError"
    summary, pipe, _ = run(tmp_path / "a", pipe=pipe, key=key, resume=True)   # the same OSError in a later process
    assert summary["games"][tag]["status"] == "not measured: error"
    procs = {r["body"]["proc"] for r in R.read_chain(tmp_path / "a" / "level1" / "chain.jsonl")
             if r["body"]["kind"] == "oserror"}
    assert len(procs) == 2


def test_a_successful_step_resets_the_oserror_count(tmp_path):
    key = make_key()
    tag = key["tags"][sorted(FAKE_GAMES)[0]]
    state = {"n": 0}

    class Flaky(FakePipe):                    # process 1: the OSError, then success; then a crash at the next step
        def sync(self, tag_):
            self.calls.append(("sync", tag_))
            if tag_ == tag:
                state["n"] += 1
                if state["n"] in (1, 3):
                    raise PermissionError(13, "Permission denied", "/sealed/work/x.json")
            return {}
    pipe = Flaky({tag: {"oom": "direction"}})
    with pytest.raises(MemoryError):
        run(tmp_path, pipe=pipe, key=key)
    recs = R.read_chain(tmp_path / "level1" / "chain.jsonl")
    assert [r["body"]["kind"] for r in recs if r["body"].get("kind") in ("oserror", "ok")
            and r["body"].get("where") == f"T {tag} sync"] == ["oserror", "ok"]
    summary, _, _ = run(tmp_path, pipe=pipe, key=key, resume=True)    # process 2 meets it once, then succeeds
    assert summary["games"][tag]["status"] == "use"


def test_the_procedure_oserror_classes():
    import errno
    for code in (errno.ENOSPC, errno.EIO, errno.ENXIO, errno.EMFILE, errno.ENFILE, errno.ENOMEM, errno.EAGAIN,
                 errno.ETIMEDOUT, errno.EBUSY):
        assert O.procedure_oserror(OSError(code, "x")), code
    import subprocess
    try:
        subprocess.run(["no-such-program-l1orch"], check=True)
    except FileNotFoundError as e:
        assert O.procedure_oserror(e)                                  # a missing program, through shutil.which
    try:
        open("/no/such/dir/x.json")
    except FileNotFoundError as e:
        assert not O.procedure_oserror(e)                              # a missing data file is a game's
    assert not O.procedure_oserror(FileNotFoundError(2, "No such file", "ffmpeg"))   # not raised by subprocess
    assert not O.procedure_oserror(PermissionError(13, "Permission denied", "/x"))


def test_the_seal_check_runs_on_every_start_and_a_failure_is_never_checkpointed(tmp_path):
    with pytest.raises(O.ProcedureStop):
        run(tmp_path, pipe=FakePipe(seal_ok=False))
    recs = R.read_chain(tmp_path / "level1" / "chain.jsonl")
    assert [r["body"]["kind"] for r in recs] == ["genesis"]
    with pytest.raises(SystemExit):
        run(tmp_path)                                                   # a fresh run meets the chain
    with pytest.raises(O.ProcedureStop):
        run(tmp_path, pipe=FakePipe(seal_ok=False), resume=True)        # still failing on the resume
    summary, pipe, _ = run(tmp_path, resume=True)                       # fixed and resumed
    assert summary["outcome"] == D.MET and ("seal", None) in pipe.calls
    kinds = [r["body"]["kind"] for r in R.read_chain(tmp_path / "level1" / "chain.jsonl")]
    assert kinds.count("seal") == 1


def test_the_rehearsal_judges_itself_with_the_tolerances_written_in_section_6(tmp_path):
    key = make_key(games=FAKE_GAMES[:1], homes={"arena_x": ["QXA"]}, identity="by_hand_rehearsal", min_arenas=1)
    tag = key["tags"][FAKE_GAMES[0]]
    good = [win(errs=[1.6] * 8 + [3.4, 3.5], cov=(99, 100)) for _ in range(6)]
    summary, _, _ = run(tmp_path / "ok", {tag: {"wins": good}}, key=key)
    rv = summary["rehearsal"]
    assert summary["gate"]["min_arenas"] == 1 and rv["passes"] and rv["checks"]["position_p90_ft"]["value"] == pytest.approx(3.41)
    assert rv["layout_chosen"] == "espn17_720" and rv["layout_same_as_registered"] is False
    assert "the rehearsal's identity was set by hand for the development video" in summary["disclosures"]
    low = [win(errs=[1.6] * 8 + [3.4, 3.5], cov=(90, 100)) for _ in range(6)]
    rv = run(tmp_path / "low", {tag: {"wins": low}}, key=key)[0]["rehearsal"]
    assert not rv["passes"] and not rv["checks"]["coverage"]["pass"]


# ── the real pipeline's parts that run without the frozen CV python ─────────────────────────────────────────────────
def real_pipe(tmp_path, key=None):
    from tools import p8_frozen as F
    p = O.RealPipeline(key or make_key(), tmp_path / "root", tmp_path / "work", tmp_path / "manifest.json")
    p.P = F.layout(tmp_path / "work")
    return p


def test_real_pipeline_retries_a_failing_build_section_and_re_raises_any_other_exit(tmp_path):
    p = real_pipe(tmp_path)
    tag = "lv1t0"
    n = {"s1": 0, "s2": 0}

    def fn(s):
        n[s] += 1
        if s == "s1" and n[s] <= 2:
            raise SystemExit("tools.p8_frozen: 1 window build(s) failed in s1")
        if s == "s2":
            raise SystemExit("tools.p8_frozen: 1 window build(s) failed in s2")
        return {"ok": True}
    failed = p._per_section("label", tag, fn, ["s1", "s2"])
    assert n == {"s1": 3, "s2": O.RETRIES + 1} and list(failed) == ["s2"]
    assert (p.P["meta"] / "done" / "label__lv1t0__s1.json").exists()

    def other(s):
        raise SystemExit("tools.p8_frozen: something else")
    with pytest.raises(SystemExit, match="something else"):
        p._per_section("label", tag, other, ["s1"])
    p.over = lambda: True
    with pytest.raises(O.StageStop, match="cap"):                      # the cap raised inside a step
        p._per_section("label", tag, fn, ["s1"])


def test_only_the_frozen_camera_fit_failure_is_a_kill(tmp_path, monkeypatch):
    import contextlib
    from tools import p8_frozen as F
    from tools import p8_multistart as M
    monkeypatch.setattr(M, "replaced_fit_game", lambda result, fh: contextlib.nullcontext(type("R", (), {"calls": 1})))

    def fail(msg):
        def step_fit(P, tag):
            raise SystemExit(msg)
        return step_fit
    monkeypatch.setattr(F, "step_fit", fail("tools.p8_frozen: lv1t0 camera fit failed: {'status': 'x'}"))
    with pytest.raises(O.StageStop, match="camera fit failed"):
        O.fit_step({}, "lv1t0", {}, "h", tmp_path / "m.json")
    monkeypatch.setattr(F, "step_fit", fail("tools.p8_frozen: fit needs every synced section labelled first"))
    with pytest.raises(SystemExit, match="labelled first"):
        O.fit_step({}, "lv1t0", {}, "h", tmp_path / "m.json")


def test_identity_follows_the_key_and_ruling_x2_a(tmp_path, monkeypatch):
    p = real_pipe(tmp_path)
    tag = "lv1t0"
    p.meta[tag]["identity"] = "other"
    with pytest.raises(O.ProcedureStop, match="no identity rule"):
        p.identity(tag)
    p.meta[tag]["identity"] = "by_hand_rehearsal"
    assert "by hand" in p.identity(tag)["note"]
    p.meta[tag].update(identity="record", identity_record_sha256="0" * 64)
    with pytest.raises(O.ProcedureStop, match="identity record"):
        p.identity(tag)
    rec = REPO / "reports" / "research" / "p8_level1_identity.json"
    p.meta[tag]["identity_record_sha256"] = O.sha256_file(rec)
    with pytest.raises(O.StageStop) as e:
        p.identity(tag)                                                 # the record does not admit this video
    assert e.value.status == "unused"
    p.meta[tag]["identity"] = "d85_selection"                          # S1's four: the frozen rule runs (X2 (a))
    (tmp_path / "manifest.json").write_text(json.dumps({"data": {}}))
    with pytest.raises(O.ProcedureStop, match="candidates"):
        p.identity(tag)
    game = p.meta[tag]["sportvu"]
    (tmp_path / "manifest.json").write_text(json.dumps({"data": {game: {"identity_candidates": [game]}}}))
    seen = []
    monkeypatch.setattr(O, "identity_ocr", lambda video, game, d, pinned=None: (seen.append(pinned),
                                                                                  {"status": "rejected", "game": None})[1])
    with pytest.raises(O.StageStop) as e:
        p.identity(tag)
    assert e.value.status == "unused"
    assert seen == [[game]]                                             # the manifest's pinned candidates
    monkeypatch.setattr(O, "identity_ocr", lambda video, game, d, pinned=None: {"status": "confirmed", "game": game})
    assert p.identity(tag)["ruling"] == "X2 (a)"


def test_prepare_splits_in_a_scratch_folder_and_reuses_only_whole_sections(tmp_path, monkeypatch):
    import harvest_driver
    key = make_key()
    p = real_pipe(tmp_path, key)
    tag, g = "lv1t0", sorted(FAKE_GAMES)[0]
    for rel in (f"video/{g}.mp4", f"sportvu/{g}_moments.json"):
        (tmp_path / "root" / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "root" / rel).write_bytes(b"x")
    for k in p.P.values():
        k.mkdir(parents=True, exist_ok=True)
    seen = []

    def split(t):
        seen.append(harvest_driver.HARVEST_VIDEO)
        for i in range(3):
            (harvest_driver.HARVEST_VIDEO / f"{t}_s{i:02d}.mp4").write_bytes(b"s" * (i + 1))
        return []
    monkeypatch.setattr(harvest_driver, "split_sections", split)
    (p.P["video"] / f"{tag}_s00.mp4").write_bytes(b"partial")          # a split killed earlier
    out = p.prepare(tag)
    assert out == {"sections": 3, "reused": False} and seen[0] != p.P["video"]
    assert harvest_driver.HARVEST_VIDEO != seen[0]
    assert sorted(x.name for x in p.P["video"].glob(f"{tag}_s*.mp4")) == [f"{tag}_s0{i}.mp4" for i in range(3)]
    assert list(p.P["failed"].glob(f"split_partial_{tag}_*/{tag}_s00.mp4"))  # moved aside, not deleted
    assert p.prepare(tag) == {"sections": 3, "reused": True}
    (p.P["video"] / f"{tag}_s01.mp4").write_bytes(b"truncated!")
    with pytest.raises(O.ProcedureStop, match="split record"):
        p.prepare(tag)


def test_the_run_lock_refuses_a_live_holder_and_the_session_restores_the_environment(tmp_path, monkeypatch):
    from tools import p8_frozen as F
    work = tmp_path / "work"
    work.mkdir()
    live = {"pid": os.getppid(), "ended": False, "boot": O.boot_time(), "start": O.proc_start(os.getppid())}
    (work / "level1.pid").write_text(json.dumps(live))
    assert O.lock_held(work)
    with pytest.raises(O.ProcedureStop):
        with O.run_lock(work):
            pass
    for dead in ({**live, "boot": "1"}, {**live, "start": "Thu Jan  1 00:00:00 1970"}, {**live, "ended": True}):
        (work / "level1.pid").write_text(json.dumps(dead))                # another boot, a reused pid, or ended
        assert not O.lock_held(work)
    p = real_pipe(tmp_path)
    monkeypatch.setattr(R, "sealed_active", lambda: make_key())
    monkeypatch.setattr(F, "install_paths", lambda root=None: F.layout(root))
    monkeypatch.setenv("P8_DEVICE_DETECTOR", "mps")
    monkeypatch.delenv("P8_TRACKER_RESET_FIX", raising=False)
    before = os.environ.get("V3_P8_ROOT")
    with p.session():
        assert os.environ["P8_DEVICE_DETECTOR"] == "cpu" and os.environ["V3_P8_ROOT"] == str(work)
        assert json.loads((work / "level1.pid").read_text()) ["ended"] is False
    assert os.environ["P8_DEVICE_DETECTOR"] == "mps" and "P8_TRACKER_RESET_FIX" not in os.environ
    assert os.environ.get("V3_P8_ROOT") == before
    assert json.loads((work / "level1.pid").read_text())["ended"] is True


def test_memory_is_logged_and_stops_the_run_above_12_gb(tmp_path, monkeypatch):
    p = real_pipe(tmp_path)
    monkeypatch.setattr(O, "rss_mb", lambda: 1000.0)
    p.mem("T lv1t0")
    assert "[rss]" in p.log.read_text() and "1000.0 MB" in p.log.read_text()
    monkeypatch.setattr(O, "rss_mb", lambda: 12 * 1024 + 1.0)
    with pytest.raises(O.ProcedureStop, match="resident memory"):
        p.mem("label lv1t0_s03")
    assert O.RSS_STOP_MB == 12 * 1024


def test_the_scorer_sends_any_exception_to_the_sealed_log_and_leaves_as_a_plain_procedure_failure(
        tmp_path, monkeypatch, capfd):
    key = make_key()
    monkeypatch.setattr(R, "sealed_active", lambda: key)

    class Boom:
        def __init__(self, *a, **k):
            raise ValueError("a secret value 4.567")
    monkeypatch.setattr(O, "RealPipeline", Boom)
    scorer = O.make_scorer(tmp_path / "root", tmp_path / "work", tmp_path / "m.json", resume=False)
    with pytest.raises(SystemExit) as e:
        scorer(key["games"])
    assert str(e.value) == "procedure failure; see the sealed log" and e.value.__cause__ is None
    out = capfd.readouterr()
    assert "4.567" not in out.out + out.err
    assert "4.567" in (tmp_path / "work" / "logs" / "level1_terminal.log").read_text()


def test_progress_only_sends_everything_but_the_say_lines_to_the_log(tmp_path, capfd):
    import subprocess
    import sys
    log = tmp_path / "logs" / "t.log"
    with O.progress_only(log) as say:
        print("a row value 1.234")
        os.write(2, b"a stderr value 5.6\n")
        subprocess.run([sys.executable, "-c", "print('a child value 7.8')"], check=True)
        say("[tools.p8_level1_orch] decision (lock 0.0 h)")
    out = capfd.readouterr()
    assert out.out == "[tools.p8_level1_orch] decision (lock 0.0 h)\n" and out.err == ""
    text = log.read_text()
    assert "1.234" in text and "5.6" in text and "7.8" in text


def test_the_development_range_comes_from_both_committed_replay_records(tmp_path):
    assert O.dev_range(tmp_path) is None
    for g, ts, lw in (("gsw_bkn_2015", 0.4, 0.8), ("gsw_cha_2016", 0.5, 0.7)):
        p = tmp_path / O.DEV_RANGE_SOURCES[g]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"game": g, "passes": True, "shares": {"truth_share": ts, "live_wide_share": lw}}))
    r = O.dev_range(tmp_path)
    assert r["truth_share"] == [0.4, 0.5] and r["live_wide_share"] == [0.7, 0.8]
    assert set(r["sources"].values()) == set(O.DEV_RANGE_SOURCES.values())
    assert not any("hou" in s or "p8_rebaseline" in s for s in r["sources"].values())


# ── command line, doors and static rules ────────────────────────────────────────────────────────────────────────────
def test_the_command_line_has_no_experiment_flag_and_runs_preflight_before_score_once(tmp_path, monkeypatch):
    src, root, ts, led, work = door_setup(tmp_path)
    with pytest.raises(SystemExit):
        O.main(["run", "--experiment", "other", "--testset", str(ts), "--ledger", str(led)])
    calls = []

    def pre(self):
        calls.append("preflight")
        raise SystemExit("preflight refuses")
    monkeypatch.setattr(O.RealPipeline, "preflight", pre)
    with pytest.raises(SystemExit, match="preflight refuses"):
        O.main(["run", "--testset", str(ts), "--ledger", str(led), "--data-root", str(root), "--work", str(work)])
    assert calls == ["preflight"] and not led.exists()
    (work / "level1").mkdir(parents=True)
    (work / "level1" / "chain.jsonl").write_text("x\n")
    with pytest.raises(SystemExit):
        O.main(["run", "--testset", str(ts), "--ledger", str(led), "--data-root", str(root), "--work", str(work)])
    assert not led.exists()


def test_the_seal_check_requires_the_ledger_name_the_rulings_and_the_development_range(tmp_path, monkeypatch):
    p = real_pipe(tmp_path)
    man = {"ledger_name": "other", "rulings": {"X1": "b", "X2": "a"}}
    b = json.dumps(man).encode()
    (tmp_path / "manifest.json").write_bytes(b)
    p.key = {**p.key, "manifest_sha256": hashlib.sha256(b).hexdigest()}
    from tools import p8_level1_manifest as M
    monkeypatch.setattr(M, "current", lambda key, data_root=None: {})
    s = p.seal_check()
    assert not s["ok"] and {"ledger_name", "commit", "rulings", "development_range", "sealed_root"} <= set(s["problems"])
    p.committed = True
    probs = p.seal_check()["problems"]
    assert {"rehearsal record p8_level1_rehearsal_identity.json",
            "rehearsal record p8_level1_rehearsal_run.json"} & set(probs) or all(
        (REPO / rel).is_file() for rel in (O.REHEARSAL_F0_FILE, O.REHEARSAL_F3_FILE))


def test_the_key_command_never_writes_the_committed_test_set(tmp_path):
    src, root = built_key(tmp_path, FAKE_GAMES, FAKE_HOMES)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"games_meta": {}, "arena_homes": {}, "root": str(root), "files": [],
                                "manifest_sha256": "a" * 64}))
    before = R.TESTSET_FILE.read_bytes()
    for target in (None, str(R.TESTSET_FILE)):
        with pytest.raises(SystemExit):
            O.main(["key", "--spec", str(spec)] + (["--testset", target] if target else []))
    assert R.TESTSET_FILE.read_bytes() == before


def test_the_orchestrator_is_the_scorer_passed_to_score_once_and_opens_no_door():
    from tests.test_research_testset import CV_DOORS, CV_TEST_STRINGS, door_call_problems
    for rel in ("tools/p8_level1_orch.py", "tools/p8_level1_decide.py", "tools/p8_level1_layouts.py",
                "tools/p8_level1_manifest.py"):
        text = (REPO / rel).read_text()
        assert door_call_problems(ast.parse(text), rel) == [] and not [d for d in CV_DOORS if d in text]
        assert not [s for s in CV_TEST_STRINGS if s in text] and "hou_cle" not in text, rel
    tree = ast.parse((REPO / "tools/p8_level1_orch.py").read_text())
    passed = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
              and getattr(n.func, "attr", None) in ("score_once", "resume_once")]
    assert len(passed) == 2 and all(isinstance(n.args[2], ast.Name) and n.args[2].id == "scorer" for n in passed)
    pre = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "preflight"
           and isinstance(n.func.value, ast.Name) and n.func.value.id == "R"]
    assert len(pre) == 1


LEVEL1_ROOT_CALLERS = ("tools/p8_level1_orch.py", "tools/p8_level1_manifest.py")


def test_the_sealed_root_is_named_only_by_the_door_and_reached_only_by_the_orchestrator_and_the_manifest():
    """level1_root() is the Level 1 key's data root, defined in the door (tools/research_testset.py). The orchestrator
    calls it only in main, to hand it to preflight and score_once or resume_once as data_root; the manifest only in
    main, at sealing. No other tool calls it, and neither calls scoring_data_root or names the committed test set."""
    users = sorted(str(p.relative_to(REPO)) for d in ("tools", "export") for p in (REPO / d).rglob("*.py")
                   if "level1_root" in p.read_text() and p.name != "research_testset.py")
    assert users == sorted(LEVEL1_ROOT_CALLERS)
    for rel in LEVEL1_ROOT_CALLERS:
        tree = ast.parse((REPO / rel).read_text())
        where = {fn.name for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
                 for c in ast.walk(fn) if isinstance(c, ast.Call)
                 and getattr(c.func, "attr", getattr(c.func, "id", None)) == "level1_root"}
        assert where == {"main"}, rel
        text = (REPO / rel).read_text()
        assert "scoring_data_root" not in text and "TESTSET_FILE" not in text and "testset.json" not in text


# ── the manifest (section 7) ────────────────────────────────────────────────────────────────────────────────────────
def test_the_manifest_sections_are_comparable_pin_the_tracked_files_and_hold_nothing_private():
    from export.schemas import find_private
    from tools import p8_level1_manifest as M
    now = {"code": M.code_section(), "constants": M.constants_section(), "machine": M.machine_section(),
           "models": {"x": "1"}, "libraries": {"python": "3"}, "pbp_sha256": {"g": "1"}}
    assert M.compare(now, json.loads(json.dumps(now))) == []
    changed = json.loads(json.dumps(now))
    changed["constants"]["bars"]["reproj_px_max"] = 11.0
    changed["models"]["x"] = "2"
    assert M.compare(now, changed) == ["models.x", "constants.bars"]
    c = now["constants"]
    assert c["layouts"] == list(L.LAYOUTS12) and c["decision"]["POOL_BOOT_N"] == 2000
    assert c["bars"]["mapped_s_min"] == 1500.0 and c["stages"]["T_CAP_S"] == O.T_CAP_S
    assert "development_range" in c and c["rss_stop_mb"] == O.RSS_STOP_MB
    assert not find_private(json.dumps(now)) and str(Path.home()) not in json.dumps(now)
    assert M.LEDGER_REL == str(R.LEDGER_FILE.relative_to(REPO))
    for path in ("data/harvest/games.json", "reports/research/p8_registry.json", "sportvu/splits.json",
                 "reports/r23_verification.json", "tools/p8_level1_orch.py", "PLANS.md"):
        assert not M.allowed(path), path
    for path in (str(R.TESTSET_FILE.relative_to(REPO)), M.LEDGER_REL, M.MANIFEST_REL, "docs/research/P8_level1_seal.md",
                 "PLAN.md"):
        assert M.allowed(path), path
    assert M.descends_from(M.git("rev-parse", "HEAD").strip()) and not M.descends_from("")


def test_sealed_frozen_builds_one_ocr_reader_per_argument_set_and_restores_it(monkeypatch):
    import sys
    import types
    made = []

    class Reader:
        def __init__(self, *a, **k):
            made.append((a, k))
    fake = types.SimpleNamespace(Reader=Reader)
    monkeypatch.setitem(sys.modules, "easyocr", fake)
    monkeypatch.setattr(R, "sealed_active", lambda: make_key())
    with O.sealed_frozen():
        r1 = fake.Reader(["en"], gpu=False, verbose=False)
        r2 = fake.Reader(["en"], gpu=False, verbose=False)
        r3 = fake.Reader(["en"], gpu=True, verbose=False)
    assert r1 is r2 and r3 is not r1 and len(made) == 2
    assert fake.Reader is Reader


def test_the_archive_recheck_uses_gits_blob_id(tmp_path):
    import subprocess
    p = tmp_path / "x.7z"
    p.write_bytes(b"\x37\x7a\xbc\xaf some archive bytes" * 100)
    want = subprocess.run(["git", "hash-object", str(p)], capture_output=True, text=True, check=True).stdout.strip()
    assert O.git_blob_sha1(p) == want


def test_the_committed_key_pins_min_arenas_2_and_only_a_temporary_rehearsal_key_may_use_1(tmp_path, monkeypatch):
    assert R.LEVEL1_MIN_ARENAS == 2
    with pytest.raises(SystemExit, match="min_arenas"):                 # 1 needs a rehearsal key
        built_key(tmp_path / "a", FAKE_GAMES, FAKE_HOMES, min_arenas=1)
    src, _ = built_key(tmp_path / "b", FAKE_GAMES[:1], {"arena_x": ["QXA"]}, identity="by_hand_rehearsal",
                       min_arenas=1)
    temp = temp_testset(tmp_path, src, "temp.json")
    assert R._load(temp)["sources"][R.LEVEL1]["min_arenas"] == 1        # a temporary rehearsal key: allowed
    good, _ = built_key(tmp_path / "c", FAKE_GAMES, FAKE_HOMES, identity="record")
    for value in (1, 3, 0, None):
        bad = json.loads(json.dumps(good))
        bad["min_arenas"] = value
        bad["key_sha256"] = R.level1_seal_hash(bad)
        committed = temp_testset(tmp_path, bad, f"committed_{value}.json")
        monkeypatch.setattr(R, "TESTSET_FILE", committed)
        with pytest.raises(SystemExit, match="min_arenas"):
            R._load()
    monkeypatch.setattr(R, "TESTSET_FILE", temp_testset(tmp_path, good, "committed_good.json"))
    assert R._load()["sources"][R.LEVEL1]["min_arenas"] == 2
    edited = json.loads(json.dumps(good))
    edited["min_arenas"] = 1                                            # sealed: an edit breaks key_sha256 too
    assert R.level1_problem(edited) is not None


def test_the_run_must_live_in_a_dedicated_worktree_on_a_detached_head(tmp_path):
    from tools import p8_level1_manifest as M
    wt = tmp_path / "nba-v3-worktrees" / "level1-run"
    main = tmp_path / "Documents" / "project"
    assert M.worktree_verdict(wt, main, True, True, ["PLAN.md", "docs/x.md", M.LEDGER_REL]) == []
    assert any("dedicated" in p for p in M.worktree_verdict(main, main, True, True, []))
    assert any("dedicated" in p for p in M.worktree_verdict(tmp_path / "elsewhere", main, True, True, []))
    assert any("detached" in p for p in M.worktree_verdict(wt, main, False, True, []))
    assert any("descend" in p for p in M.worktree_verdict(wt, main, True, False, []))
    assert any("allowlist" in p for p in M.worktree_verdict(wt, main, True, True, ["tools/p8_level1_orch.py"]))
    here = M.worktree_problems(M.git("rev-parse", "HEAD").strip())
    assert any("detached" in p for p in here)                           # this branch checkout is not a run worktree


# ── re-review fixes on f9e86459 ─────────────────────────────────────────────────────────────────────────────────────
def test_resume_refuses_a_key_or_pins_other_than_the_started_entrys(tmp_path):
    src, root, ts, led, work = started(tmp_path)
    entry = json.loads(led.read_text())[0]
    assert entry["key_sha256"] == src["key_sha256"] and entry["pins_sha256"] == src["pins_sha256"]
    other, _ = built_key(tmp_path / "k2", FAKE_GAMES, FAKE_HOMES, manifest="c" * 64)   # the same games, another key
    assert other["sha256"] == src["sha256"] and other["key_sha256"] != src["key_sha256"]
    ts2 = temp_testset(tmp_path, other, "other.json")
    resume_refused(work, ts2, led, root, "this key and these pins")


def test_the_committed_key_names_s1_games_by_the_frozen_rule_and_never_by_hand(tmp_path):
    games = R._load()["sources"][R.BROADCAST_CV]["games"]
    cv = R._load()["sources"][R.BROADCAST_CV]
    s1 = games[0]
    home = s1.split(".")[-1]
    src, _ = built_key(tmp_path, [s1], {"arena": [home]}, identity="d85_selection")
    assert R.level1_problem(src, cv, committed=True) is None
    for kind in ("record", "by_hand_rehearsal"):
        bad = json.loads(json.dumps(src))
        bad["games_meta"][src["tags"][s1]].update(identity=kind, identity_record_sha256="r" * 64)
        bad["key_sha256"] = R.level1_seal_hash(bad)
        assert "identities" in R.level1_problem(bad, cv, committed=True)
    mixed, _ = built_key(tmp_path / "m", FAKE_GAMES, FAKE_HOMES, identity="record")
    t = mixed["tags"][FAKE_GAMES[0]]
    mixed["games_meta"][t]["identity"] = "by_hand_rehearsal"               # by hand on one game only
    mixed["key_sha256"] = R.level1_seal_hash(mixed)
    assert "identities" in R.level1_problem(mixed, cv, committed=True)


def manifest_for(src, **over):
    g = src["games"]
    pins = src["files_sha256"]
    man = {"set": {"games": list(g), "arena_homes": src["arena_homes"]},
           "data": {x: {"video_sha256": pins[f"video/{x}.mp4"], "moments_sha256": pins[f"sportvu/{x}_moments.json"],
                        "pbp_sha256": pins[f"contract/sportvu_contract/{x}_pbp.parquet"]} for x in g},
           "contract_manifest_sha256": pins[R.LEVEL1_CONTRACT_MANIFEST], "candidate_pbp_sha256": {}}
    man.update(over)
    return man


def test_the_seal_check_requires_the_key_to_agree_with_the_manifests_set_and_data(tmp_path):
    src, _ = built_key(tmp_path, FAKE_GAMES, FAKE_HOMES)
    assert O.key_vs_manifest(src, manifest_for(src)) == []
    assert "set.games" in O.key_vs_manifest(src, manifest_for(src, set={"games": FAKE_GAMES[:4],
                                                                         "arena_homes": FAKE_HOMES}))
    assert "set.arena_homes" in O.key_vs_manifest(src, manifest_for(src, set={"games": FAKE_GAMES,
                                                                               "arena_homes": {"a": ["QXA"]}}))
    man = manifest_for(src)
    man["data"][FAKE_GAMES[0]]["video_sha256"] = "0" * 64
    assert any("video_sha256" in p for p in O.key_vs_manifest(src, man))
    man = manifest_for(src)
    man["data"][FAKE_GAMES[0]]["identity_candidates"] = ["10.30.2015.QQQ.at.QQR"]    # a candidate's pbp unpinned
    assert any("candidate" in p for p in O.key_vs_manifest(src, man))
    assert "contract_manifest_sha256" in O.key_vs_manifest(src, manifest_for(src, contract_manifest_sha256="x"))


def test_nothing_under_data_root_is_opened_inside_the_scorer(tmp_path):
    import pandas as pd
    drive = tmp_path / "drive"
    (drive / "sportvu_contract").mkdir(parents=True)
    f = drive / "sportvu_contract" / "m.json"
    f.write_text("{}")
    pq = drive / "sportvu_contract" / "g_pbp.parquet"
    pd.DataFrame({"period": [1]}).to_parquet(pq)
    with O.no_data_root(str(drive)):
        with pytest.raises(O.ProcedureStop):
            open(f).read()
        with pytest.raises(O.ProcedureStop):
            pd.read_parquet(pq)
        (tmp_path / "ok.txt").write_text("fine")                       # anything else opens
    assert open(f).read() == "{}" and len(pd.read_parquet(pq)) == 1    # the guard ends with the block


def test_stage_contract_copies_every_pinned_contract_file_for_the_run(tmp_path, monkeypatch):
    from tools import p8_level1_manifest as M
    drive = tmp_path / "drive" / "sportvu_contract"
    drive.mkdir(parents=True)
    names = ["manifest.json"] + [f"{g}_pbp.parquet" for g in FAKE_GAMES[:2] + ["10.30.2015.QAA.at.QQQ"]]
    for n in names:
        (drive / n).write_bytes(n.encode())
    monkeypatch.setattr(O, "identity_candidates", lambda g: sorted({g, "10.30.2015.QAA.at.QQQ"}))
    the_set = {"games": FAKE_GAMES[:2], "identity": {FAKE_GAMES[0]: "d85_selection", FAKE_GAMES[1]: "record"}}
    out = M.stage_contract(the_set, tmp_path / "sealed", tmp_path / "drive")
    assert sorted(out) == sorted(f"contract/sportvu_contract/{n}" for n in names)
    for n in names:
        assert (tmp_path / "sealed" / "contract" / "sportvu_contract" / n).read_bytes() == n.encode()
    pins = M.contract_pins(the_set, tmp_path / "sealed")
    assert set(pins["candidate_pbp_sha256"]) == {FAKE_GAMES[0], "10.30.2015.QAA.at.QQQ"}


def test_identity_ocr_runs_the_frozen_rule_end_to_end_with_only_the_video_tools_ocr_and_data_faked(
        tmp_path, monkeypatch):
    import subprocess as sp
    from tools import p8_identity as I
    from tools import p8_scorebug as SB
    game, other = "11.01.2015.QAA.at.QXA", "12.20.2015.QXA.at.QAA"
    monkeypatch.setattr(O, "identity_candidates", lambda g: sorted({g, other}))
    events = {game: [(1, 720.0, "0-0"), (1, 600.0, "10-8")], other: [(1, 720.0, "0-0"), (1, 600.0, "2-2")]}
    monkeypatch.setattr(SB, "pbp", lambda g: events[g])
    calls = []

    def run(cmd, **k):
        calls.append(cmd[0])
        if cmd[0] == "ffprobe":
            return sp.CompletedProcess(cmd, 0, stdout="2000.0\n", stderr="")
        out = Path(cmd[-1])
        if "fps=1" in cmd:
            for i in (1, 2, 3):
                (out.parent / out.name.replace("%02d", f"{i:02d}")).write_bytes(b"jpg")
        else:
            out.write_bytes(b"mp4")
        return sp.CompletedProcess(cmd, 0, stdout="", stderr="")
    monkeypatch.setattr(O.subprocess, "run", run)
    monkeypatch.setattr(I, "ocr_dir", lambda d: {j.name: ["1ST", "8:20", "10", "8"] for j in Path(d).glob("*_f*.jpg")})
    d = tmp_path / "id"
    v = O.identity_ocr(tmp_path / "v.mp4", game, d, pinned=[game, other])
    assert v["status"] == "confirmed" and v["game"] == game and len(v["moments"]) == 3
    assert sorted(p.name for p in d.iterdir()) == ["m000500", "m001000", "m001500"]    # whole folders only
    with pytest.raises(O.ProcedureStop, match="candidates"):
        O.identity_ocr(tmp_path / "v.mp4", game, d, pinned=[game])
    monkeypatch.setattr(I, "ocr_dir", lambda d: {j.name: ["1ST", "8:20", "2", "2"] for j in Path(d).glob("*_f*.jpg")})
    v = O.identity_ocr(tmp_path / "v.mp4", game, tmp_path / "id2", pinned=[game, other])
    assert v["status"] != "confirmed" or v["game"] != game
    (tmp_path / "id3" / ".m000500.part").mkdir(parents=True)            # a partial folder of a killed run
    O.identity_ocr(tmp_path / "v.mp4", game, tmp_path / "id3", pinned=[game, other])
    assert not (tmp_path / "id3" / ".m000500.part").exists() and list((tmp_path / "id3").glob(".m000500.stale.*"))


def test_the_rehearsal_identity_step_f0_judges_itself():
    vid, tag = O.REHEARSAL_F0_REUPLOAD
    ok = {"ok": True}
    rows = [{"video": vid, "tag": tag, **ok}, {"video": "abc", "tag": "gsw_cha_2016", **ok}]
    assert O.f0_verdict(rows, {"abc", vid})["passes"]
    assert not O.f0_verdict(rows, {vid})["passes"]                       # no other Track A upload
    assert not O.f0_verdict(rows[1:], {"abc"})["passes"]                 # no re-upload
    assert not O.f0_verdict([rows[0], {**rows[1], "ok": False}], {"abc", vid})["passes"]


def test_a_committed_run_uses_the_sealed_root_and_its_workspace_and_a_marker_blocks_a_second_fresh_run(
        tmp_path, monkeypatch):
    src, root, ts, led, work = door_setup(tmp_path)
    monkeypatch.setattr(R, "TESTSET_FILE", ts)
    monkeypatch.setattr(R, "LEDGER_FILE", led)
    monkeypatch.setattr(R, "level1_root", lambda: root)
    marker = tmp_path / "machine" / "_p8-level1-started.json"
    monkeypatch.setattr(O, "STARTED_MARKER_PATH", marker)
    with pytest.raises(SystemExit, match="sealed root and its own workspace"):
        O.main(["run", "--work", str(tmp_path / "elsewhere")])
    monkeypatch.setenv(R.LEVEL1_ROOT_ENV, str(root))
    with pytest.raises(SystemExit, match="unset its variable"):
        O.main(["run"])
    monkeypatch.delenv(R.LEVEL1_ROOT_ENV)
    marker.parent.mkdir()
    marker.write_text("{}")
    with pytest.raises(SystemExit, match="started marker"):
        O.main(["run"])
    assert not led.exists()
    assert O.STARTED_MARKER_PATH.parent.name == "machine"
    import importlib
    assert importlib.reload(importlib.import_module("tools.p8_level1_orch")).STARTED_MARKER_PATH == \
        Path.home() / "Developer" / "nba-v3-worktrees" / "_p8-level1-started.json"


def test_the_committed_scorer_writes_the_marker_right_after_the_genesis_record(tmp_path, monkeypatch):
    key = {**make_key(), "key_sha256": "k" * 64}
    monkeypatch.setattr(R, "sealed_active", lambda: key)
    marker = tmp_path / "machine" / "_p8-level1-started.json"
    monkeypatch.setattr(O, "STARTED_MARKER_PATH", marker)
    monkeypatch.setattr(O, "ledger_hooks", lambda: None)

    class Stop(FakePipe):
        def __init__(self, *a, **k):
            super().__init__()

        def dev_range(self):
            raise ValueError("stop after the marker")
    monkeypatch.setattr(O, "RealPipeline", Stop)
    with pytest.raises(SystemExit):
        O.make_scorer(tmp_path / "root", tmp_path / "w1", tmp_path / "m.json", resume=False)(key["games"])
    assert not marker.exists()                                         # a temporary key writes no marker
    with pytest.raises(SystemExit):
        O.make_scorer(tmp_path / "root", tmp_path / "w2", tmp_path / "m.json", resume=False,
                      committed=True)(key["games"])
    assert R.read_chain(tmp_path / "w2" / "level1" / "chain.jsonl")[0]["body"]["kind"] == "genesis"
    assert json.loads(marker.read_text())["key_sha256"] == "k" * 64


def test_the_ledgers_count_never_runs_ahead_of_the_durable_chain(tmp_path):
    seen = []
    path = tmp_path / "level1" / "chain.jsonl"
    hooks = type("H", (), {"checkpoint": staticmethod(lambda n, head: seen.append(
        (n, len(R.read_chain(path)), R.read_chain(path)[-1]["hash"] == head))), "release": staticmethod(lambda r: None)})
    run(tmp_path, hooks=hooks)
    assert seen and all(n == on_disk and same for n, on_disk, same in seen)


def test_a_released_but_unfinished_entry_is_finished_from_its_result_and_never_rescored(tmp_path):
    src, root, ts, led, work = door_setup(tmp_path)
    pipe = FakePipe()

    def scorer(games):
        hooks = O.ledger_hooks()

        def release(rel):
            raise MemoryError("power lost after the chain's release record")
        hooks.release = release
        return O.Run(R.sealed_active(), pipe, work / "level1", say=lambda s: None, hooks=hooks).go()
    with pytest.raises(MemoryError):
        R.score_once(O.EXPERIMENT, R.LEVEL1, scorer, ts, led, root)
    chain, result = work / "level1" / "chain.jsonl", work / "level1" / "result.json"
    resume_refused(work, ts, led, root, "released")
    n = len(pipe.calls)
    text = result.read_text()
    result.write_text(text.replace('"outcome"', '"outcome" ', 1))
    with pytest.raises(SystemExit, match="not the released one"):
        R.finish_released(O.EXPERIMENT, R.LEVEL1, chain, result, ts, led)
    result.write_text(text)
    summary = R.finish_released(O.EXPERIMENT, R.LEVEL1, chain, result, ts, led)
    entry = json.loads(led.read_text())[0]
    assert entry["status"] == "scored" and summary["outcome"] == D.MET and "not rescored" in entry["finished_from"]
    assert entry["release"]["result_sha256"] == summary["result_sha256"] and len(pipe.calls) == n
    with pytest.raises(SystemExit):
        R.finish_released(O.EXPERIMENT, R.LEVEL1, chain, result, ts, led)


def test_head_is_rechecked_at_every_stage(tmp_path, monkeypatch):
    from tools import p8_level1_manifest as M
    p = real_pipe(tmp_path)
    monkeypatch.setattr(M, "tree_problems", lambda: [])
    monkeypatch.setattr(M, "git", lambda *a: "bbb\n")
    p.head0 = "bbb"
    p.tree_clean()
    p.head0 = "aaa"
    with pytest.raises(O.ProcedureStop, match="HEAD moved"):
        p.tree_clean()


def test_macos_automatic_updates_are_reported(monkeypatch):
    import subprocess as sp
    monkeypatch.setattr(O.subprocess, "run", lambda cmd, **k: sp.CompletedProcess(
        cmd, 0, stdout="1\n" if cmd[-1] == "AutomaticallyInstallMacOSUpdates" else "0\n", stderr=""))
    assert O.macos_auto_updates() == ["AutomaticallyInstallMacOSUpdates"]


def test_the_rehearsal_run_refuses_until_f0_has_passed(tmp_path, monkeypatch):
    key = make_key(games=FAKE_GAMES[:1], homes={"arena_x": ["QXA"]}, identity="by_hand_rehearsal", min_arenas=1)
    p = real_pipe(tmp_path, key)
    monkeypatch.setattr(O, "IMPORTS", ())
    monkeypatch.setattr(O, "REPO", tmp_path)
    monkeypatch.setattr(O, "macos_auto_updates", lambda: [])
    monkeypatch.setattr(O.RealPipeline, "seal_check", lambda self: {"ok": True, "problems": []})
    from tools import p8_frozen as F
    monkeypatch.setattr(F, "install_paths", lambda root=None: F.layout(root))
    with pytest.raises(SystemExit, match=r"F \(0\)"):
        p.preflight()
    f0 = tmp_path / O.REHEARSAL_F0_FILE
    f0.parent.mkdir(parents=True)
    f0.write_text(json.dumps({"passes": True}))
    p.preflight()


# ── third review fixes on 7fd08376 ──────────────────────────────────────────────────────────────────────────────────
def test_pinned_files_must_be_regular_files_inside_the_sealed_root(tmp_path):
    root = tmp_path / "sealed"
    (root / "video").mkdir(parents=True)
    (root / "video" / "a.mp4").write_bytes(b"a")
    outside = tmp_path / "elsewhere.mp4"
    outside.write_bytes(b"b")
    assert O.pinned_paths_problems(root, {"video/a.mp4": "x"}) == []
    (root / "video" / "b.mp4").symlink_to(outside)
    assert O.pinned_paths_problems(root, {"video/a.mp4": "x", "video/b.mp4": "y"})
    (root / "linked").symlink_to(tmp_path, target_is_directory=True)
    assert O.pinned_paths_problems(root, {"linked/elsewhere.mp4": "z"})


def test_the_seal_check_requires_identity_candidates_and_the_committed_rehearsal_records(tmp_path, monkeypatch):
    from tools import p8_level1_manifest as M
    key = make_key(games=FAKE_GAMES[:1], homes={"arena_x": ["QXA"]})
    p = real_pipe(tmp_path, key)
    man = {"ledger_name": O.EXPERIMENT, "rulings": O.RULINGS, "data": {FAKE_GAMES[0]: {}}}
    b = json.dumps(man).encode()
    (tmp_path / "manifest.json").write_bytes(b)
    p.key = {**key, "manifest_sha256": hashlib.sha256(b).hexdigest()}
    monkeypatch.setattr(M, "current", lambda key, data_root=None: {})
    assert "identity candidates of game 1" in p.seal_check()["problems"]
    monkeypatch.setattr(O, "REPO", tmp_path)
    p.committed = True
    probs = p.seal_check()["problems"]
    assert "rehearsal record p8_level1_rehearsal_identity.json" in probs
    assert "rehearsal record p8_level1_rehearsal_run.json" in probs
    for rel in (O.REHEARSAL_F0_FILE, O.REHEARSAL_F3_FILE):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(json.dumps({"passes": True}))
    assert {"rehearsal record p8_level1_rehearsal_identity.json: code changed since it ran",
            "rehearsal record p8_level1_rehearsal_run.json: code changed since it ran"} <= set(p.seal_check()["problems"])
    head = M.git("rev-parse", "HEAD").strip()
    man["built_at_commit"] = head
    b = json.dumps(man).encode()
    (tmp_path / "manifest.json").write_bytes(b)
    p.key = {**key, "manifest_sha256": hashlib.sha256(b).hexdigest()}
    for rel in (O.REHEARSAL_F0_FILE, O.REHEARSAL_F3_FILE):
        (tmp_path / rel).write_text(json.dumps({"passes": True, "commit": head}))
    assert not [x for x in p.seal_check()["problems"] if x.startswith("rehearsal record")]


def test_the_f3_record_is_the_rehearsal_runs_own_released_verdict_and_names_its_commit(tmp_path):
    man = tmp_path / "rehearsal_manifest.json"
    man.write_text(json.dumps({"built_at_commit": "abc123"}))
    man_sha = hashlib.sha256(man.read_bytes()).hexdigest()
    src, root, ts, led, work = door_setup(tmp_path, manifest=man_sha)
    key = {**src, "games_meta": {t: {**m, "identity": "by_hand_rehearsal"} for t, m in src["games_meta"].items()}}

    def scorer(games):
        return O.Run(key, FakePipe(), work / "level1", say=lambda s: None, hooks=O.ledger_hooks()).go()
    R.score_once(O.EXPERIMENT, R.LEVEL1, scorer, ts, led, root)
    res, chain = work / "level1" / "result.json", work / "level1" / "chain.jsonl"
    rec = O.rehearsal_record(res, chain, led, man)
    assert rec["result_sha256"] == hashlib.sha256(res.read_bytes()).hexdigest() and rec["commit"] == "abc123"
    assert rec["manifest_sha256"] == man_sha
    other = tmp_path / "other_manifest.json"
    other.write_text(json.dumps({"built_at_commit": "abc123", "x": 1}))
    with pytest.raises(SystemExit, match="sealed with"):              # not the manifest the run was sealed with
        O.rehearsal_record(res, chain, led, other)
    assert "passes" in rec and rec["verdict"] == json.loads(res.read_text())["summary"]["rehearsal"]
    text = res.read_text()
    res.write_text(text + " ")
    with pytest.raises(SystemExit, match="released result"):
        O.rehearsal_record(res, chain, led, man)
    res.write_text(text)
    entries = json.loads(led.read_text())
    entries[0]["release"]["result_sha256"] = "0" * 64
    led.write_text(json.dumps(entries))
    with pytest.raises(SystemExit, match="ledger's release"):
        O.rehearsal_record(res, chain, led, man)


def test_a_rehearsal_records_commit_must_reach_the_sealed_commit_through_allowed_changes():
    from tools import p8_level1_manifest as M
    head = M.git("rev-parse", "HEAD").strip()
    assert M.record_commit_problems(head, head, O.REHEARSAL_RECORDS) == []
    assert M.record_commit_problems("", head, ()) == ["no commit"]
    assert M.record_commit_problems("e5487fae", head, O.REHEARSAL_RECORDS)       # tools/ changed since
    assert M.record_commit_problems(head, "e5487fae", ())                          # not a descendant


def test_f0_runs_only_on_a_clean_tree_and_records_its_commit(monkeypatch):
    from tools import p8_level1_manifest as M
    monkeypatch.setattr(M, "tree_problems", lambda: [" M tools/x.py"])
    with pytest.raises(SystemExit, match="clean tree"):
        O.identity_rehearsal([])
    monkeypatch.setattr(M, "tree_problems", lambda: [])
    monkeypatch.setattr(M, "git", lambda *a: "c0ffee\n")
    from tools import p8_level1_identity as L1I
    monkeypatch.setattr(L1I, "track_a_confirmed_videos", lambda: set())
    assert O.identity_rehearsal([])["commit"] == "c0ffee"


def test_finish_released_requires_the_ledgers_head_at_or_just_before_the_release(tmp_path):
    src, root, ts, led, work = door_setup(tmp_path)

    def scorer(games):
        hooks = O.ledger_hooks()

        def release(rel):
            raise MemoryError("power lost")
        hooks.release = release
        return O.Run(R.sealed_active(), FakePipe(), work / "level1", say=lambda s: None, hooks=hooks).go()
    with pytest.raises(MemoryError):
        R.score_once(O.EXPERIMENT, R.LEVEL1, scorer, ts, led, root)
    chain, result = work / "level1" / "chain.jsonl", work / "level1" / "result.json"
    entries = json.loads(led.read_text())
    good = entries[0]["chain"]["head"]
    entries[0]["chain"]["head"] = R.read_chain(chain)[-3]["hash"]       # two records behind the release
    led.write_text(json.dumps(entries))
    with pytest.raises(SystemExit, match="neither the released record"):
        R.finish_released(O.EXPERIMENT, R.LEVEL1, chain, result, ts, led)
    entries[0]["chain"]["head"] = R.read_chain(chain)[-2]["hash"]       # the record just before: allowed
    led.write_text(json.dumps(entries))
    assert R.finish_released(O.EXPERIMENT, R.LEVEL1, chain, result, ts, led)["outcome"] == D.MET
    assert good == R.read_chain(chain)[-1]["hash"]


def test_the_reserved_game_is_never_an_identity_game_candidate_or_rehearsal_video(monkeypatch):
    from tools import p8_level1_identity as L1I
    from tools import p8_search as SR
    from tools import p8_level1_manifest as M
    monkeypatch.setattr(M, "tree_problems", lambda: [])
    reserved_tag = L1I.HOU_IDS[2]
    with pytest.raises(SystemExit, match="reserved"):
        O.identity_rehearsal([("abc", "/x/abc.mp4", reserved_tag)])
    with pytest.raises(SystemExit, match="reserved"):
        O.identity_candidates(L1I.HOU_IDS[0])
    monkeypatch.setattr(SR, "contract_games", lambda: {})
    monkeypatch.setattr(L1I, "meetings", lambda teams, c: [L1I.HOU_IDS[0]])
    with pytest.raises(SystemExit, match="reserved"):
        O.identity_candidates("11.01.2015.QAA.at.QXA")


def test_the_t_checkpoint_hashes_and_syncs_the_multistart_seed_runs_and_frozen_artifacts(tmp_path):
    p = real_pipe(tmp_path)
    tag = "lv1t0"
    files = {"multistart/lv1t0/seed_00.json": "s", "multistart/lv1t0/multipool.json": "m",
             "multistart/lv1t0/truth_done.json": "t", "label_build/lv1t0_s01_w02.mp4": "clip",
             "label_build/lv1t0_s01_w02_frames.json": "f", "sync/lv1t0_s01_local_timemap.json": "tm",
             "labels/lv1t0_result.json": "r", "reports/sportvu_direction_lv1t0.json": "d",
             "meta/lv1t0_layout.json": "l", "meta/done/label__lv1t0__lv1t0_s01.json": "done",
             "builds/r23/lv1t0_s01_w02_frames.json": "b"}
    for rel, text in files.items():
        (tmp_path / "work" / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "work" / rel).write_text(text)
    t = p.files(tag, "T", sync=True)
    assert set(t) == set(files) - {"builds/r23/lv1t0_s01_w02_frames.json"}
    assert set(p.files(tag, "builds")) == {"builds/r23/lv1t0_s01_w02_frames.json"}


# ── fourth review fixes on 84d03726 ─────────────────────────────────────────────────────────────────────────────────
class Scratch(O.RealPipeline):
    """RealPipeline's file bookkeeping on a scratch workspace: every step writes the files the frozen step writes,
    under p8_frozen's real names (done_path included), with no model and no video."""

    def __init__(self, key, tmp):
        from tools import p8_frozen as F
        super().__init__(key, tmp / "root", tmp / "work", tmp / "manifest.json")
        self.F = F
        self.P = F.layout(self.work)
        for d in self.P.values():
            d.mkdir(parents=True, exist_ok=True)

    def tree_clean(self):
        return None

    def seal_check(self):
        return {"ok": True, "problems": []}

    def put(self, rel, text="x"):
        p = self.work / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def mark(self, step, tag, section=None, build=None):
        self.F.atomic_write_mk(self.F.done_path(self.P, step, tag, section, build), json.dumps({"step": step}))

    def identity(self, tag):
        return {}

    def prepare(self, tag):
        self.put(f"video/{tag}_s01.mp4")
        self.put(f"meta/{tag}_split.json")
        self.mark("split", tag)
        return {}

    def layout(self, tag):
        self.put(f"meta/{tag}_layout.json")
        return {"chosen": "espn17_720", "tried": list(L.LAYOUTS12)}

    def sync(self, tag):
        self.put(f"sync/{tag}_s01_local_timemap.json")
        self.mark("sync", tag, f"{tag}_s01")
        return {}

    def direction(self, tag):
        self.mark("direction", tag, f"{tag}_s01")
        return {}

    def mirror(self, tag):
        self.put(f"reports/sportvu_direction_{tag}.json")
        self.mark("mirror", tag)
        return {}

    def label(self, tag):
        for ext in (".mp4", "_frames.json", "_timemap.json", "_device.json"):
            self.put(f"label_build/{tag}_s01_w01{ext}")
        self.mark("label", tag, f"{tag}_s01")
        return {}

    def fit(self, tag):
        self.put(f"multistart/{tag}/seed_00.json")
        self.put(f"labels/{tag}_result.json")
        self.put(f"labels/{tag}/{tag}_s01_w01.jsonl")
        return {}

    def accept_ab(self, tag):
        return {"A": {"pass": True}, "B": {"pass": True}}

    def rebuild(self, tag):
        self.put(f"builds/r23/{tag}_s01_w01_frames.json")
        self.mark("rebuild", tag, f"{tag}_s01", "r23")
        return {}

    def check_c(self, tag):
        self.put(f"truth_v2/dev/{tag}.json")
        self.put(f"truth_accept/{tag}.json")
        return {"use": "use"}

    def score(self, tag):
        self.put(f"cache/scorecard/{tag}_s01_w01.json")
        self.mark("score", tag)
        return [win(1.0) for _ in range(4)], [extra(i) for i in range(4)]


def scratch_key():
    games = ["11.01.2015.QAA.at.QXA", "11.02.2015.QAB.at.QYA"]
    tags = {games[0]: "lv1t1", games[1]: "lv1t10"}              # lv1t1 must not match lv1t10's files
    return {"games": games, "tags": tags, "arena_homes": {"arena_x": ["QXA"], "arena_y": ["QYA"]},
            "manifest_sha256": "m" * 64, "min_arenas": 2, "video_ids": {g: f"v{i}" for i, g in enumerate(games)},
            "games_meta": {t: {"sportvu": g, "video_id": "v", "identity": "d85_selection"} for g, t in tags.items()}}


def test_stage_paths_take_only_stage_ts_own_markers_with_an_exact_tag_boundary(tmp_path):
    p = Scratch(scratch_key(), tmp_path)
    for tag in ("lv1t1", "lv1t10"):
        for step in ("prepare", "layout", "sync", "direction", "mirror", "label", "fit"):
            getattr(p, step)(tag)
    t = p.files("lv1t1", "T", sync=True)
    done = sorted(k for k in t if k.startswith("meta/done/"))
    assert done == sorted(["meta/done/direction__lv1t1__lv1t1_s01.json", "meta/done/label__lv1t1__lv1t1_s01.json",
                           "meta/done/mirror__lv1t1.json", "meta/done/split__lv1t1.json",
                           "meta/done/sync__lv1t1__lv1t1_s01.json"])
    assert not [k for k in t if "lv1t10" in k]
    for tag in ("lv1t1", "lv1t10"):                                  # later stages write their own markers
        p.rebuild(tag)
        p.check_c(tag)
        p.score(tag)
    assert p.files("lv1t1", "T") == t and not [k for k in p.files("lv1t1", "T") if "rebuild" in k or "score" in k]
    run = O.Run(scratch_key(), p, tmp_path / "level1", say=lambda s: None)
    run.check_files("11.01.2015.QAA.at.QXA", "T", t)                  # passes: later files are never evidence
    b = p.files("lv1t1", "builds", sync=True)
    run.check_files("11.01.2015.QAA.at.QXA", "builds", b)
    (tmp_path / "work" / "labels" / "lv1t1_result.json").write_text("changed")
    with pytest.raises(O.ProcedureStop, match="cannot resume"):
        run.check_files("11.01.2015.QAA.at.QXA", "T", t)
    (tmp_path / "work" / "labels" / "lv1t1_result.json").write_text("x")
    (tmp_path / "work" / "labels" / "lv1t1_result.json").unlink()      # a recorded file gone is a mismatch too
    with pytest.raises(O.ProcedureStop):
        run.check_files("11.01.2015.QAA.at.QXA", "T", t)


def test_real_file_bookkeeping_across_t_builds_and_score_never_flags_a_real_run(tmp_path):
    p = Scratch(scratch_key(), tmp_path)
    summary = O.Run(scratch_key(), p, tmp_path / "level1", say=lambda s: None).go()
    assert summary["outcome"] == D.MET
    recs = R.read_chain(tmp_path / "level1" / "chain.jsonl")
    assert not [r for r in recs if r["body"]["kind"] == "corrupt"]
    t = [r["body"]["outcome"]["files"] for r in recs if r["body"]["kind"] == "stage" and r["body"]["stage"] == "T"]
    assert len(t) == 2 and all(any(k.startswith("meta/done/label__") for k in f) for f in t)
    assert not [k for f in t for k in f if "rebuild__" in k or "score__" in k]


def test_a_resume_writes_the_committed_marker_when_it_is_absent(tmp_path, monkeypatch):
    key = {**make_key(), "key_sha256": "k" * 64}
    monkeypatch.setattr(R, "sealed_active", lambda: key)
    marker = tmp_path / "machine" / "_p8-level1-started.json"
    monkeypatch.setattr(O, "STARTED_MARKER_PATH", marker)
    monkeypatch.setattr(O, "ledger_hooks", lambda: None)

    class Stop(FakePipe):
        def __init__(self, *a, **k):
            super().__init__()

        def dev_range(self):
            raise ValueError("stop after the marker")
    monkeypatch.setattr(O, "RealPipeline", Stop)
    O.Run(key, FakePipe(), tmp_path / "w" / "level1", say=lambda s: None)          # a chain with its genesis
    with pytest.raises(SystemExit):
        O.make_scorer(tmp_path / "root", tmp_path / "w", tmp_path / "m.json", resume=True,
                      committed=True)(key["games"])
    assert json.loads(marker.read_text())["key_sha256"] == "k" * 64


# ── fifth review fixes on 7df45a7c ──────────────────────────────────────────────────────────────────────────────────
def test_an_oserror_is_never_x1_within_one_process(tmp_path):
    key = make_key()
    tag = key["tags"][sorted(FAKE_GAMES)[0]]
    seq = {"n": 0}

    class Two(FakePipe):                      # two different OSErrors in one process
        def sync(self, tag_):
            self.calls.append(("sync", tag_))
            if tag_ == tag:
                seq["n"] += 1
                raise (PermissionError(13, "Permission denied", "/w/a") if seq["n"] == 1
                       else IsADirectoryError(21, "Is a directory", "/w/b"))
            return {}
    with pytest.raises(O.ProcedureStop, match="another IsADirectoryError after an OSError"):
        run(tmp_path / "two", pipe=Two(), key=key)
    errs = {"n": 0}

    class Ends(FakePipe):                     # two different errors, then an OSError on the last attempt
        def sync(self, tag_):
            self.calls.append(("sync", tag_))
            if tag_ == tag:
                errs["n"] += 1
                if errs["n"] < 3:
                    raise RuntimeError(f"error {errs['n']}")
                raise PermissionError(13, "Permission denied", "/w/a")
            return {}
    with pytest.raises(O.ProcedureStop, match="ended on an OSError"):
        run(tmp_path / "ends", pipe=Ends(), key=key)


def test_the_ok_record_is_written_outside_the_try(tmp_path):
    key = make_key()
    pipe = FakePipe()
    r = O.Run(key, pipe, tmp_path / "level1", say=lambda s: None)
    orig = r.chain.append

    def append(body):
        if body.get("kind") == "ok":
            raise PermissionError(13, "the chain's disk refused the ok record")
        return orig(body)
    r.chain.append = append
    calls = []
    with pytest.raises(PermissionError):      # not caught as the step's own error, and the step ran once
        r.attempt("T lv1t0 sync", lambda: calls.append(1) or {})
    assert calls == [1]


def test_rehearsal_record_gives_a_usage_error_when_its_paths_are_missing(capsys):
    for argv in (["rehearsal-record"], ["rehearsal-record", "--ledger", "l.json", "--rehearsal-manifest", "m.json"],
                 ["rehearsal-record", "--work", "w", "--rehearsal-manifest", "m.json"]):
        with pytest.raises(SystemExit) as e:
            O.main(argv)
        assert e.value.code == 2 and "rehearsal-record needs" in capsys.readouterr().err
