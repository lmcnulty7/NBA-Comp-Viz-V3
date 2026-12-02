"""Tests of the Level 1 build (PLAN.md D229; docs/research/P8_level1_seal.md v4 sections 4, 6 and 7): the sealed key,
its data root and pin check, the scorer-scoped guard lift, resume_once, the 12-layout path, the decision code, the
orchestrator (with a fake pipeline) and the manifest. Every test uses temporary test sets, ledgers and files; no S1 or
admitted-game video, play-by-play or SportVU file is opened, and no hou_cle_2016 file is read."""

import ast
import hashlib
import importlib.util
import json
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
def win(err=1.0, n=5, in_frame=10, cov=(9, 10), missed=0):
    """A window_stats-like record: n matched players at error err, the counts every row reads."""
    return {"missed": missed, "far": 0, "in_frame": in_frame, "nr_ghosts": 0, "nr_boxes": 10, "unmatched_1to1": 0,
            "cov_acc": cov[0], "cov_live": cov[1], "duplicates": 0, "team": {"n": 0, "majority": 0},
            "matched": {f"p{i}": [err, 0.0, "near"] for i in range(n)}}


def extra(i=0):
    return {"window": f"w{i}", "truth_frames": 10, "testable": 5, "live_s": 20.0, "live_wide_s": 10.0}


def make_key(games=FAKE_GAMES, homes=FAKE_HOMES, manifest="m" * 64):
    tags = {g: f"lv1t{i}" for i, g in enumerate(sorted(games))}
    src = {"games": sorted(games), "tags": tags, "arena_homes": homes, "manifest_sha256": manifest,
           "video_ids": {g: f"vid{i}" for i, g in enumerate(sorted(games))},
           "games_meta": {t: {"sportvu": g, "video_id": f"vid{i}", "identity": "confirmed"}
                          for i, (g, t) in enumerate(sorted(tags.items()))}}
    return src


class FakePipe:
    """Scripted stage outcomes per tag: stop (a step name raising StageStop), A, B, C ("use", "apart", "unused"),
    crash (a step name raising RuntimeError once), err (the windows' error)."""

    def __init__(self, plan=None, seal_ok=True):
        self.plan, self.calls, self.seal_ok, self.crashed = plan or {}, [], seal_ok, set()
        self.over = lambda: False

    def _step(self, name, tag):
        self.calls.append((name, tag))
        p = self.plan.get(tag, {})
        if p.get("crash") == name and (name, tag) not in self.crashed:
            self.crashed.add((name, tag))
            raise RuntimeError("a procedure failure")
        if p.get("stop") == name:
            raise O.StageStop(f"{name} stopped")
        return {}

    def tree_clean(self):
        return None

    def seal_check(self):
        self.calls.append(("seal", None))
        return {"ok": self.seal_ok, "problems": [] if self.seal_ok else ["models.x"]}

    def __getattr__(self, name):
        if name in O.STEPS_T + O.STEPS_B and name not in ("accept_ab", "check_c"):
            return lambda tag: self._step(name, tag)
        raise AttributeError(name)

    def accept_ab(self, tag):
        self._step("accept_ab", tag)
        p = self.plan.get(tag, {})
        return {"A": {"pass": p.get("A", True)}, "B": {"pass": p.get("B", True)}}

    def check_c(self, tag):
        self._step("check_c", tag)
        return {"use": self.plan.get(tag, {}).get("C", "use")}

    def score(self, tag):
        self._step("score", tag)
        e = self.plan.get(tag, {}).get("err", 1.0)
        return [win(e) for _ in range(4)], [extra(i) for i in range(4)]


def run(tmp_path, plan=None, resume=False, pipe=None, clock=None, key=None):
    lines = []
    pipe = pipe or FakePipe(plan)
    r = O.Run(key or make_key(), pipe, tmp_path / "level1", resume=resume, say=lines.append,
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
    # windows A (5 pairs at 1 ft, coverage 2/10, 5 of 10 matched) and B (5 pairs at 3 ft, coverage 8/10, 10 of 10):
    # the resamples are AA, AB and BB, each with probability at least 1/4, so the 2.5 and 97.5 percentiles are the
    # AA and BB values
    a, b = win(1.0, n=5, cov=(2, 10)), win(3.0, n=10, cov=(8, 10))
    r = D.rows([a, b])
    assert r["position_p50_ft"]["value"] == 3.0 and r["position_p50_ft"]["interval"] == [1.0, 3.0]
    assert r["coverage"]["value"] == pytest.approx(0.5) and r["coverage"]["interval"] == [0.2, 0.8]
    assert r["matched_share"]["value"] == pytest.approx(0.75) and r["matched_share"]["interval"] == [0.5, 1.0]
    assert r["missed"]["value"] == 0 and D.criteria(D.split_rows(r)[0]) == {
        "position_p50_ft": "inconclusive", "position_p90_ft": "pass", "coverage": "inconclusive"}


def test_identical_windows_give_degenerate_intervals_and_a_pass():
    r = D.rows([win(1.0)] * 3)
    assert r["position_p50_ft"] == {"value": 1.0, "interval": [1.0, 1.0]}
    assert r["coverage"]["interval"] == [0.9, 0.9] and r["matched_share"]["interval"] == [0.5, 0.5]
    assert D.combine(D.criteria(D.split_rows(r)[0])) == "pass"


def test_the_pooled_bootstrap_is_the_pinned_aggregation_at_2000_resamples_and_seed_0():
    from tools.p8_rebaseline import unit_rows
    wins = [win(1.0 + 0.1 * i, n=3 + i % 3, cov=(5 + i % 4, 10)) for i in range(6)]
    assert (D.POOL_BOOT_N, D.POOL_SEED) == (2000, 0)
    pinned = unit_rows(wins, 2000, 0)
    mine = D.rows(wins)
    assert {k: mine[k] for k in pinned} == pinned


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
    one = D.arena_verdict({"good": [win(1.0)] * 3})
    assert one["verdict"] == "pass" and one["mixed"] is False
    arenas = {"a": one, "b": one}
    assert D.overall(arenas, ["a", "b"], True) == D.MET
    assert D.overall(arenas, ["a", "b", "c"], True) == D.NOT_SHOWN
    assert D.overall({"a": one, "b": {"verdict": "not measured"}}, ["a", "b"], True) == D.NOT_SHOWN
    assert D.overall(arenas, ["a", "b"], False) == D.NOT_SHOWN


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
        share = good.get(lay, 0.0)
        if i < share * 10:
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


def temp_testset(tmp_path, key_src=None):
    data = json.loads((REPO / "reports" / "research" / "testset.json").read_text())
    if key_src is not None:
        data["sources"][R.LEVEL1] = key_src
    p = tmp_path / "testset.json"
    p.write_text(json.dumps(data, indent=2))
    return p


def built_key(tmp_path, games, homes):
    root = tmp_path / "root"
    files = []
    for g in games:
        for rel in (f"video/{g}.mp4", f"sportvu/{g}_moments.json"):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(hashlib.sha256((g + rel).encode()).digest())
            files.append(rel)
    meta = {g: {"tag": f"lv1t{i}", "video_id": f"vidx{i}", "identity": "confirmed"} for i, g in enumerate(sorted(games))}
    return R.build_level1_key(meta, homes, root, files, "a" * 64), root


def test_the_original_key_stays_at_4_games_and_has_no_level1_source_yet():
    data = R._load()
    assert len(data["sources"][R.BROADCAST_CV]["games"]) == 4
    assert R.LEVEL1 not in data["sources"] and R.LEVEL1 != R.BROADCAST_CV


def test_the_key_builder_seals_games_tags_meta_and_pins(tmp_path):
    src, root = built_key(tmp_path, FAKE_GAMES, FAKE_HOMES)
    ts = temp_testset(tmp_path)
    R.add_level1_key(src, ts)
    data = R._load(ts)
    assert data["sources"][R.LEVEL1]["games"] == sorted(FAKE_GAMES)
    assert R.file_pins(R.LEVEL1, ts) == src["files_sha256"] and len(src["files_sha256"]) == 10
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


def test_the_guard_lifts_only_for_the_keys_own_items_and_only_inside_its_scorer(tmp_path):
    pair = s1_pair_in_one_arena()
    if pair is None:
        pytest.skip("no two S1 games share an arena")
    mine, other = pair
    home = mine.split(".")[-1]
    src, root = built_key(tmp_path, [mine], {"arena": [home]})
    ts, led = temp_testset(tmp_path, src), tmp_path / "ledger.json"
    with pytest.raises(SystemExit):
        R.refuse_cv_test([mine], "test")                                # outside the scorer
    seen = {}

    def scorer(games):
        from tools import p8_frozen as F
        import clock_reader
        R.refuse_cv_test([mine, f"x/{mine}/y", src["tags"][mine], src["video_ids"][mine]], "test")
        for bad in ([other], [f".at.{home}"], [f"{home.lower()}_tag_2015"]):
            with pytest.raises(SystemExit):
                R.refuse_cv_test(bad, "test")
        with pytest.raises(SystemExit):
            R.refuse_cv_test(["ok"], "test", homes=[home])
        before = list(clock_reader.LAYOUTS)
        seen["before"] = before
        with O.sealed_frozen():
            seen["tags"] = set(F.games())
            F.inject_layouts()
            seen["layouts"] = list(clock_reader.LAYOUTS)
        seen["restored"] = F.games.__module__ == "tools.p8_frozen" and before == list(clock_reader.LAYOUTS)
        return {"ok": True}
    R.score_once("guard-test", R.LEVEL1, scorer, testset_path=ts, ledger_path=led, data_root=root)
    assert src["tags"][mine] in seen["tags"] and seen["layouts"] == seen["before"] and seen["restored"]
    with pytest.raises(SystemExit):
        R.refuse_cv_test([mine], "test")                                # lifted no longer
    from tools import p8_frozen as F
    assert src["tags"][mine] not in F.games()
    with pytest.raises(SystemExit):
        with O.sealed_frozen():
            pass


# ── resume_once (E (i)) ─────────────────────────────────────────────────────────────────────────────────────────────
def door_setup(tmp_path):
    src, root = built_key(tmp_path, FAKE_GAMES, FAKE_HOMES)
    return src, root, temp_testset(tmp_path, src), tmp_path / "ledger.json", tmp_path / "work"


def fake_scorer(work, pipe, resume):
    def scorer(games):
        key = R.sealed_active()
        assert key is not None and sorted(games) == key["games"]
        return O.Run(key, pipe, work / "level1", resume=resume, say=lambda s: None).go()
    return scorer


def test_a_crash_leaves_the_entry_started_and_resume_once_finishes_it_without_redoing_stages(tmp_path):
    src, root, ts, led, work = door_setup(tmp_path)
    g3 = sorted(FAKE_GAMES)[2]
    pipe = FakePipe({src["tags"][g3]: {"crash": "rebuild"}})
    with pytest.raises(RuntimeError):
        R.score_once(O.EXPERIMENT, R.LEVEL1, fake_scorer(work, pipe, False), ts, led, root)
    entry = json.loads(led.read_text())[0]
    assert entry["status"] == "started"
    with pytest.raises(SystemExit):                                     # score_once never runs twice
        R.score_once(O.EXPERIMENT, R.LEVEL1, fake_scorer(work, FakePipe(), False), ts, led, root)
    first = list(pipe.calls)
    pipe.calls.clear()
    summary = R.resume_once(O.EXPERIMENT, R.LEVEL1, fake_scorer(work, pipe, True), work / "level1" / "chain.jsonl",
                            ts, led, root)
    entry = json.loads(led.read_text())[0]
    assert entry["status"] == "scored" and entry["resumed"] == 1 and entry["summary"]["outcome"] == D.MET
    l2 = (work / "level1" / "level2_held_back.json").read_bytes()
    assert entry["summary"]["level2_sha256"] == hashlib.sha256(l2).hexdigest()              # G: the hash is in the ledger
    assert "detection" not in json.dumps(entry["summary"]) and "missed" in json.dumps(entry["summary"])
    assert ("seal", None) not in pipe.calls and not [c for c in pipe.calls if c[0] in O.STEPS_T]
    assert [c for c in first if c[0] == "rebuild"] and ("rebuild", src["tags"][g3]) in pipe.calls
    clean, _, _ = run(tmp_path / "clean", key=src)
    assert {k: summary[k] for k in ("outcome", "arenas", "games", "level2_sha256")} == \
        {k: clean[k] for k in ("outcome", "arenas", "games", "level2_sha256")}
    with pytest.raises(SystemExit):                                     # released: never resumed again
        R.resume_once(O.EXPERIMENT, R.LEVEL1, fake_scorer(work, FakePipe(), True), work / "level1" / "chain.jsonl",
                      ts, led, root)


def started(tmp_path, crash_tag_index=0, stage="label"):
    src, root, ts, led, work = door_setup(tmp_path)
    pipe = FakePipe({src["tags"][sorted(FAKE_GAMES)[crash_tag_index]]: {"crash": stage}})
    with pytest.raises(RuntimeError):
        R.score_once(O.EXPERIMENT, R.LEVEL1, fake_scorer(work, pipe, False), ts, led, root)
    return src, root, ts, led, work


def test_resume_once_refuses_without_a_started_entry_or_on_another_source(tmp_path):
    src, root, ts, led, work = door_setup(tmp_path)
    with pytest.raises(SystemExit):
        R.resume_once(O.EXPERIMENT, R.LEVEL1, fake_scorer(work, FakePipe(), True), work / "c.jsonl", ts, led, root)
    with pytest.raises(SystemExit):
        R.resume_once(O.EXPERIMENT, R.BROADCAST_CV, lambda g: {}, work / "c.jsonl", ts, led, root)


def test_resume_once_refuses_a_broken_chain_a_foreign_manifest_a_release_or_changed_pins(tmp_path):
    src, root, ts, led, work = started(tmp_path)
    chain = work / "level1" / "chain.jsonl"
    text = chain.read_text()
    lines = text.splitlines()
    rec = json.loads(lines[1])
    rec["body"]["outcome"]["status"] = "use"                            # an edited checkpoint
    chain.write_text("\n".join([lines[0], json.dumps(rec)] + lines[2:]) + "\n")
    with pytest.raises(SystemExit):
        R.resume_once(O.EXPERIMENT, R.LEVEL1, fake_scorer(work, FakePipe(), True), chain, ts, led, root)
    g0 = json.loads(lines[0])
    g0["prev"] = "genesis:" + "b" * 64
    g0["hash"] = R.chain_hash(g0["prev"], g0["body"])
    chain.write_text(json.dumps(g0) + "\n")
    with pytest.raises(SystemExit):
        R.resume_once(O.EXPERIMENT, R.LEVEL1, fake_scorer(work, FakePipe(), True), chain, ts, led, root)
    chain.write_text(text)
    last = json.loads(lines[-1])["hash"]
    body = {"kind": "released"}
    chain.write_text(text + json.dumps({"prev": last, "body": body, "hash": R.chain_hash(last, body)}) + "\n")
    with pytest.raises(SystemExit):
        R.resume_once(O.EXPERIMENT, R.LEVEL1, fake_scorer(work, FakePipe(), True), chain, ts, led, root)
    chain.write_text(text)
    (root / f"video/{FAKE_GAMES[0]}.mp4").write_bytes(b"changed")
    with pytest.raises(SystemExit):
        R.resume_once(O.EXPERIMENT, R.LEVEL1, fake_scorer(work, FakePipe(), True), chain, ts, led, root)
    assert json.loads(led.read_text())[0]["status"] == "started"


# ── the orchestrator (sections 4 and 6) ─────────────────────────────────────────────────────────────────────────────
PROGRESS = re.compile(r"^\[tools\.p8_level1_orch\] (seal check|stage T: game \d+ of \d+|futility gate: (pass|stop)|"
                      r"builds and check C: game \d+ of \d+|scoring: game \d+ of \d+|decision) \(lock [\d.]+ h\)$")


def test_a_clean_run_meets_level1_prints_progress_only_and_holds_level2_back(tmp_path):
    summary, pipe, lines = run(tmp_path)
    assert summary["outcome"] == D.MET and summary["gate"] == {"passes": True, "arenas": sorted(FAKE_HOMES)}
    assert all(PROGRESS.match(ln) for ln in lines[:-1]) and json.loads(lines[-1])["outcome"] == D.MET
    out = tmp_path / "level1"
    l2 = (out / "level2_held_back.json").read_bytes()
    assert summary["level2_sha256"] == hashlib.sha256(l2).hexdigest()
    held = json.loads(l2)["rows"]
    assert set(held) == set(FAKE_HOMES) and "detection" in held["arena_x"]["pooled"]
    for a, v in summary["arenas"].items():
        assert set(v["printed_level2"]) == {"missed", "matched_share"} and "hidden_level2" not in v
        assert "detection" not in json.dumps(v) and v["selection"]["truth_share"] == pytest.approx(0.5)
    recs = R.read_chain(out / "chain.jsonl")
    assert recs[-1]["body"]["kind"] == "released" and recs[-1]["hash"] == summary["chain_head"]
    stages = [(r["body"].get("stage"), r["body"].get("game")) for r in recs[1:-1]]
    assert stages[0] == ("seal", None) and len([s for s in stages if s[0] == "T"]) == 5
    assert summary["layouts"]["tried_in_order"] == list(L.LAYOUTS12)


def test_the_futility_gate_stops_with_fewer_than_2_arenas_and_no_build_runs(tmp_path):
    key = make_key()
    plan = {key["tags"][g]: {"stop": "sync"} for g in FAKE_GAMES if not g.endswith("QXA")}
    summary, pipe, lines = run(tmp_path, plan)
    assert summary["gate"] == {"passes": False, "arenas": ["arena_x"]} and summary["outcome"] == D.NOT_SHOWN
    assert not [c for c in pipe.calls if c[0] in O.STEPS_B + ("score",)]
    assert all(v["verdict"] == "not measured" for v in summary["arenas"].values())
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
    plan = {key["tags"]["11.05.2015.QAE.at.QZB"]: {"err": 3.0}}

    class Many(FakePipe):
        def score(self, tag):
            self._step("score", tag)
            if tag == key["tags"]["11.05.2015.QAE.at.QZB"]:
                return [win(3.0)] * 2, [extra()] * 2
            return [win(1.0)] * 20, [extra()] * 20
    summary, _, _ = run(tmp_path, pipe=Many(plan), key=key)
    z = summary["arenas"]["arena_z"]
    assert z["verdict"] == "pass" and z["mixed"] is True


def test_the_stage_cap_stops_a_game_as_not_measured(tmp_path):
    key = make_key()
    slow = key["tags"][sorted(FAKE_GAMES)[0]]
    t = {"now": 0.0}

    class Slow(FakePipe):
        def label(self, tag):
            self._step("label", tag)
            if tag == slow:
                t["now"] += O.T_CAP_S + 1
            return {}
    summary, pipe, _ = run(tmp_path, pipe=Slow(), clock=lambda: t["now"], key=key)
    assert summary["games"][slow]["status"] == "unused" and summary["games"][slow]["reason"].startswith("cap")
    assert ("fit", slow) not in pipe.calls


def test_a_fresh_run_refuses_an_existing_chain_and_a_failed_seal_check_is_never_checkpointed(tmp_path):
    with pytest.raises(SystemExit):
        run(tmp_path, pipe=FakePipe(seal_ok=False))
    recs = R.read_chain(tmp_path / "level1" / "chain.jsonl")
    assert [r["body"]["kind"] for r in recs] == ["genesis"]
    with pytest.raises(SystemExit):
        run(tmp_path)                                                   # a fresh run meets the chain
    summary, pipe, _ = run(tmp_path, resume=True)                       # fixed and resumed
    assert summary["outcome"] == D.MET and ("seal", None) in pipe.calls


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


# ── the manifest (section 7) ────────────────────────────────────────────────────────────────────────────────────────
def test_the_manifest_sections_are_comparable_and_hold_nothing_private():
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
    assert not find_private(json.dumps(now)) and str(Path.home()) not in json.dumps(now)
    assert M.LEDGER_REL == str(R.LEDGER_FILE.relative_to(REPO))


def test_the_command_line_refuses_a_chain_before_score_once_and_never_writes_the_committed_test_set(tmp_path):
    src, root, ts, led, work = door_setup(tmp_path)
    (work / "level1").mkdir(parents=True)
    (work / "level1" / "chain.jsonl").write_text("x\n")
    with pytest.raises(SystemExit):
        O.main(["run", "--testset", str(ts), "--ledger", str(led), "--data-root", str(root), "--work", str(work)])
    assert not led.exists()
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"games_meta": {}, "arena_homes": {}, "root": str(root), "files": [],
                                "manifest_sha256": "a" * 64}))
    before = R.TESTSET_FILE.read_bytes()
    for target in (None, str(R.TESTSET_FILE)):
        with pytest.raises(SystemExit):
            O.main(["key", "--spec", str(spec)] + (["--testset", target] if target else []))
    assert R.TESTSET_FILE.read_bytes() == before


def test_progress_only_sends_everything_but_the_say_lines_to_the_log(tmp_path, capfd):
    import os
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


def test_the_committed_test_set_is_written_only_at_sealing(tmp_path):
    src, _ = built_key(tmp_path, FAKE_GAMES, FAKE_HOMES)
    before = R.TESTSET_FILE.read_bytes()
    with pytest.raises(SystemExit, match="sealing"):
        R.add_level1_key(src, R.TESTSET_FILE)
    assert R.TESTSET_FILE.read_bytes() == before


LEVEL1_ROOT_CALLERS = ("tools/p8_level1_orch.py", "tools/p8_level1_manifest.py")


def test_the_sealed_root_is_named_only_by_the_door_and_reached_only_by_the_orchestrator_and_the_manifest():
    """level1_root() is the Level 1 key's data root, defined in the door (tools/research_testset.py). The orchestrator
    calls it only in main, to hand it to score_once or resume_once as data_root; the manifest only in main, at
    sealing. No other tool calls it, and neither calls scoring_data_root or names the committed test set."""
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
