"""tools/p8_level1_identity.py (P8_level1_identity.md): the narrow guard, the candidates, uniqueness, admission."""

import inspect
import json

import pytest

from tools import p8_level1_identity as L
from tools import research_testset as R

HOU = "01.15.2016.CLE.at." + "HOU"


def s1():
    src = json.loads(R.TESTSET_FILE.read_text())["sources"][R.BROADCAST_CV]
    return list(src["games"]), list(src["video_ids"].values())


def test_refuse_spent_dev_hou_and_s1_videos():
    games, vids = s1()
    for item in ("12.16.2015.PHX.at.GSW", "f8lAcHg6kk0",               # spent held-out game and its video
                 "01.04.2016.CHA.at.GSW", "hoPgMa02zB4",               # a development game and its video
                 HOU, "XDdGwBq0KB8",                                   # hou_cle_2016, reserved
                 *vids):                                               # S1's videos
        with pytest.raises(SystemExit):
            L.refuse([item])
    L.refuse(["01.01.2016.CHA.at.TOR", "someVideoId1"])


def test_s1_games_by_research_testset_not_by_name():
    games, vids = s1()
    assert all(L.is_s1_game(g) for g in games) and all(L.is_s1_video(v) for v in vids)
    assert not L.is_s1_game("01.01.2016.CHA.at.TOR") and not L.is_s1_video("someVideoId1")
    assert all(not L.admits(g) for g in games)
    assert L.admits("01.01.2016.CHA.at.TOR") and L.admits("11.20.2015.UTA.at.LAC")
    assert not L.admits("01.04.2016.CHA.at.GSW") and not L.admits(HOU)


def test_candidates_from_parts_with_a_fixed_key():
    games, vids = s1()
    parts = [
        {"game": games[0], "class": "d85_test", "away": "X", "home": games[0][-3:],
         "sources": {"youtube": {"candidate_ids": [{"id": "underS1game", "length": "full"}]}}},
        {"game": "01.01.2016.CHA.at.TOR", "class": "d85_test", "away": "CHA", "home": "TOR",
         "sources": {"youtube": {"candidate_ids": [{"id": "goodVid0001", "length": "full"},
                                                   {"id": "condVid0001", "length": "condensed"},
                                                   {"id": vids[0], "length": "full"},
                                                   {"id": "hoPgMa02zB4", "length": "full"}]}}},
        {"game": "01.20.2016.CHA.at.TOR", "class": "d85_test", "away": "CHA", "home": "TOR",
         "sources": {"youtube": {"candidate_ids": [{"id": "goodVid0001", "length": "full"}]}}},
        {"game": "01.02.2016.CHA.at.BOS", "class": "training", "away": "CHA", "home": "BOS",
         "sources": {"youtube": {"candidate_ids": [{"id": "trainVid001", "length": "full"}]}}},
    ]
    c = L.candidates(parts)
    assert list(c["videos"]) == ["goodVid0001"]
    v = c["videos"]["goodVid0001"]
    assert v["listed_under"] == ["01.01.2016.CHA.at.TOR", "01.20.2016.CHA.at.TOR"] and v["key"] == [1, 0, 0]
    assert c["left_out"] == {"s1_video": 1, "refused": 1, "condensed": 1, "s1_or_non_arena_game": 1}


def test_meetings_leave_out_spent_broken_and_s1_and_need_two_teams():
    games, _ = s1()
    g0 = games[0]
    away, home = g0.split(".")[3], g0.split(".")[-1]
    contract = {g0: {"status": "ok", "away": away, "home": home},                       # S1: never read here
                f"02.01.2016.{home}.at.{away}": {"status": "ok", "away": home, "home": away},   # a training game
                f"03.01.2016.{away}.at.{home}": {"status": "broken", "away": away, "home": home},
                "12.16.2015.PHX.at.GSW": {"status": "ok", "away": "PHX", "home": "GSW"}}
    assert L.meetings(sorted([away, home]), contract) == [f"02.01.2016.{home}.at.{away}"]
    assert L.meetings(["GSW", "PHX"], contract) == []                                   # spent: never a candidate
    for bad in (["CHA"], ["CHA", "MIA", "TOR"]):
        with pytest.raises(SystemExit):
            L.meetings(bad, contract)


def test_a_video_listed_under_two_matchups_has_three_teams():
    parts = [{"game": "01.01.2016.CHA.at.TOR", "class": "d85_test", "away": "CHA", "home": "TOR",
              "sources": {"youtube": {"candidate_ids": [{"id": "sharedVid01", "length": "full"}]}}},
             {"game": "01.05.2016.ORL.at.MIA", "class": "d85_test", "away": "ORL", "home": "MIA",
              "sources": {"youtube": {"candidate_ids": [{"id": "sharedVid01", "length": "full"}]}}}]
    v = L.candidates(parts)["videos"]["sharedVid01"]
    assert len(v["teams"]) == 4                                         # cmd_list gives it "teams_ambiguous"
    src = inspect.getsource(L.cmd_list)
    assert '"teams_ambiguous"' in src and 'len(e["teams"]) != 2' in src


def test_is_s1_video_is_exact():
    _, vids = s1()
    assert all(L.is_s1_video(v) for v in vids)
    for other in ("mia_abcdefg", "tor_1234567", "lal-abcdefg", "LAC_xyzxyzx", "someVideoId1"):
        assert not L.is_s1_video(other), other
    L.refuse(["mia_abcdefg"])                                           # not dropped as S1


def test_format_verdict():
    assert L.format_verdict({"duration": 2400, "height": 720, "vcodec": "avc1.64001f"}) == "ok"
    assert L.format_verdict({"duration": 2399, "height": 720, "vcodec": "avc1"}) == "short"
    assert L.format_verdict({"duration": 7000, "height": 480, "vcodec": "avc1"}) == "low_res"
    assert L.format_verdict({"duration": 7000, "height": 720, "vcodec": "vp9"}) == "not_avc1"
    assert L.format_verdict({"error": "x"}) == "probe_error"


def test_decide_admits_only_a_non_s1_d85_arena_match():
    games, _ = s1()
    assert L.decide({"status": "confirmed", "game": games[0]}) == "confirmed_s1_not_admitted"
    assert L.decide({"status": "confirmed", "game": "02.01.2016.MIA.at.CHA"}) == "confirmed_other_not_admitted"
    assert L.decide({"status": "confirmed", "game": "01.01.2016.CHA.at.TOR"}) == "confirmed_admissible"
    assert L.decide({"status": "ambiguous", "game": None}) == "ambiguous"


def test_admit_order_caps_each_arena_at_three_with_the_listing_key():
    admissible = [("01.05.2016.ORL.at.MIA", "a", [5, 0, 0]), ("11.01.2015.X.at.MIA", "b", [3, 0, 0]),
                  ("01.01.2016.CHA.at.TOR", "c", [9, 0, 1]), ("01.20.2016.CHA.at.TOR", "d", [2, 0, 0]),
                  ("02.01.2016.DEN.at.TOR", "e", [1, 0, 0]), ("01.01.2016.CHA.at.TOR", "f", [9, 0, 0]),
                  ("12.01.2015.UTA.at.LAC", "g", [4, 0, 0])]
    assert L.admit_order(admissible) == [("11.01.2015.X.at.MIA", "b"), ("12.01.2015.UTA.at.LAC", "g"),
                                         ("01.01.2016.CHA.at.TOR", "f"), ("01.20.2016.CHA.at.TOR", "d")]


def test_check_video_refuses_before_any_download(tmp_path):
    _, vids = s1()
    for bad in (vids[0], "hoPgMa02zB4", "XDdGwBq0KB8"):
        with pytest.raises(SystemExit):
            L.check_video({"video": bad, "source": "youtube", "key": [0, 0, 0], "listed_under": [],
                           "meetings": [], "duration": 7000.0}, tmp_path)
    assert not any(tmp_path.iterdir())


def test_out_root_stays_outside_the_p8_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("V3_P8_ROOT", str(tmp_path / "work"))
    monkeypatch.setenv("V3_P8_L1ID_ROOT", str(tmp_path / "work" / "inside"))
    with pytest.raises(SystemExit):
        L.out_root()
    monkeypatch.setenv("V3_P8_L1ID_ROOT", str(tmp_path / "sibling"))
    assert L.out_root() == (tmp_path / "sibling").resolve()


def test_no_door_no_test_root_name_and_no_position_truth_or_score():
    src = inspect.getsource(L)
    for word in ("cv_test_videos", "cv_test_dir", "cv_test_video(", "_p8-cvtest", "V3_P8_TEST_ROOT", "_load",
                 "_test_games", "score_window", "truth_rows", "_moments.json", "p8_scorecard", "H_truth",
                 "I.check(", "I.batch(", "I.work_dir"):
        assert word not in src, word
    from sportvu.manifest import MIN_BROADCAST_S
    assert L.CAP_PER_ARENA == 3 and L.FULL_MIN_S == MIN_BROADCAST_S == 2400


def test_resume_reuses_only_whole_matching_records(tmp_path):
    row = {"video": "goodVid0001", "source": "youtube", "key": [1, 0, 0], "listed_under": ["01.01.2016.CHA.at.TOR"]}
    good = {"video": "goodVid0001", "key": [1, 0, 0], "listed_under": ["01.01.2016.CHA.at.TOR"], "rule": L.RULE,
            "moments": [{}, {}, {}], "status": "rejected", "game": None, "decision": "rejected"}
    d = tmp_path / "youtube_goodVid0001"
    d.mkdir()
    (d / "identity.json").write_text(json.dumps(good))
    assert L.load_finished(row, tmp_path) == good
    for bad in ({**good, "key": [2, 0, 0]}, {**good, "listed_under": []}, {**good, "rule": "old"},
                {**good, "video": "otherVid001"}, {**good, "moments": [{}, {}]}, {k: v for k, v in good.items()
                                                                                   if k != "decision"},
                {**good, "decision": "confirmed_admissible"}):
        (d / "identity.json").write_text(json.dumps(bad))
        assert L.load_finished(row, tmp_path) is None
    (d / "identity.json").write_text("{partial")
    assert L.load_finished(row, tmp_path) is None
    assert L.RESUME_CAP_S == 120 * 60


def test_guard_fix_refuses_development_reuploads(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        L.refuse(["5ehjglPdY2g"])                                       # the gsw_bkn_2015 re-upload
    d = tmp_path / "work" / "identity" / "youtube_reuplVid01"
    d.mkdir(parents=True)
    (d / "identity.json").write_text(json.dumps({"video_id": "reuplVid01x", "status": "confirmed"}))
    (tmp_path / "work" / "identity" / "youtube_rejVid00001").mkdir()
    (tmp_path / "work" / "identity" / "youtube_rejVid00001" / "identity.json").write_text(
        json.dumps({"video_id": "rejVid00001", "status": "rejected"}))
    monkeypatch.setenv("V3_P8_ROOT", str(tmp_path / "work"))
    assert L.track_a_confirmed_videos() == {"reuplVid01x"}
    with pytest.raises(SystemExit):
        L.refuse(["reuplVid01x"])                                       # a Track A confirmed upload
    L.refuse(["rejVid00001"])                                           # a rejected one is not a development upload


def test_rejection_reasons_only_describe():
    def rec(*games, frames=8):
        return {"moments": [{"games": list(g), "frames": frames} for g in games]}
    assert L.rejection_reason(rec([], [], [], frames=0)) == "no_frames_read"
    assert L.rejection_reason(rec([], [], [])) == "frames_but_no_meeting_hit"
    assert L.rejection_reason(rec(["A"], [], ["A"])) == "one_meeting_hit_at_only_1_or_2_moments"
    assert L.rejection_reason(rec(["A"], ["B"], [])) == "different_meetings_at_different_moments"


def test_compile_record_excludes_the_reupload_and_needs_every_file(tmp_path):
    rows, files = [], {}
    for i, (vid, dec, game) in enumerate((("goodVid0001", "confirmed_admissible", "01.01.2016.CHA.at.TOR"),
                                          ("rejVid00001", "rejected", None))):
        row = {"video": vid, "source": "youtube", "key": [i, 0, 0], "listed_under": ["01.01.2016.CHA.at.TOR"]}
        rec = {"video": vid, "key": [i, 0, 0], "listed_under": row["listed_under"], "rule": L.RULE,
               "moments": [{"games": [], "frames": 8}] * 3, "status": "confirmed" if game else "rejected",
               "game": game, "decision": dec}
        d = tmp_path / f"youtube_{vid}"
        d.mkdir()
        (d / "identity.json").write_text(json.dumps(rec))
        rows.append(row)
    rows.append({"video": "5ehjglPdY2g", "source": "youtube", "key": [9, 0, 0], "listed_under": ["x.at.LAL"]})
    out = L.compile_record(rows, tmp_path)
    assert out["per_video"]["5ehjglPdY2g"] == L.GUARD_FIX_NOTE
    assert out["admitted"] == [("01.01.2016.CHA.at.TOR", "goodVid0001")]
    assert out["rejection_reasons_read_only"] == {"frames_but_no_meeting_hit": 1}
    rows.append({"video": "missing0001", "source": "youtube", "key": [10, 0, 0], "listed_under": []})
    with pytest.raises(SystemExit):
        L.compile_record(rows, tmp_path)


def test_compile_as_run_keeps_the_checked_reupload():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        row = {"video": "5ehjglPdY2g", "source": "youtube", "key": [9, 0, 0], "listed_under": ["x.at.LAL"]}
        rec = {"video": "5ehjglPdY2g", "key": [9, 0, 0], "listed_under": ["x.at.LAL"], "rule": L.RULE,
               "moments": [{"games": [], "frames": 8}] * 3, "status": "rejected", "game": None, "decision": "rejected"}
        (folder / "youtube_5ehjglPdY2g").mkdir()
        (folder / "youtube_5ehjglPdY2g" / "identity.json").write_text(json.dumps(rec))
        out = L.compile_record([row], folder, exclude_refused=False)
        assert out["per_video"] == {"5ehjglPdY2g": "rejected"}
        assert out["rejection_reasons_read_only"] == {"frames_but_no_meeting_hit": 1}
        assert L.compile_record([row], folder)["per_video"] == {"5ehjglPdY2g": L.GUARD_FIX_NOTE}


def test_meetings_leave_out_the_reserved_game():
    contract = {HOU: {"status": "ok", "away": "CLE", "home": "HOU"},
                "02.01.2016.HOU.at.CLE": {"status": "ok", "away": "HOU", "home": "CLE"}}
    from analytics.eval import is_heldout_game
    assert L.is_reserved(HOU) and not L.is_reserved("02.01.2016.HOU.at.CLE")
    assert not is_heldout_game(HOU)                                     # so only is_reserved keeps it out
    assert L.meetings(["CLE", "HOU"], contract) == []                    # HOU at CLE is a spent-arena game too


def test_the_committed_lists_meetings_hold_no_reserved_game():
    from pathlib import Path
    lst = json.loads((Path(__file__).resolve().parents[1] / "reports" / "research" / L.LIST_FILE).read_text())
    assert lst["rows"] and not any(L.is_reserved(g) for r in lst["rows"] for g in r["meetings"])
