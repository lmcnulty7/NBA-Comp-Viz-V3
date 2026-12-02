"""tools/p8_level1_identity.py (P8_level1_identity.md): the narrow guard, the candidates and the admission order."""

import inspect

import pytest

from tools import p8_level1_identity as L

HOU = "01.15.2016.CLE.at." + "HOU"


def test_refuse_spent_dev_hou_and_s1():
    for item in ("12.16.2015.PHX.at.GSW", "f8lAcHg6kk0",               # spent held-out game and its video
                 "01.04.2016.CHA.at.GSW", "hoPgMa02zB4",               # a development game and its video
                 HOU, "XDdGwBq0KB8",                                   # hou_cle_2016, reserved
                 "12.25.2015.NOP.at.MIA", L.s1_video_ids()[0]):        # S1
        with pytest.raises(SystemExit):
            L.refuse([item])
    L.refuse(["01.01.2016.CHA.at.TOR", "someVideoId1"])                # a D85-arena candidate passes


def test_admits_only_d85_arenas_not_s1():
    assert L.admits("01.01.2016.CHA.at.TOR") and L.admits("11.20.2015.UTA.at.LAC") and L.admits("01.05.2016.ORL.at.MIA")
    assert not L.admits("01.04.2016.CHA.at.GSW") and not L.admits(HOU) and not L.admits("12.09.2015.SAS.at.TOR")


def test_candidates_from_parts():
    s1v = L.s1_video_ids()[0]
    parts = [
        {"game": "01.01.2016.CHA.at.TOR", "class": "d85_test", "away": "CHA", "home": "TOR",
         "sources": {"youtube": {"candidate_ids": [{"id": "goodVid0001", "length": "full"},
                                                   {"id": "condVid0001", "length": "condensed"},
                                                   {"id": s1v, "length": "full"},
                                                   {"id": "hoPgMa02zB4", "length": "full"}]}}},
        {"game": "01.20.2016.CHA.at.TOR", "class": "d85_test", "away": "CHA", "home": "TOR",
         "sources": {"youtube": {"candidate_ids": [{"id": "goodVid0001", "length": "full"}]}}},
        {"game": "01.02.2016.CHA.at.BOS", "class": "training", "away": "CHA", "home": "BOS",
         "sources": {"youtube": {"candidate_ids": [{"id": "trainVid001", "length": "full"}]}}},
    ]
    c = L.candidates(parts)
    assert list(c["videos"]) == ["goodVid0001"]
    assert c["videos"]["goodVid0001"]["listed_under"] == ["01.01.2016.CHA.at.TOR", "01.20.2016.CHA.at.TOR"]
    assert c["left_out"] == {"s1_video": 1, "refused": 1, "condensed": 1, "not_admitted_game": 0}


def test_candidate_games_and_format():
    contract = {"01.01.2016.CHA.at.TOR": {"status": "ok", "away": "CHA", "home": "TOR"},
                "03.01.2016.TOR.at.CHA": {"status": "ok", "away": "TOR", "home": "CHA"},
                "02.01.2016.CHA.at.TOR": {"status": "broken", "away": "CHA", "home": "TOR"}}
    assert L.candidate_games(["CHA", "TOR"], contract) == ["01.01.2016.CHA.at.TOR"]
    assert L.format_ok({"height": 720, "vcodec": "avc1.64001f"})
    assert not L.format_ok({"height": 480, "vcodec": "avc1"}) and not L.format_ok({"height": 720, "vcodec": "vp9"})
    assert not L.format_ok({"error": "x"})


def test_admit_order_caps_each_arena_at_three():
    confirmed = [("01.05.2016.ORL.at.MIA", "a"), ("11.01.2015.X.at.MIA", "b"), ("01.01.2016.CHA.at.TOR", "c"),
                 ("01.20.2016.CHA.at.TOR", "d"), ("02.01.2016.DEN.at.TOR", "e"), ("01.01.2016.CHA.at.TOR", "f"),
                 ("12.01.2015.UTA.at.LAC", "g")]
    out = L.admit_order(confirmed)
    assert out == [("11.01.2015.X.at.MIA", "b"), ("12.01.2015.UTA.at.LAC", "g"), ("01.01.2016.CHA.at.TOR", "c"),
                   ("01.20.2016.CHA.at.TOR", "d")]                       # MIA +1, TOR +2, Staples +1; c kept over f


def test_check_video_refuses_before_any_download(tmp_path):
    with pytest.raises(SystemExit):
        L.check_video("youtube", "hoPgMa02zB4", 7000.0, ["01.01.2016.CHA.at.TOR"], tmp_path)
    with pytest.raises(SystemExit):
        L.check_video("youtube", "goodVid0001", 7000.0, ["01.04.2016.CHA.at.GSW"], tmp_path)
    assert not any(tmp_path.iterdir())


def test_reads_no_position_truth_or_score():
    src = inspect.getsource(L)
    for word in ("score_window", "truth_rows", "_moments.json", "p8_scorecard", "H_truth", "sportvu.truth"):
        assert word not in src
    assert L.CAP_PER_ARENA == 3 and L.S1_PER_ARENA == {"MIA": 2, "TOR": 1, "Staples": 1}
