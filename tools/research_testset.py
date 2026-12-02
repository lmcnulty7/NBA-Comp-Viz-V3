"""tools/research_testset.py: the D71 test set of the post-V3 experiments, and the only door to it.

    python3 -m tools.research_testset verify                   recompute every hash of the committed file
    python3 -m tools.research_testset ledger                   print the scoring ledger
    python3 -m tools.research_testset fix-pbp --root DIR       fix the 2025-26 season (once; tools.research_pbp2526)

The committed file reports/research/testset.json lists, per source, the test games and the sha256 of the sorted list.
It was fixed before any experiment result existed (PLAN.md D71, D77): the 10 2015-16 games the frozen models never
read, and 10 Liga ACB 2025-26 games as an out-of-distribution check. The 17 held-out games of sportvu/splits.json are
spent and are never in it. A third source (PLAN.md D85 (1)) is the broadcast CV test set of P8: 4 games in 3 whole
arenas, with their video ids, their SportVU archive blob pins and the home teams of those arenas, all hashed. No P8
development game may be one of its games, use one of its videos or be played in one of its arenas (refuse_cv_test).
The play-by-play lanes (winprob, lineups) score on the 2025-26 NBA season (source PBP, basketball-reference game codes
YYYYMMDD0HOME), fixed by fix_pbp from the files tools.research_pbp2526 converted, with the sha256 of each file, before
any play-by-play experiment ran (D78, D79, D83, D84). Their development seasons are 2020-21 to 2023-24
(PBP_DEV_SEASONS); 2024-25 was their held-out season and is spent.

Rules, enforced here and by tests/test_research_testset.py:
- Experiment code gets its development games from dev_games() and runs refuse_test() on every game id it fits,
  tunes or validates on. It never opens the committed file and never names a test game.
- Test games are read in exactly one place: score_once(experiment, source, scorer). It refuses an experiment that
  already has a ledger entry, so each experiment is scored on the test set once. The ledger
  (reports/research/scoring_ledger.json) is committed with the experiment's report.
- The converted files of a source with file pins (files_sha256) are hashed by score_once against the pins before
  its scorer runs, and are reached only through scoring_data_root(source), which works only inside that scorer.
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTSET_FILE = REPO_ROOT / "reports" / "research" / "testset.json"
LEDGER_FILE = REPO_ROOT / "reports" / "research" / "scoring_ledger.json"

TRACKING = "sportvu_2015_16_untouched"
OOD = "skillcorner_acb_2025_26"
BROADCAST_CV = "broadcast_cv_2015_16"
# The optional keyed lists of a source and the hash that seals each one (a sorted "key value" line per entry).
SEALED_MAPS = {"archive_git_blob_sha1": "pins_sha256", "video_ids": "video_pins_sha256",
               "arena_homes": "arena_homes_sha256", "files_sha256": "pins_sha256"}
# Keys a source must carry (a missing key is an edit of the test set, not an empty list).
REQUIRED_KEYS = {BROADCAST_CV: ("video_ids", "video_pins_sha256", "arena_homes", "arena_homes_sha256",
                                "archive_git_blob_sha1", "pins_sha256")}
PBP = "pbp_2025_26"
PBP_TEST_SEASON = "2025-26"
PBP_DEV_SEASONS = ("2020-21", "2021-22", "2022-23", "2023-24")      # D79
PBP_SPENT_SEASONS = ("2024-25",)                                    # scored once at the freeze (D79, rule 4)
PBP_FILES = ("collect/stints/playbyplay/2025-26.parquet", "collect/stints/starters/2025-26.parquet",
             "collect/bref_schedule/games/2025-26.parquet")
PBP_ROOT_ENV = "V3_RESEARCH_PBP"
DEFAULT_PBP_ROOT = Path.home() / "Developer" / "nba-v3-worktrees" / "_research-data" / PBP
REQUIRED_KEYS[PBP] = ("files_sha256", "pins_sha256")
# The Level 1 sealed key (PLAN.md D229, docs/research/P8_level1_seal.md section 7): its games, videos, arenas, tags,
# pinned files and the signed manifest's sha256. Its files are hashed by score_once under level1_root().
LEVEL1 = "broadcast_cv_2015_16_level1"
REQUIRED_KEYS[LEVEL1] = ("files_sha256", "pins_sha256", "video_ids", "video_pins_sha256", "arena_homes",
                         "arena_homes_sha256", "tags", "games_meta", "manifest_sha256", "min_arenas", "key_sha256")
LEVEL1_ROOT_ENV = "V3_P8_TEST_ROOT"
# the tracked files the sealing (the key) and score_once (the ledger) change: the Level 1 manifest leaves them out of its
# pin of every tracked file (tools.p8_level1_manifest.CODE_ALLOW), without opening them
LEVEL1_CHANGING = (str(TESTSET_FILE.relative_to(REPO_ROOT)), str(LEDGER_FILE.relative_to(REPO_ROOT)))
LEVEL1_TAG = re.compile(r"^lv1t\d{1,2}$")          # neutral tags: no game, video, arena or home code in them
# identity of a Level 1 game (X2, Lucien's ruling): an identity-pass record (the admitted game), D85's selection (S1's
# four games: stage T runs the frozen identity rule under X2 (a), or the selection stands under X2 (b)), or set by hand
# for the rehearsal's development video (said so in its record)
LEVEL1_IDENTITY = ("record", "d85_selection", "by_hand_rehearsal")
BREF_CODE = re.compile(r"^(\d{4})(\d{2})(\d{2})0([A-Z]{3})$")
# First and last game date (any season type) of each season, as basketball-reference dates them. 2015-16 and 2020-21
# to 2024-25 equal the frozen schedule tables of DATA_ROOT (collect/bref_schedule/games), 2025-26 the table of
# tools.research_pbp2526; tests/test_research_testset.py checks every table it finds against this one. 2016-17 to
# 2019-20 have no schedule table; their dates are the league calendar (2019-20 ends with the bubble playoffs).
PBP_SEASON_DATES = {
    "2015-16": ("2015-10-27", "2016-06-19"), "2016-17": ("2016-10-25", "2017-06-12"),
    "2017-18": ("2017-10-17", "2018-06-08"), "2018-19": ("2018-10-16", "2019-06-13"),
    "2019-20": ("2019-10-22", "2020-10-11"), "2020-21": ("2020-12-22", "2021-07-20"),
    "2021-22": ("2021-10-19", "2022-06-16"), "2022-23": ("2022-10-18", "2023-06-12"),
    "2023-24": ("2023-10-24", "2024-06-17"), "2024-25": ("2024-10-22", "2025-06-22"),
    "2025-26": ("2025-10-21", "2026-06-13"),
}
_SCORING = None          # (experiment, source, verified data root or None) while score_once runs a scorer
_SEALED = None           # the Level 1 key while score_once or resume_once runs a scorer of that source
_LIFT = False            # True only when that scorer runs on the committed test set and ledger (the guard lift)
_LEDGER_P = None         # the ledger path of that scorer (record_checkpoint, record_release)


def list_hash(games) -> str:
    return hashlib.sha256("\n".join(sorted(games)).encode()).hexdigest()


def is_spent(game_id) -> bool:
    """True for a game the frozen V3 split holds out (spent; never a test or development game here). The frozen
    check analytics.eval.is_heldout_game decides, so the arena rule (every game at CLE) is included."""
    from analytics.eval import is_heldout_game
    return bool(is_heldout_game(game_id))


def map_hash(mapping: dict) -> str:
    """The sha256 of a keyed list: one sorted "key value" line per entry, a list value giving one line per item."""
    return list_hash(f"{k} {v}" for k, vs in mapping.items() for v in (vs if isinstance(vs, list) else [vs]))


def _load(path=None) -> dict:
    data = json.loads(Path(path or TESTSET_FILE).read_text())
    for name, src in data["sources"].items():
        if list_hash(src["games"]) != src["sha256"]:
            raise SystemExit(f"{name}: the committed test games do not match their sha256; the test set was edited")
        missing = [k for k in REQUIRED_KEYS.get(name, ()) if not src.get(k)]
        if missing:
            raise SystemExit(f"{name}: the committed test set lacks {missing}; the test set was edited")
        for key, seal in SEALED_MAPS.items():
            if key in src and (not src.get(seal) or map_hash(src[key]) != src[seal]):
                raise SystemExit(f"{name}: {key} does not match {seal}; the test set was edited")
        if name == LEVEL1:
            committed = Path(path or TESTSET_FILE).resolve() == Path(TESTSET_FILE).resolve()
            bad = level1_problem(src, data["sources"].get(BROADCAST_CV), committed)
            if bad:
                raise SystemExit(f"{name}: {bad}; the test set was edited")
    return data


def level1_seal_hash(src: dict) -> str:
    """The sha256 of the Level 1 key's tags, games_meta, manifest_sha256 and min_arenas (canonical JSON)."""
    body = {k: src.get(k) for k in ("tags", "games_meta", "manifest_sha256", "min_arenas")}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


LEVEL1_CONTRACT = "contract"     # the sealed root's stand-in for DATA_ROOT: copies of the contract files the run reads
LEVEL1_CONTRACT_MANIFEST = f"{LEVEL1_CONTRACT}/sportvu_contract/manifest.json"


def level1_files(game: str) -> tuple:
    """The files a Level 1 key must pin for each game, relative to its data root: the video, the SportVU archive (its
    git blob is rechecked at the seal check), the moments parsed from it, and the game's play-by-play copied from the
    contract at sealing (the run never reads DATA_ROOT). The contract manifest (LEVEL1_CONTRACT_MANIFEST) and every
    identity candidate's play-by-play are pinned too (level1_problem, the seal check)."""
    return (f"video/{game}.mp4", f"sportvu/{game}.7z", f"sportvu/{game}_moments.json",
            f"{LEVEL1_CONTRACT}/sportvu_contract/{game}_pbp.parquet")


LEVEL1_MIN_ARENAS = 2       # the futility gate of the sealed key (D227 (2)); 1 only for the rehearsal's one-game key


def level1_problem(src: dict, cv_src: dict | None = None, committed: bool = False):
    """Why a Level 1 key is not whole, or None: its games, video ids and tags name the same games, games_meta is keyed
    by the tags; every tag matches LEVEL1_TAG and is neutral (no CV test hit for the tag or a window clip named after
    it, so the build child's guard passes without the lift); every game sits in one of its arenas, has an identity of
    LEVEL1_IDENTITY, no "layout" field, and its files pinned (level1_files); min_arenas (the futility gate) is
    LEVEL1_MIN_ARENAS, or 1 for a key whose every game's identity is set by hand for the rehearsal, and always
    LEVEL1_MIN_ARENAS in the committed test set; key_sha256 seals tags, games_meta, the manifest and min_arenas."""
    games = sorted(src.get("games") or [])
    tags = src.get("tags") or {}
    if sorted(src.get("video_ids") or {}) != games or sorted(tags) != games:
        return "games, video_ids and tags differ"
    if sorted(src.get("games_meta") or {}) != sorted(tags.values()) or len(set(tags.values())) != len(games):
        return "games_meta is not keyed by the tags"
    for t in tags.values():
        if not LEVEL1_TAG.match(str(t)):
            return f"a tag does not match {LEVEL1_TAG.pattern}"
        if cv_src is not None and _hits(cv_src, [t, f"x/{t}_s00_w00.mp4"]):
            return "a tag is not neutral (the CV guard flags it)"
    meta = src.get("games_meta") or {}
    for t, m in meta.items():
        if "layout" in m:
            return "games_meta carries a layout"
        if m.get("identity") not in LEVEL1_IDENTITY:
            return f"a game's identity is not one of {LEVEL1_IDENTITY}"
        if m.get("identity") == "record" and not m.get("identity_record_sha256"):
            return "an identity record is named without its sha256"
    if committed:                      # D230 X2 (a): S1's games by the frozen rule, the admitted game by its record
        s1 = set((cv_src or {}).get("games") or [])
        for t, m in meta.items():
            want = "d85_selection" if m.get("sportvu") in s1 else "record"
            if m.get("identity") != want:
                return "the committed key's identities must be d85_selection for S1's games and record otherwise"
    rehearsal = bool(meta) and all(m.get("identity") == "by_hand_rehearsal" for m in meta.values())
    if src.get("min_arenas") not in ((LEVEL1_MIN_ARENAS, 1) if rehearsal and not committed else (LEVEL1_MIN_ARENAS,)):
        return f"min_arenas must be {LEVEL1_MIN_ARENAS}" + ("" if committed else " (1 only for a rehearsal key)")
    pins = src.get("files_sha256") or {}
    if any(f not in pins for g in games for f in level1_files(g)) or LEVEL1_CONTRACT_MANIFEST not in pins:
        return "files_sha256 does not cover every game's video, archive, moments and play-by-play, and the contract"
    homes = {h for hs in (src.get("arena_homes") or {}).values() for h in hs}
    if any(_home_of(g) not in homes for g in games):
        return "a game lies outside the key's arenas"
    if level1_seal_hash(src) != src.get("key_sha256"):
        return "tags, games_meta or manifest_sha256 do not match key_sha256"
    return None


def build_level1_key(games_meta: dict, arena_homes: dict, root, files: list, manifest_sha256: str,
                     min_arenas: int = LEVEL1_MIN_ARENAS) -> dict:
    """The Level 1 key (seal v4 section 7) from games_meta {game id: {"tag", "video_id", "identity", ...}}, the arenas
    {arena: [home codes]}, and the files under root (relative paths) whose sha256 are pinned. Hashes every file; writes
    nothing. Used only at sealing (by the lead) and by tests on temporary files."""
    root = Path(root)
    games = sorted(games_meta)
    meta = {}
    for g in games:
        m = dict(games_meta[g])
        meta[m.pop("tag")] = {"sportvu": g, **m}
    tags = {g: games_meta[g]["tag"] for g in games}
    videos = {g: games_meta[g]["video_id"] for g in games}
    pins = {}
    for rel in sorted(files):
        if not (root / rel).is_file():
            raise SystemExit(f"{LEVEL1}: {rel} is not a file under the data root")
        pins[rel] = sha256_file(root / rel)
    src = {"games": games, "sha256": list_hash(games), "video_ids": videos, "video_pins_sha256": map_hash(videos),
           "arena_homes": arena_homes, "arena_homes_sha256": map_hash(arena_homes), "tags": tags, "games_meta": meta,
           "files_sha256": pins, "pins_sha256": map_hash(pins), "manifest_sha256": manifest_sha256,
           "min_arenas": min_arenas}
    src["key_sha256"] = level1_seal_hash(src)
    bad = level1_problem(src)
    if bad:
        raise SystemExit(f"{LEVEL1}: {bad}")
    return src


def add_level1_key(src: dict, testset_path, seal: bool = False) -> None:
    """Write the key into a test-set file as the LEVEL1 source; refused when the source is already there (a key is
    written once) or when the original broadcast key would change. The committed test set is written only with
    seal=True, Lucien's step at sealing; every other call writes a temporary test set."""
    p = Path(testset_path)
    if p.resolve() == TESTSET_FILE.resolve() and not seal:
        raise SystemExit(f"{LEVEL1}: the committed test set is written only at sealing (seal=True)")
    if not seal:                       # a temporary key never names a CV test game, video or tag
        hits = cv_test_hits(list(src["games"]) + list(src["video_ids"].values()) + list(src["tags"].values()))
        if hits:
            raise SystemExit(f"{LEVEL1}: a temporary key names {len(hits)} CV test item(s)")
    data = json.loads(p.read_text())
    if LEVEL1 in data["sources"]:
        raise SystemExit(f"{LEVEL1} is already in {p.name}; a sealed key is written once")
    before = json.dumps(data["sources"].get(BROADCAST_CV), sort_keys=True)
    data["sources"][LEVEL1] = src
    if json.dumps(data["sources"].get(BROADCAST_CV), sort_keys=True) != before:
        raise SystemExit("the original broadcast key would change")
    part = p.with_name(p.name + ".part")
    part.write_text(json.dumps(data, indent=2) + "\n")
    try:
        _load(part)
    except SystemExit:
        part.unlink()
        raise
    os.replace(part, p)


def _test_games(source: str, path=None) -> list:
    """The test games of one source. Private: only score_once and refuse_test may call it."""
    return list(_load(path)["sources"][source]["games"])


def ingest_pins(source: str = TRACKING, path=None) -> dict:
    """Game id -> archive git blob sha1 of a source, for tools.research_ingest only: it downloads and converts the
    test games and checks their bytes. Ingest fits, tunes and scores nothing; no experiment code may call this."""
    src = _load(path)["sources"][source]
    pins = dict(src.get("archive_git_blob_sha1") or {})
    if sorted(pins) != sorted(src["games"]):
        raise SystemExit(f"{source}: the archive pins do not name exactly the committed test games")
    if not src.get("pins_sha256") or list_hash(f"{g} {pins[g]}" for g in pins) != src["pins_sha256"]:
        raise SystemExit(f"{source}: the archive pins do not match their sha256; the pins were edited")
    return pins


def pbp_season(code) -> str:
    """'202510210LAL' -> '2025-26': the season of a basketball-reference game code, by the date ranges of
    PBP_SEASON_DATES (so a July 2021 Finals game is 2020-21 and an August 2020 bubble game is 2019-20). SystemExit for
    anything else, a code dated outside every range included, so a play-by-play guard never passes an id it cannot
    place."""
    m = BREF_CODE.match(str(code))
    if not m:
        raise SystemExit(f"{code!r} is not a basketball-reference game code (YYYYMMDD0HOME)")
    date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    for season, (first, last) in PBP_SEASON_DATES.items():
        if first <= date <= last:
            return season
    raise SystemExit(f"{code!r} is dated outside every season of PBP_SEASON_DATES")


def refuse_test(game_ids, who: str, source: str = TRACKING, path=None) -> int:
    """SystemExit when any id is a test game of the source -> the number of ids checked. For PBP, every game of the
    test season and of the spent season 2024-25 is refused too, listed or not."""
    ids = {str(g) for g in game_ids}
    bad = sorted(ids & set(_test_games(source, path)))
    if source == PBP:
        bad = sorted(set(bad) | {g for g in ids if pbp_season(g) in (PBP_TEST_SEASON,) + PBP_SPENT_SEASONS})
    if bad:
        raise SystemExit(f"{who}: {len(bad)} D71 test game(s) reached development code, for example {bad[0]}")
    return len(ids)


def dev_games(all_games, who: str, source: str = TRACKING, path=None) -> list:
    """The development games: every given game that is neither a D71 test game nor a spent held-out game. For the
    broadcast CV source, a game played in one of its test arenas is left out too. For PBP, only games of the
    development seasons 2020-21 to 2023-24 (D79)."""
    test = set(_test_games(source, path))
    if source == PBP:
        out = sorted(str(g) for g in all_games if str(g) not in test and pbp_season(g) in PBP_DEV_SEASONS)
    else:
        homes = _test_homes(source, path)
        out = sorted(str(g) for g in all_games
                     if str(g) not in test and not is_spent(g) and _home_of(str(g)) not in homes)
    refuse_test(out, who, source, path)
    return out


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def file_pins(source: str = PBP, path=None) -> dict:
    """Relative path -> sha256 of the converted files of a source, checked against their committed pins_sha256."""
    src = _load(path)["sources"][source]
    pins = dict(src.get("files_sha256") or {})
    if not pins or not src.get("pins_sha256") or list_hash(f"{f} {pins[f]}" for f in pins) != src["pins_sha256"]:
        raise SystemExit(f"{source}: the file pins are missing or do not match their sha256; the pins were edited")
    return pins


def _checked_root(source: str, root=None, path=None) -> Path:
    """The data root of a file-pinned source after every pinned file under it matched its sha256, else SystemExit."""
    base = Path(root or (level1_root() if source == LEVEL1 else os.environ.get(PBP_ROOT_ENV) or DEFAULT_PBP_ROOT))
    for rel, sha in file_pins(source, path).items():
        if not (base / rel).exists() or sha256_file(base / rel) != sha:
            raise SystemExit(f"{source}: {rel} under {base} is missing or differs from its pinned sha256")
    return base


def scoring_data_root(source: str = PBP) -> Path:
    """The folder holding a source's converted test files, whose bytes score_once checked against the pins before
    the scorer started. Refused unless score_once is running a scorer of this file-pinned source."""
    if _SCORING is None or _SCORING[1] != source or _SCORING[2] is None:
        raise SystemExit(f"the test data of {source} is read only inside the scorer that score_once runs")
    return _SCORING[2]


def _home_of(game_id: str):
    """The home team of a SportVU game name (MM.DD.YYYY.AWAY.at.HOME); None for any other id."""
    parts = game_id.split(".")
    return parts[5] if len(parts) == 6 and parts[4] == "at" else None


def _test_homes(source: str, path=None) -> set:
    """The home team codes of a source's test arenas (empty for a source without arenas). Private."""
    src = _load(path)["sources"][source]
    return {h for hs in (src.get("arena_homes") or {}).values() for h in hs}


def cv_test_hits(items, path=None, homes=()) -> list:
    """The items that reach the broadcast CV test set, by substring and without regard to case, like
    sportvu.splits.heldout_hits: an item (a game id, video id, tag, section stem, path or URL) is a hit when it
    contains a test game id, a test video id, ".at.<home>" of a test arena, or a tag that starts with "<home>_" of a
    test arena (home-first tags such as mia_nop_2015, at the start of the item or of any path segment). The optional
    homes are team codes checked as homes against the test arenas (a registry entry's own home)."""
    return _hits(_load(path)["sources"][BROADCAST_CV], items, homes)


def _hits(src: dict, items, homes=()) -> list:
    """cv_test_hits on a given broadcast CV source (no file read)."""
    tokens = [t.lower() for t in list(src["games"]) + list(src["video_ids"].values())]
    test_homes = sorted({h.lower() for hs in src["arena_homes"].values() for h in hs})
    tokens += [f".at.{h}" for h in test_homes]
    tag_re = re.compile(r"(?:^|[/\\\s=])(?:%s)_" % "|".join(test_homes))
    hits = [str(i) for i in items if any(t in str(i).lower() for t in tokens) or tag_re.search(str(i).lower())]
    hits += [f"home {h}" for h in homes if str(h).lower() in test_homes]
    return hits


def refuse_cv_test(items, who: str, path=None, homes=()) -> int:
    """The P8 guard. SystemExit when any item reaches the broadcast CV test set (cv_test_hits: a test game, a test
    video, a game in a test arena, by substring, in any id, tag, stem, path or URL), or when one of the given home team
    codes plays in a test arena -> the number of items checked. Every P8 tool runs it on each id, tag and path it
    downloads, syncs, builds, labels, fits, tunes or scores on, outside score_once."""
    items = [str(i) for i in items]
    bad = [b for b in cv_test_hits(items, path, homes) if not _sealed_allows(b)]
    if bad:
        raise SystemExit(f"{who}: {len(bad)} broadcast CV test item(s) reached development code (a test game, a test "
                         f"video or a game in a test arena), for example {bad[0]}")
    return len(items)


def level1_root() -> Path:
    """The sealed test root of the Level 1 key (the folder the CV test videos sit under). Called only in the main of
    tools.p8_level1_orch, which passes it to score_once or resume_once as the key's data root, and in the main of
    tools.p8_level1_manifest at sealing (tests/test_p8_level1_orch.py checks)."""
    return Path(os.environ.get(LEVEL1_ROOT_ENV) or Path.home() / "Developer" / "nba-v3-worktrees" / "_p8-cvtest")


def sealed_active():
    """The Level 1 key while its scorer runs inside score_once or resume_once (any test set: the rehearsal's temporary
    key too), else None. It registers the key's games; it lifts no guard (_sealed_allows)."""
    return _SEALED if (_SCORING is not None and _SCORING[1] == LEVEL1) else None


def _committed_paths(testset_path, ledger_path) -> bool:
    return Path(testset_path or TESTSET_FILE).resolve() == Path(TESTSET_FILE).resolve() and \
        Path(ledger_path or LEDGER_FILE).resolve() == Path(LEDGER_FILE).resolve()


def _sealed_allows(item: str) -> bool:
    """Inside the Level 1 scorer, and only when it runs on the committed test set and ledger: an item that names one of
    the key's own games, videos or tags passes the CV guard. Anything else (another game in a test arena, a home code,
    any other test item) is still refused; a temporary test set lifts nothing."""
    key = sealed_active()
    if not key or not _LIFT:
        return False
    tokens = [str(t).lower() for t in list(key["games"]) + list(key["video_ids"].values()) + list(key["tags"].values())]
    return any(t and t in str(item).lower() for t in tokens)


def sealed_games() -> dict:
    """tag -> {sportvu, video_id, home, ...} of the Level 1 key, only while its scorer runs; {} otherwise."""
    key = sealed_active()
    return {t: dict(m) for t, m in key["games_meta"].items()} if key else {}


# ── the checkpoint chain (resume_once) ──────────────────────────────────────────────────────────────────────────────
def chain_hash(prev: str, body: dict) -> str:
    return hashlib.sha256((prev + "\n" + json.dumps(body, sort_keys=True)).encode()).hexdigest()


def read_chain(path) -> list:
    """The checkpoint chain written by tools.p8_level1_orch: one JSON line per record, {"prev", "body", "hash"}, the
    first prev "genesis:<manifest sha256>". A torn last line (a write cut by a crash: not JSON, or a record without its
    hash) is the end of the chain; SystemExit on any other break."""
    p = Path(path)
    lines = [ln for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []
    recs = []
    for i, line in enumerate(lines):
        try:
            r = json.loads(line)
            if not isinstance(r, dict) or not {"prev", "body", "hash"} <= set(r):
                raise ValueError
        except ValueError:
            if i == len(lines) - 1:
                break
            raise SystemExit(f"the checkpoint chain record {i} is not a record")
        recs.append(r)
    prev = None
    for i, r in enumerate(recs):
        if i == 0:
            if not str(r.get("prev", "")).startswith("genesis:"):
                raise SystemExit("the checkpoint chain has no genesis record")
        elif r.get("prev") != prev:
            raise SystemExit(f"the checkpoint chain is broken at record {i}")
        if chain_hash(r["prev"], r["body"]) != r.get("hash"):
            raise SystemExit(f"the checkpoint chain record {i} does not match its hash")
        prev = r["hash"]
    return recs


def _resumable(experiment: str, source: str, chain_path, testset_path=None, ledger_path=None, data_root=None):
    """resume_once's refusals -> (key, verified root). Exactly one "started" entry of the experiment with this key and
    no release in it; the pins re-hash; the chain is whole (a torn last line ends it), starts from the key's manifest,
    holds no "released" record and is at least as long as the ledger's recorded checkpoints, with the recorded head at
    that position (so a truncated chain cannot replay)."""
    if source != LEVEL1:
        raise SystemExit(f"resume_once is for {LEVEL1} only")
    mine = [e for e in _ledger(ledger_path) if e["experiment"] == experiment and e["source"] == source]
    if len(mine) != 1 or mine[0].get("status") != "started":
        raise SystemExit(f"{experiment} has no single started entry on {source}; nothing to resume")
    if mine[0].get("release"):
        raise SystemExit(f"{experiment}: the ledger records a release; it cannot be resumed")
    data = _load(testset_path)
    key = data["sources"][source]
    if mine[0].get("sha256") != key["sha256"] or mine[0].get("key_sha256") != key["key_sha256"] or \
            mine[0].get("pins_sha256") != key["pins_sha256"]:
        raise SystemExit(f"{experiment}: the started entry was not made with this key and these pins")
    root = _checked_root(source, data_root, testset_path) if key.get("files_sha256") else None
    recs = read_chain(chain_path)
    if not recs or recs[0]["prev"] != f"genesis:{key['manifest_sha256']}":
        raise SystemExit(f"{experiment}: the checkpoint chain does not start from the sealed manifest")
    if any(r["body"].get("kind") == "released" for r in recs):
        raise SystemExit(f"{experiment}: output was already released; it cannot be resumed")
    if any(r["body"].get("kind") == "corrupt" for r in recs):
        raise SystemExit(f"{experiment}: a checkpointed stage's files changed after their durable checkpoint; "
                         "the run cannot resume")
    ck = mine[0].get("chain") or {}
    n = int(ck.get("n", 0))
    if len(recs) < n or (n and recs[n - 1]["hash"] != ck.get("head")):
        raise SystemExit(f"{experiment}: the checkpoint chain is shorter than, or differs from, the ledger's record")
    return key, root


def resume_once(experiment: str, source: str, scorer, chain_path, testset_path=None, ledger_path=None,
                data_root=None) -> dict:
    """PLAN.md D229 (E (i)): continue a "started" Level 1 entry after a procedure failure (refusals: _resumable). The
    entry counts the resume and is completed as score_once completes it."""
    key, root = _resumable(experiment, source, chain_path, testset_path, ledger_path, data_root)
    _update_entry(ledger_path, experiment, source, resumed=int(_entry(ledger_path, experiment, source).get("resumed", 0)) + 1,
                  resumed_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    summary = _run_level1(experiment, source, key, root, scorer, testset_path, ledger_path)
    _update_entry(ledger_path, experiment, source, status="scored",
                  scored_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), summary=summary)
    return summary


def preflight(experiment: str, source: str, check, testset_path=None, ledger_path=None, data_root=None,
              chain_path=None) -> None:
    """Every refusal score_once (chain_path None) or resume_once (chain_path given) would make, and check(key), with
    nothing written: the Level 1 orchestrator runs its preconditions here, before any "started" entry exists."""
    if source != LEVEL1:
        raise SystemExit(f"preflight is for {LEVEL1} only")
    if chain_path is None:
        data = _load(testset_path)
        _level1_fresh(experiment, data["sources"][source], _ledger(ledger_path))
        key = data["sources"][source]
        _checked_root(source, data_root, testset_path)
    else:
        key, _ = _resumable(experiment, source, chain_path, testset_path, ledger_path, data_root)
    check(key)


def _level1_fresh(experiment: str, key: dict, entries: list) -> None:
    """A Level 1 key is scored once: refused when the experiment has an entry, or any entry carries this key."""
    if any(e["experiment"] == experiment and e["source"] == LEVEL1 for e in entries):
        raise SystemExit(f"{experiment} was already scored on {LEVEL1}; each experiment is scored once per source")
    if any(e.get("source") == LEVEL1 and e.get("sha256") == key["sha256"] for e in entries):
        raise SystemExit(f"{LEVEL1}: a ledger entry already carries this key")


def _entry(ledger_path, experiment: str, source: str) -> dict:
    mine = [e for e in _ledger(ledger_path) if e["experiment"] == experiment and e["source"] == source]
    if len(mine) != 1:
        raise SystemExit(f"{experiment}: no single ledger entry on {source}")
    return mine[0]


def _update_entry(ledger_path, experiment: str, source: str, **fields) -> None:
    """Re-read the ledger, update the experiment's one entry, write it atomically."""
    p = Path(ledger_path or LEDGER_FILE)
    entries = _ledger(ledger_path)
    mine = [e for e in entries if e["experiment"] == experiment and e["source"] == source]
    if len(mine) != 1:
        raise SystemExit(f"{experiment}: no single ledger entry on {source}")
    mine[0].update(fields)
    _write_atomic(p, entries)


def _run_level1(experiment, source, key, root, scorer, testset_path, ledger_path):
    global _SCORING, _SEALED, _LIFT, _LEDGER_P
    _SCORING, _SEALED = (experiment, source, root), key
    _LIFT, _LEDGER_P = _committed_paths(testset_path, ledger_path), ledger_path
    try:
        return scorer(list(key["games"]))
    finally:
        _SCORING, _SEALED, _LIFT, _LEDGER_P = None, None, False, None


def is_committed_run(testset_path=None, ledger_path=None) -> bool:
    """True when score_once or resume_once would run on the committed test set and ledger (the guard lift's case)."""
    return _committed_paths(testset_path, ledger_path)


def finish_released(experiment: str, source: str, chain_path, result_path, testset_path=None, ledger_path=None) -> dict:
    """A started Level 1 entry whose chain holds a "released" record (a crash after the release, before score_once
    finished the entry): finished from the pinned result file, when its sha256 is the released one. Never rescored;
    the result is read, not recomputed."""
    if source != LEVEL1:
        raise SystemExit(f"finish_released is for {LEVEL1} only")
    mine = [e for e in _ledger(ledger_path) if e["experiment"] == experiment and e["source"] == source]
    if len(mine) != 1 or mine[0].get("status") != "started":
        raise SystemExit(f"{experiment} has no single started entry on {source}")
    key = _load(testset_path)["sources"][source]
    if mine[0].get("key_sha256") != key["key_sha256"]:
        raise SystemExit(f"{experiment}: the started entry was not made with this key")
    recs = read_chain(chain_path)
    if not recs or recs[0]["prev"] != f"genesis:{key['manifest_sha256']}":
        raise SystemExit(f"{experiment}: the checkpoint chain does not start from the sealed manifest")
    rel = [r for r in recs if r["body"].get("kind") == "released"]
    if len(rel) != 1:
        raise SystemExit(f"{experiment}: the chain holds no single released record; resume_once is the door")
    i = next(k for k, r in enumerate(recs) if r is rel[0])
    head = (mine[0].get("chain") or {}).get("head")
    if head not in {rel[0]["hash"], recs[i - 1]["hash"]}:
        raise SystemExit(f"{experiment}: the ledger's chain head is neither the released record nor the one before it")
    b = Path(result_path).read_bytes()
    if hashlib.sha256(b).hexdigest() != rel[0]["body"].get("result_sha256"):
        raise SystemExit(f"{experiment}: the result file is not the released one")
    summary = {**json.loads(b)["summary"], "result_sha256": rel[0]["body"]["result_sha256"],
               "chain_head": rel[0]["hash"]}
    release = {k: rel[0]["body"][k] for k in ("level2_sha256", "result_sha256")}
    _update_entry(ledger_path, experiment, source, status="scored", summary=summary,
                  release=mine[0].get("release") or {**release, "chain_head": rel[0]["hash"]},
                  finished_from="the released result file (finish_released); not rescored",
                  scored_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    return summary


def record_checkpoint(n: int, head: str) -> None:
    """Inside the Level 1 scorer: the chain's length and head hash, kept in the ledger entry (resume_once refuses a
    chain shorter than this)."""
    if sealed_active() is None:
        raise SystemExit("record_checkpoint runs only inside the Level 1 scorer")
    _update_entry(_LEDGER_P, _SCORING[0], LEVEL1, chain={"n": int(n), "head": head})


def record_release(release: dict) -> None:
    """Inside the Level 1 scorer, before any result is printed: the release (result and Level 2 sha256, chain head)
    written into the ledger entry. resume_once refuses an entry that has one."""
    if sealed_active() is None:
        raise SystemExit("record_release runs only inside the Level 1 scorer")
    _update_entry(_LEDGER_P, _SCORING[0], LEVEL1, release=dict(release))


def cv_test_videos(path=None) -> dict:
    """Game id -> video id of the broadcast CV test set, for tools.p8_fetch only: it downloads the test videos into
    their sealed folder and checks the container with ffprobe. It runs no model on them; no other P8 code may call
    this (tests/test_research_testset.py)."""
    src = _load(path)["sources"][BROADCAST_CV]
    vids = dict(src["video_ids"])
    if sorted(vids) != sorted(src["games"]):
        raise SystemExit(f"{BROADCAST_CV}: the video ids do not name exactly the committed test games")
    return vids


def _ledger(path=None) -> list:
    p = Path(path or LEDGER_FILE)
    return json.loads(p.read_text()) if p.exists() else []


def score_once(experiment: str, source: str, scorer, testset_path=None, ledger_path=None, data_root=None) -> dict:
    """The single final scoring call of an experiment on one source: scorer(test_games) -> a JSON-able summary.
    Refused when (experiment, source) already has a ledger entry, finished or not. A "started" entry is written
    before the scorer runs, so a run that crashes still uses up its one score; the entry is completed afterwards.
    For a source with file pins, every pinned file under data_root (else $V3_RESEARCH_PBP, else DEFAULT_PBP_ROOT) is
    hashed against its pin first; a missing or changed file refuses the call before the ledger entry is written."""
    p = Path(ledger_path or LEDGER_FILE)
    entries = _ledger(ledger_path)
    if any(e["experiment"] == experiment and e["source"] == source for e in entries):
        raise SystemExit(f"{experiment} was already scored on {source}; each experiment is scored once per source")
    data = _load(testset_path)
    if source == LEVEL1:
        _level1_fresh(experiment, data["sources"][source], entries)
    games = list(data["sources"][source]["games"])
    root = _checked_root(source, data_root, testset_path) if data["sources"][source].get("files_sha256") else None
    entry = {"experiment": experiment, "source": source, "sha256": data["sources"][source]["sha256"],
             "games": len(games), "started_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
             "status": "started"}
    if source == LEVEL1:               # resume_once requires the same key and pins
        entry.update(key_sha256=data["sources"][source]["key_sha256"], pins_sha256=data["sources"][source]["pins_sha256"])
    entries.append(entry)
    p.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(p, entries)
    if source == LEVEL1:               # the scorer writes checkpoints and the release into the entry: re-read it
        summary = _run_level1(experiment, source, data["sources"][source], root, scorer, testset_path, ledger_path)
        _update_entry(ledger_path, experiment, source, status="scored",
                      scored_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), summary=summary)
        return summary
    global _SCORING
    _SCORING = (experiment, source, root)
    try:
        summary = scorer(games)
    finally:
        _SCORING = None
    entry.update(status="scored", scored_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                 summary=summary)
    _write_atomic(p, entries)
    return summary


def full_sync(fd: int) -> None:
    """fsync, with F_FULLFSYNC where the platform has it (macOS: through the drive's cache)."""
    import fcntl
    try:
        fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
    except (AttributeError, OSError):
        os.fsync(fd)


def durable_replace(part: Path, path: Path) -> None:
    """Sync part, rename it onto path, sync the folder."""
    with open(part, "rb") as f:
        full_sync(f.fileno())
    os.replace(part, path)
    fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        full_sync(fd)
    finally:
        os.close(fd)


def _write_atomic(path: Path, entries: list) -> None:
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(entries, indent=2) + "\n")
    durable_replace(part, path)


ELO_STATE_MODULE = "tools.research_winprob_elo"        # the only caller of elo_state_games_2024_25 (D89)
ELO_STATE_COLUMNS = ("game_id", "date", "home", "away", "home_score", "away_score")


def elo_state_games_2024_25(data_root=None):
    """PLAN.md D89: the played games of the spent season 2024-25 from the frozen schedule table
    (DATA_ROOT/collect/bref_schedule/games/2024-25.parquet), as a DataFrame of ELO_STATE_COLUMNS only (game id,
    date, home team, away team, final scores), sorted by date and game id, every season type of the table (the
    playoffs and the NBA Cup final carry the Regular Season tag; Play-In games are included). winprob-E1 reads them
    as time-forward Elo state only, game by game, with every Elo parameter chosen on 2020-21 to 2023-24: nothing is
    fitted, tuned or scored on them, and dev_games and refuse_test still refuse every 2024-25 game. Callable only
    from ELO_STATE_MODULE (checked here at run time and by tests/test_research_testset.py). Computes nothing."""
    caller = sys._getframe(1).f_globals.get("__name__")
    if caller != ELO_STATE_MODULE:
        raise SystemExit(f"elo_state_games_2024_25 is read only by {ELO_STATE_MODULE} (D89), not by {caller}")
    import pyarrow.parquet as pq
    root = data_root or os.environ.get("DATA_ROOT")
    if not root:
        raise SystemExit("DATA_ROOT is not set, so the frozen 2024-25 schedule table cannot be found")
    table = Path(root) / "collect" / "bref_schedule" / "games" / "2024-25.parquet"
    df = pq.read_table(table, columns=list(ELO_STATE_COLUMNS)).to_pandas()
    df = df[df["home_score"].notna() & df["away_score"].notna()].drop_duplicates("game_id")
    if any(pbp_season(g) != "2024-25" for g in df["game_id"]):
        raise SystemExit(f"{table.name}: the table holds games outside 2024-25")
    return df.sort_values(["date", "game_id"]).reset_index(drop=True)[list(ELO_STATE_COLUMNS)]


def fix_pbp(root, path=None, ledger_path=None, accept_missing: bool = False) -> dict:
    """Move the 2025-26 season from pending to sources, once, before any play-by-play result exists: the game list
    (every game with converted play-by-play), the cut-off date, and the sha256 of each converted file (PBP_FILES).
    Reads game ids and dates only, no outcome column. Refused when the source is already fixed, when the ledger holds
    any entry of it, or (unless accept_missing) when a game of the collected schedule has no play-by-play."""
    import pyarrow.parquet as pq
    p = Path(path or TESTSET_FILE)
    data = _load(p)
    if PBP in data["sources"]:
        raise SystemExit(f"{PBP} is already fixed; a fixed source is never rewritten")
    if PBP not in data.get("pending", {}):
        raise SystemExit(f"{PBP} is not pending in {p.name}")
    if any(e["source"] == PBP for e in _ledger(ledger_path)):
        raise SystemExit(f"{PBP} already has a ledger entry, so a result exists; it can no longer be fixed")
    root = Path(root)
    missing = [f for f in PBP_FILES if not (root / f).exists()]
    if missing:
        raise SystemExit(f"{PBP}: converted files missing under {root}: {missing}")
    pbp = pq.read_table(root / PBP_FILES[0], columns=["game_id", "game_date", "season"]).to_pandas()
    starters = pq.read_table(root / PBP_FILES[1], columns=["game_id"]).to_pandas()
    sched = pq.read_table(root / PBP_FILES[2], columns=["game_id", "date", "season_type"]).to_pandas()
    games = sorted(str(g) for g in pbp["game_id"].unique())
    if set(pbp["season"].astype(str)) != {PBP_TEST_SEASON} or any(pbp_season(g) != PBP_TEST_SEASON for g in games):
        raise SystemExit(f"{PBP}: the play-by-play table holds games outside {PBP_TEST_SEASON}")
    fetch = json.loads((root / "fetch.json").read_text()) if (root / "fetch.json").exists() else {}
    listed = (fetch.get("schedule") or {}).get("games")
    not_fetched = (listed - len(games)) if listed is not None else None
    if not_fetched and not accept_missing:
        raise SystemExit(f"{PBP}: {not_fetched} scheduled game(s) have no play-by-play; finish the fetch or pass "
                         "--accept-missing to record them as missing")
    pins = {f: sha256_file(root / f) for f in PBP_FILES}
    src = {
        "role": "the scoring set of the play-by-play lanes (winprob, lineups), forward in time",
        "origin": ("basketball-reference.com, 2025-26 season, fetched by tools.research_pbp2526 with the V3 collectors "
                   "unchanged (collect.bref_schedule, collect.bref_seasons, collect.bref_boxscores) at most 15 requests "
                   "a minute"),
        "selection": ("every game collect.bref_schedule.games_for_season lists with the collectors' default season "
                      "types (played games; Play-In left out; the playoffs and the NBA Cup final carry the Regular "
                      "Season tag, as in the frozen seasons 2020-21 to 2024-25) that has converted play-by-play"),
        "season": PBP_TEST_SEASON,
        "cut_off_date": str(pbp["game_date"].max()),
        "first_date": str(pbp["game_date"].min()),
        "fetched_on": (fetch.get("written") or "")[:10] or None,
        "games": games,
        "counts": {"playbyplay_rows": int(len(pbp)), "games": len(games),
                   "games_with_starters": len(set(starters["game_id"].astype(str)) & set(games)),
                   "scheduled_games": int(listed) if listed is not None else None,
                   "scheduled_without_playbyplay": int(not_fetched) if not_fetched is not None else None,
                   "schedule_rows_by_type": {str(k): int(v) for k, v in sched["season_type"].value_counts().items()}},
        "files_sha256": pins,
        "sha256": list_hash(games),
        "pins_sha256": list_hash(f"{f} {pins[f]}" for f in pins),
    }
    data["sources"][PBP] = src
    data["pending"].pop(PBP)
    if not data["pending"]:
        data.pop("pending")
    data.setdefault("fixed_later", {})[PBP] = {"fixed_on": dt.date.today().isoformat(),
                                               "decision": "PLAN.md D78, D79, D83, D84"}
    part = p.with_name(p.name + ".part")
    part.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(part, p)
    _load(p)
    return src


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tools.research_testset")
    ap.add_argument("command", choices=("verify", "ledger", "fix-pbp"))
    ap.add_argument("--root", default=str(DEFAULT_PBP_ROOT), help="fix-pbp: the fetch root of tools.research_pbp2526")
    ap.add_argument("--accept-missing", action="store_true", help="fix-pbp: record scheduled games without play-by-play")
    a = ap.parse_args(argv)
    if a.command == "verify":
        data = _load()
        for name, src in data["sources"].items():
            extra = f"; {len(file_pins(name))} file pins verified" if src.get("files_sha256") else ""
            print(f"{name}: {len(src['games'])} games, sha256 {src['sha256']} verified{extra}")
    elif a.command == "fix-pbp":
        src = fix_pbp(a.root, accept_missing=a.accept_missing)
        print(json.dumps({k: src[k] for k in ("season", "first_date", "cut_off_date", "fetched_on", "counts",
                                              "files_sha256", "sha256", "pins_sha256")}, indent=2))
    else:
        print(json.dumps(_ledger(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
