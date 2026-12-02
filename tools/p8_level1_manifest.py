"""tools/p8_level1_manifest.py: the Level 1 manifest of seal v4 section 7 (PLAN.md D229), what Lucien signs, hashed into
the sealed key (manifest_sha256), and the seal check the orchestrator runs against it before stage T.

    <frozen CV python> -m tools.p8_level1_manifest build --set SET.json --out FILE [--with-data]

build is the lead's step at sealing (not run on this branch). Without --with-data nothing under the sealed data root
or DATA_ROOT is read; with it, the videos, moments and play-by-play named in SET.json are hashed (sealing only).

Sections: set (games, arenas, identity record hashes), data (video and moments sha256 and format, play-by-play
sha256), code (the blob of every git-tracked .py outside tests/, the commit it was built at), models (r23 court and
detector, the V3 court, gate v2's head, models/thresholds.json), constants (D178's BARS, the 12 layouts and the
selection rule, the decision code's constants, multipool v1's seeds and pools, the stage caps, the device flags, the
scorer pin), libraries (Python, torch, ultralytics, OpenCV, numpy, scipy, easyocr and its weights, ffmpeg), machine
(architecture, macOS version), the test and the one-time rule (by reference), and the ledger name.
compare(sealed, current) lists every difference in the sections the seal check recomputes (COMPARED). No path in the
manifest is absolute (export.schemas.find_private is run on it in the tests).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

from tools.p8_common import REPO, main_checkout
from tools.research_testset import LEVEL1_CHANGING

P8_NO_GAMES = True
WHO = "tools.p8_level1_manifest"
LEDGER_REL = "reports/research/scoring_ledger.json"      # score_once's ledger: changed by the run itself
MANIFEST_REL = "reports/research/p8_level1_manifest.json"
# Tracked files that may change between the manifest's commit and the run: the test set (the key is written after the
# manifest) and the ledger (research_testset.LEVEL1_CHANGING), the manifest itself, docs/ and PLAN.md (the lead adds D
# lines and merges other branches in the main checkout during the run, which lives in its own worktree). Every other tracked file is pinned (code, registries such as
# data/harvest/games.json, reports/research/p8_registry.json, sportvu/splits.json, reports/r23_verification.json).
CODE_ALLOW = (*LEVEL1_CHANGING, MANIFEST_REL, "docs/", "PLAN.md")
WORKTREES_DIR = "nba-v3-worktrees"       # the run lives in a dedicated worktree there, never the main checkout (D44)
COMPARED = ("code", "models", "constants", "libraries", "machine")      # data: the key's pins (key_vs_manifest)
IDENTITY_RECORDS = ("reports/research/p8_level1_identity.json", "reports/research/p8_level1_identity_candidates.json")
REPO_MODELS = ("models/player_detector.pt", "models/court_grid_snapped.pt", "models/thresholds.json")
MAIN_MODELS = ("models/court_grid_r23.pt", "models/trained_head_v2.joblib")
LIBRARIES = ("torch", "ultralytics", "opencv-python", "numpy", "scipy", "easyocr")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def tree_problems(ignore=(LEDGER_REL,)) -> list:
    """Every uncommitted change or untracked file in the repository except the ledger score_once writes (section 7:
    a full-repository clean-tree check at sealing and at each stage)."""
    lines = [ln for ln in git("status", "--porcelain", "--untracked-files=all").splitlines() if ln.strip()]
    return [ln for ln in lines if ln[3:].strip() not in ignore]


def allowed(path: str, allow=CODE_ALLOW) -> bool:
    return any(path == a or (a.endswith("/") and path.startswith(a)) for a in allow)


def code_section() -> dict:
    """The git blob of every tracked file but CODE_ALLOW (with a clean tree, what runs and what it reads)."""
    rows = [ln.split(None, 3) for ln in git("ls-files", "-s").splitlines()]
    blobs = {r[3]: r[1] for r in rows if not allowed(r[3])}
    return {"tracked_sha256": hashlib.sha256(json.dumps(blobs, sort_keys=True).encode()).hexdigest(),
            "files": len(blobs), "allowlist": list(CODE_ALLOW), "orchestrator_blob": blobs.get("tools/p8_level1_orch.py"),
            "decision_blob": blobs.get("tools/p8_level1_decide.py"), "layouts_blob": blobs.get("tools/p8_level1_layouts.py")}


def worktree_verdict(repo: Path, main: Path | None, detached: bool, descends: bool, changed: list) -> list:
    """Pure: why this checkout may not hold the sealed run. It must be a dedicated worktree under nba-v3-worktrees,
    not the main checkout, on a detached HEAD at the manifest's commit or a descendant whose changes from it are all
    allowlisted paths."""
    out = []
    if WORKTREES_DIR not in Path(repo).resolve().parts or (main and Path(repo).resolve() == Path(main).resolve()):
        out.append("worktree: not a dedicated worktree under nba-v3-worktrees")
    if not detached:
        out.append("worktree: HEAD is not detached")
    if not descends:
        out.append("worktree: HEAD does not descend from the manifest's commit")
    bad = [p for p in changed if not allowed(p)]
    if bad:
        out.append(f"worktree: {len(bad)} path(s) changed since the manifest's commit outside the allowlist")
    return out


def worktree_problems(built_at_commit: str) -> list:
    """worktree_verdict for this checkout."""
    detached = subprocess.run(["git", "symbolic-ref", "-q", "HEAD"], cwd=REPO, capture_output=True).returncode != 0
    ok = descends_from(built_at_commit)
    changed = git("diff", "--name-only", built_at_commit, "HEAD").split() if ok else []
    return worktree_verdict(REPO, main_checkout(), detached, ok, changed)


def record_commit_problems(commit: str, sealed_commit: str, records: tuple) -> list:
    """A rehearsal record's code is the sealed code: the sealed manifest's commit descends from the record's commit,
    and every path changed between them is a rehearsal record or allowlisted."""
    if not commit or not sealed_commit:
        return ["no commit"]
    r = subprocess.run(["git", "merge-base", "--is-ancestor", commit, sealed_commit], cwd=REPO, capture_output=True)
    if r.returncode != 0:
        return ["the sealed commit does not descend from the record's"]
    changed = git("diff", "--name-only", commit, sealed_commit).split()
    bad = [p for p in changed if p not in records and not allowed(p)]
    return [f"{len(bad)} path(s) changed outside the allowlist"] if bad else []


def descends_from(commit: str) -> bool:
    """HEAD is the manifest's commit or descends from it."""
    if not commit:
        return False
    r = subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=REPO, capture_output=True)
    return r.returncode == 0


def models_section() -> dict:
    out = {}
    main = main_checkout()
    for rel in REPO_MODELS:
        p = REPO / rel
        out[rel] = sha256_file(p) if p.exists() else None
    for rel in MAIN_MODELS:
        p = (REPO / rel) if (REPO / rel).exists() else (main / rel if main else None)
        out[f"main checkout {rel}"] = sha256_file(p) if p and p.exists() else None
    return out


def constants_section() -> dict:
    from tools import p8_level1_decide as D
    from tools import p8_level1_layouts as L
    from tools import p8_level1_orch as O
    from tools.p8_truth_accept import BARS
    multipool = {}
    try:
        from tools import p8_multistart as M
        multipool = {"SEED_SETS": {k: list(v) for k, v in M.SEED_SETS.items()}, "CHUNKS": M.CHUNKS, "CHUNK": M.CHUNK,
                     "STAB_FT": M.STAB_FT, "CONV": [M.CONV_FT, M.CONV_COST], "TIE_REL": M.TIE_REL,
                     "REPRO_FT": M.REPRO_FT}
    except ImportError as e:                       # its frozen imports need the CV python
        multipool = {"unavailable": str(e)}
    return {"bars": BARS, "layouts": list(L.LAYOUTS12), "layout_rule": L.RULE,
            "layout_constants": {"MIN_LAYOUT_SHARE": L.MIN_LAYOUT_SHARE, "CONSISTENCY_TOP": L.CONSISTENCY_TOP},
            "decision": {"POOL_BOOT_N": D.POOL_BOOT_N, "POOL_SEED": D.POOL_SEED, "THRESHOLDS": D.THRESHOLDS,
                         "PRINTED_L2": list(D.PRINTED_L2)},
            "multipool_v1": multipool,
            "stages": {"T_CAP_S": O.T_CAP_S, "BUILD_CAP_S": O.BUILD_CAP_S, "LABEL_FAIL_MAX": O.LABEL_FAIL_MAX,
                       "RETRIES": O.RETRIES, "STEPS_T": list(O.STEPS_T), "STEPS_B": list(O.STEPS_B)},
            "device": {"set": O.ENV_SET, "unset": list(O.ENV_UNSET)},
            "rss_stop_mb": O.RSS_STOP_MB,
            "rehearsal": {"tolerances": O.REHEARSAL_TOL, "coverage_min": O.REHEARSAL_COVERAGE_MIN},
            "development_range": O.dev_range(),
            "scorer_pin_sha256": scorer_pin_sha256()}


def scorer_pin_sha256():
    """sha256 of tools.p8_pin.current() (the scorer pin, section 7), or None where the scorer cannot be imported."""
    try:
        from tools import p8_pin
        return hashlib.sha256(json.dumps(p8_pin.current(), sort_keys=True, default=str).encode()).hexdigest()
    except ImportError:
        return None


def libraries_section() -> dict:
    from importlib import metadata
    out = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    try:
        first = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=30).stdout.splitlines()
        out["ffmpeg"] = first[0] if first else None
    except (OSError, subprocess.TimeoutExpired):
        out["ffmpeg"] = None
    weights = Path.home() / ".EasyOCR" / "model"
    out["easyocr_weights"] = {p.name: sha256_file(p) for p in sorted(weights.glob("*.pth"))} if weights.exists() else {}
    return out


def machine_section() -> dict:
    return {"machine": platform.machine(), "system": platform.system(), "macos": platform.mac_ver()[0] or None}


def current(key: dict, data_root=None) -> dict:
    """The sections the seal check recomputes at run time, for the key's games."""
    return {"code": code_section(), "models": models_section(), "constants": constants_section(),
            "libraries": libraries_section(), "machine": machine_section()}


def compare(sealed: dict, now: dict) -> list:
    """Every difference between the sealed manifest and now in COMPARED, as "section.key" names."""
    out = []
    for sec in COMPARED:
        a, b = sealed.get(sec), now.get(sec)
        if not isinstance(a, dict) or not isinstance(b, dict):
            if a != b:
                out.append(sec)
            continue
        out += [f"{sec}.{k}" for k in sorted(set(a) | set(b)) if json.dumps(a.get(k), sort_keys=True, default=str)
                != json.dumps(b.get(k), sort_keys=True, default=str)]
    return out


def candidates_of(the_set: dict) -> dict:
    """The frozen identity rule's candidates of every game whose identity is D85's selection (X2 (a))."""
    from tools.p8_level1_orch import identity_candidates
    return {g: identity_candidates(g) for g in sorted(the_set["games"])
            if (the_set.get("identity") or {}).get(g) == "d85_selection"}


def stage_contract(the_set: dict, sealed_root: Path, data_root=None) -> list:
    """Sealing only (the lead's step): copy the contract manifest and the play-by-play of every game and every
    identity candidate from DATA_ROOT into <sealed root>/contract/sportvu_contract/, each written whole and renamed
    into place (the run never reads DATA_ROOT). -> the copied paths, relative to the sealed root, for the key's pins."""
    import shutil
    from tools.research_testset import LEVEL1_CONTRACT, LEVEL1_CONTRACT_MANIFEST
    src = Path(data_root or os.environ["DATA_ROOT"]) / "sportvu_contract"
    names = {"manifest.json"} | {f"{g}_pbp.parquet" for g in the_set["games"]} | \
        {f"{c}_pbp.parquet" for cs in candidates_of(the_set).values() for c in cs}
    out = []
    dest = Path(sealed_root) / LEVEL1_CONTRACT / "sportvu_contract"
    dest.mkdir(parents=True, exist_ok=True)
    for n in sorted(names):
        part = dest / (n + ".part")
        shutil.copyfile(src / n, part)
        os.replace(part, dest / n)
        out.append(f"{LEVEL1_CONTRACT}/sportvu_contract/{n}")
    assert LEVEL1_CONTRACT_MANIFEST in out
    return out


def data_section(the_set: dict, sealed_root: Path) -> dict:
    """Sealing only: the sha256 and probed format of each video, the sha256 of each moments file and of each game's
    play-by-play copy under the sealed data root (the paths the key's files_sha256 pins), and the identity candidates
    of S1's games."""
    from tools.research_testset import LEVEL1_CONTRACT
    cands = candidates_of(the_set)
    out = {}
    for g in sorted(the_set["games"]):
        v, m = sealed_root / "video" / f"{g}.mp4", sealed_root / "sportvu" / f"{g}_moments.json"
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=codec_name,width,height,avg_frame_rate", "-of", "json", str(v)],
                               capture_output=True, text=True, timeout=120)
        out[g] = {"video": f"video/{g}.mp4", "video_sha256": sha256_file(v),
                  "format": json.loads(probe.stdout or "{}").get("streams"),
                  "moments": f"sportvu/{g}_moments.json", "moments_sha256": sha256_file(m),
                  "pbp_sha256": sha256_file(sealed_root / LEVEL1_CONTRACT / "sportvu_contract" / f"{g}_pbp.parquet")}
        if g in cands:
            out[g]["identity_candidates"] = cands[g]
    return out


def contract_pins(the_set: dict, sealed_root: Path) -> dict:
    """Sealing only: the sha256 of the contract manifest copy and of every identity candidate's play-by-play copy."""
    from tools.research_testset import LEVEL1_CONTRACT
    base = Path(sealed_root) / LEVEL1_CONTRACT / "sportvu_contract"
    return {"contract_manifest_sha256": sha256_file(base / "manifest.json"),
            "candidate_pbp_sha256": {c: sha256_file(base / f"{c}_pbp.parquet")
                                     for cs in candidates_of(the_set).values() for c in cs}}


def build(the_set: dict, sealed_root: Path | None = None, with_data: bool = False, data_root=None) -> dict:
    """the_set: {"games": [...], "arena_homes": {...}, "archive_git_blob_sha1": {...}} (the lead's input at sealing).
    -> the manifest. Refused on a dirty tree."""
    from tools import p8_level1_orch as O
    bad = tree_problems()
    if bad:
        raise SystemExit(f"{WHO}: the tree is not clean ({bad[:3]})")
    if not O.dev_range():
        raise SystemExit(f"{WHO}: the development range must exist before the manifest (the rehearsal's replays)")
    man = {"version": 1, "design": "docs/research/P8_level1_seal.md v4 section 7; PLAN.md D229",
           "ledger_name": "level1_s1", "built_at_commit": git("rev-parse", "HEAD").strip(),
           "rulings": dict(O.RULINGS),
           "set": {"games": sorted(the_set["games"]), "arena_homes": the_set["arena_homes"],
                   "archive_git_blob_sha1": the_set.get("archive_git_blob_sha1"),
                   "identity_records_sha256": {r: sha256_file(REPO / r) for r in IDENTITY_RECORDS
                                               if (REPO / r).exists()}},
           "test": "seal v4 section 4 (outcome cells and the futility gate) and section 5's power statement",
           "one_time_rule": "seal v4 section 6 with E (i), resume_once (D229)",
           "level2": "G (i): the missed rate and matched share printed beside each arena, every other Level 2 row "
                     "held back in a file whose sha256 is in the ledger entry (D229)",
           "code": code_section(), "models": models_section(), "constants": constants_section(),
           "libraries": libraries_section(), "machine": machine_section(),
           "data": data_section(the_set, sealed_root) if with_data else None,
           **(contract_pins(the_set, sealed_root) if with_data else {}),
           "sealed_root_sha256": (hashlib.sha256(str(Path(sealed_root).resolve()).encode()).hexdigest()
                                  if with_data else None)}
    return man


def main(argv=None) -> int:
    from tools.research_testset import level1_root
    ap = argparse.ArgumentParser(prog=f"python -m {WHO}")
    ap.add_argument("command", choices=("build", "stage-contract"))
    ap.add_argument("--set", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--with-data", action="store_true")
    ap.add_argument("--root", default=None, help="the sealed root (default: the Level 1 key's; a rehearsal's own)")
    a = ap.parse_args(argv)
    root = Path(a.root) if a.root else level1_root()
    the_set = json.loads(Path(a.set).read_text())
    if a.command == "stage-contract":
        print(json.dumps({"copied": stage_contract(the_set, root)}, indent=1))
        return 0
    man = build(the_set, root, a.with_data)
    Path(a.out).write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"out": Path(a.out).name, "sha256": sha256_file(Path(a.out))}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
