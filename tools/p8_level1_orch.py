"""tools/p8_level1_orch.py: the Level 1 orchestrator (PLAN.md D229; docs/research/P8_level1_seal.md v4 sections 4, 6
and 7). Written and tested; it runs on the sealed key only after the rehearsal, its review and Lucien's word.

    <frozen CV python> -m tools.p8_level1_orch run    [--testset F --ledger F --data-root D --work D --manifest F]
    <frozen CV python> -m tools.p8_level1_orch resume [same]
    python3 -m export.heavy --name "p8 level1 s1" -- <one of the above>       (one lock job for the whole run)

The whole orchestrator is the scorer function passed to tools.research_testset.score_once (section 6): score_once
writes the "started" ledger entry, then the scorer runs, in order,
  seal    the seal check: the manifest's sha256 is the key's, and the code, models, constants, libraries, machine and
          play-by-play pins match the manifest (tools.p8_level1_manifest.compare); the tree is clean before every stage;
  T       per game: identity, prepare (link the pinned video and moments, split), the 12-layout check
          (tools.p8_level1_layouts, never step_layout or inject_layouts), sync with check B's mapped-seconds bar,
          direction, the mirror vote, the label builds (r23 detector on CPU, the tracker reset fix), the camera fit
          (multipool v1, D199) and acceptance A and B (tools.p8_truth_accept BARS);
  gate    the futility gate (D227 (2)): at least 2 arenas with a game passing T, else "Level 1 not shown on S1" and
          no build;
  builds  per game that passed B: the r23 rebuild, then check C (tools.p8_truth_v2 measure-dev and
          tools.p8_truth_accept, unchanged);
  score   per game in use or apart: the pinned scorer through tools.p8_resetfix.score_pair, as D202 scored;
  decide  tools.p8_level1_decide: arena-pooled rows, cells and verdicts; the Level 2 file, hashed.
Each stage of each game ends with a hashed checkpoint (the chain, research_testset.read_chain). Nothing but progress
is printed (stage names, game counts, the gate's pass or stop, elapsed lock time) until the "released" record is
written; then the result is printed. resume_once continues a started entry from the chain (E (i)).

Definitions (section 6): a kill (a stage's own outcome) reads "not measured" and is never diagnosed; a procedure
failure (a crash, out of memory, power loss, a hang) is an exception that leaves the entry "started" for resume_once.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from tools.research_testset import LEVEL1, refuse_cv_test

WHO = "tools.p8_level1_orch"
EXPERIMENT = "level1_s1"
# Section 9: stage T is 2.9 to 5.2 lock hours a game and the builds with scores 2.0 to 3.3; each stops at 1.5 times its
# upper estimate (section 3's 1.5 times lock rule), and the stopped game reads "not measured".
T_CAP_S = 1.5 * 5.2 * 3600
BUILD_CAP_S = 1.5 * 3.3 * 3600
LABEL_FAIL_MAX = 0.10                    # section 3: more than 10 percent of windows failing to build kills the game
RETRIES = 2                              # a failing section step is retried at most twice (tools/p8_truth_cpu.sh)
STEPS_T = ("identity", "prepare", "layout", "sync", "direction", "mirror", "label", "fit", "accept_ab")
STEPS_B = ("rebuild", "check_c")
ENV_SET = {"P8_DEVICE_DETECTOR": "cpu", "P8_TRACKER_RESET_FIX": "1"}
ENV_UNSET = ("P8_DEVICE", "P8_DEVICE_COURT", "P8_DEVICE_GATE", "P8_MPS_CLIP_FIX", "TRACKER_REID", "COURT_GRID_WEIGHTS")
POWER_NOTE = ("Power and what S1 can support: docs/research/P8_level1_seal.md section 5 (closer to a threshold than "
              "about 2 SE, inconclusive is the expected reading; per arena, accepted-truth frames of these broadcasts, "
              "within-game window intervals, Mac only)")


class StageStop(Exception):
    """A kill or a stage's own negative outcome: the game reads "not measured" (or unused), never a procedure failure."""
    def __init__(self, reason: str, values: dict | None = None):
        super().__init__(reason)
        self.reason, self.values = reason, values or {}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, indent=1, default=str).encode()


# ── the checkpoint chain ────────────────────────────────────────────────────────────────────────────────────────────
class Chain:
    """One JSON line per checkpoint, each hashing the previous one (research_testset.chain_hash). A fresh run refuses
    an existing chain; a resume reads and checks it (read_chain), refuses a released one and a foreign genesis."""

    def __init__(self, path: Path, manifest_sha256: str, resume: bool):
        from tools.research_testset import read_chain
        self.path = Path(path)
        genesis = f"genesis:{manifest_sha256}"
        if resume:
            self.recs = read_chain(self.path)
            if not self.recs or self.recs[0]["prev"] != genesis:
                raise SystemExit(f"{WHO}: the checkpoint chain does not start from this manifest")
            if any(r["body"].get("kind") == "released" for r in self.recs):
                raise SystemExit(f"{WHO}: output was already released; nothing to resume")
        else:
            if self.path.exists() and self.path.read_text().strip():
                raise SystemExit(f"{WHO}: a checkpoint chain already exists at the start of a fresh run")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.recs = []
            self._write(genesis, {"kind": "genesis", "manifest_sha256": manifest_sha256})

    def _write(self, prev: str, body: dict) -> str:
        from tools.research_testset import chain_hash
        body = json.loads(json.dumps(body, default=str))
        rec = {"prev": prev, "body": body, "hash": chain_hash(prev, body)}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.recs.append(rec)
        return rec["hash"]

    def append(self, body: dict) -> str:
        return self._write(self.recs[-1]["hash"], body)

    def done(self, stage: str, game: str | None = None) -> dict | None:
        for r in self.recs:
            b = r["body"]
            if b.get("kind") == "stage" and b.get("stage") == stage and b.get("game") == game:
                return b
        return None

    @property
    def head(self) -> str:
        return self.recs[-1]["hash"]


# ── the run ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def arena_of(game: str, arena_homes: dict) -> str:
    home = game.split(".")[-1]
    hits = [a for a, hs in arena_homes.items() if home in hs]
    if len(hits) != 1:
        raise SystemExit(f"{WHO}: a game is in {len(hits)} of the key's arenas")
    return hits[0]


class Run:
    def __init__(self, key: dict, pipe, out: Path, resume: bool = False, clock=time.monotonic, say=None):
        self.key, self.pipe, self.out, self.clock = key, pipe, Path(out), clock
        self.say_ = say or (lambda line: print(line, flush=True))
        self.t0 = clock()
        self.chain = Chain(self.out / "chain.jsonl", key["manifest_sha256"], resume)
        self.games = sorted(key["games"])
        self.tag = dict(key["tags"])
        self.arena = {g: arena_of(g, key["arena_homes"]) for g in self.games}

    def say(self, what: str) -> None:
        self.say_(f"[{WHO}] {what} (lock {round((self.clock() - self.t0) / 3600, 2)} h)")

    def record(self, name: str, obj) -> str:
        """Write a record file next to the chain; -> its sha256 (kept in the checkpoint)."""
        d = self.out / "records"
        d.mkdir(parents=True, exist_ok=True)
        b = canonical(obj)
        part = d / (name + ".part")
        part.write_bytes(b)
        os.replace(part, d / name)
        return sha256_bytes(b)

    def load_record(self, name: str, sha: str):
        p = self.out / "records" / name
        if not p.exists() or sha256_bytes(p.read_bytes()) != sha:
            raise SystemExit(f"{WHO}: the record {name} does not match its checkpoint")
        return json.loads(p.read_text())

    def stage(self, stage: str, game: str | None, fn) -> dict:
        """A checkpointed stage: the recorded outcome on resume, else fn() then a checkpoint."""
        b = self.chain.done(stage, game)
        if b is not None:
            return b["outcome"]
        self.pipe.tree_clean()
        out = fn()
        self.chain.append({"kind": "stage", "stage": stage, "game": game, "outcome": out})
        return out

    def steps(self, game: str, names: tuple, cap_s: float) -> dict:
        """Run the steps of one stage for one game; a StageStop or the cap ends it (the pipeline checks pipe.over()
        between sections and windows; this loop between steps). -> {"stopped", "reason", "steps", "seconds"}."""
        t0, tag, res = self.clock(), self.tag[game], {}
        self.pipe.over = lambda: self.clock() - t0 > cap_s

        def done(stopped, reason):
            return {"stopped": stopped, "reason": reason, "steps": res, "seconds": self.clock() - t0}
        for name in names:
            if self.pipe.over():
                return done(True, f"cap: {name} not started within 1.5 times the estimate")
            try:
                res[name] = getattr(self.pipe, name)(tag) or {}
            except StageStop as e:
                res[name] = {"stop": e.reason, **e.values}
                return done(True, f"{name}: {e.reason}")
        if self.pipe.over():
            return done(True, "cap: passed 1.5 times the estimate")
        return done(False, None)

    def stage_t(self, game: str) -> dict:
        r = self.steps(game, STEPS_T, T_CAP_S)
        if r["stopped"]:
            return {**r, "status": "unused"}
        ab = r["steps"]["accept_ab"]
        if not ab["B"]["pass"]:
            status = "unused"
        else:
            status = "pass" if ab["A"]["pass"] else "apart"
        return {**r, "status": status}

    def stage_builds(self, game: str, t_status: str) -> dict:
        """D178's semantics (section 4): in use only with A, B and C passing; a game apart at T (A failed) stays apart
        whatever check C reads, unless acceptance reads unused (the platform)."""
        r = self.steps(game, STEPS_B, BUILD_CAP_S)
        if r["stopped"]:
            return {**r, "status": "not measured"}
        st = {"use": "use", "apart": "apart"}.get(r["steps"]["check_c"]["use"], "unused")
        if t_status == "apart" and st == "use":
            st = "apart"
        return {**r, "status": st}

    def stage_score(self, game: str, spent_s: float) -> dict:
        """Scoring shares the builds' cap (section 9: the r23 rebuild and scores, 2.0 to 3.3 lock hours)."""
        t0 = self.clock()
        self.pipe.over = lambda: spent_s + self.clock() - t0 > BUILD_CAP_S
        try:
            wins, extras = self.pipe.score(self.tag[game])
        except StageStop as e:
            return {"stopped": True, "reason": f"score: {e.reason}", "status": "not measured"}
        if self.pipe.over():
            return {"stopped": True, "reason": "cap: scoring passed 1.5 times the estimate", "status": "not measured"}
        name = f"windows__{self.tag[game]}.json"
        return {"stopped": False, "status": "scored", "record": name,
                "sha256": self.record(name, {"windows": wins, "extras": extras}), "windows": len(wins)}

    def go(self) -> dict:
        n = len(self.games)
        self.say("seal check")
        if self.chain.done("seal") is None:
            self.pipe.tree_clean()
            seal = self.pipe.seal_check()
            if not seal.get("ok"):      # never checkpointed: a procedure stop, resumable once the environment is fixed
                raise SystemExit(f"{WHO}: the seal check failed; fix the environment and resume ({seal.get('problems')})")
            self.chain.append({"kind": "stage", "stage": "seal", "game": None, "outcome": seal})
        T = {}
        for i, g in enumerate(self.games):
            self.say(f"stage T: game {i + 1} of {n}")
            T[g] = self.stage("T", g, lambda g=g: self.stage_t(g))
        gate_arenas = sorted({self.arena[g] for g in self.games if T[g]["status"] == "pass"})
        gate = self.stage("gate", None, lambda: {"passes": len(gate_arenas) >= 2, "arenas": gate_arenas})
        self.say(f"futility gate: {'pass' if gate['passes'] else 'stop'}")
        builds, scores = {}, {}
        if gate["passes"]:
            todo = [g for g in self.games if T[g]["status"] in ("pass", "apart")]
            for i, g in enumerate(todo):
                self.say(f"builds and check C: game {i + 1} of {len(todo)}")
                builds[g] = self.stage("builds", g, lambda g=g: self.stage_builds(g, T[g]["status"]))
            todo = [g for g in todo if builds[g]["status"] in ("use", "apart")]
            for i, g in enumerate(todo):
                self.say(f"scoring: game {i + 1} of {len(todo)}")
                scores[g] = self.stage("score", g, lambda g=g: self.stage_score(g, builds[g]["seconds"]))
        self.say("decision")
        return self.decide(T, gate, builds, scores)

    def decide(self, T: dict, gate: dict, builds: dict, scores: dict) -> dict:
        from tools import p8_level1_decide as D
        from tools.p8_level1_layouts import LAYOUTS12, RULE
        status = {}
        for g in self.games:
            st = T[g]["status"]
            if g in builds:
                st = builds[g]["status"]
            if g in scores and scores[g]["status"] != "scored":
                st = "not measured"
            status[g] = st
        data = {g: self.load_record(scores[g]["record"], scores[g]["sha256"]) for g in scores
                if scores[g]["status"] == "scored"}
        arenas, hidden, apart = {}, {}, {}
        for a in sorted(self.key["arena_homes"]):
            in_use = {self.tag[g]: data[g]["windows"] for g in self.games if self.arena[g] == a and status[g] == "use"}
            v = D.arena_verdict(in_use)
            if in_use:
                extras = [e for g in self.games if self.arena[g] == a and status[g] == "use" for e in data[g]["extras"]]
                v["selection"] = D.selection_shares(extras)
                v["report_only_game_bootstrap"] = D.game_bootstrap(in_use)
                hidden[a] = {"pooled": v.pop("hidden_level2"),
                             "per_game": {t: D.split_rows(D.rows(w))[2] for t, w in in_use.items()}}
            arenas[a] = v
        for g in self.games:
            if status[g] == "apart" and g in data:
                l1, shown, hid = D.split_rows(D.rows(data[g]["windows"]))
                apart[self.tag[g]] = {"arena": self.arena[g], "level1": l1, "printed_level2": shown,
                                      "cells_report_only": D.criteria(l1)}
                hidden.setdefault("apart", {})[self.tag[g]] = hid
        builds_ran = bool(gate["passes"])
        outcome = D.overall(arenas, sorted(self.key["arena_homes"]), builds_ran)
        level2 = {"experiment": EXPERIMENT, "held_back_until": "the end of P8 (seal v4 section 4 G)", "rows": hidden}
        l2_bytes = canonical(level2)
        (self.out / "level2_held_back.json").write_bytes(l2_bytes)
        summary = {
            "experiment": EXPERIMENT, "design": "docs/research/P8_level1_seal.md v4; PLAN.md D229",
            "outcome": outcome, "gate": gate,
            "games": {self.tag[g]: {"arena": self.arena[g], "status": status[g],
                                    "reason": (builds.get(g) or T[g]).get("reason") or (scores.get(g) or {}).get("reason"),
                                    "layout": ((T[g]["steps"].get("layout") or {}).get("chosen"))}
                      for g in self.games},
            "arenas": arenas, "apart": apart,
            "layouts": {"tried_in_order": list(LAYOUTS12), "rule": RULE},
            "printed_level2": "missed rate and matched share, disclosed as a partial Level 2 release (D229, G (i))",
            "level2_file": "level2_held_back.json", "level2_sha256": sha256_bytes(l2_bytes),
            "manifest_sha256": self.key["manifest_sha256"], "power": POWER_NOTE}
        res_bytes = canonical({"summary": summary, "stage_T": T, "builds": builds, "scores": scores})
        (self.out / "result.json").write_bytes(res_bytes)
        summary["result_sha256"] = sha256_bytes(res_bytes)
        summary["chain_head"] = self.chain.append({"kind": "released", "level2_sha256": summary["level2_sha256"],
                                                   "result_sha256": summary["result_sha256"]})
        self.say_(json.dumps({k: summary[k] for k in ("outcome", "gate", "games", "arenas", "apart", "level2_sha256")},
                             indent=1, default=str))
        return summary


# ── the real pipeline (frozen CV python; verified by the rehearsal, section 6 F) ────────────────────────────────────
@contextlib.contextmanager
def sealed_frozen():
    """Inside the Level 1 scorer only: tools.p8_frozen's games() also holds the key's games
    (research_testset.sealed_games), and inject_layouts() adds nothing, so make_reader, sync, direction and label read
    exactly clock_reader's 12 frozen layouts (seal v4 section 3). The module's attributes are replaced for the block
    and restored after it, as tools.p8_multistart.replaced_fit_game replaces fit_game; tools/p8_frozen.py is not
    edited (it is under the scorer pin)."""
    from tools import p8_frozen as F
    from tools.p8_common import dev_games
    from tools.research_testset import sealed_active, sealed_games
    if sealed_active() is None:
        raise SystemExit(f"{WHO}: sealed_frozen runs only inside the Level 1 scorer")
    orig = F.games, F.inject_layouts

    def games() -> dict:
        return {**dev_games(), **sealed_games()}

    def inject_layouts() -> None:
        return None
    F.games, F.inject_layouts = games, inject_layouts
    try:
        yield
    finally:
        F.games, F.inject_layouts = orig
        if (F.games, F.inject_layouts) != orig:
            raise SystemExit(f"{WHO}: tools.p8_frozen was not restored")


@contextlib.contextmanager
def progress_only(log: Path):
    """For the whole scorer: file descriptors 1 and 2 (Python, logging handlers bound to the old streams, and
    subprocesses alike) go to the sealed workspace's log; the yielded say(line) writes to the terminal. So only the
    orchestrator's progress lines, and the result after the "released" record, reach the terminal (section 6)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    term = os.fdopen(os.dup(saved[0]), "w")
    with open(log, "a") as f:
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
        try:
            with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
                yield lambda line: (term.write(line + "\n"), term.flush())
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            for fd in saved:
                os.close(fd)
            term.close()


@contextlib.contextmanager
def quiet(log: Path):
    """Python-level stdout and stderr of the frozen steps go to the sealed workspace's log, never to the terminal
    (progress-only prints)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        yield


def mapped_seconds(P: dict, tag: str) -> float:
    """Check B's mapped running clock: tools.p8_truth_accept.accept's sum over the game's section time maps."""
    return sum(json.loads(p.read_text()).get("mapped_video_s", 0)
               for p in sorted(P["sync"].glob(f"{tag}_s[0-9][0-9]_local_timemap.json")))


class capture_score_window:
    """Within the block, tools.p8_scorecard.score_window is wrapped to keep its first record (the universe and
    coverage counts the decision prints need); score_pair calls it unchanged."""
    def __enter__(self):
        from tools import p8_scorecard as S
        self.S, self.orig, self.rec = S, S.score_window, None

        def wrap(*a, **k):
            full = self.orig(*a, **k)
            if self.rec is None:
                self.rec = full[0]
            return full
        S.score_window = wrap
        return self

    def __exit__(self, *exc):
        self.S.score_window = self.orig
        return False


def window_extras(rec: dict) -> dict:
    return {"window": rec["window"], "truth_frames": rec["truth_frames"], "testable": rec["testable"],
            "live_s": rec["coverage"]["live_s"], "live_wide_s": rec["coverage"]["live_wide_s"]}


class RealPipeline:
    """The frozen steps, in process, on the sealed workspace. Every call is made inside the Level 1 scorer, where
    tools.research_testset lifts the CV guard for the key's own games only and p8_frozen.games() holds them."""

    def __init__(self, key: dict, data_root: Path, work: Path, manifest_path: Path):
        self.key, self.root, self.work, self.manifest_path = key, Path(data_root), Path(work), Path(manifest_path)
        self.meta = {t: dict(m) for t, m in key["games_meta"].items()}
        self.log = self.work / "logs" / "level1_pipeline.log"
        self.P = None
        self.over = lambda: False        # set by Run before each stage: True once the stage's cap has passed

    def setup(self) -> None:
        import clock_reader
        from tools import p8_frozen as F
        from tools.p8_common import check_outside
        from tools.p8_level1_layouts import check_registry
        from tools.research_testset import sealed_active
        if sealed_active() is None:
            raise SystemExit(f"{WHO}: the pipeline runs only inside the Level 1 scorer")
        bad = [v for v in ENV_UNSET if os.environ.get(v)]
        if bad:
            raise SystemExit(f"{WHO}: {bad} must be unset")
        check_outside(self.work)
        os.environ["V3_P8_ROOT"] = str(self.work)
        os.environ.update(ENV_SET)
        check_registry(list(clock_reader.LAYOUTS))
        self.P = F.install_paths(self.work)
        refuse_cv_test([t for t in self.meta], WHO)

    def tree_clean(self) -> None:
        from tools.p8_level1_manifest import tree_problems
        bad = tree_problems()
        if bad:
            raise SystemExit(f"{WHO}: the tree is not clean ({bad[:3]}); a procedure stop, resume after a fix")

    def seal_check(self) -> dict:
        from tools import p8_level1_manifest as M
        b = self.manifest_path.read_bytes()
        if sha256_bytes(b) != self.key["manifest_sha256"]:
            return {"ok": False, "problems": ["the manifest file is not the sealed one"]}
        problems = M.compare(json.loads(b), M.current(self.key))
        return {"ok": not problems, "problems": problems}

    def _done(self, step: str, tag: str, section=None, build=None, res=None) -> None:
        from tools import p8_frozen as F
        F.atomic_write_mk(F.done_path(self.P, step, tag, section, build),
                          json.dumps({"step": step, "tag": tag, "section": section, "result": res}, default=str))

    def _per_section(self, step: str, tag: str, fn, sections: list, build=None) -> dict:
        """fn(section) per section, each retried at most RETRIES times on a frozen build failure (fail_if); -> the
        sections still failing."""
        failed = {}
        for s in sections:
            if self.over():
                raise StageStop(f"cap: {step} passed 1.5 times the estimate")
            for attempt in range(RETRIES + 1):
                try:
                    with quiet(self.log):
                        res = fn(s)
                    self._done(step, tag, s, build, res)
                    failed.pop(s, None)
                    break
                except SystemExit as e:
                    if "window build(s) failed" not in str(e):
                        raise
                    failed[s] = str(e)
        return failed

    def synced(self, tag: str) -> list:
        from tools import p8_frozen as F
        return [s for s in F.sections(self.P, tag) if (self.P["sync"] / f"{s}_local_timemap.json").exists()]

    # stage T
    def identity(self, tag: str) -> dict:
        m = self.meta[tag]
        refuse_cv_test([tag, m["sportvu"], m["video_id"]], WHO)
        if m.get("identity") != "confirmed":
            raise StageStop("identity is not confirmed in the key")
        return {"identity": m["identity"], "source": m.get("identity_source")}

    def prepare(self, tag: str) -> dict:
        from tools import p8_frozen as F
        m = self.meta[tag]
        links = {self.P["video"] / f"{tag}.mp4": self.root / "video" / f"{m['sportvu']}.mp4",
                 self.P["sportvu"] / f"{m['sportvu']}_moments.json": self.root / "sportvu" / f"{m['sportvu']}_moments.json"}
        for dst, src in links.items():
            if not src.is_file():
                raise SystemExit(f"{WHO}: a pinned file is missing under the data root")
            if not dst.exists():
                dst.symlink_to(src)
        with quiet(self.log):
            res = F.step_split(self.P, tag)
        self._done("split", tag, res=res)
        return res

    def layout(self, tag: str) -> dict:
        import clock_reader
        from clock_reader import ClockReader
        from sportvu.prepare import sample_frames
        from tools.p8_frozen import atomic_write
        from tools.p8_level1_layouts import LAYOUTS12, check_registry, choose
        check_registry(list(clock_reader.LAYOUTS))
        readers = {lay: ClockReader(lay) for lay in LAYOUTS12}
        with quiet(self.log):
            rec = choose(sample_frames(tag), lambda lay, fr: readers[lay].read(fr))
        atomic_write(self.P["meta"] / f"{tag}_layout.json", json.dumps(rec, indent=1))
        if not rec["chosen"]:
            raise StageStop("no frozen layout is chosen", {"layout": rec})
        return rec

    def sync(self, tag: str) -> dict:
        from tools import p8_frozen as F
        from tools.p8_truth_accept import BARS
        for s in F.sections(self.P, tag):
            if self.over():
                raise StageStop("cap: sync passed 1.5 times the estimate")
            with quiet(self.log):
                res = F.step_sync(self.P, tag, s)
            self._done("sync", tag, s, res=res)
        mapped = mapped_seconds(self.P, tag)
        if mapped < BARS["mapped_s_min"]:
            raise StageStop("mapped running clock under check B's bar", {"mapped_s": mapped})
        return {"mapped_s": mapped}

    def direction(self, tag: str) -> dict:
        from tools import p8_frozen as F
        failed = self._per_section("direction", tag, lambda s: F.step_direction(self.P, tag, s), self.synced(tag))
        if failed:
            raise StageStop("direction builds failed after retries", {"sections": sorted(failed)})
        return {"sections": len(self.synced(tag))}

    def mirror(self, tag: str) -> dict:
        from tools import p8_frozen as F
        with quiet(self.log):
            res = F.step_mirror(self.P, tag)
        self._done("mirror", tag, res=res)
        if res.get("status") != "ok":
            raise StageStop("the frozen mirror vote does not resolve", {"mirror": res})
        return res

    def label(self, tag: str) -> dict:
        from tools import p8_frozen as F
        if os.environ.get("COURT_GRID_WEIGHTS"):
            raise SystemExit(f"{WHO}: COURT_GRID_WEIGHTS is set before a label build")
        secs = self.synced(tag)
        failed = self._per_section("label", tag, lambda s: F.step_label(self.P, tag, s), secs)
        wins = F.label_windows(self.P, tag)
        lb = self.P["label_build"]
        bad = [w["window"] for w in wins if not (lb / (w["window"] + "_frames.json")).exists()
               and not F.gate_empty_path(lb, w["window"]).exists()]
        share = len(bad) / len(wins) if wins else 1.0
        if share > LABEL_FAIL_MAX:
            raise StageStop("more than 10 percent of windows failed to build", {"failed_share": share})
        if failed:
            raise StageStop("label builds failed after retries; the fit cannot be complete (check B)",
                            {"failed_share": share, "sections": sorted(failed)})
        return {"windows": len(wins), "failed_share": share}

    def fit(self, tag: str) -> dict:
        with quiet(self.log):
            return multipool_v1(self.P, tag, self.work / "multistart" / tag)

    def accept_ab(self, tag: str) -> dict:
        from tools.p8_truth_accept import check_a, check_b
        result = json.loads((self.P["labels"] / f"{tag}_result.json").read_text())
        return {"A": check_a(result), "B": check_b(result, mapped_seconds(self.P, tag))}

    # builds
    def rebuild(self, tag: str) -> dict:
        from tools import p8_frozen as F
        before = os.environ.get("COURT_GRID_WEIGHTS")
        try:
            failed = self._per_section("rebuild", tag, lambda s: F.step_rebuild(self.P, tag, s, "r23"),
                                       self.synced(tag), build="r23")
        finally:
            if before is None:
                os.environ.pop("COURT_GRID_WEIGHTS", None)
            else:
                os.environ["COURT_GRID_WEIGHTS"] = before
        if failed:
            raise StageStop("r23 rebuilds failed after retries", {"sections": sorted(failed)})
        return {"sections": len(self.synced(tag))}

    def check_c(self, tag: str) -> dict:
        from tools import p8_truth_accept as TA
        from tools import p8_truth_v2 as TV
        with quiet(self.log):
            TV.cmd_measure_dev(argparse.Namespace(tag=tag))
            out = TA.accept(tag, self.work)
        return out

    # scoring
    def score(self, tag: str) -> tuple:
        with quiet(self.log):
            return score_windows(self.P, tag, self.over)


def score_windows(P: dict, tag: str, over=lambda: False) -> tuple:
    """Every scored window of a game's builds/r23 through tools.p8_resetfix.score_pair, as tools.p8_rebaseline scored
    D202 (window order, context, both arms the composite) -> (window records, per-window extras). Also the exact
    replay of section 6 F (1) on a development game's stored artifacts."""
    from sportvu import bench as B
    from sportvu.sync import MIRRORS
    from tools import p8_frozen as F
    from tools import p8_scorecard as S
    from tools.p8_resetfix import score_pair
    refuse_cv_test([tag], WHO)
    g = F.game_of(tag)
    S.load_fixed_constants()
    mirror = F.mirror_of(P, tag)
    mom = S.Moments(json.loads((P["sportvu"] / f"{g['sportvu']}_moments.json").read_text())["moments"])
    ctx = {"mom": mom, "mirror": mirror, "refs": B.References(), "events": S.pbp_events(g["sportvu"]),
           "fx": MIRRORS[mirror][0], "fy": MIRRORS[mirror][1]}
    comp = P["builds"] / "r23"
    wins = sorted((w for w in F.label_windows(P, tag) if (comp / f"{w['window']}_frames.json").exists()),
                  key=lambda w: w["window"])
    stems = {p.name[:-len(".jsonl")] for p in (P["labels"] / tag).glob(f"{tag}_s*.jsonl")}
    if stems != {w["window"] for w in wins}:
        raise StageStop("the truth's label windows are not the scored windows",
                        {"labels": len(stems), "scored": len(wins)})
    recs, extras = [], []
    for w in wins:
        if over():
            raise StageStop("cap: scoring passed 1.5 times the estimate")
        side = json.loads((comp / f"{w['window']}_frames.json").read_text())
        with capture_score_window() as cap:
            recs.append(score_pair(P, tag, w, {"r23": comp, "new": comp}, {"r23": side, "new": side}, ctx)["r23"])
        extras.append(window_extras(cap.rec))
    return recs, extras


def multipool_v1(P: dict, tag: str, d: Path) -> dict:
    """The camera fit, multipool v1 (D199): tools.p8_multistart's stage 1 procedure (its seed sets, chunks, kill rule 1,
    J, selection and stability) on this game's label builds, then tools.p8_frozen.step_fit with fit_game replaced by
    the truth set's selection (tools.p8_multistart.replaced_fit_game). Not stable, or a failed fit -> StageStop."""
    import numpy as np
    from sportvu import camera as cam
    from sportvu.sync import SportVUIndex
    from tools import p8_frozen as F
    from tools import p8_multistart as M
    from tools.p8_cha_fit import inits_of
    from tools.p8_common import atomic_write
    g = F.game_of(tag)
    mirror = F.mirror_of(P, tag)
    index = SportVUIndex(json.loads((P["sportvu"] / f"{g['sportvu']}_moments.json").read_text())["moments"])
    secs = [s for s in F.sections(P, tag) if (P["sync"] / f"{s}_local_timemap.json").exists()]
    wins = [w for s in secs for w in F.label_windows(P, tag, s)]
    refuse_cv_test([w["window"] for w in wins], WHO)
    frames = M.build_inputs(P, wins, index, mirror, P["label_build"])
    inits = inits_of(frames)
    if not inits:
        raise StageStop("no camera init frame")
    init_frames = [fr for fr, _ in inits]
    C0 = np.median(np.array([p[2] for _, p in inits]), axis=0)
    d.mkdir(parents=True, exist_ok=True)
    fh = M.keys_hash(frames)
    runs = {}
    for set_name, seeds in M.SEED_SETS.items():
        for seed in seeds:
            rp = d / f"seed_{seed:02d}.json"
            if rp.exists():
                r = json.loads(rp.read_text())
                stale = M.stale_run(r, fh, C0, len(inits))
                if stale:
                    raise SystemExit(f"{WHO}: {rp.name} is stale ({stale})")
                runs[seed] = r
                continue
            fz = cam.fit_game(frames, seed=seed)
            pool = M.pool_of(inits, seed)
            resid, _ = M.problem(pool)
            x0 = M.start_vector(pool, C0)
            first, x1 = M.run_chunks(pool, x0, 1)
            diff = float(np.linalg.norm(np.asarray(first[0]["C"]) - np.asarray(fz["C"])))
            if diff > M.REPRO_FT:
                raise StageStop("multipool kill rule 1: the first chunk does not reproduce fit_game", {"seed": seed})
            rest, x = M.run_chunks(pool, x1, M.CHUNKS - 1)
            chunks = first + rest
            jr = M.common_objective(x[:3], init_frames)
            r = {"seed": seed, "set": set_name, "frames_hash": fh, "C": x[:3].tolist(), "C0": C0.tolist(), "J": jr["J"],
                 "fit_frame_failed": jr["fit_frame_failed"],
                 "report_only_all_inits_median_px": jr["report_only_all_inits_median_px"],
                 "pooled_median_px": chunks[-1]["pooled_median_px"],
                 "pooled_median_px_at_start": round(float(np.median(np.abs(resid(x0)))), 2),
                 "cost": chunks[-1]["cost"], "converged_at_chunk": M.converged_at(chunks),
                 "first_chunk_vs_fit_game_ft": diff, "inits": len(inits), "pooled_frames": len(pool), "chunks": chunks}
            atomic_write(rp, json.dumps(r, indent=1))
            runs[seed] = r
    if any(not np.isfinite(r["J"]) or r["fit_frame_failed"] for r in runs.values()):
        raise StageStop("multipool: invalid J")
    sel = {name: M.select([runs[s] for s in seeds]) for name, seeds in M.SEED_SETS.items()}
    sidecars = {}
    for w in wins:
        sp = P["label_build"] / (w["window"] + "_frames.json")
        if sp.exists():
            sidecars[w["window"]] = {int(r["frame"]): r["boxes"] for r in json.loads(sp.read_text())["frames"]}
    maps = {name: M.foot_maps(r["C"], init_frames, M.per_frame(r["C"], init_frames), sidecars)
            for name, r in sel.items()}
    stab = M.stability(maps)
    rec = {"frames_hash": fh, "C0": C0.tolist(), "inits": len(inits), "stability": stab,
           "selected": {name: {k: r[k] for k in ("seed", "C", "J", "pooled_median_px", "pooled_median_px_at_start",
                                                 "cost", "converged_at_chunk", "report_only_all_inits_median_px",
                                                 "pooled_frames", "inits")} for name, r in sel.items()}}
    atomic_write(d / "multipool.json", json.dumps(rec, indent=1, default=str))
    if not stab["passes"]:
        raise StageStop("multipool: the selections are not stable; no truth is written", {"stability": stab})
    marker = d / "truth_done.json"
    if marker.exists():                  # a resume after the truth was written and before its checkpoint
        done = json.loads(marker.read_text())
        if done.get("frames_hash") == fh:
            return done["out"]
    result = M.truth_result(rec["selected"]["truth"], rec)
    try:                                 # step_fit rewrites every label file of the game, so a rerun is whole
        with M.replaced_fit_game(result, fh) as rp:
            res = F.step_fit(P, tag)
    except SystemExit as e:
        raise StageStop(f"fit failed: {e}")
    out = {"fit_step": res, "fit_game_calls": rp.calls, "stable": True, "seed": rec["selected"]["truth"]["seed"]}
    atomic_write(marker, json.dumps({"frames_hash": fh, "out": out}, default=str))
    return out


# ── the rehearsal's first two steps (section 6 F (1) and (2)), on development games' stored D202 artifacts ────────
REPLAY_GAMES = ("gsw_bkn_2015", "gsw_cha_2016")      # D202's pooled development games, current truth in work_ms


def stored_windows(ref: Path, game: str) -> dict:
    """D202's stored per-window records of a game's current truth (tools.p8_rebaseline score__<game>__current.json)."""
    return json.loads((ref / "rebaseline" / f"score__{game}__current.json").read_text())["windows"]


def replay(game: str) -> dict:
    """F (1): score_windows and the decision code's aggregation on the game's stored D202 artifacts (the reference
    root's builds and clips, work_ms's current truth) must reproduce D202's per-window records and rows bit for bit.
    V3_P8_ROOT must be the reference root, as tools.p8_rebaseline ran."""
    from tools import p8_frozen as F
    from tools.p8_common import guard, p8_root
    from tools.p8_rebaseline import roots, unit_rows
    if game not in REPLAY_GAMES:
        raise SystemExit(f"{WHO}: replay is for {REPLAY_GAMES} only")
    refuse_cv_test([game], WHO)
    guard([game], WHO)
    r = roots()
    if p8_root().resolve() != r["ref"].resolve():
        raise SystemExit(f"{WHO}: V3_P8_ROOT must be the reference root")
    stored = stored_windows(r["ref"], game)
    P = {**F.install_paths(r["ref"]), "labels": r["ms"] / "labels"}
    recs, extras = score_windows(P, game)
    mine = {e["window"]: json.loads(json.dumps(rec)) for e, rec in zip(extras, recs)}
    differ = sorted(k for k in set(mine) | set(stored) if mine.get(k) != stored.get(k))
    d202 = unit_rows([stored[k] for k in sorted(stored)])
    from tools import p8_level1_decide as D
    ours = D.rows([mine[k] for k in sorted(mine)])
    rows_differ = sorted(k for k in d202 if json.dumps(d202[k], sort_keys=True) != json.dumps(ours.get(k), sort_keys=True))
    return {"game": game, "windows": len(mine), "stored_windows": len(stored), "windows_differ": differ,
            "rows_differ": rows_differ, "passes": not differ and not rows_differ}


def pool() -> dict:
    """F (2): the arena-pooled bootstrap and coverage interval on gsw_cha_2016 and gsw_bkn_2015's stored current
    windows as one two-game "arena" (report only; checked against the hand-computable tests)."""
    from tools.p8_common import guard
    from tools.p8_rebaseline import roots
    from tools import p8_level1_decide as D
    refuse_cv_test(list(REPLAY_GAMES), WHO)
    guard(list(REPLAY_GAMES), WHO)
    ref = roots()["ref"]
    games = {g: [w for _, w in sorted(stored_windows(ref, g).items())] for g in REPLAY_GAMES}
    v = D.arena_verdict(games)
    v["report_only_game_bootstrap"] = D.game_bootstrap(games)
    return {"games": list(REPLAY_GAMES), "rehearsal": "seal v4 section 6 F (2)", "arena": v}


# ── the scorer and the command line ─────────────────────────────────────────────────────────────────────────────────
def default_work(data_root: Path) -> Path:
    return Path(data_root) / "work"


def make_scorer(root: Path, work: Path, manifest_path: Path, resume: bool):
    """The function passed to score_once or resume_once, with the data root that main passes to them as data_root (so
    every pinned file under it was hashed against the key before the scorer starts). Inside it, and only there, the
    key is read (research_testset.sealed_active)."""
    def scorer(games):
        from tools.research_testset import sealed_active
        key = sealed_active()
        if key is None or sorted(games) != sorted(key["games"]):
            raise SystemExit(f"{WHO}: the scorer runs only on the Level 1 key")
        w = Path(work)
        pipe = RealPipeline(key, root, w, manifest_path)
        with progress_only(w / "logs" / "level1_terminal.log") as say, sealed_frozen():
            pipe.setup()
            return Run(key, pipe, w / "level1", resume=resume, say=say).go()
    return scorer


def main(argv=None) -> int:
    from tools import research_testset as R
    ap = argparse.ArgumentParser(prog=f"python -m {WHO}")
    ap.add_argument("command", choices=("run", "resume", "replay", "pool", "key"))
    ap.add_argument("--game", default="gsw_bkn_2015", help="replay: the development game")
    ap.add_argument("--spec", default=None, help="key: a JSON spec (games_meta, arena_homes, root, files, "
                                                 "manifest_sha256) for a temporary key, never the committed test set")
    ap.add_argument("--experiment", default=EXPERIMENT)
    ap.add_argument("--testset", default=None)
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--manifest", default=str(Path(__file__).resolve().parents[1] / "reports" / "research"
                                              / "p8_level1_manifest.json"))
    a = ap.parse_args(argv)
    if a.command in ("replay", "pool"):
        out = replay(a.game) if a.command == "replay" else pool()
        name = f"p8_level1_rehearsal_{a.command}.json"
        p = Path(__file__).resolve().parents[1] / "reports" / "research" / name
        p.write_text(json.dumps(out, indent=1, default=str) + "\n")
        print(json.dumps({k: out[k] for k in out if k != "arena"}, indent=1, default=str))
        return 0
    if a.command == "key":
        if not a.testset:
            raise SystemExit(f"{WHO}: key needs --testset, a temporary test set")
        spec = json.loads(Path(a.spec).read_text())
        src = R.build_level1_key(spec["games_meta"], spec["arena_homes"], spec["root"], spec["files"],
                                 spec["manifest_sha256"])
        R.add_level1_key(src, a.testset)
        print(json.dumps({"testset": Path(a.testset).name, "games": len(src["games"]), "sha256": src["sha256"]}))
        return 0
    root = Path(a.data_root) if a.data_root else R.level1_root()
    work = Path(a.work) if a.work else default_work(root)
    chain = work / "level1" / "chain.jsonl"
    if a.command == "run":
        if chain.exists():               # refused before score_once, so no entry is written
            raise SystemExit(f"{WHO}: a checkpoint chain exists; a fresh run never meets one (use resume)")
        scorer = make_scorer(root, work, Path(a.manifest), resume=False)
        R.score_once(a.experiment, LEVEL1, scorer, testset_path=a.testset, ledger_path=a.ledger, data_root=root)
    else:
        scorer = make_scorer(root, work, Path(a.manifest), resume=True)
        R.resume_once(a.experiment, LEVEL1, scorer, chain, testset_path=a.testset,
                      ledger_path=a.ledger, data_root=root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
