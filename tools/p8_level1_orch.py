"""tools/p8_level1_orch.py: the Level 1 orchestrator (PLAN.md D229; docs/research/P8_level1_seal.md v4 sections 4, 6
and 7). Written and tested; it runs on the sealed key only after the rehearsal, its review and Lucien's word.

    <frozen CV python> -m tools.p8_level1_orch run    [--testset F --ledger F --data-root D --work D --manifest F]
    <frozen CV python> -m tools.p8_level1_orch resume [same]
    python3 -m export.heavy --name "p8 level1 s1" -- <one of the above>       (one lock job for the whole run)

Before score_once writes its "started" entry, main runs every precondition through research_testset.preflight: the
environment, the interpreter and its imports, the workspace outside the repository and DATA_ROOT, the 12 layouts, the
workspace paths, the CV guard on the tags, the rulings, the process lock and the full seal check. Then the whole
orchestrator is the scorer function passed to score_once (section 6). The scorer's first act is the chain's genesis
record; then, in order,
  seal    the seal check again, on every start, fresh or resumed (never skipped by a checkpoint): the manifest's
          sha256 is the key's, its ledger name is EXPERIMENT, the tracked files (but an allowlist) and the models,
          constants, libraries, machine and play-by-play match it, HEAD descends from its commit, and each game's
          SportVU archive has its git blob; the tree is clean before every stage;
  T       per game: identity (X2), prepare (link the pinned moments, split the pinned video atomically), the 12-layout
          check (tools.p8_level1_layouts, never step_layout or inject_layouts), sync with check B's mapped-seconds bar,
          direction, the mirror vote, the label builds (r23 detector on CPU, the tracker reset fix), the camera fit
          (multipool v1, D199) and acceptance A and B (tools.p8_truth_accept BARS);
  gate    the futility gate (D227 (2)): at least 2 arenas with a game passing T, else "Level 1 not shown on S1" and
          no build;
  builds  per game that passed B: the r23 rebuild, then check C (tools.p8_truth_v2 measure-dev and
          tools.p8_truth_accept, unchanged);
  score   per game in use or apart: the pinned scorer through tools.p8_resetfix.score_pair, as D202 scored;
  decide  tools.p8_level1_decide: arena-pooled rows, cells and verdicts; the Level 2 file, hashed; the release written
          into the chain and the ledger entry before anything is printed.
Each stage of each game starts with a dated record and ends with a hashed checkpoint (the chain,
research_testset.read_chain), whose length and head the ledger entry keeps. The checkpoints of T and the builds hash
the files later stages read, checked before those stages. Nothing but progress is printed (stage names, "game i of n"
over every game, the gate's pass or stop, elapsed lock time) until the release; then the result is printed.
resume_once continues a started entry from the chain (E (i)).

Definitions (section 6): a kill (a stage's own outcome) reads "not measured" and is never diagnosed; a procedure
failure (a crash, out of memory, power loss, a hang, a tree, seal, pin or file check) leaves the entry "started" for
resume_once. Any other error in a game's stage is retried once and then follows ruling X1.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

from tools.research_testset import LEVEL1, refuse_cv_test

WHO = "tools.p8_level1_orch"
EXPERIMENT = "level1_s1"
REPO = Path(__file__).resolve().parents[1]
# Rulings for Lucien (pending). The run refuses to start while either is None; tests cover both branches.
#   X1: a game whose stage raises the same non-kill error twice: "a" reads "not measured: error" and the run goes on;
#       "b" is a procedure failure (the run stops for a reviewed fix and resume_once).
#   X2: S1's four original games: "a" runs the identity pass's frozen rule (3 moments, exactly one meeting) in stage T,
#       a fail reads unused; "b" lets D85's selection stand as their identity. The admitted game uses its record.
RULING_X1 = None
RULING_X2 = None
# Section 9: stage T is 2.9 to 5.2 lock hours a game and the builds with scores 2.0 to 3.3; each stops at 1.5 times its
# upper estimate (section 3's 1.5 times lock rule), and the stopped game reads "not measured". Elapsed time counts from
# the stage's dated start record, across a resume.
T_CAP_S = 1.5 * 5.2 * 3600
BUILD_CAP_S = 1.5 * 3.3 * 3600
LABEL_FAIL_MAX = 0.10                    # section 3: more than 10 percent of windows failing to build kills the game
LABEL_KILL_NOTE = ("the 10 percent label kill is effectively 0 percent: tools.p8_frozen.step_fit needs every synced "
                   "section labelled, so a section still failing after its retries leaves the game without a complete "
                   "fit (check B)")
RETRIES = 2                              # a failing section step is retried at most twice (tools/p8_truth_cpu.sh)
RSS_STOP_MB = 12 * 1024                  # the 16 GB Mac: a procedure stop above 12 GB resident (CLAUDE.md rule 7)
STEPS_T = ("identity", "prepare", "layout", "sync", "direction", "mirror", "label", "fit", "accept_ab")
STEPS_B = ("rebuild", "check_c")
ENV_SET = {"P8_DEVICE_DETECTOR": "cpu", "P8_TRACKER_RESET_FIX": "1"}
ENV_UNSET = ("P8_DEVICE", "P8_DEVICE_COURT", "P8_DEVICE_GATE", "P8_MPS_CLIP_FIX", "TRACKER_REID", "COURT_GRID_WEIGHTS")
IMPORTS = ("clock_reader", "easyocr", "torch", "ultralytics", "cv2", "sportvu.camera", "sportvu.autolabel",
           "sportvu.local_sync", "sportvu.direction", "sportvu.prepare", "tools.p8_frozen", "tools.p8_multistart",
           "tools.p8_truth_v2", "tools.p8_truth_accept", "tools.p8_resetfix", "tools.p8_scorecard", "tools.p8_identity")
POWER_NOTE = ("Power and what S1 can support: docs/research/P8_level1_seal.md section 5 (closer to a threshold than "
              "about 2 SE, inconclusive is the expected reading; per arena, accepted-truth frames of these broadcasts, "
              "within-game window intervals, Mac only)")
# Section 6 F (3): the whole path on the development re-upload, with tolerances written before it runs
REHEARSAL_TOL = {"position_p50_ft": (1.593, 0.10), "position_p90_ft": (3.430, 0.25)}
REHEARSAL_COVERAGE_MIN = 0.95
REHEARSAL_REGISTERED_LAYOUT = "csn_ba16_720"
GATE_MIN_ARENAS = 2                      # D227 (2); the rehearsal's one-game key (identity by hand) uses 1
# The development range printed beside the truth share and live-wide share (D202's current truths of the two pooled
# GSW development games, measured by the rehearsal's replay of their stored D202 artifacts and committed there)
REPLAY_GAMES = ("gsw_bkn_2015", "gsw_cha_2016")
DEV_RANGE_SOURCES = {g: f"reports/research/p8_level1_rehearsal_replay_{g}.json" for g in REPLAY_GAMES}


class StageStop(Exception):
    """A kill or a stage's own negative outcome: the game reads status ("not measured", or "unused" for an identity
    fail), never a procedure failure."""
    def __init__(self, reason: str, values: dict | None = None, status: str = "not measured"):
        super().__init__(reason)
        self.reason, self.values, self.status = reason, values or {}, status


class ProcedureStop(SystemExit):
    """A tree, seal, pin, memory or file check, or an X1 (b) error: never caught per game; the entry stays started."""


KEEP_RAISING = (KeyboardInterrupt, MemoryError, ProcedureStop, GeneratorExit)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(p: Path) -> str:
    """git's blob id of a file (the SportVU archive pins of the key are git blob ids)."""
    h = hashlib.sha1(b"blob %d\0" % p.stat().st_size)
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, indent=1, default=str).encode()


def write_durable(path: Path, b: bytes) -> None:
    """Write, fsync, rename into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)


# ── the checkpoint chain ────────────────────────────────────────────────────────────────────────────────────────────
class Chain:
    """One JSON line per record, each hashing the previous one (research_testset.chain_hash). A fresh run refuses an
    existing chain; a resume reads and checks it (read_chain: a torn last line ends it and is rewritten away), refuses a
    released one and a foreign genesis. on_append(n, head) runs after every durable append (the ledger keeps them)."""

    def __init__(self, path: Path, manifest_sha256: str, resume: bool, on_append=None):
        from tools.research_testset import read_chain
        self.path, self.on_append = Path(path), on_append
        genesis = f"genesis:{manifest_sha256}"
        if resume:
            self.recs = read_chain(self.path)
            if not self.recs or self.recs[0]["prev"] != genesis:
                raise ProcedureStop(f"{WHO}: the checkpoint chain does not start from this manifest")
            if any(r["body"].get("kind") == "released" for r in self.recs):
                raise ProcedureStop(f"{WHO}: output was already released; nothing to resume")
            lines = [ln for ln in self.path.read_text().splitlines() if ln.strip()]
            if len(lines) != len(self.recs):          # a torn last line: rewrite the whole records only
                write_durable(self.path, "".join(json.dumps(r, sort_keys=True) + "\n" for r in self.recs).encode())
        else:
            if self.path.exists() and self.path.read_text().strip():
                raise ProcedureStop(f"{WHO}: a checkpoint chain already exists at the start of a fresh run")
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
        if self.on_append:
            self.on_append(len(self.recs), rec["hash"])
        return rec["hash"]

    def append(self, body: dict) -> str:
        return self._write(self.recs[-1]["hash"], body)

    def find(self, kind: str, stage: str | None = None, game: str | None = None) -> dict | None:
        for r in self.recs:
            b = r["body"]
            if b.get("kind") == kind and b.get("stage") == stage and b.get("game") == game:
                return b
        return None

    def done(self, stage: str, game: str | None = None) -> dict | None:
        return self.find("stage", stage, game)

    @property
    def head(self) -> str:
        return self.recs[-1]["hash"]


# ── the run ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def arena_of(game: str, arena_homes: dict) -> str:
    home = game.split(".")[-1]
    hits = [a for a, hs in arena_homes.items() if home in hs]
    if len(hits) != 1:
        raise ProcedureStop(f"{WHO}: a game is in {len(hits)} of the key's arenas")
    return hits[0]


def rehearsal_verdict(summary: dict) -> dict:
    """Section 6 F (3), judged by the code: one game, in use (A, B and C pass), p50 within 0.10 ft of 1.593, p90 within
    0.25 ft of 3.430, coverage at least 0.95; the layout the 12-layout check chose against the registered one."""
    games = summary["games"]
    if len(games) != 1:
        return {"passes": False, "why": "the rehearsal names one game"}
    tag, g = next(iter(games.items()))
    out = {"game": tag, "status": g["status"], "abc_pass": g["status"] == "use",
           "layout_chosen": g.get("layout"), "layout_registered": REHEARSAL_REGISTERED_LAYOUT,
           "layout_same_as_registered": g.get("layout") == REHEARSAL_REGISTERED_LAYOUT, "checks": {}}
    rows = ((summary["arenas"].get(g["arena"]) or {}).get("per_game") or {}).get(tag, {}).get("level1") or {}
    for k, (ref, tol) in REHEARSAL_TOL.items():
        v = (rows.get(k) or {}).get("value")
        out["checks"][k] = {"value": v, "reference": ref, "tolerance": tol,
                            "pass": v is not None and abs(v - ref) <= tol}
    cov = (rows.get("coverage") or {}).get("value")
    out["checks"]["coverage"] = {"value": cov, "minimum": REHEARSAL_COVERAGE_MIN,
                                 "pass": cov is not None and cov >= REHEARSAL_COVERAGE_MIN}
    out["passes"] = out["abc_pass"] and all(c["pass"] for c in out["checks"].values())
    return out


class Run:
    def __init__(self, key: dict, pipe, out: Path, resume: bool = False, clock=time.time, say=None, log=None,
                 x1=None, hooks=None, dev_range=None):
        self.key, self.pipe, self.out, self.clock = key, pipe, Path(out), clock
        self.say_ = say or (lambda line: print(line, flush=True))
        self.errlog = Path(log) if log else self.out.parent / "logs" / "level1_errors.log"
        self.x1, self.hooks, self.dev_range = x1, hooks, dev_range
        self.t0 = clock()
        self.chain = Chain(self.out / "chain.jsonl", key["manifest_sha256"], resume,
                           on_append=(hooks.checkpoint if hooks else None))
        self.games = sorted(key["games"])
        self.tag = dict(key["tags"])
        meta = key["games_meta"].values()
        self.rehearsal = bool(meta) and all(m.get("identity") == "by_hand_rehearsal" for m in meta)
        self.gate_min = 1 if self.rehearsal else GATE_MIN_ARENAS
        self.arena = {g: arena_of(g, key["arena_homes"]) for g in self.games}

    def say(self, what: str) -> None:
        self.say_(f"[{WHO}] {what} (lock {round((self.clock() - self.t0) / 3600, 2)} h)")

    def log_error(self, where: str) -> None:
        """The traceback of the error being handled, to the sealed log only."""
        self.errlog.parent.mkdir(parents=True, exist_ok=True)
        with open(self.errlog, "a") as f:
            f.write(f"--- {time.strftime('%Y-%m-%dT%H:%M:%S')} {where}\n{traceback.format_exc()}\n")

    def mem(self, where: str) -> None:
        m = getattr(self.pipe, "mem", None)
        if m:
            m(where)

    def record(self, name: str, obj) -> str:
        """Write a record file next to the chain, durably; -> its sha256 (kept in the checkpoint)."""
        b = canonical(obj)
        write_durable(self.out / "records" / name, b)
        return sha256_bytes(b)

    def load_record(self, name: str, sha: str):
        p = self.out / "records" / name
        if not p.exists() or sha256_bytes(p.read_bytes()) != sha:
            raise ProcedureStop(f"{WHO}: the record {name} does not match its checkpoint")
        return json.loads(p.read_text())

    def started_at(self, stage: str, game: str) -> float:
        """The stage's dated start record (written once; a resume keeps the first)."""
        b = self.chain.find("start", stage, game)
        if b is None:
            at = self.clock()
            self.chain.append({"kind": "start", "stage": stage, "game": game, "at": at})
            return at
        return float(b["at"])

    def stage(self, stage: str, game: str | None, fn) -> dict:
        """A checkpointed stage: the recorded outcome on resume, else fn() then a checkpoint."""
        b = self.chain.done(stage, game)
        if b is not None:
            return b["outcome"]
        self.pipe.tree_clean()
        self.mem(f"before {stage} {game or ''}")
        out = fn()
        self.chain.append({"kind": "stage", "stage": stage, "game": game, "outcome": out})
        self.mem(f"after {stage} {game or ''}")
        return out

    def attempt(self, where: str, fn):
        """-> ("ok", value) | ("stop", StageStop) | ("error", text). A non-kill error is logged and retried once; the
        second follows X1: "a" returns the error, anything else raises a procedure failure."""
        errors = []
        for _ in range(2):
            try:
                return "ok", fn()
            except StageStop as e:
                return "stop", e
            except KEEP_RAISING:
                raise
            except BaseException as e:            # noqa: B036 (SystemExit from frozen steps included, on purpose)
                self.log_error(where)
                errors.append(type(e).__name__)
        if self.x1 == "a":
            return "error", f"{where} raised twice ({', '.join(errors)}); see the sealed log"
        raise ProcedureStop(f"{WHO}: procedure failure: {where} raised twice (X1 (b)); see the sealed log")

    def steps(self, game: str, names: tuple, cap_s: float, stage: str) -> dict:
        """Run the steps of one stage for one game. A StageStop, the cap (the pipeline checks pipe.over() between
        sections and windows, this loop between steps) or an X1 (a) error ends it. A stage whose steps all finished
        keeps its outcome. -> {"stopped", "reason", "status", "steps", "seconds"}."""
        t0, tag, res = self.started_at(stage, game), self.tag[game], {}
        self.pipe.over = lambda: self.clock() - t0 > cap_s

        def done(stopped, reason, status=None):
            return {"stopped": stopped, "reason": reason, "status": status, "steps": res,
                    "seconds": self.clock() - t0}
        for name in names:
            if self.pipe.over():
                return done(True, f"cap: {name} not started within 1.5 times the estimate", "not measured")
            kind, v = self.attempt(f"{stage} {tag} {name}", lambda name=name: getattr(self.pipe, name)(tag))
            if kind == "ok":
                res[name] = v or {}
            elif kind == "stop":
                res[name] = {"stop": v.reason, **v.values}
                return done(True, f"{name}: {v.reason}", v.status)
            else:
                res[name] = {"error": v}
                return done(True, f"{name}: error", "not measured: error")
        return done(False, None)

    def stage_t(self, game: str) -> dict:
        r = self.steps(game, STEPS_T, T_CAP_S, "T")
        if not r["stopped"]:
            ab = r["steps"]["accept_ab"]
            r["status"] = "unused" if not ab["B"]["pass"] else ("pass" if ab["A"]["pass"] else "apart")
        r["files"] = self.pipe.files(self.tag[game], "T") if r["status"] in ("pass", "apart") else {}
        return r

    def stage_builds(self, game: str, t_status: str) -> dict:
        """D178's semantics (section 4): in use only with A, B and C passing; a game apart at T (A failed) stays apart
        whatever check C reads, unless acceptance reads unused (the platform)."""
        r = self.steps(game, STEPS_B, BUILD_CAP_S, "builds")
        if not r["stopped"]:
            st = {"use": "use", "apart": "apart"}.get(r["steps"]["check_c"]["use"], "unused")
            r["status"] = "apart" if (t_status == "apart" and st == "use") else st
        r["files"] = self.pipe.files(self.tag[game], "builds") if r["status"] in ("use", "apart") else {}
        return r

    def stage_score(self, game: str, builds_s: float) -> dict:
        """Scoring shares the builds' cap (section 9: the r23 rebuild and scores, 2.0 to 3.3 lock hours)."""
        t0, tag = self.started_at("score", game), self.tag[game]
        self.pipe.over = lambda: builds_s + self.clock() - t0 > BUILD_CAP_S
        kind, v = self.attempt(f"score {tag}", lambda: self.pipe.score(tag))
        if kind == "stop":
            return {"stopped": True, "reason": f"score: {v.reason}", "status": v.status}
        if kind == "error":
            return {"stopped": True, "reason": "score: error", "status": "not measured: error", "error": v}
        wins, extras = v
        name = f"windows__{tag}.json"
        return {"stopped": False, "status": "scored", "record": name,
                "sha256": self.record(name, {"windows": wins, "extras": extras}), "windows": len(wins)}

    def check_files(self, game: str, stage: str, want: dict) -> None:
        """The files a later stage reads still hash as at the stage's checkpoint."""
        now = self.pipe.files(self.tag[game], stage)
        if now != want:
            bad = sorted(k for k in set(now) | set(want) if now.get(k) != want.get(k))
            raise ProcedureStop(f"{WHO}: {len(bad)} file(s) of {stage} changed since its checkpoint")

    def seal(self) -> None:
        """The seal check on every start, fresh or resumed; a failure is never checkpointed."""
        self.pipe.tree_clean()
        s = self.pipe.seal_check()
        if not s.get("ok"):
            raise ProcedureStop(f"{WHO}: the seal check failed; fix the environment and resume ({s.get('problems')})")
        self.chain.append({"kind": "seal", "outcome": s, "at": self.clock()})

    def go(self) -> dict:
        n = len(self.games)
        self.say("seal check")
        self.seal()
        T = {}
        for i, g in enumerate(self.games):
            self.say(f"stage T: game {i + 1} of {n}")
            T[g] = self.stage("T", g, lambda g=g: self.stage_t(g))
        gate_arenas = sorted({self.arena[g] for g in self.games if T[g]["status"] == "pass"})
        gate = self.stage("gate", None, lambda: {"passes": len(gate_arenas) >= self.gate_min, "arenas": gate_arenas,
                                                 "min_arenas": self.gate_min})
        self.say(f"futility gate: {'pass' if gate['passes'] else 'stop'}")
        builds, scores = {}, {}
        if gate["passes"]:
            for i, g in enumerate(self.games):
                self.say(f"builds and check C: game {i + 1} of {n}")
                if T[g]["status"] in ("pass", "apart"):
                    self.check_files(g, "T", T[g]["files"])
                    builds[g] = self.stage("builds", g, lambda g=g: self.stage_builds(g, T[g]["status"]))
            for i, g in enumerate(self.games):
                self.say(f"scoring: game {i + 1} of {n}")
                if g in builds and builds[g]["status"] in ("use", "apart"):
                    self.check_files(g, "T", T[g]["files"])
                    self.check_files(g, "builds", builds[g]["files"])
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
                st = scores[g]["status"]
            status[g] = st
        data = {g: self.load_record(scores[g]["record"], scores[g]["sha256"]) for g in scores
                if scores[g]["status"] == "scored"}
        arenas, hidden, apart = {}, {}, {}
        for a in sorted(self.key["arena_homes"]):
            use = [g for g in self.games if self.arena[g] == a and status[g] == "use"]
            in_use = {self.tag[g]: data[g]["windows"] for g in use}
            v = D.arena_verdict(in_use)
            if in_use:
                v["selection"] = {**D.selection_shares([e for g in use for e in data[g]["extras"]]),
                                  "development_range": self.dev_range}
                v["report_only_game_bootstrap"] = D.game_bootstrap(in_use)
                hidden[a] = {"pooled": v.pop("hidden_level2"),
                             "per_game": {t: D.split_rows(D.rows(w))[2] for t, w in in_use.items()}}
            arenas[a] = v
        for g in self.games:
            if status[g] == "apart" and g in data:
                w = data[g]["windows"]
                _, shown, hid = D.split_rows(D.rows(w))
                apart[self.tag[g]] = {"arena": self.arena[g], "level1": D.display_rows(w, "scorer"),
                                      "printed_level2": shown, "cells_report_only": D.cells_of(w, "scorer")}
                hidden.setdefault("apart", {})[self.tag[g]] = hid
        outcome = D.overall(arenas, sorted(self.key["arena_homes"]), bool(gate["passes"]))
        level2 = {"experiment": EXPERIMENT, "held_back_until": "the end of P8 (seal v4 section 4 G)", "rows": hidden}
        l2_bytes = canonical(level2)
        write_durable(self.out / "level2_held_back.json", l2_bytes)
        meta = self.key["games_meta"]
        summary = {
            "experiment": EXPERIMENT, "design": "docs/research/P8_level1_seal.md v4; PLAN.md D229",
            "outcome": outcome, "gate": gate,
            "games": {self.tag[g]: {"arena": self.arena[g], "status": status[g],
                                    "reason": ((scores.get(g) or {}).get("reason") or (builds.get(g) or {}).get("reason")
                                               or T[g].get("reason")),
                                    "identity": meta[self.tag[g]].get("identity"),
                                    "layout": (T[g]["steps"].get("layout") or {}).get("chosen"),
                                    "layouts_tried": (T[g]["steps"].get("layout") or {}).get("tried")}
                      for g in self.games},
            "arenas": arenas, "apart": apart,
            "layouts": {"frozen_12_in_order": list(LAYOUTS12), "rule": RULE},
            "printed_level2": "missed rate and matched share, disclosed as a partial Level 2 release (D229, G (i))",
            "rulings": {"X1": self.x1, "X2": RULING_X2},
            "disclosures": [LABEL_KILL_NOTE] + (["the rehearsal's identity was set by hand for the development video"]
                                                if any(m.get("identity") == "by_hand_rehearsal" for m in meta.values())
                                                else []),
            "level2_file": "level2_held_back.json", "level2_sha256": sha256_bytes(l2_bytes),
            "manifest_sha256": self.key["manifest_sha256"], "power": POWER_NOTE}
        if self.rehearsal:
            summary["rehearsal"] = rehearsal_verdict(summary)
        res_bytes = canonical({"summary": summary, "stage_T": T, "builds": builds, "scores": scores})
        write_durable(self.out / "result.json", res_bytes)
        summary["result_sha256"] = sha256_bytes(res_bytes)
        release = {"level2_sha256": summary["level2_sha256"], "result_sha256": summary["result_sha256"]}
        summary["chain_head"] = self.chain.append({"kind": "released", **release})
        if self.hooks:                                  # the ledger holds the release before anything is printed
            self.hooks.release({**release, "chain_head": summary["chain_head"], "checkpoints": len(self.chain.recs)})
        self.say_(json.dumps({k: summary[k] for k in ("outcome", "gate", "games", "arenas", "apart", "level2_sha256")},
                             indent=1, default=str))
        return summary


def ledger_hooks():
    from tools.research_testset import record_checkpoint, record_release
    return SimpleNamespace(checkpoint=record_checkpoint, release=record_release)


# ── the real pipeline (frozen CV python; verified by the rehearsal, section 6 F) ────────────────────────────────────
@contextlib.contextmanager
def sealed_frozen():
    """Inside the Level 1 scorer only: tools.p8_frozen's games() also holds the key's games
    (research_testset.sealed_games), inject_layouts() adds nothing (so make_reader, sync, direction and label read
    exactly clock_reader's 12 frozen layouts, seal v4 section 3), and easyocr.Reader returns one reader per argument
    set for the whole run (clock_reader.ClockReader builds one per instance, and the frozen steps make one per section
    and the layout check one per layout). The module attributes are replaced for the block and restored after it, as
    tools.p8_multistart.replaced_fit_game replaces fit_game; no pinned file is edited."""
    from tools import p8_frozen as F
    from tools.p8_common import dev_games
    from tools.research_testset import sealed_active, sealed_games
    if sealed_active() is None:
        raise SystemExit(f"{WHO}: sealed_frozen runs only inside the Level 1 scorer")
    try:
        import easyocr
    except ImportError:                                  # the system Python (tests): nothing to cache
        easyocr = None
    orig = F.games, F.inject_layouts
    orig_reader = easyocr.Reader if easyocr else None
    cache = {}

    def games() -> dict:
        return {**dev_games(), **sealed_games()}

    def inject_layouts() -> None:
        return None

    def reader(*a, **k):
        key = json.dumps([a, k], sort_keys=True, default=str)
        if key not in cache:
            cache[key] = orig_reader(*a, **k)
        return cache[key]
    F.games, F.inject_layouts = games, inject_layouts
    if easyocr:
        easyocr.Reader = reader
    try:
        yield
    finally:
        F.games, F.inject_layouts = orig
        if easyocr:
            easyocr.Reader = orig_reader
        if (F.games, F.inject_layouts) != orig:
            raise SystemExit(f"{WHO}: tools.p8_frozen was not restored")


@contextlib.contextmanager
def progress_only(log: Path):
    """For the whole scorer: file descriptors 1 and 2 (Python, logging handlers bound to the old streams, and
    subprocesses alike) go to the sealed workspace's log; the yielded say(line) writes to the terminal. So only the
    orchestrator's progress lines, and the result after the release, reach the terminal (section 6)."""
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
    """Python-level stdout and stderr of the frozen steps go to the sealed workspace's log (progress_only also holds
    the file descriptors)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        yield


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lock_held(work: Path) -> bool:
    """True while another live process holds the workspace's run lock (level1.pid, not marked ended)."""
    p = Path(work) / "level1.pid"
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text())
    except ValueError:
        return False
    return not d.get("ended") and int(d.get("pid", 0)) != os.getpid() and pid_alive(int(d.get("pid", 0)))


@contextlib.contextmanager
def run_lock(work: Path):
    """The workspace's run lock: a resume refuses while the original process lives. Marked ended on exit (the file is
    kept, never deleted)."""
    if lock_held(work):
        raise ProcedureStop(f"{WHO}: another orchestrator process holds this workspace")
    p = Path(work) / "level1.pid"
    write_durable(p, json.dumps({"pid": os.getpid(), "ended": False, "at": time.time()}).encode())
    try:
        yield
    finally:
        write_durable(p, json.dumps({"pid": os.getpid(), "ended": True, "at": time.time()}).encode())


def rss_mb() -> float | None:
    """This process's resident set size in MB (ps), or None."""
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip()) / 1024.0
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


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


def identity_ocr(video: Path, game: str, d: Path) -> dict:
    """X2 (a): the identity pass's frozen rule (tools.p8_identity's moments, section length, retry shift, OCR worker,
    parsing, matching and verdict; tools.p8_level1_identity's meetings) on the pinned local video: sections cut at the
    3 moments, OCR in this process, the game confirmed only when it is the one meeting matched at every moment."""
    from tools import p8_identity as I
    from tools import p8_level1_identity as L1I
    from tools import p8_search as SR
    from tools.p8_scorebug import pbp
    a, h = game.split(".")[3], game.split(".")[5]
    cands = sorted(set(L1I.meetings([a, h], SR.contract_games())) | {game})
    events = {g: pbp(g) for g in cands}
    d.mkdir(parents=True, exist_ok=True)
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                str(video)], capture_output=True, text=True, check=True).stdout.strip())

    def cut(start: int) -> Path:
        out = d / ("s%06d.mp4" % start)
        if not out.exists():
            part = d / ("s%06d.part.mp4" % start)
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", str(start), "-i", str(video),
                            "-t", str(I.SECTION_S), "-an", "-c:v", "libx264", "-preset", "veryfast", str(part)],
                           check=True)
            os.replace(part, out)
        return out
    moments = []
    for frac in I.MOMENTS:
        start = int(frac * dur)
        frames_paths = I.frames_of(cut(start))
        tokens = I.ocr_dir(d)
        frames = [I.parse_tokens(tokens.get(f.name, [])) for f in frames_paths]
        hits = I.moment_games(frames, events)
        if not hits:
            frames_paths = I.frames_of(cut(start + I.RETRY_SHIFT_S))
            tokens = I.ocr_dir(d)
            frames = [I.parse_tokens(tokens.get(f.name, [])) for f in frames_paths]
            hits = I.moment_games(frames, events)
        moments.append({"moment": frac, "games": hits, "frames": len(frames)})
    v = I.verdict([m["games"] for m in moments], cands)
    return {"candidates": len(cands), "moments": moments, **v, "rule": L1I.RULE}


class RealPipeline:
    """The frozen steps, in process, on the sealed workspace. Every stage call is made inside the Level 1 scorer, where
    research_testset lifts the CV guard for the key's own games (on the committed key only) and sealed_frozen registers
    them."""

    def __init__(self, key: dict, data_root: Path, work: Path, manifest_path: Path, x2=None):
        self.key, self.root, self.work, self.manifest_path = key, Path(data_root), Path(work), Path(manifest_path)
        self.x2 = RULING_X2 if x2 is None else x2
        self.meta = {t: dict(m) for t, m in key["games_meta"].items()}
        self.log = self.work / "logs" / "level1_pipeline.log"
        self.P = None
        self.over = lambda: False        # set by Run before each stage: True once the stage's cap has passed

    # preconditions, before score_once (research_testset.preflight)
    def preflight(self) -> None:
        import importlib
        import clock_reader
        from tools import p8_frozen as F
        from tools.p8_common import check_outside
        from tools.p8_level1_layouts import check_registry
        if RULING_X1 is None or self.x2 is None:
            raise SystemExit(f"{WHO}: rulings X1 and X2 are not set (Lucien's)")
        bad = [v for v in ENV_UNSET if os.environ.get(v)]
        if bad:
            raise SystemExit(f"{WHO}: {bad} must be unset")
        for mod in IMPORTS:
            importlib.import_module(mod)
        check_outside(self.work)
        check_registry(list(clock_reader.LAYOUTS))
        if lock_held(self.work):
            raise SystemExit(f"{WHO}: another orchestrator process holds this workspace")
        self.P = F.install_paths(self.work)
        refuse_cv_test(list(self.meta), WHO)
        s = self.seal_check()
        if not s["ok"]:
            raise SystemExit(f"{WHO}: the seal check fails before the run: {s['problems']}")

    @contextlib.contextmanager
    def session(self):
        """Inside the scorer: the run lock, the environment (restored on exit) and the workspace paths."""
        from tools import p8_frozen as F
        from tools.research_testset import sealed_active
        if sealed_active() is None:
            raise SystemExit(f"{WHO}: the pipeline runs only inside the Level 1 scorer")
        keys = ("V3_P8_ROOT", "COURT_GRID_WEIGHTS", *ENV_SET)
        before = {k: os.environ.get(k) for k in keys}
        with run_lock(self.work):
            try:
                os.environ["V3_P8_ROOT"] = str(self.work)
                os.environ.update(ENV_SET)
                self.P = F.install_paths(self.work)
                yield self
            finally:
                for k, v in before.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def tree_clean(self) -> None:
        from tools.p8_level1_manifest import tree_problems
        bad = tree_problems()
        if bad:
            raise ProcedureStop(f"{WHO}: the tree is not clean ({len(bad)} change(s)); resume after a fix")

    def manifest(self) -> dict:
        return json.loads(self.manifest_path.read_bytes())

    def seal_check(self) -> dict:
        from tools import p8_level1_manifest as M
        b = self.manifest_path.read_bytes()
        if sha256_bytes(b) != self.key["manifest_sha256"]:
            return {"ok": False, "problems": ["the manifest file is not the sealed one"]}
        man = json.loads(b)
        problems = []
        if man.get("ledger_name") != EXPERIMENT:
            problems.append("ledger_name")
        problems += M.compare(man, M.current(self.key))
        if not M.descends_from(man.get("built_at_commit") or ""):
            problems.append("commit")
        blobs = (man.get("set") or {}).get("archive_git_blob_sha1") or {}
        for g in self.key["games"]:
            p = self.root / "sportvu" / f"{g}.7z"
            if not p.is_file() or git_blob_sha1(p) != blobs.get(g):
                problems.append(f"archive blob of game {self.key['games'].index(g) + 1}")
        if RULING_X1 is None or self.x2 is None or (man.get("rulings") or {}) != {"X1": RULING_X1, "X2": self.x2}:
            problems.append("rulings")
        if not (man.get("constants") or {}).get("development_range"):
            problems.append("development_range")
        return {"ok": not problems, "problems": problems}

    def dev_range(self):
        return (self.manifest().get("constants") or {}).get("development_range")

    def mem(self, where: str) -> None:
        """RSS to the sealed log; a procedure stop above RSS_STOP_MB."""
        r = rss_mb()
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, "a") as f:
            f.write(f"[rss] {time.strftime('%Y-%m-%dT%H:%M:%S')} {where}: {r} MB\n")
        if r is not None and r > RSS_STOP_MB:
            raise ProcedureStop(f"{WHO}: resident memory passed {RSS_STOP_MB} MB ({where})")

    def files(self, tag: str, stage: str) -> dict:
        """sha256 of the files later stages read: after T the fit result, its labels and the label builds' sidecars and
        time maps; after the builds the r23 builds, the check C record and the acceptance."""
        P = self.P
        if stage == "T":
            ps = [P["labels"] / f"{tag}_result.json", P["labels"] / f"{tag}_offsets.json",
                  *sorted((P["labels"] / tag).glob("*.jsonl")),
                  *sorted(P["label_build"].glob(f"{tag}_s[0-9][0-9]_w[0-9][0-9]_frames.json")),
                  *sorted(P["label_build"].glob(f"{tag}_s[0-9][0-9]_w[0-9][0-9]_timemap.json"))]
        else:
            ps = [*sorted((P["builds"] / "r23").glob(f"{tag}_s[0-9][0-9]_w[0-9][0-9]_*.json")),
                  self.work / "truth_v2" / "dev" / f"{tag}.json",
                  self.work / "truth_accept" / f"{tag}.json"]
        return {str(p.relative_to(self.work)): sha256_file(p) for p in ps if p.is_file()}

    def _done(self, step: str, tag: str, section=None, build=None, res=None) -> None:
        from tools import p8_frozen as F
        F.atomic_write_mk(F.done_path(self.P, step, tag, section, build),
                          json.dumps({"step": step, "tag": tag, "section": section, "result": res}, default=str))

    def _per_section(self, step: str, tag: str, fn, sections: list, build=None) -> dict:
        """fn(section) per section, each retried at most RETRIES times on a frozen build failure (fail_if); any other
        exception is raised (the Run's error path). -> the sections still failing."""
        failed = {}
        for s in sections:
            if self.over():
                raise StageStop(f"cap: {step} passed 1.5 times the estimate")
            self.mem(f"{step} {s}")
            for _ in range(RETRIES + 1):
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
        kind = m.get("identity")
        if kind == "record":
            from tools.p8_level1_identity import RULE
            rp = REPO / "reports" / "research" / "p8_level1_identity.json"
            if sha256_file(rp) != m.get("identity_record_sha256"):
                raise ProcedureStop(f"{WHO}: the identity record is not the one the key names")
            if [m["sportvu"], m["video_id"]] not in json.loads(rp.read_text()).get("admitted", []):
                raise StageStop("the identity record does not admit this video for this game", status="unused")
            return {"identity": "record", "rule": RULE}
        if kind == "by_hand_rehearsal":
            return {"identity": kind, "note": "set by hand for the rehearsal's development video"}
        if kind == "d85_selection" and self.x2 == "b":
            return {"identity": kind, "ruling": "X2 (b): D85's selection stands"}
        if kind == "d85_selection" and self.x2 == "a":
            with quiet(self.log):
                v = identity_ocr(self.root / "video" / f"{m['sportvu']}.mp4", m["sportvu"],
                                 self.work / "identity" / tag)
            if v.get("status") != "confirmed" or v.get("game") != m["sportvu"]:
                raise StageStop("the frozen identity rule does not confirm the game", {"identity": v}, status="unused")
            return {"identity": kind, "ruling": "X2 (a)", "check": v}
        raise ProcedureStop(f"{WHO}: no identity rule for this game (ruling X2 not set?)")

    def prepare(self, tag: str) -> dict:
        """Link the pinned moments; split the pinned video into sections in a scratch folder and rename them into
        place, so a killed split never leaves sections a later run would take as whole. Sections already there are
        reused only when they match the split record (names and sizes); anything else is moved aside, never deleted."""
        import harvest_driver
        m = self.meta[tag]
        P = self.P
        video = self.root / "video" / f"{m['sportvu']}.mp4"
        moments = self.root / "sportvu" / f"{m['sportvu']}_moments.json"
        if not video.is_file() or not moments.is_file():
            raise ProcedureStop(f"{WHO}: a pinned file is missing under the data root")
        dst = P["sportvu"] / moments.name
        if not dst.exists():
            dst.symlink_to(moments)
        marker = P["meta"] / f"{tag}_split.json"
        have = sorted(P["video"].glob(f"{tag}_s[0-9][0-9].mp4"))
        if marker.exists():
            rec = json.loads(marker.read_text())
            if [[p.name, p.stat().st_size] for p in have] != rec["sections"]:
                raise ProcedureStop(f"{WHO}: the sections differ from their split record")
            return {"sections": len(have), "reused": True}
        stamp = str(int(time.time()))
        if have:                                  # a split killed while moving: set aside, split again
            aside = P["failed"] / f"split_partial_{tag}_{stamp}"
            aside.mkdir(parents=True, exist_ok=True)
            for p in have:
                os.replace(p, aside / p.name)
        tmp = P["tmp"] / f"split_{tag}"
        if tmp.exists():
            os.replace(tmp, P["failed"] / f"split_tmp_{tag}_{stamp}")
        tmp.mkdir(parents=True)
        (tmp / f"{tag}.mp4").symlink_to(video)
        old = harvest_driver.HARVEST_VIDEO
        harvest_driver.HARVEST_VIDEO = tmp
        try:
            with quiet(self.log):
                harvest_driver.split_sections(tag)
        finally:
            harvest_driver.HARVEST_VIDEO = old
        secs = sorted(tmp.glob(f"{tag}_s[0-9][0-9].mp4"))
        if not secs:
            raise RuntimeError("the split wrote no section")
        for p in secs:
            os.replace(p, P["video"] / p.name)
        have = sorted(P["video"].glob(f"{tag}_s[0-9][0-9].mp4"))
        write_durable(marker, json.dumps({"sections": [[p.name, p.stat().st_size] for p in have]}).encode())
        self._done("split", tag, res={"sections": len(have)})
        return {"sections": len(have), "reused": False}

    def layout(self, tag: str) -> dict:
        import clock_reader
        from clock_reader import ClockReader
        from sportvu.prepare import sample_frames
        from tools import p8_frozen as F
        from tools.p8_level1_layouts import LAYOUTS12, check_registry, choose
        check_registry(list(clock_reader.LAYOUTS))
        readers = {lay: ClockReader(lay) for lay in LAYOUTS12}
        with quiet(self.log):
            rec = choose(sample_frames(tag), lambda lay, fr: readers[lay].read(fr))
        F.atomic_write(self.P["meta"] / f"{tag}_layout.json", json.dumps(rec, indent=1))
        if not rec["chosen"]:
            raise StageStop("no frozen layout is chosen", {"layout": rec})
        if F.layout_of(self.P, tag) != rec["chosen"]:
            raise ProcedureStop(f"{WHO}: layout_of does not return the layout the check chose")
        return rec

    def sync(self, tag: str) -> dict:
        from tools import p8_frozen as F
        from tools.p8_truth_accept import BARS
        for s in F.sections(self.P, tag):
            if self.over():
                raise StageStop("cap: sync passed 1.5 times the estimate")
            self.mem(f"sync {s}")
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
            raise ProcedureStop(f"{WHO}: COURT_GRID_WEIGHTS is set before a label build")
        failed = self._per_section("label", tag, lambda s: F.step_label(self.P, tag, s), self.synced(tag))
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
    the truth set's selection (tools.p8_multistart.replaced_fit_game). Not stable, or the frozen "camera fit failed",
    -> StageStop; any other exit of step_fit is an error (the Run's error path, ruling X1)."""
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
                    raise ProcedureStop(f"{WHO}: {rp.name} is stale ({stale})")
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
    return fit_step(P, tag, result, fh, marker)


def fit_step(P: dict, tag: str, result: dict, fh: str, marker: Path) -> dict:
    """step_fit with the selection in place of fit_game. Only the frozen "camera fit failed" is a kill; any other exit
    is raised (an error, ruling X1). step_fit rewrites every label file of the game, so a rerun is whole."""
    from tools import p8_frozen as F
    from tools import p8_multistart as M
    try:
        with M.replaced_fit_game(result, fh) as rp:
            res = F.step_fit(P, tag)
    except SystemExit as e:
        if "camera fit failed" in str(e):
            raise StageStop("camera fit failed") from None
        raise
    out = {"fit_step": res, "fit_game_calls": rp.calls, "stable": True,
           "seed": (result.get("multipool") or {}).get("seed")}
    write_durable(marker, json.dumps({"frames_hash": fh, "out": out}, default=str).encode())
    return out


# ── the rehearsal's first two steps (section 6 F (1) and (2)), on development games' stored D202 artifacts ────────
def stored_windows(ref: Path, game: str) -> dict:
    """D202's stored per-window records of a game's current truth (tools.p8_rebaseline score__<game>__current.json)."""
    return json.loads((ref / "rebaseline" / f"score__{game}__current.json").read_text())["windows"]


def replay(game: str) -> dict:
    """F (1): score_windows and the decision code's aggregation on the game's stored D202 artifacts (the reference
    root's builds and clips, work_ms's current truth) must reproduce D202's per-window records and rows bit for bit.
    Its truth share and live-wide share are the development range's values (DEV_RANGE_SOURCES). V3_P8_ROOT must be
    the reference root, as tools.p8_rebaseline ran."""
    from tools import p8_frozen as F
    from tools import p8_level1_decide as D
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
    ours = D.rows([mine[k] for k in sorted(mine)])
    rows_differ = sorted(k for k in d202 if json.dumps(d202[k], sort_keys=True) != json.dumps(ours.get(k), sort_keys=True))
    sh = D.selection_shares(extras)
    return {"game": game, "windows": len(mine), "stored_windows": len(stored), "windows_differ": differ,
            "rows_differ": rows_differ, "passes": not differ and not rows_differ,
            "shares": {"truth_share": sh["truth_share"], "live_wide_share": sh["live_wide_share"],
                       "counts": sh["counts"]}}


def dev_range(repo: Path = REPO) -> dict | None:
    """The development range of the truth share and live-wide share: [min, max] over REPLAY_GAMES' committed replay
    records (DEV_RANGE_SOURCES), each of which must pass; None until both exist."""
    vals = {}
    for g, rel in DEV_RANGE_SOURCES.items():
        p = Path(repo) / rel
        if not p.exists():
            return None
        d = json.loads(p.read_text())
        if d.get("game") != g or not d.get("passes") or not d.get("shares"):
            return None
        vals[g] = d["shares"]
    out = {k: [min(v[k] for v in vals.values()), max(v[k] for v in vals.values())]
           for k in ("truth_share", "live_wide_share")}
    return {**out, "sources": dict(DEV_RANGE_SOURCES), "games": list(REPLAY_GAMES)}


def pool() -> dict:
    """F (2): the arena-pooled bootstrap and coverage interval on gsw_cha_2016 and gsw_bkn_2015's stored current
    windows as one two-game "arena" (report only; checked against the hand-computable tests)."""
    from tools import p8_level1_decide as D
    from tools.p8_common import guard
    from tools.p8_rebaseline import roots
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
    key is read (research_testset.sealed_active). Its first act is the chain's genesis (fresh run); every exception is
    written to the sealed log and leaves as a plain procedure failure."""
    def scorer(games):
        from tools.research_testset import sealed_active
        key = sealed_active()
        if key is None or sorted(games) != sorted(key["games"]):
            raise SystemExit(f"{WHO}: the scorer runs only on the Level 1 key")
        w = Path(work)
        with progress_only(w / "logs" / "level1_terminal.log") as say:
            try:
                pipe = RealPipeline(key, root, w, manifest_path)          # holds paths only; reads nothing
                run = Run(key, pipe, w / "level1", resume=resume, say=say, x1=RULING_X1, hooks=ledger_hooks())
                run.dev_range = pipe.dev_range()                          # after the genesis record
                with sealed_frozen(), pipe.session():
                    return run.go()
            except BaseException:                 # noqa: B036
                traceback.print_exc()             # into the sealed log (progress_only holds fd 2)
                raise SystemExit("procedure failure; see the sealed log") from None
    return scorer


def main(argv=None) -> int:
    from tools import research_testset as R
    ap = argparse.ArgumentParser(prog=f"python -m {WHO}")
    ap.add_argument("command", choices=("run", "resume", "replay", "pool", "key"))
    ap.add_argument("--game", default="gsw_bkn_2015", help="replay: the development game")
    ap.add_argument("--spec", default=None, help="key: a JSON spec (games_meta, arena_homes, root, files, "
                                                 "manifest_sha256) for a temporary key, never the committed test set")
    ap.add_argument("--testset", default=None)
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--manifest", default=str(REPO / "reports" / "research" / "p8_level1_manifest.json"))
    a = ap.parse_args(argv)
    if a.command in ("replay", "pool"):
        out = replay(a.game) if a.command == "replay" else pool()
        name = f"p8_level1_rehearsal_replay_{a.game}.json" if a.command == "replay" else "p8_level1_rehearsal_pool.json"
        (REPO / "reports" / "research" / name).write_text(json.dumps(out, indent=1, default=str) + "\n")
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
    resume = a.command == "resume"
    if not resume and chain.exists():             # refused before score_once, so no entry is written
        raise SystemExit(f"{WHO}: a checkpoint chain exists; a fresh run never meets one (use resume)")

    def check(key):
        RealPipeline(key, root, work, Path(a.manifest)).preflight()
    R.preflight(EXPERIMENT, LEVEL1, check, testset_path=a.testset, ledger_path=a.ledger, data_root=root,
                chain_path=chain if resume else None)
    scorer = make_scorer(root, work, Path(a.manifest), resume=resume)
    if resume:
        R.resume_once(EXPERIMENT, LEVEL1, scorer, chain, testset_path=a.testset, ledger_path=a.ledger,
                      data_root=root)
    else:
        R.score_once(EXPERIMENT, LEVEL1, scorer, testset_path=a.testset, ledger_path=a.ledger, data_root=root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
