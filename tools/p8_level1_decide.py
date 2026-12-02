"""tools/p8_level1_decide.py: the Level 1 decision code (docs/research/P8_level1_seal.md v4 section 4 C and G; PLAN.md
D229). Pure functions on per-window scorer statistics (tools.p8_e1_score.window_stats records). No game is named here
and nothing is read.

- Rows: tools.p8_rebaseline.unit_rows, the pinned D202 aggregation, on one game's windows (per-game rows) or on the
  windows of an arena's in-use games pooled (the arena verdict), with its window-cluster bootstrap at 2,000 resamples,
  seed 0 (POOL_BOOT_N, POOL_SEED). Coverage is its ratio row cov_acc / cov_live with the same resamples.
- Level 1 rows: position p50 and p90 and coverage. Printed beside them under D229 (2): the missed rate and the matched
  share (matched pairs over in-frame players), disclosed as a partial Level 2 release. Every other row is Level 2 and
  is held back in a hashed file.
- Outcome cells (section 4 C): per criterion pass, fail or inconclusive on the interval; per arena pass, fail,
  inconclusive or not measured; "mixed" when the pooled verdict passes but an in-use game's own rows fail; overall
  "Level 1 met on S1" only if every arena is measured and passes.
- Intervals for the cells are unrounded (l1_intervals); rounded values are for display only. The arena verdict uses
  the pooled resamples (POOL_BOOT_N, POOL_SEED, the pinned picks); a game's own cells use the pinned scorer's window
  bootstrap (tools.p8_scorecard.boot_windows: BOOT_N 1,000, BOOT_SEED 0, windows with observations), as section 4 C
  says per-game rows keep the scorer's own intervals. The scorer has no coverage interval; a game's coverage interval
  uses the same scorer-style resampling over windows with live wide seconds.
"""

from __future__ import annotations

import numpy as np

P8_NO_GAMES = True
POOL_BOOT_N, POOL_SEED = 2000, 0
THRESHOLDS = {"position_p50_ft": ("max", 2.0), "position_p90_ft": ("max", 5.0), "coverage": ("min", 0.50)}
LEVEL1_ROWS = tuple(THRESHOLDS)
PRINTED_L2 = ("missed", "matched_share")
MET, NOT_SHOWN = "Level 1 met on S1", "Level 1 not shown on S1"


def rows(wins: list, n_boot: int = POOL_BOOT_N, seed: int = POOL_SEED) -> dict:
    """The pinned aggregation (p8_rebaseline.unit_rows) plus the matched share with the same resamples."""
    from tools.p8_rebaseline import unit_rows
    from tools.p8_resetfix import resample_picks
    out = unit_rows(wins, n_boot, seed)
    m = np.array([len(w.get("matched") or {}) for w in wins], float)
    d = np.array([w["in_frame"] for w in wins], float)
    iv = None
    if len(wins) >= 2:
        picks = resample_picks(len(wins), n_boot, seed)
        sm, sd = m[picks].sum(1), d[picks].sum(1)
        v = sm[sd > 0] / sd[sd > 0]
        iv = [round(float(np.percentile(v, 2.5)), 5), round(float(np.percentile(v, 97.5)), 5)] if len(v) else None
    out["matched_share"] = {"value": (m.sum() / d.sum()) if d.sum() else None, "interval": iv}
    return out


def split_rows(r: dict) -> tuple:
    """-> (Level 1 rows, the printed Level 2 rows, the held-back Level 2 rows)."""
    l1 = {k: r[k] for k in LEVEL1_ROWS}
    shown = {k: r[k] for k in PRINTED_L2}
    hidden = {k: v for k, v in r.items() if k not in LEVEL1_ROWS and k not in PRINTED_L2}
    return l1, shown, hidden


def _pct_iv(vals: list):
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def _l1_stats(wins: list) -> dict:
    errs = [m[0] for w in wins for m in (w.get("matched") or {}).values()]
    den = sum(w["cov_live"] for w in wins)
    return {"position_p50_ft": float(np.percentile(errs, 50)) if errs else None,
            "position_p90_ft": float(np.percentile(errs, 90)) if errs else None,
            "coverage": sum(w["cov_acc"] for w in wins) / den if den else None}


def l1_intervals(wins: list, method: str = "pooled") -> dict:
    """Unrounded 95 percent intervals of the Level 1 rows. "pooled": the pinned picks (p8_resetfix.resample_picks,
    POOL_BOOT_N, POOL_SEED) over every window, so rounding them to 5 places gives unit_rows' intervals. "scorer": the
    pinned scorer's boot_windows draws (its BOOT_N and BOOT_SEED, a fresh generator per row, over the windows with
    observations of that row)."""
    out = {k: None for k in LEVEL1_ROWS}
    if method == "pooled":
        from tools.p8_resetfix import resample_picks
        if len(wins) < 2:
            return out
        acc = {k: [] for k in LEVEL1_ROWS}
        for pk in resample_picks(len(wins), POOL_BOOT_N, POOL_SEED):
            st = _l1_stats([wins[i] for i in pk])
            for k, v in st.items():
                if v is not None:
                    acc[k].append(v)
        return {k: _pct_iv(v) for k, v in acc.items()}
    from tools.p8_scorecard import BOOT_N, BOOT_SEED
    keep = {"position_p50_ft": lambda w: bool(w.get("matched")), "position_p90_ft": lambda w: bool(w.get("matched")),
            "coverage": lambda w: w["cov_live"] > 0}
    for k in LEVEL1_ROWS:
        groups = [w for w in wins if keep[k](w)]
        if len(groups) < 2:
            continue
        rng = np.random.default_rng(BOOT_SEED)
        vals = []
        for _ in range(BOOT_N):
            pick = rng.choice(len(groups), size=len(groups), replace=True)
            v = _l1_stats([groups[i] for i in pick])[k]
            if v is not None:
                vals.append(v)
        out[k] = _pct_iv(vals)
    return out


def display_rows(wins: list, method: str = "pooled") -> dict:
    """The Level 1 rows shown: the pinned point values with the intervals of the method, rounded for display only
    (5 places as unit_rows rounds, 3 as the scorer rounds)."""
    pt = _l1_stats(wins)
    iv = l1_intervals(wins, method)
    nd = 5 if method == "pooled" else 3
    return {k: {"value": pt[k], "interval": [round(x, nd) for x in iv[k]] if iv[k] else None,
                "method": method} for k in LEVEL1_ROWS}


def cell(name: str, row: dict) -> str:
    """Section 4 C: pass if the interval's far end is on the right side of the threshold, fail if its near end is on
    the wrong side, else inconclusive. p50 and p90: upper end at or under; coverage: lower end at or over. Pass the
    unrounded interval (l1_intervals); a rounded one is for display."""
    kind, t = THRESHOLDS[name]
    iv = row.get("interval")
    if not iv or iv[0] is None or iv[1] is None:
        return "inconclusive"
    lo, hi = iv
    if kind == "max":
        return "pass" if hi <= t else ("fail" if lo > t else "inconclusive")
    return "pass" if lo >= t else ("fail" if hi < t else "inconclusive")


def criteria(l1: dict) -> dict:
    return {k: cell(k, l1[k]) for k in LEVEL1_ROWS}


def cells_of(wins: list, method: str = "pooled") -> dict:
    """The cells on unrounded intervals."""
    iv = l1_intervals(wins, method)
    return {k: cell(k, {"interval": iv[k]}) for k in LEVEL1_ROWS}


def combine(cells: dict) -> str:
    v = list(cells.values())
    if any(c == "fail" for c in v):
        return "fail"
    return "pass" if all(c == "pass" for c in v) else "inconclusive"


def arena_verdict(in_use_games: dict) -> dict:
    """in_use_games: {game: its windows} of an arena's in-use games (A, B and C passed). -> the pooled rows, cells and
    verdict; "not measured" with no in-use game; "mixed" when the pooled verdict passes and an in-use game's own cells
    fail (the default Lucien signed, D229)."""
    if not in_use_games:
        return {"verdict": "not measured", "games": []}
    pooled = [w for g in sorted(in_use_games) for w in in_use_games[g]]
    r = rows(pooled)
    l1, shown, hidden = split_rows(r)
    cells = cells_of(pooled, "pooled")
    verdict = combine(cells)
    per_game = {}
    for g in sorted(in_use_games):
        _, gshown, _ = split_rows(rows(in_use_games[g]))
        per_game[g] = {"level1": display_rows(in_use_games[g], "scorer"), "printed_level2": gshown,
                       "cells": cells_of(in_use_games[g], "scorer")}
    mixed = verdict == "pass" and any(combine(v["cells"]) == "fail" for v in per_game.values())
    return {"verdict": verdict, "mixed": mixed, "cells": cells, "level1": l1, "printed_level2": shown,
            "hidden_level2": hidden, "games": sorted(in_use_games), "per_game": per_game,
            "bootstrap": {"n": POOL_BOOT_N, "seed": POOL_SEED, "unit": "window"}}


def selection_shares(extras: list) -> dict:
    """Section 4 G's prints: truth share (frames with accepted truth over live wide frames, the scorer's universe) and
    live-wide share (live wide seconds over live seconds), from per-window counts."""
    tf, te = sum(e["truth_frames"] for e in extras), sum(e["testable"] for e in extras)
    ls, lw = sum(e["live_s"] for e in extras), sum(e["live_wide_s"] for e in extras)
    return {"truth_share": te / tf if tf else None, "live_wide_share": lw / ls if ls else None,
            "counts": {"truth_frames": tf, "testable": te, "live_s": ls, "live_wide_s": lw}}


def game_bootstrap(in_use_games: dict, n_boot: int = POOL_BOOT_N, seed: int = POOL_SEED) -> dict | None:
    """Section 4 C: the pooled game-bootstrap, reported beside and never a verdict (with so few games it is close to
    their range, D200). Games resampled with replacement, their windows pooled; None with fewer than 2 games."""
    from tools.p8_rebaseline import matched_values, ratio_values
    names = sorted(in_use_games)
    if len(names) < 2:
        return None
    rng = np.random.default_rng(seed)
    acc = {k: [] for k in LEVEL1_ROWS}
    for _ in range(n_boot):
        pick = rng.choice(len(names), len(names), replace=True)
        wins = [w for i in pick for w in in_use_games[names[i]]]
        vals = {**ratio_values(wins), **matched_values(wins)}
        for k in LEVEL1_ROWS:
            if vals[k]["value"] is not None:
                acc[k].append(vals[k]["value"])
    return {"report_only": True, "games": names, "n": n_boot, "seed": seed,
            "interval": {k: ([round(float(np.percentile(v, 2.5)), 5), round(float(np.percentile(v, 97.5)), 5)]
                             if v else None) for k, v in acc.items()}}


def overall(arenas: dict, expected_arenas: list, builds_ran: bool) -> str:
    """Section 4 C: met only if every expected arena is measured and passes; otherwise not shown."""
    if not builds_ran:
        return NOT_SHOWN
    if all(a in arenas and arenas[a]["verdict"] == "pass" for a in expected_arenas):
        return MET
    return NOT_SHOWN
