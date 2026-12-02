"""tools/p8_level1_layouts.py: the Level 1 layout check over exactly the 12 frozen clock_reader layouts (PLAN.md D229,
docs/research/P8_level1_seal.md v4 section 3). Pure; no game is named and nothing is read here.

tools.p8_frozen.step_layout calls inject_layouts(), which adds the P8 registry's hand-measured layouts and the finder's
proposal (barred by D178 and by seal v4 section 3). The Level 1 path never calls step_layout or inject_layouts: it runs
the frozen selection rule of sportvu.prepare.do_layout (as step_layout scores it) over LAYOUTS12, in that order, and
refuses to start when clock_reader.LAYOUTS holds anything else.

Selection, the frozen rule: each layout's plausible share over the sampled pairs; the top CONSISTENCY_TOP at a share of
MIN_LAYOUT_SHARE or more, by plausible share with ties in LAYOUTS12's order; consistency on those; the highest
consistency is chosen if it is MIN_LAYOUT_SHARE or more, else none (the game has no truth); on a consistency tie, the
earlier of the top 3 wins.
"""

from __future__ import annotations

P8_NO_GAMES = True
LAYOUTS12 = ("espn_saturday_480", "espn_ecf_720", "abc_finals16_720", "tnt_playoffs16_720", "espn_strip16_720",
             "csn_ba16_720", "espn17_720", "csn_ba15_720", "espn13_720", "espn_wed15_720", "fso15_720",
             "fsse_csn15_720")
# sportvu.prepare's constants, written out so that this module imports nothing frozen; a test checks they agree
MIN_LAYOUT_SHARE = 0.25
CONSISTENCY_TOP = 3
RULE = "sportvu.prepare.do_layout scoring as tools.p8_frozen.step_layout runs it, over LAYOUTS12 only"


def check_registry(names) -> None:
    """SystemExit unless the layout registry (clock_reader.LAYOUTS, in order) is exactly LAYOUTS12: nothing injected,
    nothing missing."""
    if tuple(names) != LAYOUTS12:
        extra = [n for n in names if n not in LAYOUTS12]
        raise SystemExit(f"tools.p8_level1_layouts: clock_reader.LAYOUTS is not the 12 frozen layouts "
                         f"(extra {extra}, missing {[n for n in LAYOUTS12 if n not in names]})")


def plausible(p, c) -> bool:
    return p is not None and 1 <= p <= 4 and c is not None and 0 <= c <= 720


def choose(pairs: list, read) -> dict:
    """pairs: (frame, frame 1 s later); read(layout, frame) -> (period, clock). -> the record: the layouts tried, in
    order, each one's plausible and consistent share, and the chosen layout or None."""
    tried = []

    def rd(lay, fr):
        if lay not in LAYOUTS12:
            raise SystemExit(f"tools.p8_level1_layouts: {lay} is not one of the 12 frozen layouts")
        if lay not in tried:
            tried.append(lay)
        return read(lay, fr)[:2]

    n = max(len(pairs), 1)
    shares = {lay: round(sum(plausible(*rd(lay, a)) for a, _ in pairs) / n, 3) for lay in LAYOUTS12}
    top = sorted((lay for lay in LAYOUTS12 if shares[lay] >= MIN_LAYOUT_SHARE), key=lambda lay: -shares[lay])
    top = top[:CONSISTENCY_TOP]
    consist = {}
    for lay in top:
        good = 0
        for a, b in pairs:
            p1, c1 = rd(lay, a)
            p2, c2 = rd(lay, b)
            if plausible(p1, c1) and plausible(p2, c2) and p1 == p2:
                d = c1 - c2
                good += abs(d) < 0.25 or 0.5 <= d <= 1.5
        consist[lay] = round(good / n, 3)
    best = max(consist, key=consist.get) if consist else None
    chosen = best if best is not None and consist[best] >= MIN_LAYOUT_SHARE else None
    return {"rule": RULE, "layouts": list(LAYOUTS12), "tried": tried, "pairs": len(pairs), "plausible_share": shares,
            "consistent_share": consist, "chosen": chosen}
