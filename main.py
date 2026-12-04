#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot (JSON) and writes a ranked shortlist of at most 10
eligible game ids (total visits under 25,000) most likely to reach 100,000
visits within the 30 days after the snapshot.

Method, per game: a robust log-linear trend over the daily visits since the
game's release (single-day spikes cut, levels winsorized against the median
of the nonzero days), weighted by how smoothly the game actually grows --
the R-squared of the log fit: a steady climber earns its slope, a spiky
one does not. A retention nudge from the favorites share and the average
session length shifts the expected future daily rate, and a normal CDF
turns the gap between that rate and the rate the game would need to reach
100k into a breakout probability. Fresh launches (under 5 nonzero days)
borrow the platform drift instead of trusting their own slope. The week's
platform drift sets the shape of the answer: a fast-falling platform means
a no-breakout week and an empty list, a flat one a short list, a surging
one a full list of ten.

Python 3.13 standard library only; no network; no randomness; deterministic.
"""

import json
import math
import os
import statistics
import sys

TARGET = 100000          # breakout threshold, total visits
ELIGIBLE = 25000         # a game must be under this many visits to be picked
HORIZON = 30             # days after the snapshot the breakout is judged over
MAX_PICKS = 10

SPIKE = 4.0              # cap a one-day jump at this multiple of the day before
WIN = 8.0                # winsorize daily levels at this multiple of the nonzero median
SLOPE_KEEP = 1.0         # how much of the fitted trend survives into the future
SHRINK = 2.0             # age shrinkage: slope * nonzero / (nonzero + SHRINK)
R2_GAMMA = 2.5           # slope credibility: slope * R^2 ** R2_GAMMA
RET_BUMP = 0.015         # scale of the retention nudge on the future rate
SIGMA = 0.06             # spread of the future rate around its expectation
GATE_DRIFT = -0.0165     # platform drift at/below this means an empty week
GATE_TOP_P = 0.80        # ... unless the best pick is at least this sure
YOUNG_DAYS = 5           # fewer nonzero days than this: a fresh launch
YOUNG_LEVEL_CAP = 1000.0  # cap the fitted level of a fresh launch at this

# Answer shape by platform drift: (max picks, minimum probability).
# Drift under 0.002 is a quiet week (2-4 breakouts): keep the list short so
# a wrong pick cannot dilute the score. Up to 0.015 is a normal week (4-8).
# Above that is a viral week (11-18): list the full ten.
TIERS = ((0.002, 2, 0.40), (0.015, 4, 0.30), (float("inf"), 10, 0.30))


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def norm_cdf(z):
    """Standard normal CDF, via erf."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def clean_series(daily):
    """Daily counts since release, spike-cut and winsorized.

    Days before release are zeros and carry no signal, so the series starts
    at the first nonzero day. A one-day jump over 4x the day before is cut
    back to 4x, and levels are capped at 8x the median of the nonzero days
    (a median over all days would be zero for a young game and crush its
    real levels). Returns (cleaned counts, nonzero day count).
    """
    raw = [float(v) for v in daily]
    first = next((i for i, v in enumerate(raw) if v > 0), len(raw))
    series = raw[first:]
    for i in range(1, len(series)):
        if series[i - 1] > 0 and series[i] > SPIKE * series[i - 1]:
            series[i] = SPIKE * series[i - 1]
    nonzero = [v for v in series if v > 0]
    med = statistics.median(nonzero) if nonzero else 0.0
    cap = WIN * max(med, 1.0)
    return [min(v, cap) for v in series], len(series)


def trend(series):
    """Log-linear OLS fit. Returns (slope per day, fitted level at last day,
    R-squared of the fit). Fewer than 3 points fit perfectly by definition.
    """
    n = len(series)
    if n == 0:
        return 0.0, 0.0, 1.0
    logs = [math.log(max(v, 1.0)) for v in series]
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(logs) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, math.exp(my), 1.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, logs)) / den
    level = math.exp(my + slope * (n - 1 - mx))
    if n < 3:
        return slope, level, 1.0
    inter = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in logs)
    ss_res = sum((y - (inter + slope * x)) ** 2 for x, y in zip(xs, logs))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return slope, level, r2


def platform_drift(games):
    """Median per-day log drift of the platform, from 7-day halves.

    For each game with 14 daily counts, compare the second week's total
    against the first week's; the median over games is the week's drift.
    """
    drifts = []
    for g in games:
        d = g.get("daily_visits") or []
        if len(d) < 14:
            continue
        first = sum(d[:7])
        second = sum(d[7:14])
        if first > 0 and second > 0:
            drifts.append(math.log(second / first) / 7.0)
    if not drifts:
        return 0.0
    return statistics.median(drifts)


def retention_nudge(game):
    """Staying-power nudge: favorites share and session length, either way.

    Both signals are scaled against typical values (6% favorites, 15 min
    sessions) and averaged; the result moves the future daily rate by at
    most about one RET_BUMP in either direction.
    """
    visits = max(game.get("visits") or 0, 1)
    fav = (game.get("favorites") or 0) / visits
    sess = game.get("avg_session_min") or 0.0
    fav_part = clamp(fav / 0.06, 0.0, 2.0)
    sess_part = clamp(sess / 15.0, 0.0, 2.0)
    return RET_BUMP * (0.5 * fav_part + 0.5 * sess_part - 1.0)


def required_rate(level, visits):
    """Daily growth rate a game needs to reach TARGET within HORIZON days.

    The 30-day total of a geometric series starting at `level` and growing
    at rate r is level * ((1 + r) ** HORIZON - 1) / r; solve for r by
    bisection. Returns 0 when the current level alone already suffices.
    """
    need = TARGET - visits
    if need <= 0:
        return 0.0
    if level <= 0:
        return float("inf")
    if level * HORIZON >= need:
        return 0.0
    lo, hi = 0.0, 2.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        total = level * ((1.0 + mid) ** HORIZON - 1.0) / mid
        if total >= need:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def breakout_probability(game, drift):
    """Probability this eligible game passes 100k visits in 30 days."""
    series, nonzero = clean_series(game.get("daily_visits") or [])
    slope, level, r2 = trend(series)
    if nonzero < YOUNG_DAYS:
        # A fresh launch has too little history to trust its own slope:
        # borrow the platform drift, but never let a fading launch borrow
        # a positive drift, and do not let a tiny base over-promise.
        slope = min(drift, slope)
        level = min(level, YOUNG_LEVEL_CAP)
    else:
        # A slope only earns its keep when the growth was smooth: weight it
        # by the fit's R-squared, and shrink young histories toward zero.
        slope = slope * (nonzero / (nonzero + SHRINK)) * (r2 ** R2_GAMMA)
    if level <= 0:
        return 0.0
    future = SLOPE_KEEP * slope + retention_nudge(game)
    need = required_rate(level, game.get("visits") or 0)
    if need == float("inf"):
        return 0.0
    return norm_cdf((future - need) / SIGMA)


def rank_games(snapshot):
    """Return the ranked shortlist for one snapshot."""
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    scored = []
    for game in games:
        if (game.get("visits") or 0) >= ELIGIBLE:
            continue
        p = breakout_probability(game, drift)
        scored.append((game["id"], p))
    scored.sort(key=lambda item: (-item[1], item[0]))
    if drift <= GATE_DRIFT:
        # A platform sliding this fast is a no-breakout week: answer empty
        # unless the single best pick is near-certain.
        if not scored or scored[0][1] < GATE_TOP_P:
            return []
        return [scored[0][0]]
    for bound, max_n, min_p in TIERS:
        if drift < bound:
            return [gid for gid, p in scored if p >= min_p][:max_n]
    return []


def find_case():
    """Locate the snapshot to read and where to write the answer.

    With two arguments, use them as input and output paths. With one, the
    output goes next to the input with the extension swapped to .out.
    Otherwise the grader mounts one <id>.in under /input and expects
    /output/<id>.out.
    """
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    if len(sys.argv) == 2:
        in_path = sys.argv[1]
        stem = in_path[:-3] if in_path.endswith(".in") else in_path
        return in_path, stem + ".out"
    in_dir = "/input"
    out_dir = "/output"
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        raise SystemExit("no input file under /input")
    name = names[0]
    return os.path.join(in_dir, name), os.path.join(
        out_dir, name[:-3] + ".out"
    )


def main():
    in_path, out_path = find_case()
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_games(snapshot)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
