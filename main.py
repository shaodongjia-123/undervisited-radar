#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (JSON: {"snapshot_date": ..., "games": [...]}) from
/input/<id>.in (or from argv) and writes {"ranked": [...]} to
/output/<id>.out (or to argv[2]).  Only the standard library, no network,
fully deterministic: the same input always produces the same bytes.

Model (calibrated on the 12 public practice snapshots):
  * For each eligible game (visits < 25,000) fit a log-linear trend to its
    14 daily visit counts, after cutting the series at the first single-day
    spike (a jump to >4x the previous nonzero day, which always fades) and
    winsorizing days above 8x the median.  The cap is deliberately loose:
    on viral weeks sustained multi-day growth, not one-day spikes, is
    what pushes games over the line, and a tight 3x cap clipped that
    real growth (practice total 9.9493 -> 10.108 when loosened to 8x).  The fit gives a slope b (daily
    log growth) and a current level L (fitted visits on the last day).
  * Future growth decays: the 30 days after the snapshot grow at about
    half the snapshot slope (regression on all practice games:
    r_future ~= 0.5 * b, residual sd ~0.035).  Staying power, noisily
    signalled by favorites share and session length, nudges the rate up.
  * A game breaks out when visits + its next 30 days reach 100,000, so
    solve for the growth rate r* it would need, then score it by
    P = Phi((r_hat - r*) / 0.05): the chance its future growth clears
    the bar.  Rank by P, keep picks with P >= 0.40, at most 10.
  * Games with fewer than 5 nonzero days (fresh launches) have no usable
    slope: give them a prior rate tied to the week's platform drift
    (2 * drift) and cap their level at 1000 for the r* computation, since
    very large first days are launch spikes that fizzle.
  * Platform drift is the median fitted slope of the established games
    (visits >= 25,000, released > 30 days ago).  It cleanly separates
    week types: viral ~+0.026, normal ~0.00, quiet ~-0.01, no-breakout
    ~-0.024.  When drift <= -0.0165 the week is almost surely a
    no-breakout week, so answer [] unless some game is overwhelming
    (top P >= 0.80); any pick in a no-breakout week scores 0.
"""

import json
import math
import os
import statistics
import sys

ELIGIBLE_MAX = 25000          # only games under 25,000 visits may be picked
TARGET = 100000               # breakout = reach 100,000 visits in 30 days
HORIZON = 30                  # days after the snapshot
ALPHA = 0.5                   # future growth ~= ALPHA * snapshot slope
SIGMA = 0.05                  # spread of future growth around its estimate
PICK_P = 0.40                 # keep picks with P >= PICK_P
RET_BUMP = 0.015              # retention bump coefficient (favorites/session)
YOUNG_MIN_POINTS = 5          # fewer nonzero days -> use the week prior
YOUNG_LEVEL_CAP = 1000        # cap a young game's level for r* (launch spikes)
YOUNG_DRIFT_K = 2.0           # young-game prior rate = YOUNG_DRIFT_K * drift
GATE_DRIFT = -0.0165          # at or below this drift, the week looks empty
GATE_STRONG_P = 0.80          # ...unless a pick is this certain
MAX_PICKS = 10


def phi(x):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def fit_trend(daily):
    """Robust log-linear fit of daily visits -> (slope, level, n_points).

    Cut the series at the first >4x jump from a nonzero day (a one-day
    spike that fades), winsorize at 8x the median of positive days, then
    ordinary least squares on log visits.  Level is the fitted value on
    the last day.  Games with <2 nonzero days return slope 0 and level
    equal to their single value (or 0).
    """
    days = list(daily)
    for i in range(1, len(days)):
        if days[i - 1] > 0 and days[i] > 4 * days[i - 1]:
            days = days[:i]
            break
    positive = [v for v in days if v > 0]
    if not positive:
        return 0.0, 0.0, 0
    med = statistics.median(positive)
    capped = [min(v, 8 * med) if med > 0 else v for v in days]
    pts = [(i, math.log(v)) for i, v in enumerate(capped) if v > 0]
    if len(pts) == 1:
        return 0.0, math.exp(pts[0][1]), 1
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den else 0.0
    intercept = my - slope * mx
    level = math.exp(intercept + slope * (len(days) - 1))
    return slope, level, n


def sum_next_30(level, rate):
    """Sum of daily visits over the next 30 days at constant log rate."""
    if level <= 0:
        return 0.0
    if abs(rate) < 1e-9:
        return HORIZON * level
    return level * math.exp(rate) * (math.exp(HORIZON * rate) - 1) / (math.exp(rate) - 1)


def required_rate(level, need):
    """Growth rate a game needs for its next 30 days to total `need`."""
    if level <= 0 or need <= 0:
        return None
    if sum_next_30(level, 0.6) < need:
        return 0.6
    if sum_next_30(level, -0.2) >= need:
        return -0.2
    lo, hi = -0.2, 0.6
    for _ in range(50):
        mid = (lo + hi) / 2.0
        if sum_next_30(level, mid) < need:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []

    # Platform drift: median trend slope of established games.  It is the
    # only week-type signal and it is stable (standard error ~0.002).
    big_slopes = []
    for g in games:
        if g.get("visits", 0) >= ELIGIBLE_MAX and g.get("days_since_release", 0) > 30:
            slope, _level, npts = fit_trend(g.get("daily_visits") or [])
            if npts >= YOUNG_MIN_POINTS:
                big_slopes.append(slope)
    drift = statistics.median(big_slopes) if big_slopes else 0.0

    scored = []  # (probability, game id)
    for g in games:
        visits = g.get("visits", 0)
        if visits >= ELIGIBLE_MAX:
            continue
        slope, level, npts = fit_trend(g.get("daily_visits") or [])
        fav = (g.get("favorites", 0) / visits) if visits else 0.0
        sess = g.get("avg_session_min", 0.0) or 0.0
        if npts >= YOUNG_MIN_POINTS:
            # Established trend: future rate ~ half the snapshot slope,
            # nudged up by retention signals.
            rate = (ALPHA * slope
                    + RET_BUMP * ((fav - 0.045) / 0.05)
                    + 0.5 * RET_BUMP * ((sess - 13.0) / 10.0))
            use_level = level
        else:
            # Fresh launch: no usable slope.  Prior rate follows the
            # week's drift; cap the level because huge first days are
            # launch spikes that fade, not growers.
            rate = YOUNG_DRIFT_K * drift
            use_level = min(level, YOUNG_LEVEL_CAP)
        need = TARGET - visits
        r_star = required_rate(use_level, need)
        if r_star is None or use_level <= 0:
            continue
        prob = phi((rate - r_star) / SIGMA)
        scored.append((prob, str(g["id"])))

    # Highest probability first; id breaks ties so output is deterministic.
    scored.sort(key=lambda item: (-item[0], item[1]))
    picks = [gid for prob, gid in scored if prob >= PICK_P][:MAX_PICKS]

    # Empty-week gate: in a deeply down-drifting week nothing breaks out,
    # and any pick scores 0, so stay silent unless a pick is overwhelming.
    if drift <= GATE_DRIFT and (not picks or scored[0][0] < GATE_STRONG_P):
        return []
    return picks


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        in_dir = "/input"
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if not names:
            return 1
        in_path = os.path.join(in_dir, names[0])
        case_id = names[0][:-3]
        out_path = os.path.join("/output", case_id + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank_snapshot(snapshot)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
