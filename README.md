# Undervisited Radar

Ranks the eligible Roblox games (< 25,000 visits) most likely to pass
100,000 visits within 30 days of a snapshot.

Run: `python3 main.py` reads `/input/<id>.in`, writes `/output/<id>.out`
(or `python3 main.py <input> <output>`).

Method: robust log-linear trend per game (spike-cut + winsorized), future
growth taken as ~half the snapshot slope, retention nudge from favorites
share and session length, breakout probability from the growth rate the
game would need to reach 100k, ranked with a 0.40 cutoff (max 10 picks).
Fresh launches use a week-drift prior. A deep negative platform drift
(median slope of established games <= -0.0165) means a no-breakout week,
so the answer is empty unless a pick is overwhelming (P >= 0.80).

Standard library only, no network, deterministic.
