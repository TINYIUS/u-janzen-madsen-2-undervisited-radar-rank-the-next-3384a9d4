#!/usr/bin/env python3
"""Undervisited Radar v2 — rank the Roblox games most likely to break out.

Reads one snapshot JSON ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} — at most 10 eligible game ids
(visits < 25,000), likeliest breakout first — to /output/<id>.out.

Method (fitted on the 12 public practice snapshots):
  * Per game, a log-linear fit of daily visits over the active days gives a
    full-window slope, a recent-7-day slope and a fit residual; the robust
    level is the median of the last 3 days (the last day's value for games
    released <= 2 days ago). Favorites ratio is capped at 0.10, average
    session at 22 minutes, slopes at 0.25/day. Short histories shrink their
    slopes by (nact-1)/(nact+1); with fewer than 4 active days the residual
    is replaced by the neutral value 0.17.
  * Two models rank the games: a logistic model for breakout probability and
    a ridge model for log future-visit growth. Their percentile ranks are
    averaged with weights 0.5 (logistic) : 1 (ridge); in an ultra-quiet
    week (smooth-growth share < 0.055) a headroom term — log(30 days at the
    robust level) minus log(visits still needed to reach 100k) — joins
    with weight 0.5, because slow growth makes the distance to the
    threshold decide more than the slope does.
  * Two hard filters: a game released >= 7 days ago whose residual is
    >= 0.30 is a one-day spike trap and is never picked; in a week whose
    smooth-growth share is < 0.20, games released <= 2 days ago are never
    picked.
  * Week type, from the share of eligible games growing smoothly
    (slope > 0.08 and residual < 0.27) plus the platform's total-visit
    drift, sets the list length: share < 0.055 and drift < 0.010 -> empty
    (a week where nothing breaks out); share < 0.055 otherwise -> 2 picks
    (only 2-4 games break out in such a week, so a third pick usually
    only dilutes the score); < 0.145 -> 3 picks; < 0.20 -> 6;
    >= 0.20 -> 10 picks.

Python 3.13, standard library only, no network, fully deterministic.
"""

import json
import math
import os
import sys

# Fitted constants (feature order: slope_full, slope_recent, resid,
# log_level, fav_ratio, avg_session_min), fitted on the 12 practice
# snapshots: logistic regression (L2=3) on breakout, ridge regression
# (L2=30) on log(outcome / visits).
MU = [0.013211734084668044, 0.00868813535346093, 0.22543481420445854,
      4.699452282472806, 0.05078885745850984, 13.065892473118282]
SD = [0.068253295124985, 0.08775043613279386, 0.20407221836958153,
      1.5318461106258, 0.025647939545651966, 6.102964034790245]
W_LOG = [1.1708081972116462, 0.09248012587585927, -1.2155292617903508,
         1.4802723612277762, 0.3995040057293263, 0.40715504770090855]
B_LOG = -5.427204335390447
W_RIDGE = [0.6262371180549425, -0.11569828399594421, -0.5560736750749952,
           0.40777250560313555, 0.052602160795833686, 0.025761124466850242]

W_LOGISTIC = 0.5
W_RIDGE_W = 1.0

ELIGIBLE_VISITS = 25000
MAX_PICKS = 10


def _ols(xs, ys):
    """Least-squares line through (xs, ys); returns (slope, rmse)."""
    n = len(xs)
    if n < 2:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0.0:
        return 0.0, math.sqrt(sum((y - my) ** 2 for y in ys) / n)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    inter = my - slope * mx
    rmse = math.sqrt(sum((y - (inter + slope * x)) ** 2
                         for x, y in zip(xs, ys)) / n)
    return slope, rmse


def _cap(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def game_features(game):
    """Feature dict for one game record."""
    daily = game["daily_visits"]
    dsr = game["days_since_release"]
    active = [v for v in daily if v > 0]
    nact = len(active)
    logs = [math.log(v + 1.0) for v in active]

    slope_full, resid = _ols(list(range(nact)), logs)
    k = min(7, nact)
    slope_recent, _ = _ols(list(range(k)), logs[-k:]) if k >= 2 else (0.0, 0.0)

    if nact >= 2:
        shrink = (nact - 1) / (nact + 1)
        slope_full = _cap(slope_full, -0.25, 0.25) * shrink
        slope_recent = _cap(slope_recent, -0.25, 0.25) * shrink
    else:
        slope_full = 0.0
        slope_recent = 0.0
    if nact < 4:
        resid = 0.17

    if dsr <= 2:
        level = float(daily[-1]) if daily else 0.0
    else:
        last3 = sorted(daily[-3:])
        level = float(last3[1]) if len(last3) == 3 else float(daily[-1])

    visits = game["visits"]
    fav = min(game["favorites"] / visits, 0.10) if visits > 0 else 0.0
    sess = min(game["avg_session_min"], 22.0)
    return {
        "id": game["id"],
        "visits": visits,
        "dsr": dsr,
        "nact": nact,
        "slope_full": slope_full,
        "slope_recent": slope_recent,
        "resid": resid,
        "level": level,
        "log_level": math.log(level + 1.0),
        "fav": fav,
        "sess": sess,
    }


def _percentile(values, feats):
    """Rank position / (n - 1), ties broken deterministically by level/id."""
    n = len(values)
    if n <= 1:
        return [0.0] * n
    order = sorted(range(n),
                   key=lambda j: (values[j], -feats[j]["level"], feats[j]["id"]))
    perc = [0.0] * n
    for pos, j in enumerate(order):
        perc[j] = pos / (n - 1)
    return perc


def solve_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games") or []
    if not games:
        return []

    feats = [game_features(g) for g in games if g["visits"] < ELIGIBLE_VISITS]
    if not feats:
        return []

    # Week type: smooth-growth share among eligible games + platform drift.
    smooth = sum(1 for f in feats
                 if f["slope_full"] > 0.08 and f["resid"] < 0.27)
    share = smooth / len(feats)
    width = min(7, len(games[0]["daily_visits"]))
    first = sum(sum(g["daily_visits"][:width]) for g in games)
    last = sum(sum(g["daily_visits"][-width:]) for g in games)
    if first > 0 and last > 0:
        drift = (math.log(last + 1.0) - math.log(first + 1.0)) / width
    else:
        drift = 0.0

    if share < 0.055 and drift < 0.010:
        limit = 0
    elif share < 0.055:
        # Ultra-quiet week: only 2-4 games break out, so a third pick is
        # usually wrong and only dilutes the score; keep the two best.
        limit = 2
    elif share < 0.145:
        limit = 3
    elif share < 0.20:
        limit = 6
    else:
        limit = MAX_PICKS
    if limit == 0:
        return []

    # Hard filters: old spike traps, and brand-new games in slow weeks.
    cand = [f for f in feats
            if not (f["dsr"] >= 7 and f["resid"] >= 0.30)
            and not (share < 0.20 and f["dsr"] <= 2)]
    if not cand:
        return []

    # Logistic (breakout probability) + ridge (log future growth), combined
    # as a weighted average of percentile ranks, 0.5 : 1.
    keys = ("slope_full", "slope_recent", "resid", "log_level", "fav", "sess")
    plog = []
    pridge = []
    for f in cand:
        xs = [ (f[key] - MU[i]) / SD[i] for i, key in enumerate(keys) ]
        z = B_LOG + sum(w * x for w, x in zip(W_LOG, xs))
        plog.append(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z)))))
        pridge.append(sum(w * x for w, x in zip(W_RIDGE, xs)))
    perc_log = _percentile(plog, cand)
    perc_ridge = _percentile(pridge, cand)
    # Headroom: log(30 days at the robust level) minus log(visits still
    # needed to reach 100k). In an ultra-quiet week (share < 0.055) growth
    # is slow, so how far a game still has to go decides more than its
    # slope does; in faster weeks slope dominates and headroom is ignored.
    hr = [math.log(30.0 * f["level"] + 1.0) - math.log(100000.0 - f["visits"])
          for f in cand]
    perc_hr = _percentile(hr, cand)
    hr_w = 0.5 if share < 0.055 else 0.0
    total = W_LOGISTIC + W_RIDGE_W + hr_w
    combined = [(W_LOGISTIC * a + W_RIDGE_W * b + hr_w * c) / total
                for a, b, c in zip(perc_log, perc_ridge, perc_hr)]

    order = sorted(range(len(cand)),
                   key=lambda j: (-combined[j], -cand[j]["level"], cand[j]["id"]))
    return [cand[j]["id"] for j in order[:limit]]


def solve_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        picks = solve_snapshot(snapshot)
    except Exception:
        picks = []
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")


def main(argv):
    if len(argv) >= 3:
        solve_file(argv[1], argv[2])
        return 0
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    if len(argv) >= 2:
        in_path = argv[1]
        out_path = os.path.join(
            out_dir,
            os.path.splitext(os.path.basename(in_path))[0] + ".out")
        os.makedirs(out_dir, exist_ok=True)
        solve_file(in_path, out_path)
        return 0
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for name in names:
        solve_file(os.path.join(in_dir, name),
                   os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
