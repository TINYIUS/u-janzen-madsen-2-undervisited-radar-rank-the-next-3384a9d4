#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot JSON from /input/<id>.in (or a path given on the command
line) and writes {"ranked": [...]} with at most 10 eligible game ids
(visits < 25,000) to /output/<id>.out, likeliest breakout first.

Method (fitted on the 12 public practice snapshots):
  * Per game, a log-linear fit over the 14 daily visit counts gives a
    full-window slope, a last-7-day slope and a fit residual.  One-day-spike
    games have a huge residual (breakouts never exceed ~0.26, while 241
    non-breakouts sit at >= 0.35), so older games with residual >= 0.30 are
    never picked.
  * Two logistic models score breakout probability: one for established
    games (days > 5), one for new launches (days <= 5), from the recent
    level (median of the last 3 days), slopes, residual, favorites ratio,
    session length, age, how the recent level compares with the daily
    visits still needed to reach 100k, and the platform drift (log slope
    of the big games' total daily visits).
  * A ridge regression on log10(final visits after 30 days) gives a second
    opinion; the final order is the average of the two rank orders.
  * Picks are the games (in that order) whose logistic probability is at
    least 0.15, at most 10.  When the platform is drifting down hard and
    the expected number of breakouts is low, the week is treated as a
    no-breakout week and the list is empty.

Standard library only, deterministic, no network.
"""

import glob
import json
import math
import os
import sys

# ---------------------------------------------------------------- features
OLD_FEATS = ["loglast3", "slope", "slope7", "resid", "favr", "sess",
             "logdays", "needratio", "drift"]
NEW_FEATS = ["loglast3", "needratio", "favr", "sess", "drift", "nz"]

# Logistic model for established games (days_since_release > 5).
OLD_W = [0.7454872891556027, 1.1763403202845202, -0.15508610314336568,
         -1.1797905660860233, 0.3857737034154966, 0.17115292695805698,
         0.237735351700294, 0.7409787403960383, 0.3792130109501516]
OLD_B = -5.322630450340336
OLD_MU = [1.957392607754323, 0.018744354975208547, 0.020151871041359192,
          0.2433100230861607, 0.05247525422483739, 13.98663987945756,
          1.7424619358275046, -1.5333251426225032, 0.008300948341919322]
OLD_SD = [0.658755078942368, 0.08187000379013841, 0.13487518180065072,
          0.21747359371980168, 0.02964768520665138, 7.76189628655468,
          0.5380879132012117, 0.676163855830522, 0.018723379641646085]

# Logistic model for new launches (days_since_release <= 5).
NEW_W = [-0.09915377175417046, -0.07540475285499375, 0.3453285138015879,
         0.5517623869847427, 0.8344520341972017, -0.06934058643656023]
NEW_B = -3.4519071676769295
NEW_MU = [2.1429477793493756, -1.3722881413487387, 0.052419257791431785,
          13.374550898203594, 0.0064560541238796445, 2.9011976047904193]
NEW_SD = [1.007655180679739, 1.0128031090504375, 0.031008350242349894,
          7.644639952796235, 0.01807477881397985, 1.2353810061731663]

# Ridge regression on log10(visits after 30 days), all games.
OLS_W = [-0.46507037366281084, 0.1764795845081546, -0.07342146009708543,
         -0.09869641305876561, 0.018577923482061404, 0.020049719359833344,
         0.027630523221501224, 0.8643527547368192, 0.026142928222841994]
OLS_B = 6.91935722188232
OLS_MU = [1.9840487055232467, 0.01648684528243717, 0.01790704996412754,
          0.21873044895803898, 0.05246721000601697, 13.898709677419355,
          1.5516363086419542, -1.5101912250201646, 0.008035918376833191]
OLS_SD = [0.722299778551086, 0.09656147830484521, 0.13910657495555784,
          0.21218339803579048, 0.029846974926636682, 7.74813570720197,
          0.6869423068513257, 0.7362517312910789, 0.01864282638106073]

PROB_FLOOR = 0.15
RESID_CAP = 0.30
NOBO_DRIFT = -0.008
NOBO_SUM_P = 4.0
MAX_PICKS = 10


def _ols(xs, ys):
    """Ordinary least squares on (xs, ys); returns (slope, intercept, rmse)."""
    if len(xs) < 2:
        return 0.0, (ys[0] if ys else 0.0), 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else 0.0
    inter = my - slope * mx
    resid = math.sqrt(sum((y - (inter + slope * x)) ** 2
                          for x, y in zip(xs, ys)) / len(xs))
    return slope, inter, resid


def platform_drift(games):
    """Log-linear slope of the big games' (visits >= 25000) total daily visits."""
    big = [g for g in games if g.get("visits", 0) >= 25000]
    if not big:
        return 0.0
    n = len(big[0].get("daily_visits", []))
    if n < 2:
        return 0.0
    totals = [sum(g.get("daily_visits", [0] * n)[i] for g in big)
              for i in range(n)]
    xs = list(range(n))
    ys = [math.log(max(1, t)) for t in totals]
    slope, _, _ = _ols(xs, ys)
    return slope


def game_features(game, drift):
    """Feature dict for one game, matching the fitted models."""
    dv = game.get("daily_visits", [])
    visits = game.get("visits", 0)
    xs = [i for i, v in enumerate(dv) if v > 0]
    ys = [math.log(v) for v in dv if v > 0]
    slope, _, resid = _ols(xs, ys)
    slope7, _, _ = _ols([i for i, v in enumerate(dv[-7:]) if v > 0],
                        [math.log(v) for v in dv[-7:] if v > 0])
    last3 = sorted(dv[-3:])[1] if len(dv) >= 3 else (dv[-1] if dv else 0)
    nz = sum(1 for v in dv if v > 0)
    need = (100000 - visits) / 30.0
    days = game.get("days_since_release", 1) or 1
    return {
        "loglast3": math.log10(last3 + 1),
        "slope": max(-0.3, min(0.4, slope)),
        "slope7": max(-0.3, min(0.5, slope7)),
        "resid": min(1.2, resid),
        "favr": game.get("favorites", 0) / visits if visits else 0.0,
        "sess": game.get("avg_session_min", 0),
        "logdays": math.log10(days),
        "needratio": math.log10((last3 + 1) / max(1.0, need)),
        "drift": drift,
        "new": 1.0 if days <= 5 else 0.0,
        "nz": nz,
    }


def _linear(weights, bias, means, sds, feats, names):
    z = bias
    for w, name, mu, sd in zip(weights, names, means, sds):
        z += w * (feats[name] - mu) / sd
    return z


def breakout_prob(feats):
    if feats["new"] > 0:
        z = _linear(NEW_W, NEW_B, NEW_MU, NEW_SD, feats, NEW_FEATS)
    else:
        z = _linear(OLD_W, OLD_B, OLD_MU, OLD_SD, feats, OLD_FEATS)
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def predicted_log_final(feats):
    return _linear(OLS_W, OLS_B, OLS_MU, OLS_SD, feats, OLD_FEATS)


def rank_games(snapshot):
    games = snapshot.get("games", [])
    drift = platform_drift(games)
    scored = []
    for game in games:
        if game.get("visits", 0) >= 25000:
            continue
        feats = game_features(game, drift)
        # One-day-spike games: huge log-fit residual, never break out.
        if feats["nz"] >= 7 and feats["resid"] >= RESID_CAP:
            continue
        prob = breakout_prob(feats)
        pred = predicted_log_final(feats)
        scored.append((prob, pred, game["id"]))
    if not scored:
        return []
    total_prob = sum(p for p, _, _ in scored)
    if drift < NOBO_DRIFT and total_prob < NOBO_SUM_P:
        return []  # No-breakout week: an empty list is the only pass.
    # List length tracks the expected number of breakouts: extra picks past
    # it only inflate the score's denominator.  In a viral week (many
    # breakouts expected) the denominator is already capped at 10 picks,
    # so take the full 10.
    if total_prob >= 7.0:
        limit = MAX_PICKS
    else:
        limit = max(2, min(MAX_PICKS, math.floor(total_prob + 0.5)))
    # Average of the logistic-probability rank and the regression rank.
    by_prob = sorted(range(len(scored)), key=lambda i: (-scored[i][0], scored[i][2]))
    by_pred = sorted(range(len(scored)), key=lambda i: (-scored[i][1], scored[i][2]))
    rank_prob = {i: pos + 1 for pos, i in enumerate(by_prob)}
    rank_pred = {i: pos + 1 for pos, i in enumerate(by_pred)}
    order = sorted(range(len(scored)),
                   key=lambda i: ((rank_prob[i] + rank_pred[i]) / 2.0,
                                  scored[i][2]))
    return [scored[i][2] for i in order
            if scored[i][0] >= PROB_FLOOR][:limit]


def find_input():
    """Locate the snapshot: argv paths, else the single *.in under /input."""
    if len(sys.argv) >= 2:
        return sys.argv[1], (sys.argv[2] if len(sys.argv) >= 3 else None)
    in_dir = os.environ.get("RADAR_INPUT_DIR", "/input")
    out_dir = os.environ.get("RADAR_OUTPUT_DIR", "/output")
    ins = sorted(glob.glob(os.path.join(in_dir, "*.in")))
    if not ins:
        raise SystemExit("no .in file found under %s" % in_dir)
    src = ins[0]
    stem = os.path.splitext(os.path.basename(src))[0]
    return src, os.path.join(out_dir, stem + ".out")


def main():
    src, dst = find_input()
    if dst is None:
        base = os.path.splitext(os.path.basename(src))[0]
        dst = os.path.join(os.path.dirname(src), base + ".out")
    with open(src, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_games(snapshot)
    parent = os.path.dirname(dst)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
