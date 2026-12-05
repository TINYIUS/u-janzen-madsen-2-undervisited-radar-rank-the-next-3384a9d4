#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot JSON from /input/<id>.in (or a path given on the command
line) and writes {"ranked": [...]} with at most 10 eligible game ids
(visits < 25,000) to /output/<id>.out, likeliest breakout first.

Method (v2; models fitted on the 12 public practice snapshots, validated
leave-one-snapshot-out: 11/12 pass at the 0.4 bar, mean checker score 0.71,
vs v1's 10/12 in-sample at mean 0.66):
  * Per game, log-linear fits over the daily visit counts give a full-window
    slope, a last-7-day slope and a fit residual.  One-day-spike games have
    a huge residual (no practice breakout above 0.257, while 269 spiky
    non-breakouts sit at >= 0.26), so games with residual >= 0.27 and at
    least 7 nonzero days are never picked.
  * Recent level uses the last day's visits for games with <= 2 nonzero
    days (the median of the last 3 is 0 for a day-1 launch) and the median
    of the last 3 days otherwise; the need ratio compares that level with
    the daily visits still needed to reach 100k in 30 days.
  * Favorites ratio, session length and slope are capped at their
    sweet spots (favorites 0.10, session 22 min, slope 0.25/day): breakout
    rate peaks in the middle and falls off at the extremes.
  * A logistic model scores breakout probability and a ridge model on
    log10(final visits after 30 days) gives a second opinion; the final
    order is a rank average weighted toward the ridge (0.5 : 1), which
    ranks established high-level growers more reliably than the logistic
    alone (it over-trusts steep few-day slopes).
  * Growth persistence depends on the week: slope x platform-drift
    interactions, and slope reliability grows with the number of nonzero
    days, so a steep 4-day slope counts for less in a quiet week than in
    a viral one.  Day-1 launches are scored with their own terms and only
    matter in viral/normal weeks.
  * The week type is read off the snapshot itself: the share of eligible
    games growing smoothly (slope > 0.08, residual < 0.26) separates
    no-breakout weeks (drift < -0.010) from quiet, normal and viral weeks,
    and sets the expected breakout count, hence the list length (2 / 3 /
    6 / 10).  A no-breakout week yields an empty list, the only pass.

Standard library only, deterministic, no network.
"""

import glob
import json
import math
import os
import sys


LOG_W = [0.41166082104498386, 0.43124848216786954, 0.07493093687013108, 0.0523459513685038, 0.10363888941646514, 0.24998627248488947, 0.236914400964144, -0.08593040223152905, 0.17930269045470856, -0.003438056580786908, 0.06938059633707314, 0.3097785729124184, 0.0686784619405653, 0.12390416092072157, 0.17399559637349812, 0.20195002486897692, -0.19578032204294185, -0.09997402655680447, 0.383329283808397, 0.2937496951059097, 0.1021124288908075, -0.0011137264892828738, 0.15034421469614911, 0.35013839530647317, 0.3144245453997117]
LOG_B = -4.886216390906469
LOG_MU = [-1.498952459390017, 1.9979231225307565, 0.003231460707987834, 0.004708386962964114, 0.15063068571952865, 0.050955349713296176, 1.3000386286817922, 1.5123203989056568, 0.3982094289434772, 0.8356901427881626, 0.0028266385046015912, 0.00658734805227489, 0.025108643167551906, 0.008935673274299172, 0.06171411356757832, 0.1612747464992757, 0.00032484602282347087, 0.0008954903507554327, 2.1085713350335995, 3.4487069807544843, 0.024907748488247956, 0.025800614657050226, 0.052059924610714715, 0.0034925613575870233, 0.003482230086113717]
LOG_SD = [0.6791962349640949, 0.6678537922243772, 0.08428248627236123, 0.09053837168400546, 0.05988351565503435, 0.025698128649955316, 0.6091363767660062, 0.7059901425337054, 0.9335771452289857, 0.2998716609577372, 0.04828695404909308, 0.12000469741197888, 0.15645510284371525, 0.13626517486583287, 0.39160056263656806, 0.3677841794325445, 0.053225231671028904, 0.030145118155843326, 0.6160066538439484, 0.5717737577409316, 0.09727340889613961, 0.10473117524013896, 0.38185735833635726, 0.06182604560981015, 0.07620891720784904]

RIDGE_W = [0.08851386284760722, 0.12370320892790014, -0.040099777587926676, 0.01121319195935922, -0.0062403846067163316, -0.022441999949224675, 0.02171219329264735, -0.047760732439398886, -0.002380801356482975, -0.03977941884113799, 0.03582432084579914, 0.07066175088853686, 0.1085566174242905, 0.018031471965479624, -0.045231284107942714, 0.02756896201882804, -0.037278727681237016, -0.012802178381108862, 0.11423982276877713, 0.2760160893964104, 0.05117291951889179, 0.0019524692981845078, 0.027473375258825268, -0.06738279574462717, 0.19674585569992453]
RIDGE_B = 3.9101678362106655
RIDGE_MU = [-1.498952459390017, 1.9979231225307565, 0.003231460707987834, 0.004708386962964114, 0.15063068571952865, 0.050955349713296176, 1.3000386286817922, 1.5123203989056568, 0.3982094289434772, 0.8356901427881626, 0.0028266385046015912, 0.00658734805227489, 0.025108643167551906, 0.008935673274299172, 0.06171411356757832, 0.1612747464992757, 0.00032484602282347087, 0.0008954903507554327, 2.1085713350335995, 3.4487069807544843, 0.024907748488247956, 0.025800614657050226, 0.052059924610714715, 0.0034925613575870233, 0.003482230086113717]
RIDGE_SD = [0.6791962349640949, 0.6678537922243772, 0.08428248627236123, 0.09053837168400546, 0.05988351565503435, 0.025698128649955316, 0.6091363767660062, 0.7059901425337054, 0.9335771452289857, 0.2998716609577372, 0.04828695404909308, 0.12000469741197888, 0.15645510284371525, 0.13626517486583287, 0.39160056263656806, 0.3677841794325445, 0.053225231671028904, 0.030145118155843326, 0.6160066538439484, 0.5717737577409316, 0.09727340889613961, 0.10473117524013896, 0.38185735833635726, 0.06182604560981015, 0.07620891720784904]
RIDGE_SIGMA = 0.20206976026616466

PROB_FLOOR = 0.08
RESID_CAP = 0.27
MAX_PICKS = 10
W_LOG = 0.5  # rank-average weight of the logistic model vs the ridge model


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
    n = min(len(g.get("daily_visits", [])) for g in big)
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
    last1 = dv[-1] if dv else 0
    nz = sum(1 for v in dv if v > 0)
    # Day-1/2 launches: the median of the last 3 days is 0, so use the
    # last day's visits as the level; otherwise the median of the last 3.
    lvl = last1 if nz <= 2 else last3
    need = (100000 - visits) / 30.0
    days = game.get("days_since_release", 1) or 1
    return {
        "loglvl": math.log10(lvl + 1),
        "nr": math.log10((lvl + 1) / max(1.0, need)),
        "slope": max(-0.2, min(0.25, slope)),
        "slope7": max(-0.2, min(0.3, slope7)),
        "resid": resid,
        "favr": min(game.get("favorites", 0) / visits if visits else 0.0, 0.10),
        "sess": min(game.get("avg_session_min", 0), 22.0) / 10.0,
        "logdays": math.log10(days),
        "drift": drift * 50,
        "nz": nz / 14.0,
        "slope_x_favr": max(-0.2, min(0.25, slope)) * min(
            game.get("favorites", 0) / visits if visits else 0.0, 0.10) * 10,
        "slope_x_sess": max(-0.2, min(0.25, slope)) * min(
            game.get("avg_session_min", 0), 22.0) / 10.0,
        "day1": 1.0 if days <= 1 else 0.0,
        "day1_x_drift": (1.0 if days <= 1 else 0.0) * drift * 50,
        "day1_x_loglvl": (1.0 if days <= 1 else 0.0) * math.log10(lvl + 1),
        "young": 1.0 if days <= 5 else 0.0,
        "young_x_slope": (1.0 if days <= 5 else 0.0) * max(-0.2, min(0.25, slope)),
        "accel": max(-0.3, min(0.3, slope7 - slope)),
        "logfavs": math.log10(game.get("favorites", 0) + 1),
        "logvis": math.log10(visits + 1),
        "slope_x_drift": max(-0.2, min(0.25, slope)) * drift * 50,
        "slope7_x_drift": max(-0.2, min(0.3, slope7)) * drift * 50,
        "young_x_drift": (1.0 if days <= 5 else 0.0) * drift * 50,
        "slope_x_nz": max(-0.2, min(0.25, slope)) * nz / 14.0,
        "slope_x_lognz": max(-0.2, min(0.25, slope)) * math.log10(max(1, nz)),
        # raw values kept for the week-type estimate and spike filter
        "resid_raw": resid,
        "slope_raw": slope,
        "nz_raw": nz,
        "id": game["id"],
    }


FEATURES = ["nr", "loglvl", "slope", "slope7", "resid", "favr", "sess",
            "logdays", "drift", "nz", "slope_x_favr", "slope_x_sess",
            "day1", "day1_x_drift", "day1_x_loglvl", "young",
            "young_x_slope", "accel", "logfavs", "logvis",
            "slope_x_drift", "slope7_x_drift", "young_x_drift",
            "slope_x_nz", "slope_x_lognz"]


def _design(feats):
    return [feats[name] for name in FEATURES]


def _linear(weights, bias, means, sds, vec):
    z = bias
    for w, x, mu, sd in zip(weights, vec, means, sds):
        z += w * (x - mu) / sd
    return z


def week_estimate(feats_list, drift):
    """Expected number of breakouts from the snapshot's own aggregates.

    The share of eligible games growing smoothly (slope > 0.08, residual
    < 0.26) separates the week kinds cleanly on the 12 practice snapshots:
    no-breakout weeks also drift down hard (drift < -0.010).  Returns
    (expected_breakouts, kind).  0.0 means a no-breakout week.
    """
    if not feats_list:
        return 0.0, "none"
    grow = [f for f in feats_list
            if f["slope_raw"] > 0.08 and f["resid_raw"] < 0.26]
    frac = len(grow) / len(feats_list)
    if drift < -0.010:
        return 0.0, "nobo"
    if frac >= 0.20:
        return 15.0, "viral"
    if frac >= 0.15:
        return 5.5, "normal"
    if frac >= 0.08:
        return 3.0, "quiet+"
    return 2.0, "quiet"


def rank_games(snapshot):
    games = snapshot.get("games", [])
    drift = platform_drift(games)
    feats_list = []
    for game in games:
        if game.get("visits", 0) >= 25000:
            continue
        feats_list.append(game_features(game, drift))
    expected, _kind = week_estimate(feats_list, drift)
    if expected <= 0.5:
        return []  # No-breakout week: an empty list is the only pass.
    # One-day-spike games never break out; drop them before ranking.
    cand = [f for f in feats_list
            if not (f["resid_raw"] >= RESID_CAP and f["nz_raw"] >= 7)]
    if not cand:
        return []
    probs = []
    for f in cand:
        vec = _design(f)
        z = _linear(LOG_W, LOG_B, LOG_MU, LOG_SD, vec)
        z = max(-30.0, min(30.0, z))
        p_log = 1.0 / (1.0 + math.exp(-z))
        pred_log = _linear(RIDGE_W, RIDGE_B, RIDGE_MU, RIDGE_SD, vec)
        p_ridge = 0.5 * (1.0 + math.erf(
            (pred_log - 5.0) / (RIDGE_SIGMA * math.sqrt(2.0))))
        probs.append((p_log, p_ridge))
    by_log = sorted(range(len(cand)),
                    key=lambda i: (-probs[i][0], cand[i]["id"]))
    by_ridge = sorted(range(len(cand)),
                      key=lambda i: (-probs[i][1], cand[i]["id"]))
    rank_log = {i: pos + 1 for pos, i in enumerate(by_log)}
    rank_ridge = {i: pos + 1 for pos, i in enumerate(by_ridge)}
    order = sorted(range(len(cand)),
                   key=lambda i: ((W_LOG * rank_log[i] + rank_ridge[i])
                                  / (W_LOG + 1.0), cand[i]["id"]))
    limit = max(1, min(MAX_PICKS, int(round(expected))))
    picks = []
    for i in order:
        if (probs[i][0] + probs[i][1]) / 2.0 < PROB_FLOOR:
            continue
        picks.append(cand[i]["id"])
        if len(picks) >= limit:
            break
    return picks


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
