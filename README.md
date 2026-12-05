# Undervisited Radar v2 — Rank the Next Roblox Breakout

[![make.fun](https://img.shields.io/badge/make.fun-Undervisited%20Radar-blue)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org/)
[![stdlib only](https://img.shields.io/badge/deps-stdlib%20only-green)](https://docs.python.org/3/library/)
[![license: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A program that reads one snapshot of Roblox game records and ranks the
under-25,000-visit games most likely to pass 100,000 visits within the next
30 days. Entry for the
[Undervisited Radar](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
competition on make.fun ($500, winner-takes-all, blind rounds).

## Usage

```sh
python3 main.py            # reads /input/*.in, writes /output/*.out
python3 main.py in.json out.json   # single snapshot
```

Reads `/input/<id>.in`, writes `/output/<id>.out` as
`{"ranked": ["g123", ...]}` — at most 10 eligible game ids, likeliest
breakout first (an empty list for a week where nothing breaks out).
`INPUT_DIR` / `OUTPUT_DIR` environment variables override the directories.
Python 3.13, standard library only, no network, fully deterministic
(~50 ms per snapshot, far inside the 2 s cap).

## How it works (v2)

Per game, a log-linear fit of the 14 daily visit counts gives a full-window
slope, a recent-7-day slope and a fit residual; the robust level is the
median of the last 3 days (the last day's value for games released ≤ 2 days
ago). Favorites ratio is capped at 0.10, average session at 22 minutes,
slopes at 0.25/day. Short histories shrink their slopes by
(nact−1)/(nact+1); with fewer than 4 active days the residual is replaced
by the neutral value 0.17.

Two models rank the games — a logistic model for breakout probability and
a ridge model for log future-visit growth (both fitted on the 12 public
practice snapshots, weights embedded in `main.py`) — and their percentile
ranks are averaged with weights 0.5 (logistic) : 1 (ridge).

Two hard filters:

- a game released ≥ 7 days ago whose residual is ≥ 0.30 is a one-day spike
  trap and is never picked;
- in a week whose smooth-growth share is < 0.20, games released ≤ 2 days
  ago are never picked.

Week type, from the share of eligible games growing smoothly (slope > 0.08
and residual < 0.27) plus the platform's total-visit drift, sets the list
length: share < 0.055 and drift < 0.010 → empty list; < 0.145 → 3 picks;
< 0.20 → 6 picks; ≥ 0.20 → 10 picks.

## Practice results (kit checker, bar 0.4)

| case | score | | case | score | | case | score |
| ---- | ----- | | ---- | ----- | | ---- | ----- |
| ex1  | 1.000 ✓ | | p05  | 0.637 ✓ | | p09  | 0.775 ✓ |
| p01  | 0.296 ✗ | | p06  | 0.586 ✓ | | p10  | 1.000 ✓ |
| p02  | 0.765 ✓ | | p07  | 0.523 ✓ | | p11  | 1.000 ✓ |
| p03  | 0.765 ✓ | | p08  | 0.931 ✓ | | p12  | 1.000 ✓ |
| p04  | 0.553 ✓ | |      |       | |      |       |

11 of 12 practice snapshots pass (mean score 0.736); ex1 scores 1.000.
The one miss, p01 (0.296), is a quiet week where the top two candidates
are separated by 0.007 in combined rank — the true breakout sits 2nd.
Two runs produce byte-identical outputs.
