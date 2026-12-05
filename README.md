# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/TINYIUS/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/TINYIUS/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A Python 3.13 program (stdlib only) that reads one snapshot of Roblox game
records from `/input/<id>.in` and writes a ranked shortlist of the games under
25,000 visits most likely to pass 100,000 visits within 30 days to
`/output/<id>.out`.

How it forecasts (v2): per-game log-linear fits over the 14 daily visit counts
(full-window slope, last-7-day slope, fit residual), robust recent level
(last day's visits for launches with <= 2 nonzero days, median of the last
3 otherwise), favorites ratio, session length and days since release, all
capped at their sweet spots (favorites 0.10, session 22 min, slope
0.25/day). A smoothness filter removes one-day-spike traps (no practice
breakout has a log-fit residual above 0.257, while spiky non-breakouts sit
at 0.26 and up). A logistic model and a ridge model on log final visits
give breakout probabilities; the final order is a rank average weighted
toward the ridge (0.5 : 1), which ranks established high-level growers
more reliably. Growth persistence depends on the week (slope x platform
drift, slope reliability by nonzero days). The week type is read off the
snapshot itself — the share of smoothly growing games plus the platform
drift — and sets the expected breakout count and hence the list length
(quiet 2–3, normal 6, viral 10); a no-breakout week yields an empty list.

Public examples (kit checker): ex1 scores 1.0000; 11 of the 12 practice
snapshots pass at the 0.4 bar (only p06 misses at 0.2163 in-sample;
leave-one-snapshot-out validation also gives 11/12, mean 0.71, vs v1's
10/12 in-sample at mean 0.66). All three no-breakout weeks score 1.0000
with an empty list. Deterministic, ~0.05 s per case.
