# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/TINYIUS/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/TINYIUS/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A Python 3.13 program (stdlib only) that reads one snapshot of Roblox game
records from `/input/<id>.in` and writes a ranked shortlist of the games under
25,000 visits most likely to pass 100,000 visits within 30 days to
`/output/<id>.out`.

How it forecasts: per-game log-linear fits over the 14 daily visit counts
(full-window slope, last-7-day slope, fit residual), robust recent level,
favorites ratio, session length and days since release. A smoothness filter
removes one-day-spike traps (no practice breakout has a log-fit residual above
0.26, while spiky non-breakouts sit at 0.35 and up). Two logistic models
(established games vs new launches) plus a ridge model on log final visits
give breakout probabilities; list length follows the expected breakout count,
and a week with no real signal yields an empty list.

Public examples (kit checker): ex1 scores 1.0000; 10 of the 12 practice
snapshots pass at the 0.4 bar (p02 0.1952 and p06 0.2558 miss); all three
no-breakout weeks score 1.0000 with an empty list. Deterministic, ~0.05 s
per case.
