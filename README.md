[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/abdul2774/roblox-radar-4-dec/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/abdul2774/roblox-radar-4-dec/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)

# Undervisited Radar — Roblox Breakout Forecaster

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

Given one simulated snapshot of Roblox games (total visits, favorites,
session length, age, 14 days of daily visits), the program ranks the
under-25,000-visit games most likely to pass 100,000 visits within the
next 30 days, and writes at most 10 ids to `/output/<id>.out`.

## Method (v1)

A fitted logistic-regression forecaster, not a hand-tuned heuristic
(naive heuristics scored 0–16/96 on the dev examples; this model scores
72/96 leave-one-snapshot-out, bar 0.4):

1. **Platform-drift gate.** When established games (≥25k visits) drift
   down (last-day / first-day daily visits < 0.88), the week almost
   certainly has no breakout, so the answer is an empty list. An empty
   list scores 1 on a no-breakout week and any pick scores 0.
2. **12 features per eligible game:** robust recent rate (median of the
   last 3 non-zero days), log-linear slopes over 7 and 3 days, a 30-day
   geometric projection vs the visits still needed, favorites ratio,
   session length, spike measures, age, history length, growth ratio
   and a new-launch flag.
3. **Logistic regression** fitted offline on the 12 public practice
   snapshots (68 breakouts / 2,325 eligible games), shipped as
   `weights.json`. Picks above a probability threshold, with the list
   length capped by the week's drift (2 / 4 / 8) — short lists are what
   score in quiet weeks, where even a perfect 10-pick list caps at ~0.36.

## Run

```sh
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
python3 main.py in/ out/   # local testing with explicit directories
```

Python 3.13, standard library only. Fully deterministic (no randomness;
ties broken by game id). A single case runs in well under the 2-second cap.

## Files

- `main.py` — the forecaster (entrypoint).
- `weights.json` — fitted logistic weights, means and standard deviations
  (plain-text data file, as the rules allow).

## License

MIT — see `LICENSE`.
