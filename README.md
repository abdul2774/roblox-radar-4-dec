# Roblox Radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/abdul2774/roblox-radar-4-dec/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/abdul2774/roblox-radar-4-dec/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty **"Undervisited Radar: Rank the Next Roblox Breakout"** ($500, 15 paid places, free entry). The program reads a snapshot of Roblox games and ranks the undervisited ones by their chance of breaking out to 100,000+ visits within 30 days.

## How it works

A fitted **logistic-regression forecaster** over 17 features per eligible game
(visits < 25,000):

- robust recent rate — median of the last 3 non-zero days
- log-linear slope over 7 days and 3 days (capped −0.10..+0.18)
- 30-day geometric projection vs the visits still needed to reach 100,000
- favorites ratio and average session length
- spike and last-day spike (a lone huge last day is a trap, not a breakout)
- game age, history length, growth ratio, new-launch flag
- trend-quality signals: R² of the log-linear fit over the full history,
  slope minus platform drift slope, recent-5-day slope, a spike cap ratio,
  and a spike-capped projection

Fitted on the 12 practice snapshots (68 breakouts / 2,325 eligible games),
L2 = 0.5, positive weight 3.0, validated leave-one-snapshot-out (88/96).

**Platform-drift gate:** drift of established games (last-day / first-day
daily visits) below 0.88 means a no-breakout week — the program outputs an
empty list. **Ranking gates:** single-day-spike games are dropped, and in
quiet weeks (drift < 1.3) games with four or fewer non-zero days are
dropped. **Adaptive list length:** every game within half of the top
probability (and above the 0.03 threshold) is picked, up to 10 — the list
stays short unless the week is hot, because a wrong pick hurts.

## Files

- `main.py` — the forecaster (Python 3.13, standard library only)
- `weights.json` — fitted weights and thresholds (plain text data file)
- `LICENSE` — MIT

## Running

```sh
python3 main.py /input /output
```

Reads `/input/<id>.in` (one JSON snapshot each), writes
`/output/<id>.out` as `{"ranked": ["g123", ...]}` — at most 10 ids, most
confident first, or an empty list when no game clears the bar. Fully
deterministic: two runs write byte-identical output. Fast: at most
0.15 s per case (limit 2 s).

## Dev results

**92/100** on the 13 public dev examples (example + 12 practice snapshots).

## Results (dev)

Official kit checker (`examples/reference/checker/pack/main.ts`), bar 0.4
per practice case, 4 points for the example:

| case | score | picks | pass | | case | score | picks | pass |
|------|-------|-------|------|-|------|-------|-------|------|
| ex1  | 1.000 | 1     | yes  | | p07  | 0.531 | 10    | yes  |
| p01  | 0.469 | 3     | yes  | | p08  | 0.789 | 10    | yes  |
| p02  | 0.390 | 4     | no   | | p09  | 0.461 | 10    | yes  |
| p03  | 0.469 | 2     | yes  | | p10  | 1.000 | 0     | yes  |
| p04  | 0.485 | 4     | yes  | | p11  | 1.000 | 0     | yes  |
| p05  | 0.637 | 4     | yes  | | p12  | 1.000 | 0     | yes  |
| p06  | 0.550 | 8     | yes  | | **total** | | | **92/100** |

Viral weeks are strong (0.46–0.79) and the quiet weeks are fixed except
p02 (0.390, just below the 0.4 bar). The three no-breakout weeks all score
1.000 via the drift gate. Leave-one-snapshot-out estimate: 88/96.
