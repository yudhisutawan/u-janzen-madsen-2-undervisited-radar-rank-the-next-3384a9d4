# Undervisited Radar: Rank the Next Roblox Breakout

[![Competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yudhisutawan/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yudhisutawan/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A make.fun bounty entry ($500): given one snapshot of Roblox game records,
rank the games under 25,000 total visits most likely to pass 100,000 visits
within the 30 days after the snapshot.

## How it works

`main.py` is a pure-stdlib Python program. It reads the snapshot from
`/input/<id>.in` and writes `{"ranked": [...]}` (at most ten game ids,
likeliest first) to `/output/<id>.out`.

The ranking comes from a histogram gradient-boosting model with a logistic
loss, fitted offline on the twelve public practice snapshots:

- **Signals.** 35 per-game features from each game's own record: recent
  levels and medians, robust growth slopes (Theil-Sen on the log of the
  3-day moving average, and least squares over the nonzero days), favorites
  share, session length, age, coverage of the visits still needed, and
  exponential projections of the next 30 days. One-day spikes are measured
  separately so they cannot pass as sustained growth.
- **Model.** Five independently seeded forests of 400 depth-3 trees each
  (learning rate 0.04), averaged in probability space. The fitted trees and
  their quantile bin edges ship in `model.json`; `main.py` only evaluates
  them.
- **Week guard.** The platform's median growth separates dead weeks from
  live ones: below 0.92 the snapshot answers with an empty list (the only
  answer that scores when nothing breaks out), with a borderline band that
  also requires the typical game to still be shrinking.
- **Pick count.** The number of picks follows the model's own arithmetic --
  the expected number of breakouts, or the count maximizing the expected
  official score, as `model.json` names. Order is by averaged probability,
  ties broken by id, so repeated runs write identical bytes.

## Validation

Leave-one-out over the twelve practice snapshots (fit on eleven, rank the
held-out one, score with the official formula at the 0.4 bar): **88/96
points**. The entry is deterministic, runs in well under the 2-second cap
per case, and uses only the Python standard library.

## Files

- `main.py` -- the entry program (stdlib only)
- `model.json` -- fitted forests (5 seeds x 400 trees) and bin edges
- `LICENSE` -- MIT
