# undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yudhisutawan/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yudhisutawan/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline program that reads one snapshot of Roblox game records and ranks
the under-25k-visit games most likely to pass 100,000 visits within 30 days.

## How it works

`main.py` (Python 3.13, stdlib only) reads the snapshot from
`/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`.

1. **Features per game** — robust growth slopes (median/Theil–Sen on log
   3-day moving averages, so a single spike day cannot fake momentum),
   recent level vs. the visits still needed to reach 100k, an exponential
   30-day projection, and staying-power signals (favorites ratio, session
   length, age). New launches (few days of history) are scored on their
   active-days level, not on a meaningless slope.
2. **Model** — a small histogram gradient-boosted-trees ensemble
   (5 seeds × 400 depth-3 trees, quantile-binned; fitted weights in
   `model.json`), trained on the 12 public practice snapshots.
3. **Week gate** — if the platform-wide median daily-visits ratio (last 7
   days vs first 7) is below 0.92, the week is a no-breakout week and the
   program answers with an empty list (an empty list scores 1 there, any
   pick scores 0).
4. **Pick count** — the number of picks is chosen to maximise the expected
   official score under the model's probabilities (1–10): about 2–4 in
   quiet weeks, up to 10 in viral weeks, so weak extra picks do not dilute
   the score through the denominator.

## Validation (leave-one-snapshot-out on the 12 practice snapshots)

- Dev points at the 0.4 bar: **88/96**; mean official score **0.68**
  (no-breakout weeks all score 1.0 via the week gate).
- On 80 synthetic held-out snapshots built by mixing games across practice
  snapshots: mean score 0.93, 100% at or above the 0.4 bar.
- Deterministic (two runs byte-identical); ~0.3 s per test, far under the
  2 s cap.

## Run locally

```sh
mkdir -p input output
cp <snapshot>.in input/
python3 main.py   # writes output/<id>.out
```

---

<sub>Entered on [make.fun](https://make.fun/?ref=daring-heron-28&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
