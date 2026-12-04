# Steam hardware survey: who meets the floor

**Question.** game-rag targets machines with at least **16 GB of system RAM
and 8 GB of VRAM**: below that, a game, a local language model and its
retrieval cannot share the machine without results too poor to work around.
How much of the Steam player base is that?

```sh
python3 survey.py                       # the floor, last 12 months
python3 survey.py --ram 32 --vram 12    # another floor
python3 survey.py --months 36 --format csv
python3 survey.py --refresh             # re-download the data
```

Standard library only; Python 3.10+.

## Source

The [Steam Hardware & Software Survey](https://store.steampowered.com/hwsurvey)
publishes only the current month. [jdegene/steamHWsurvey](https://github.com/jdegene/steamHWsurvey)
collects every month since November 2008 into one CSV (`shs.csv`), updated
monthly. The script downloads it into `.cache/` and **it is never
committed**: that repository carries no licence and the figures are Valve's.
What is committed here is our own analysis of them.

## Method

- A machine meets a RAM or VRAM floor when its bucket's size is at or
  above it. "Other" (under 2% of VRAM, under 1% of RAM) counts as not
  meeting it, so every figure is conservative by at most that much.
- **The survey never publishes RAM and VRAM jointly**, so the share meeting
  both is not observable. It is bounded: at least `RAM + VRAM - 1` (the
  Fréchet bound), at most `min(RAM, VRAM)`. Since a machine with an 8 GB+
  graphics card almost always has 16 GB+ of RAM, the truth is likely close
  to the upper bound. The survey's GPU-model table could tighten this; not
  done yet.
- A month whose shares do not sum to 100% within 1% is flagged, since a
  scrape that lost rows would look like a real shift.

## Findings (data to November 2026, read 2026-12-04)

| month | RAM ≥ 16 GB | VRAM ≥ 8 GB | both, at least | both, at most |
| --- | --- | --- | --- | --- |
| 2025-12 | 86.9% | 66.9% | 53.7% | 66.9% |
| 2026-03 | 87.0% | 73.5% | 60.5% | 73.5% |
| 2026-06 | 87.7% | 75.2% | 62.9% | 75.2% |
| 2026-09 | 89.2% | 79.6% | 68.8% | 79.6% |
| 2026-11 | 88.4% | 78.3% | 66.7% | 78.3% |

Over the twelve months to November 2026:

- **RAM is not the constraint.** 87.7% on average, flat (± 0.7).
- **VRAM is**, and it is moving: 66.9% → 78.3%, **+11.4 points** in a year,
  about one a month.
- So the floor reaches **roughly two-thirds to three-quarters-plus** of
  surveyed Steam machines today, and more each month.

## Caveats

- **Month-to-month noise is large.** A single VRAM bucket moved 8–9 points
  in one month (November 2026: 8 GB +8.1, 16 GB −9.3). Quote a mean over
  several months, not one month.
- **About 5% report 128 MB–1 GB of VRAM**, almost certainly integrated
  graphics reporting reserved memory. They fall below the floor either way.
- **Surveyed Steam users are not our audience.** People who buy a game that
  runs a language model locally will skew towards better hardware; these
  figures are a lower bound on reach, not an estimate of it.
- **VRAM is not ours alone.** The floor says nothing about how the 8 GB is
  split between rendering, the language model and its KV cache. That budget
  is a separate decision.
