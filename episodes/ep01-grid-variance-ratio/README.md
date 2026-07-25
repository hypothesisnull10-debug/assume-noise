# Episode 1 — Grid bot vs the variance ratio

**Verdict: DOESN'T WORK**

## Reproduce

```bash
python fetch_moex.py --ticker USDRUBF --interval 60 --years 3
python diagnose.py --csv USDRUBF_60.csv
```

## What the run showed

| Metric | Value |
|---|---|
| Bars | 11,996 hourly, 2023-07 to 2026-07 |
| Variance ratio, q=24 | **1.254** (~5 sigma above 1) |
| Variance ratio, q=2 | 1.006 |
| Half-life of mean reversion | 2,893 bars |
| ADX above 30 | 41.9% of the time |

Every horizon at or above 1.0. This market trends; a grid is a bet on the
opposite and loses by construction.

## The trap

The first data pull was 30 days (the broker API cap for hourly bars). On that
sample the variance ratio at q=2 came out at **0.818** — apparent mean reversion.
It was bid-ask bounce in a 376-bar sample. Three years of data turned it into 1.006.

Check that your edge survives a bigger sample before checking that it survives
your parameters.
