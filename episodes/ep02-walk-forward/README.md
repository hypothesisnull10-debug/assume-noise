# Episode 2 — Walk-forward analysis

## Reproduce

```bash
python walkforward.py --csv USDRUBF_60.csv --train 2500 --test 1500 --min-trades 6
```

## What the run showed

| Metric | Value |
|---|---|
| Windows | 6 |
| Median in-sample Calmar | 5.99 |
| Median out-of-sample Calmar | 3.05 |
| **Walk-forward efficiency** | **0.51** |
| Losing windows | 0 of 6 |

Forward expectation is about half the backtest number.

## Parameter stability — the free diagnostic

| Parameter | Choices across windows | Read |
|---|---|---|
| `channel_period` | 36 in 5 of 6 | stable — a real finding |
| `initial_stop_atr` | 1.5 × 3, 2.0 × 3 | **coin flip** — the market does not distinguish |
| `trail_atr` | 3.0 × 3, 4.0 × 3 | coin flip |

A parameter that changes every window is not an optimum. It's noise that won once.
