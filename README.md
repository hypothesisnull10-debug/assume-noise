# Assume Noise

Code for every episode of [**@assumenoise**](https://www.youtube.com/@assumenoise) —
I test trading strategies with real data and publish the verdict, including when
the answer is no.

Every number shown on the channel is produced by the code in this repository.
Clone it, run it on your own market, and check whether you get the same answer.

> **This is research code, not investment advice.** Nothing here is a
> recommendation to trade. Futures can lose more than your deposit.

---

## What's in here

| Tool | What it answers |
|---|---|
| `diagnose.py` | Is this market suitable for the strategy at all? Variance ratio, half-life, cost floor, filter behaviour |
| `backtest.py` | Grid strategy simulation with commission, slippage and position limits |
| `trend.py` | Trend strategy: Donchian breakout, ATR trailing stop, risk-based sizing |
| `optimize.py` | Parameter search with a train/test split |
| `walkforward.py` | Rolling re-optimisation — measures whether parameter selection transfers at all |
| `report.py` | Post-hoc analysis: profit concentration, Monte Carlo drawdown, bootstrap, gap stress test |
| `sensitivity.py` | Ablation, inversion and parameter sweeps — which indicators actually do anything |
| `scan.py` | Multi-instrument portfolio effect and correlation |
| `fetch_moex.py` | Long history from the MOEX ISS public API (no key required) |
| `bot.py` | Live execution loop — paper and live modes |

## Quick start

```bash
pip install -r requirements.txt

# 1. Get data — three years of hourly bars, no API key needed
python fetch_moex.py --ticker USDRUBF --interval 60 --years 3

# 2. Is this market even suitable?
python diagnose.py --csv USDRUBF_60.csv

# 3. Find parameters, honestly
python walkforward.py --csv USDRUBF_60.csv

# 4. Interrogate the result
python report.py --csv USDRUBF_60.csv --config config.optimized.yaml
```

## The one test worth running first

If you take one thing from this repository, take the variance ratio. It answers
whether a market mean-reverts or trends, which decides whether a grid strategy or
a trend strategy is even the right shape of bet:

```python
def variance_ratio(close, q):
    r = np.diff(np.log(close.values))
    v1 = np.var(r, ddof=1)
    rq = np.array([r[i:i+q].sum() for i in range(0, len(r) - q, q)])
    return np.var(rq, ddof=1) / (q * v1)
```

- **below 0.9** — mean reverting. Grid territory.
- **around 1.0** — random walk. Expected profit before costs is zero.
- **above 1.1** — trending. A grid will be run over.

## Live trading

`bot.py` runs in paper mode by default and prints every order it *would* send.
Live trading requires three independent confirmations — `mode.live: true` in the
config, plus `--live` and `--i-understand-the-risk` on the command line. That is
deliberate.

```bash
export FINAM_API_SECRET="..."     # never commit this
python bot.py --config config.optimized.yaml            # paper
```

## Methodology notes

Things this code does that most public backtests don't:

- decisions use the **previous** closed bar — no lookahead (there's a test for it)
- stops jumped by a gap fill at the bar open, not at the stop price
- position size derived from a fixed cash risk, with a buffer for gap slippage
- walk-forward efficiency reported alongside the backtest number
- Monte Carlo over trade order — because your observed drawdown is one sample

## Tests

```bash
python test_indicators.py
```

24 tests covering indicator correctness, absence of lookahead, grid geometry,
position sizing, risk limits and backtest accounting.

## Data

Market data is not committed. `fetch_moex.py` pulls it from the MOEX ISS public
API, which needs no key. Broker APIs cap history at 30 days for intraday bars,
which is not enough to conclude anything — that limitation is itself the subject
of one of the episodes.

## Episodes

| Episode | Folder | Verdict |
|---|---|---|
| 1. I Built a Grid Trading Bot. The Math Says It Can't Work. | `episodes/ep01-grid-variance-ratio/` | DOESN'T WORK |
| 2. Your Backtest Is Lying. Here's the Test That Catches It. | `episodes/ep02-walk-forward/` | — |

## License

MIT. Use it, break it, publish what you find.
