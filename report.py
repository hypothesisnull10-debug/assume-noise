#!/usr/bin/env python3
"""
Разбор результата: не «сколько заработали», а «на чём именно и насколько это надёжно».

Хорошие цифры в optimize.py ничего не значат сами по себе. Здесь проверяется:
  * не держится ли весь PnL на двух-трёх сделках
  * равномерно ли распределён результат по месяцам и годам
  * не заработано ли всё в одном направлении (лонги на девальвации)
  * как долго длилась худшая просадка по времени, а не только по деньгам
  * что останется при проскальзывании на гэпах

    python report.py --csv USDRUBF_60.csv --config config.optimized.yaml
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
import yaml


def rub(x: float) -> str:
    return f"{x:,.0f}"


def section(t: str) -> None:
    print("\n" + "=" * 72)
    print(t)
    print("=" * 72)


def run(df: pd.DataFrame, cfg: dict, override=None):
    if cfg.get("strategy", "grid") == "trend":
        from trend import run_trend_backtest
        return run_trend_backtest(df, cfg, override=override)
    from backtest import run_backtest
    return run_backtest(df, cfg, grid_override=override)



def pick_config(path: str) -> str:
    """
    config.optimized.yaml is produced by optimize.py and is git-ignored,
    so a fresh clone will not have it. Fall back to config.yaml instead of
    crashing, and say so.
    """
    import os
    if os.path.exists(path):
        return path
    if os.path.exists("config.yaml"):
        print(f"note: {path} not found, using config.yaml")
        return "config.yaml"
    raise SystemExit(f"Neither {path} nor config.yaml found. Run from the project folder.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.optimized.yaml")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--split", type=float, default=0.7, help="граница train/test как в optimize")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(pick_config(args.config), encoding="utf-8"))
    df = pd.read_csv(args.csv, parse_dates=["time"]).set_index("time").sort_index()
    res = run(df, cfg)
    j = res.journal

    print(f"Config: {args.config} | strategy: {cfg.get('strategy')}")
    print(f"Data: {len(df)} bars, {df.index[0]:%Y-%m-%d} .. {df.index[-1]:%Y-%m-%d}")
    print(f"\n{res.summary()}")

    if j is None or j.empty:
        print("\nNo trades - nothing to analyse.")
        return 1

    j = j.copy()
    j["close_time"] = pd.to_datetime(j["close_time"])

    # ---------------------------------------------------------------
    section("PROFIT CONCENTRATION - the main test for luck")
    pnl = j["pnl"].sort_values(ascending=False)
    total = pnl.sum()
    for n in (1, 3, 5, 10):
        if n > len(pnl):
            break
        top = pnl.head(n).sum()
        rest = total - top
        print(f"  top-{n:<2} trades give {rub(top):>10}; without them {rub(rest):>10} remains"
              f"  ({'PROFIT' if rest > 0 else 'LOSS'})")
    top3_share = pnl.head(3).sum() / total if total else 0
    print(f"\n  share of top-3 in total: {top3_share * 100:.0f}%")
    if top3_share > 0.7:
        print("  !! the result rests on three trades. That is not a strategy, that is luck -")
        print("     the next period may simply not contain those three moves")
    elif top3_share > 0.5:
        print("  !! half the profit is in three trades. Normal for trend systems,")
        print("     but it means heavy dependence on rare large moves")
    else:
        print("  profit is reasonably distributed")

    # ---------------------------------------------------------------
    section("DISTRIBUTION OVER TIME")
    monthly = j.set_index("close_time")["pnl"].resample("ME").sum()
    pos = int((monthly > 0).sum())
    print(f"  months total      : {len(monthly)}")
    print(f"  profitable        : {pos} ({pos / len(monthly) * 100:.0f}%)")
    print(f"  best / worst      : {rub(monthly.max())} / {rub(monthly.min())}")
    yearly = j.set_index("close_time")["pnl"].resample("YE").agg(["sum", "count"])
    print("\n  by year:")
    for ts, row in yearly.iterrows():
        flag = "" if row["sum"] > 0 else "   <- losing year"
        print(f"    {ts.year}: {rub(row['sum']):>10}, trades {int(row['count']):>3}{flag}")
    if (yearly["sum"] <= 0).any():
        print("\n  !! there is a losing year - a strategy does not work always, that is normal,")
        print("     but the drawdown can stretch for months")

    # ---------------------------------------------------------------
    section("LONGS VERSUS SHORTS")
    for d, g in j.groupby("dir"):
        wr = (g["pnl"] > 0).mean() * 100
        print(f"  {d:<6}: trades {len(g):>3}, PnL {rub(g['pnl'].sum()):>10}, "
              f"win {wr:.0f}%, avg {rub(g['pnl'].mean()):>7}")
    by_dir = j.groupby("dir")["pnl"].sum()
    if len(by_dir) == 2 and (by_dir < 0).any():
        loser = by_dir.idxmin()
        print(f"\n  !! the '{loser}' side is unprofitable. The whole result may be one")
        print("     directional market move rather than working logic")

    # ---------------------------------------------------------------
    section("DRAWDOWN IN TIME")
    eq = res.equity
    if len(eq):
        peak = eq.cummax()
        under = eq < peak
        longest, cur, start, worst_start = pd.Timedelta(0), None, None, None
        for ts, flag in under.items():
            if flag and start is None:
                start = ts
            elif not flag and start is not None:
                if ts - start > longest:
                    longest, worst_start = ts - start, start
                start = None
        if start is not None and eq.index[-1] - start > longest:
            longest, worst_start = eq.index[-1] - start, start
        print(f"  maximum drawdown  : {rub(res.max_drawdown)}")
        print(f"  longest underwater: {longest.days} days"
              + (f", from {worst_start:%Y-%m-%d}" if worst_start is not None else ""))
        if longest.days > 180:
            print("  !! more than six months underwater. That is hard to sit through -")
            print("     be honest about whether you would switch the bot off halfway")

    print(f"\n  median trade duration: {j['bars_held'].median():.0f} bars")
    print(f"  exit reasons: {dict(j['reason'].value_counts())}")

    # ---------------------------------------------------------------
    section("STRESS TEST: slippage on gaps")
    base_slip = float(cfg["optimize"].get("slippage_points", 0.002))
    print(f"  base slippage in backtest: {base_slip} in price")
    print("  Stops fill exactly at price in the model. On gaps they fill worse.\n")
    for mult in (1, 2, 3, 5):
        c2 = yaml.safe_load(open(args.config, encoding="utf-8"))
        c2["optimize"]["slippage_points"] = base_slip * mult
        r2 = run(df, c2)
        verdict = "" if r2.net_pnl > 0 else "   <- goes negative"
        print(f"    x{mult}  ({base_slip * mult:.4f}): PnL {rub(r2.net_pnl):>10}, "
              f"PF {r2.profit_factor:.2f}{verdict}")
    print("\n  If the strategy breaks at x2-x3, there is no safety margin.")


    # ---------------------------------------------------------------
    section("MONTE CARLO: how much of the drawdown was luck")
    print("  Trade order is reshuffled 2000 times. Same set of trades,")
    print("  only the sequence changes - that is, how losses cluster.\n")
    rng = np.random.default_rng(0)
    pnls = j["pnl"].values
    dds, finals = [], []
    for _ in range(2000):
        seq = rng.permutation(pnls)
        eqc = np.cumsum(seq)
        dds.append(float(np.max(np.maximum.accumulate(eqc) - eqc)))
        finals.append(float(eqc[-1]))
    dds = np.array(dds)
    print(f"  actual drawdown      : {rub(res.max_drawdown)}")
    print(f"  median across sims   : {rub(np.median(dds))}")
    for q in (50, 75, 90, 95, 99):
        print(f"    {q}th percentile : {rub(np.percentile(dds, q)):>10}")
    ratio = np.percentile(dds, 95) / max(res.max_drawdown, 1)
    print(f"\n  95th percentile is {ratio:.1f}x the actual drawdown")
    if ratio > 2:
        print("  !! the observed drawdown was a lucky one. Size your capital")
        print(f"     for {rub(np.percentile(dds, 95))}, not for {rub(res.max_drawdown)}")
    pct_bad = float((dds > res.max_drawdown * 1.5).mean()) * 100
    print(f"  probability of a drawdown 1.5x worse than observed: {pct_bad:.0f}%")

    # ---------------------------------------------------------------
    section("BOOTSTRAP: spread of the final result")
    boot = []
    for _ in range(2000):
        seq = rng.choice(pnls, size=len(pnls), replace=True)
        boot.append(float(seq.sum()))
    boot = np.array(boot)
    print("  Trades resampled with replacement - simulating another sample like this one.\n")
    for q in (5, 25, 50, 75, 95):
        print(f"    {q:>2}th percentile : {rub(np.percentile(boot, q)):>10}")
    p_loss = float((boot < 0).mean()) * 100
    print(f"\n  probability of a loss on a similar sample: {p_loss:.1f}%")
    if p_loss > 10:
        print("  !! one in ten scenarios loses money - the edge is weaker than it looks")

    # ---------------------------------------------------------------
    section("SUMMARY")
    checks = []
    checks.append(("profit is not in three trades", top3_share <= 0.6))
    checks.append(("no losing years", not (yearly["sum"] <= 0).any()))
    checks.append(("both sides profitable", not (len(by_dir) == 2 and (by_dir < 0).any())))
    checks.append(("more than 50 trades", res.trades > 50))
    checks.append(("underwater period < 180 days",
                   len(eq) == 0 or longest.days <= 180))
    checks.append(("drawdown was not luck (95th pct < 2x actual)", ratio <= 2))
    checks.append(("bootstrap loss probability < 10%", p_loss < 10))
    for name, ok in checks:
        print(f"  [{'v' if ok else 'x'}] {name}")
    passed = sum(ok for _, ok in checks)
    print(f"\n  passed {passed} of {len(checks)}")
    if passed < len(checks):
        print("  A failed check is not fatal, but each one means")
        print("  the live result may differ a lot from the backtest.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
