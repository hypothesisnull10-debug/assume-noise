#!/usr/bin/env python3
"""
Диагностика инструмента перед запуском сетки.

Отвечает на один вопрос: подходит ли USDRUBF (или другой символ) для сеточной
торговли на выбранном таймфрейме, и не выключат ли фильтры бота сетку навсегда.

    export FINAM_API_SECRET=...
    python diagnose.py
    python diagnose.py --csv bars.csv
    python diagnose.py --tf TIME_FRAME_M15 --days 30
"""
from __future__ import annotations

import argparse
import sys
from typing import Optional

import numpy as np
import pandas as pd
import yaml

import indicators as ind


def variance_ratio(close: pd.Series, q: int = 12) -> float:
    """
    VR(q) = Var(q-барных доходностей) / (q * Var(1-барных).
      VR < 1  - возврат к среднему (сетке хорошо)
      VR ~ 1  - случайное блуждание (сетка работает в ноль минус комиссия)
      VR > 1  - трендовость (сетку разорвёт)
    """
    r = np.diff(np.log(close.values))
    r = r[np.isfinite(r)]
    if len(r) < q * 10:
        return float("nan")
    v1 = np.var(r, ddof=1)
    rq = np.array([r[i : i + q].sum() for i in range(0, len(r) - q, q)])
    vq = np.var(rq, ddof=1)
    return float(vq / (q * v1)) if v1 > 0 else float("nan")


def max_adverse_run(df: pd.DataFrame, atr_series: pd.Series, window: int = 288) -> float:
    """
    Худший однонаправленный ход внутри окна, в единицах ATR.
    Показывает, сколько уровней сетки рынок способен съесть без отката.
    """
    close = df["close"]
    roll_max = close.rolling(window, min_periods=window).max()
    roll_min = close.rolling(window, min_periods=window).min()
    up = (roll_max - close) / atr_series
    down = (close - roll_min) / atr_series
    worst = pd.concat([up, down], axis=1).max(axis=1).dropna()
    return float(worst.quantile(0.99)) if len(worst) else float("nan")



def half_life(close: pd.Series) -> float:
    """
    Период полураспада отклонения (модель Орнштейна-Уленбека через AR(1)).
      dP = lambda * (P[t-1] - mu) + eps ;  HL = -ln(2)/lambda
    lambda < 0 -> возврат к среднему, HL показывает, за сколько баров
    отклонение сокращается вдвое. Это естественный масштаб для шага сетки.
    """
    p = close.values.astype(float)
    p = p[np.isfinite(p)]
    if len(p) < 100:
        return float("nan")
    lag, dp = p[:-1], np.diff(p)
    lam = np.polyfit(lag - lag.mean(), dp, 1)[0]
    return float(-np.log(2) / lam) if lam < 0 else float("inf")


def cost_analysis(cfg: dict, price_step: float, atr_med: float, spread: Optional[float]) -> None:
    """Минимальный тейк, который вообще окупает издержки."""
    step_cost = float(cfg["instrument"]["price_step_cost"])
    pt = step_cost / price_step                      # руб на 1.0 цены
    comm = float(cfg["optimize"]["commission_per_contract"])
    measured = bool(spread and np.isfinite(spread))
    sp = spread if measured else 2 * price_step

    breakeven = (2 * comm) / pt + sp                 # в единицах цены
    print()
    print("=" * 72)
    print("COSTS: the smallest take-profit that pays for itself")
    print("=" * 72)
    print(f"  value of 1.0 price move : {pt:,.0f} per contract")
    print(f"  round-trip commission   : {2 * comm:.1f} = {(2 * comm) / pt:.5f} in price")
    print(f"  spread {'(from order book)' if measured else '(ASSUMED, not measured!)'}"
          f": {sp:.5f} in price")
    if not measured:
        print("    -> no order book with --csv. Re-measure during the session, otherwise this margin is fiction")
    print(f"  BREAK-EVEN              : take-profit at least {breakeven:.5f} = "
          f"{breakeven / atr_med:.2f} ATR")
    tp_cfg = float(cfg["grid"]["take_profit_atr_mult"])
    print(f"  in config               : take_profit_atr_mult = {tp_cfg}")
    if tp_cfg < breakeven / atr_med * 1.5:
        print(f"  !! take-profit does not clear costs with margin. Needs at least "
              f"{breakeven / atr_med * 2:.1f} ATR, иначе комиссия съест стратегию")
    else:
        print(f"  margin over costs       : x{tp_cfg / (breakeven / atr_med):.1f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--csv")
    ap.add_argument("--tf")
    ap.add_argument("--days", type=int)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    symbol = cfg["instrument"]["symbol"]
    tf = args.tf or cfg["instrument"]["timeframe"]
    days = args.days or int(cfg["optimize"]["history_days"])
    price_step = float(cfg["instrument"]["price_step"])
    spread_est: Optional[float] = None

    # ---------- данные ----------
    if args.synthetic:
        from backtest import synthetic_bars
        df = synthetic_bars(6000, 80.0)
        print("DATA: synthetic (code check only)")
    elif args.csv:
        df = pd.read_csv(args.csv, parse_dates=["time"]).set_index("time").sort_index()
        print(f"DATA: {args.csv}")
    else:
        from finam_api import FinamAPIError, FinamClient
        client = FinamClient(cfg)
        print("=" * 72)
        print("CONNECTION")
        print("=" * 72)
        print(f"  account          : {client.resolve_account_id()}")
        try:
            asset = client.get_asset(symbol)
            print(f"  instrument       : {symbol} - {asset.get('name', '?')}")
        except FinamAPIError as e:
            print(f"  ERROR: {symbol} not found: {e}")
            print("  Look up the exact symbol: GET /v1/assets (format ticker@mic)")
            return 1
        try:
            p = client.asset_params(symbol)
            step = p.get("price_step") or p.get("min_step")
            if step:
                price_step = float(step["value"] if isinstance(step, dict) else step)
            print(f"  price step (API) : {price_step}")
            print(f"  in config        : {cfg['instrument']['price_step']}"
                  f"{'  <-- FIX THIS' if abs(price_step - float(cfg['instrument']['price_step'])) > 1e-12 else '  ok'}")
            if not p.get("tradeable", True):
                print("  WARNING: instrument not tradeable on this account")
        except FinamAPIError as e:
            print(f"  params not available: {e}")
        try:
            ob = client.orderbook(symbol)
            rows = ob.get("orderbook", ob).get("rows", [])
            bids = [float(r["price"]["value"]) for r in rows if r.get("buy_size")]
            asks = [float(r["price"]["value"]) for r in rows if r.get("sell_size")]
            if bids and asks:
                spread = min(asks) - max(bids)
                spread_est = spread
                print(f"  spread in book   : {spread:.4f} ({spread / price_step:.0f} price steps)")
        except Exception:
            pass
        eq = None
        try:
            eq = client.equity()
        except FinamAPIError:
            pass
        print(f"  equity           : {eq if eq else 'n/a'}")
        print()
        df = client.history(symbol, tf, days)
        if df.empty:
            print("No history returned - check that your token has market data access")
            return 1

    data = ind.compute_all(df, cfg["indicators"])

    # Таймфрейм определяем по самим данным, а не по конфигу: при --csv они
    # расходятся, и окно "один день" считается по неверному числу баров.
    deltas = pd.Series(df.index).diff().dt.total_seconds().dropna()
    bar_sec = float(deltas.median()) if len(deltas) else 300.0
    session_hours = 14.0                      # основная + вечерняя сессия FORTS
    bars_per_day = max(2, int(round(session_hours * 3600 / bar_sec)))
    detected = (f"M{int(bar_sec // 60)}" if bar_sec < 3600
                else f"H{int(bar_sec // 3600)}" if bar_sec < 86400 else "D")
    if args.csv or args.synthetic:
        tf = f"{detected} (detected from data)"
    print()

    print("=" * 72)
    print(f"MARKET CHARACTER - {symbol}, {tf}")
    print("=" * 72)
    print(f"  bars             : {len(df)}  ({df.index[0]:%Y-%m-%d} .. {df.index[-1]:%Y-%m-%d})")
    print(f"  bars per day     : ~{bars_per_day} (median spacing {bar_sec / 60:.0f} min)")
    px = float(df["close"].iloc[-1])
    print(f"  last price       : {px:.4f}")

    atr_s = data["atr"].dropna()
    atr_med = float(atr_s.median())
    print(f"  ATR(14) median   : {atr_med:.4f}  ({atr_med / px * 100:.3f}% of price)")
    print(f"  ATR min/max      : {atr_s.min():.4f} / {atr_s.max():.4f}")

    daily = df["close"].resample("1D").agg(["max", "min"]).dropna()
    dr = (daily["max"] - daily["min"])
    print(f"  daily range      : median {dr.median():.4f}, max {dr.max():.4f}")

    # --- шаг сетки, который получится ---
    step_mult = float(cfg["grid"]["step_atr_mult"])
    step = max(step_mult * atr_med, float(cfg["grid"]["min_step_points"]))
    levels = int(cfg["grid"]["levels_per_side"])
    print()
    print(f"  grid step will be: {step:.4f}  ({step / price_step:.0f} price steps)")
    print(f"  {levels} levels cover  : {step * levels:.4f} "
          f"({step * levels / atr_med:.1f} ATR, {step * levels / dr.median() * 100:.0f}% of daily range)")
    if step < 3 * price_step:
        print("  !! grid step is barely above the tick size - commission will eat everything")
    if step * levels < dr.median() * 0.5:
        print("  !! grid is narrower than half the daily range - price will break out constantly")

    # --- ADX: не встанет ли бот навсегда в паузу ---
    print()
    print("=" * 72)
    print("BOT FILTERS ON THIS DATA")
    print("=" * 72)
    if "adx" in data:
        a = data["adx"].dropna()
        thr = float(cfg["indicators"]["adx"]["trend_threshold"])
        share = float((a > thr).mean())
        print(f"  ADX median       : {a.median():.1f}")
        print(f"  ADX > {thr:.0f}          : {share * 100:.1f}% of the time -> grid paused")
        if share > 0.5:
            print("  !! bot would sit idle more than half the time. Raise the threshold to "
                  f"{a.quantile(0.75):.0f} или откажись от сетки здесь")
        elif share < 0.05:
            print("  !! filter almost never fires - there is effectively no trend protection. "
                  f"Lower the threshold to ~{a.quantile(0.85):.0f}")
        else:
            print("  threshold looks reasonable")

    if "rsi" in data:
        r = data["rsi"].dropna()
        ob = float(cfg["indicators"]["rsi"]["overbought"])
        os_ = float(cfg["indicators"]["rsi"]["oversold"])
        print(f"  RSI > {ob:.0f}          : {(r > ob).mean() * 100:.1f}% of the time (longs off)")
        print(f"  RSI < {os_:.0f}          : {(r < os_).mean() * 100:.1f}% of the time (shorts off)")

    if "bb_upper" in data:
        d = data.dropna(subset=["bb_upper", "bb_lower"])
        out = ((d["close"] > d["bb_upper"]) | (d["close"] < d["bb_lower"])).mean()
        print(f"  price outside BB : {out * 100:.1f}% of the time")

    # --- пригодность для сетки ---
    print()
    print("=" * 72)
    print("IS A GRID VIABLE HERE")
    print("=" * 72)
    print("  Variance ratio by horizon (VR<0.9 favours a grid, >1.1 is dangerous):")
    best_q, best_vr = None, 1.0
    for q in (2, 3, 4, 6, 8, 12, 24, 48, 96):
        v = variance_ratio(df["close"], q=q)
        if not np.isfinite(v):
            continue
        mark = "  <- mean reverting" if v < 0.9 else ("  <- trending" if v > 1.1 else "")
        bar = "#" * int(min(v, 2.0) * 25)
        print(f"    q={q:>3}  VR={v:5.3f}  {bar}{mark}")
        if v < best_vr:
            best_q, best_vr = q, v
    vr = variance_ratio(df["close"], q=12)

    hl = half_life(df["close"])
    print(f"  half-life        : {hl:.1f} bars"
          if np.isfinite(hl) else "  half-life        : no mean reversion")
    if np.isfinite(hl) and hl > 0:
        print(f"    -> natural holding horizon for a level is ~{hl:.0f} bars")

    if best_q and best_vr < 0.9:
        print(f"  BEST HORIZON     : q={best_q} (VR={best_vr:.3f}) - "
              f"try a timeframe about {best_q}x larger")
    else:
        print("  No mean reversion at any horizon - "
              "a grid has no source of profit in this data")

    mae = max_adverse_run(df, data["atr"], window=bars_per_day)
    print(f"  run without pullback (99th pct, window {bars_per_day} bars = 1 day): {mae:.1f} ATR")
    covered = step * levels / atr_med
    print(f"  grid covers      : {covered:.1f} ATR")
    if np.isfinite(mae) and mae > covered:
        print(f"  !! market regularly travels {mae:.1f} ATR - it will run straight through the grid.")
        print(f"     You would need ~{int(np.ceil(mae / (step / atr_med)))} levels "
              f"or a step of {mae / levels:.2f} ATR instead of {step_mult}")
    else:
        print("  coverage is sufficient")

    # --- сколько стоит пробой ---
    step_cost = float(cfg["instrument"]["price_step_cost"])
    pt = step_cost / price_step
    qty = int(cfg["grid"]["base_qty"])
    worst = sum(step * i for i in range(1, levels + 1)) * pt * qty
    def rub(x: float) -> str:
        return f"{x:,.0f}"

    print()
    print(f"  loss if price runs through the whole grid (base_qty={qty}): ~{rub(worst)}")
    print(f"  daily loss limit in config: {rub(float(cfg['risk']['max_daily_loss_rub']))}")
    if worst > float(cfg["risk"]["max_daily_loss_rub"]):
        print("  !! one grid breakout exceeds the daily limit - the kill switch fires "
              "before the grid can work. Cut levels/size, or raise the limit deliberately")

    cost_analysis(cfg, price_step, atr_med, spread_est)

    print()
    print("Verdict: if VR > 1.1, or the ADX filter pauses the bot more than half the time,")
    print("or the market runs further than the grid covers - do not go live.")
    print("Next: python optimize.py, and look at the out-of-sample column.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
