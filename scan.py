#!/usr/bin/env python3
"""
Портфельное масштабирование: прогон стратегии по нескольким инструментам
и оценка эффекта диверсификации.

Поднимать риск на сделку — не масштабирование, а плечо: доходность и просадка
растут одинаково. Реальный рычаг — несколько НЕкоррелированных рынков с тем же
риском на сделку: доход растёт ~линейно по числу рынков, волатильность ~как
корень. Этот скрипт считает, насколько эффект реален на конкретном наборе.

    python scan.py --tickers USDRUBF CNYRUBF EURRUBF GLDRUBF
    python scan.py --tickers USDRUBF CNYRUBF --years 3 --cache
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml

# перпетуалы MOEX с непрерывной историей (у квартальников тикер меняется)
DEFAULT = ["USDRUBF", "CNYRUBF", "EURRUBF", "GLDRUBF"]


def rub(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ")


def section(t: str) -> None:
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def load(ticker: str, years: float, cache: bool) -> pd.DataFrame:
    path = f"{ticker}_60.csv"
    if cache and os.path.exists(path):
        print(f"  {ticker}: из кэша {path}")
        return pd.read_csv(path, parse_dates=["time"]).set_index("time").sort_index()
    from fetch_moex import fetch
    from datetime import date, timedelta
    end = date.today()
    start = end - timedelta(days=int(years * 365))
    frames, cur = [], start
    while cur < end:
        nxt = min(cur + timedelta(days=365), end)
        part = fetch(ticker, 60, cur, nxt)
        if not part.empty:
            frames.append(part)
        cur = nxt
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.to_csv(path, index_label="time")
    print(f"  {ticker}: {len(df)} баров -> {path}")
    return df


def variance_ratio(close: pd.Series, q: int) -> float:
    r = np.diff(np.log(close.values))
    r = r[np.isfinite(r)]
    if len(r) < q * 10:
        return float("nan")
    v1 = np.var(r, ddof=1)
    rq = np.array([r[i:i + q].sum() for i in range(0, len(r) - q, q)])
    return float(np.var(rq, ddof=1) / (q * v1)) if v1 > 0 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.optimized.yaml")
    ap.add_argument("--tickers", nargs="+", default=DEFAULT)
    ap.add_argument("--years", type=float, default=3)
    ap.add_argument("--cache", action="store_true", help="брать локальные CSV, если есть")
    args = ap.parse_args()

    cfg_path = args.config if os.path.exists(args.config) else "config.yaml"
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    if cfg.get("strategy") != "trend":
        print("scan.py рассчитан на strategy: trend")
        return 1
    from trend import run_trend_backtest

    section("ЗАГРУЗКА ДАННЫХ")
    data: Dict[str, pd.DataFrame] = {}
    for t in args.tickers:
        try:
            df = load(t, args.years, args.cache)
            if len(df) > 500:
                data[t] = df
            else:
                print(f"  {t}: мало данных ({len(df)}), пропуск")
        except Exception as e:
            print(f"  {t}: ошибка загрузки — {e}")
    if not data:
        print("Нет данных.")
        return 1

    section("ПО ИНСТРУМЕНТАМ (те же параметры, тот же риск на сделку)")
    print(f"  {'тикер':<10} {'VR(24)':>7} {'PnL':>12} {'PF':>6} {'просадка':>10} "
          f"{'Calmar':>7} {'сделок':>7} {'win':>6}")
    print("  " + "-" * 74)
    results: Dict[str, object] = {}
    daily: Dict[str, pd.Series] = {}
    for t, df in data.items():
        r = run_trend_backtest(df, cfg)
        if r.journal is None or r.journal.empty:
            print(f"  {t:<10} сделок нет")
            continue
        vr = variance_ratio(df["close"], 24)
        results[t] = r
        j = r.journal.copy()
        j["close_time"] = pd.to_datetime(j["close_time"])
        daily[t] = j.set_index("close_time")["pnl"].resample("D").sum()
        print(f"  {t:<10} {vr:>7.3f} {rub(r.net_pnl):>12} {r.profit_factor:>6.2f} "
              f"{rub(r.max_drawdown):>10} {r.calmar:>7.2f} {r.trades:>7} "
              f"{r.win_rate * 100:>5.0f}%")

    if len(results) < 2:
        print("\nДля портфельного эффекта нужно минимум два инструмента с сделками.")
        return 0

    section("КОРРЕЛЯЦИЯ ДНЕВНЫХ РЕЗУЛЬТАТОВ")
    print("  Чем ниже, тем сильнее эффект диверсификации.")
    print("  Выше 0.5 — рынки ходят вместе, портфель почти не помогает.\n")
    mat = pd.DataFrame(daily).fillna(0.0)
    corr = mat.corr()
    print(corr.round(2).to_string())
    off = corr.values[np.triu_indices_from(corr.values, k=1)]
    mean_corr = float(np.nanmean(off))
    print(f"\n  средняя парная корреляция: {mean_corr:.2f}", end="  ")
    if mean_corr > 0.5:
        print("<- высокая, диверсификации почти нет")
    elif mean_corr > 0.25:
        print("<- умеренная")
    else:
        print("<- низкая, портфель имеет смысл")

    section("ПОРТФЕЛЬ ПРОТИВ ОДНОГО ИНСТРУМЕНТА")
    port = mat.sum(axis=1).sort_index()
    eq = port.cumsum()
    port_dd = float((eq.cummax() - eq).max())
    port_pnl = float(port.sum())
    sum_dd = sum(r.max_drawdown for r in results.values())
    best = max(results.items(), key=lambda kv: kv[1].calmar)

    print(f"  сумма PnL по инструментам : {rub(port_pnl)} руб")
    print(f"  просадка портфеля         : {rub(port_dd)} руб")
    print(f"  сумма отдельных просадок  : {rub(sum_dd)} руб")
    print(f"  экономия на диверсификации: {rub(sum_dd - port_dd)} руб "
          f"({(1 - port_dd / sum_dd) * 100 if sum_dd else 0:.0f}%)")
    print()
    print(f"  Calmar портфеля           : {port_pnl / port_dd if port_dd else 0:.2f}")
    print(f"  Calmar лучшего одиночного : {best[1].calmar:.2f}  ({best[0]})")
    gain = (port_pnl / port_dd) / best[1].calmar if port_dd and best[1].calmar else 0
    print(f"  выигрыш портфеля          : x{gain:.2f}")
    print(f"\n  теоретический предел при нулевой корреляции: x{np.sqrt(len(results)):.2f}")
    if gain < 1.15:
        print("  !! портфель почти не помогает — инструменты слишком похожи.")
        print("     Нужны рынки другой природы: нефть, металлы, индекс, а не три валюты к рублю")

    section("СКОЛЬКО КАПИТАЛА НУЖНО")
    risk = float(cfg["trend"]["risk_per_trade_rub"])
    n = len(results)
    print(f"  риск на сделку            : {rub(risk)} руб")
    print(f"  инструментов              : {n}")
    print(f"  худший случай одновременно: {rub(risk * n)} руб (все позиции против нас)")
    print(f"  просадка портфеля по факту: {rub(port_dd)} руб")
    print(f"\n  Чтобы просадка портфеля составляла не более X% депозита:")
    for pct in (5, 10, 20):
        print(f"    {pct:>2}% -> депозит от {rub(port_dd / pct * 100)} руб")
    print("\n  Это по историческим данным. Реальную просадку планируй в 1.5-2 раза больше —")
    print("  см. блок Монте-Карло в report.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
