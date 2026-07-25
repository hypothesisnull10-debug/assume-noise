#!/usr/bin/env python3
"""
Что на самом деле делают индикаторы.

Три проверки:
  1. АБЛЯЦИЯ  — выключаем каждый фильтр по очереди. Если результат не меняется,
     фильтр не работает и его можно убрать.
  2. ИНВЕРСИЯ — меняем числа местами (EMA 21/89 -> 89/21, RSI 30/70 -> 70/30).
     Если перевёрнутая логика не хуже — значит логики нет, есть подгонка.
  3. ЧУВСТВИТЕЛЬНОСТЬ — гоняем каждое число по диапазону. Ровное плато вокруг
     выбранного значения = устойчиво. Одинокий пик = подгонка под историю.

    python sensitivity.py --csv USDRUBF_60.csv --config config.optimized.yaml
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import List, Tuple

import numpy as np
import pandas as pd
import yaml

from trend import run_trend_backtest


def rub(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ")


def section(t: str) -> None:
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def setpath(cfg: dict, path: str, value) -> dict:
    c = copy.deepcopy(cfg)
    node = c
    parts = path.split(".")
    for k in parts[:-1]:
        node = node[k]
    node[parts[-1]] = value
    return c


_DF = None


def _init(df):
    global _DF
    _DF = df


def _job(cfg):
    r = run_trend_backtest(_DF, cfg)
    return r.net_pnl, r.max_drawdown, r.calmar, r.trades


def run(df, cfg) -> Tuple[float, float, float, int]:
    r = run_trend_backtest(df, cfg)
    return r.net_pnl, r.max_drawdown, r.calmar, r.trades


def run_many(df, cfgs, jobs):
    if jobs <= 1:
        return [run(df, c) for c in cfgs]
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init, initargs=(df,)) as pool:
        return list(pool.map(_job, cfgs, chunksize=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--config", default="config.optimized.yaml")
    ap.add_argument("--only", choices=["ablation", "inversion", "sweep", "all"], default="all")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--from", dest="i_from", type=int, default=0)
    ap.add_argument("--to", dest="i_to", type=int, default=999)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    df = pd.read_csv(args.csv, parse_dates=["time"]).set_index("time").sort_index()

    base_pnl, base_dd, base_calmar, base_tr = run(df, cfg)
    print(f"БАЗА: PnL {rub(base_pnl)} | DD {rub(base_dd)} | Calmar {base_calmar:.2f} | "
          f"сделок {base_tr}")

    # ------------------------------------------------------------------
    do = args.only
    if do in ("all", "ablation"):
      section("1. АБЛЯЦИЯ — что будет, если фильтр выключить")
      print(f"  {'фильтр':<22} {'PnL':>11} {'изм.':>8} {'DD':>9} {'Calmar':>7} {'сделок':>7}")
      print("  " + "-" * 68)
      ablations = [
        ("ADX (тренд)", "trend.use_adx"),
        ("MACD (импульс)", "trend.use_macd"),
        ("EMA (режим)", "trend.use_ema_filter"),
        ("RSI (перегрев)", "trend.use_rsi_guard"),
      ]
      cfgs = [setpath(cfg, path, False) for _, path in ablations]
      for (name, _), (p, d, cal, tr) in zip(ablations, run_many(df, cfgs, args.jobs)):
        delta = (p - base_pnl) / abs(base_pnl) * 100 if base_pnl else 0
        mark = "  <- не нужен" if abs(delta) < 3 else ""
        print(f"  {name:<22} {rub(p):>11} {delta:>7.0f}% {rub(d):>9} {cal:>7.2f} {tr:>7}{mark}")

      c = copy.deepcopy(cfg)
      for _, path in ablations:
        c = setpath(c, path, False)
      p, d, cal, tr = run(df, c)
      print(f"  {'ВСЕ выключены':<22} {rub(p):>11} "
          f"{(p - base_pnl) / abs(base_pnl) * 100:>7.0f}% {rub(d):>9} {cal:>7.2f} {tr:>7}")
      print("\n  Если 'все выключены' не сильно хуже базы — индикаторы декоративны,")
      print("  и вся работа делается пробоем канала со стопом.")

    # ------------------------------------------------------------------
    if do in ("all", "inversion"):
      section("2. ИНВЕРСИЯ — числа местами")
      print(f"  {'что поменяли':<34} {'PnL':>11} {'изм.':>8} {'Calmar':>7} {'сделок':>7}")
      print("  " + "-" * 70)
      swaps: List[Tuple[str, dict]] = [
        ("EMA 21/89 -> 89/21",
         {"indicators.ema.fast": cfg["indicators"]["ema"]["slow"],
          "indicators.ema.slow": cfg["indicators"]["ema"]["fast"]}),
        ("RSI 30/70 -> 70/30",
         {"indicators.rsi.oversold": cfg["indicators"]["rsi"]["overbought"],
          "indicators.rsi.overbought": cfg["indicators"]["rsi"]["oversold"]}),
        ("MACD 12/26 -> 26/12",
         {"indicators.macd.fast": cfg["indicators"]["macd"]["slow"],
          "indicators.macd.slow": cfg["indicators"]["macd"]["fast"]}),
        ("стоп/трейлинг местами",
         {"trend.initial_stop_atr": cfg["trend"]["trail_atr"],
          "trend.trail_atr": cfg["trend"]["initial_stop_atr"]}),
      ]
      swap_cfgs = []
      for _, changes in swaps:
        c = copy.deepcopy(cfg)
        for path, val in changes.items():
            c = setpath(c, path, val)
        swap_cfgs.append(c)
      for (name, _), (p, d, cal, tr) in zip(swaps, run_many(df, swap_cfgs, args.jobs)):
        delta = (p - base_pnl) / abs(base_pnl) * 100 if base_pnl else 0
        mark = "  <- перевёрнутое не хуже!" if p > base_pnl * 0.9 else ""
        print(f"  {name:<34} {rub(p):>11} {delta:>7.0f}% {cal:>7.2f} {tr:>7}{mark}")

    # ------------------------------------------------------------------
    if do in ("all", "sweep"):
      section("3. ЧУВСТВИТЕЛЬНОСТЬ — плато или пик")
      sweeps = [
        ("EMA fast", "indicators.ema.fast", [8, 13, 21, 34, 55]),
        ("EMA slow", "indicators.ema.slow", [55, 89, 144, 233]),
        ("RSI период", "indicators.rsi.period", [7, 10, 14, 21, 28]),
        ("ATR период", "indicators.atr.period", [7, 10, 14, 21, 28]),
        ("ADX период", "indicators.adx.period", [7, 10, 14, 21, 28]),
        ("ADX порог входа", "trend.adx_min", [10, 15, 20, 25, 30]),
        ("RSI стоп-перегрев", "trend.rsi_extreme", [70, 75, 80, 85, 90, 95]),
        ("период канала", "trend.channel_period", [12, 18, 24, 36, 48, 72]),
        ("стартовый стоп", "trend.initial_stop_atr", [1.0, 1.5, 2.0, 2.5, 3.0]),
        ("трейлинг", "trend.trail_atr", [2.0, 2.5, 3.0, 3.5, 4.0]),
        ("буфер на гэп", "trend.gap_buffer_atr", [0.0, 0.25, 0.5, 0.75, 1.0]),
      ]
      for name, path, values in sweeps[args.i_from:args.i_to]:
        cur = cfg
        for k in path.split("."):
            cur = cur[k]
        print(f"\n  {name}  (сейчас {cur})")
        outs = run_many(df, [setpath(cfg, path, v) for v in values], args.jobs)
        rows = [(v, o[0], o[2], o[3]) for v, o in zip(values, outs)]
        best = max(r[1] for r in rows)
        for v, p, cal, tr in rows:
            width = int(max(0, p) / max(best, 1) * 40)
            here = " <-" if v == cur else "   "
            print(f"    {str(v):>6}{here} {rub(p):>10}  Calmar {cal:>5.2f}  "
                  f"сделок {tr:>4}  {'#' * width}")
        pnls = [r[1] for r in rows]
        spread = (max(pnls) - min(pnls)) / abs(np.mean(pnls)) if np.mean(pnls) else 0
        if spread > 1.5:
            print(f"    !! разброс {spread * 100:.0f}% — параметр критичен, риск подгонки")
        elif spread < 0.4:
            print(f"    плато (разброс {spread * 100:.0f}%) — устойчиво")

    section("КАК ЧИТАТЬ")
    print("  Хорошо: фильтры дают вклад, инверсия ухудшает, вокруг выбранных")
    print("          значений ровное плато.")
    print("  Плохо : выключение фильтров ничего не меняет, перевёрнутая логика")
    print("          работает не хуже, результат держится на одном значении.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
