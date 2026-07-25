#!/usr/bin/env python3
"""
Скользящая переоптимизация (walk-forward analysis).

Обычный train/test даёт ОДНУ границу и один ответ. Здесь окно едет по всей
истории: на каждом шаге параметры подбираются на прошлом куске и применяются
к следующему, которого оптимизатор не видел. Все такие куски склеиваются в
одну честную out-of-sample кривую.

Это отвечает на другой вопрос, чем optimize.py:
    optimize.py  — "какие параметры лучшие на этих данных?"
    walkforward  — "работает ли вообще подбор параметров, или это самообман?"

Ключевые метрики:
  * WFE (walk-forward efficiency) = OOS результат / in-sample результат.
    Больше 0.5 — процедура переносится в будущее. Меньше 0.3 — подгонка.
  * стабильность параметров: если на каждом окне выбирается что-то своё,
    "оптимума" не существует, есть шум.

    python walkforward.py --csv USDRUBF_60.csv
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml

from trend import run_trend_backtest

SEARCH = {
    "channel_period": [18, 24, 36],
    "initial_stop_atr": [1.5, 2.0],
    "trail_atr": [3.0, 4.0],
}


def rub(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ")


def section(t: str) -> None:
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def combos(search: dict) -> List[dict]:
    keys = list(search)
    return [dict(zip(keys, v)) for v in itertools.product(*(search[k] for k in keys))]


_DF = None
_CFG = None


def _init(df, cfg):
    global _DF, _CFG
    _DF, _CFG = df, cfg


def _job(task):
    lo, hi, params = task
    r = run_trend_backtest(_DF.iloc[lo:hi], _CFG, override=params)
    return r.net_pnl, r.max_drawdown, r.calmar, r.trades, r.journal


def score(pnl: float, dd: float, trades: int, min_trades: int) -> float:
    if trades < min_trades:
        return -1e9
    return pnl / dd if dd > 0 else pnl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--config", default="config.optimized.yaml")
    ap.add_argument("--train", type=int, default=3000, help="баров в обучающем окне")
    ap.add_argument("--test", type=int, default=1200, help="баров в тестовом окне")
    ap.add_argument("--min-trades", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=max(1, os.cpu_count() or 2))
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    df = pd.read_csv(args.csv, parse_dates=["time"]).set_index("time").sort_index()
    grid = combos(SEARCH)

    folds: List[Tuple[int, int, int, int]] = []
    start = 0
    while start + args.train + args.test <= len(df):
        folds.append((start, start + args.train,
                      start + args.train, start + args.train + args.test))
        start += args.test
    if not folds:
        print("Мало данных для walk-forward.")
        return 1

    print(f"Баров: {len(df)} | окон: {len(folds)} | "
          f"train {args.train} / test {args.test} | комбинаций {len(grid)}")
    print(f"Всего прогонов: {len(folds) * len(grid) + len(folds)}")

    section("ОКНА")
    print(f"  {'#':>2} {'период теста':<26} {'выбранные параметры':<52} "
          f"{'IS Calmar':>10} {'OOS PnL':>10} {'OOS Calmar':>11}")
    print("  " + "-" * 112)

    oos_journals: List[pd.DataFrame] = []
    is_scores, oos_scores, chosen = [], [], []

    with ProcessPoolExecutor(max_workers=args.jobs, initializer=_init,
                             initargs=(df, cfg)) as pool:
        for k, (tr_lo, tr_hi, te_lo, te_hi) in enumerate(folds, 1):
            res = list(pool.map(_job, [(tr_lo, tr_hi, p) for p in grid], chunksize=1))
            scored = [(score(r[0], r[1], r[3], args.min_trades), p, r)
                      for p, r in zip(grid, res)]
            best_s, best_p, best_r = max(scored, key=lambda x: x[0])
            if best_s <= -1e8:
                print(f"  {k:>2} — на обучающем окне нет комбинаций с {args.min_trades}+ сделками")
                continue

            te = list(pool.map(_job, [(te_lo, te_hi, best_p)]))[0]
            oos_pnl, oos_dd, oos_cal, oos_tr, oos_j = te
            period = f"{df.index[te_lo]:%Y-%m-%d}..{df.index[te_hi - 1]:%Y-%m-%d}"
            print(f"  {k:>2} {period:<26} {json.dumps(best_p, ensure_ascii=False):<52} "
                  f"{best_r[2]:>10.2f} {rub(oos_pnl):>10} {oos_cal:>11.2f}")

            is_scores.append(best_r[2])
            oos_scores.append(oos_cal)
            chosen.append(best_p)
            if oos_j is not None and not oos_j.empty:
                oos_journals.append(oos_j)

    if not oos_journals:
        print("\nOOS-сделок не набралось.")
        return 1

    # ------------------------------------------------------------------
    section("СКЛЕЕННАЯ OUT-OF-SAMPLE КРИВАЯ")
    allj = pd.concat(oos_journals).sort_values("close_time")
    pnl = allj["pnl"].values
    eq = np.cumsum(pnl)
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    total = float(pnl.sum())
    wins = int((pnl > 0).sum())
    gp = float(pnl[pnl > 0].sum())
    gl = float(-pnl[pnl < 0].sum())
    print(f"  сделок            : {len(pnl)}")
    print(f"  PnL               : {rub(total)} руб")
    print(f"  просадка          : {rub(dd)} руб")
    print(f"  Calmar            : {total / dd if dd else 0:.2f}")
    print(f"  profit factor     : {gp / gl if gl else 0:.2f}")
    print(f"  win rate          : {wins / len(pnl) * 100:.1f}%")

    section("ЭФФЕКТИВНОСТЬ ПОДБОРА (WFE)")
    med_is, med_oos = float(np.median(is_scores)), float(np.median(oos_scores))
    wfe = med_oos / med_is if med_is else 0
    print(f"  медиана Calmar на обучении : {med_is:.2f}")
    print(f"  медиана Calmar вне выборки : {med_oos:.2f}")
    print(f"  WFE                        : {wfe:.2f}")
    print()
    if wfe >= 0.5:
        print("  Подбор параметров переносится в будущее. Это хороший результат:")
        print("  можно переоптимизировать раз в несколько месяцев и доверять этому.")
    elif wfe >= 0.3:
        print("  Подбор частично работает. Ожидай вперёд примерно половину того,")
        print("  что показывает бэктест.")
    else:
        print("  !! Подбор параметров НЕ переносится. Лучшее на прошлом куске не")
        print("     работает на следующем — значит 'оптимум' это шум, а не свойство рынка.")
    neg = sum(1 for s in oos_scores if s <= 0)
    print(f"\n  убыточных окон: {neg} из {len(oos_scores)}")

    section("СТАБИЛЬНОСТЬ ПАРАМЕТРОВ")
    print("  Если на каждом окне выбирается разное — оптимума не существует.\n")
    for key in SEARCH:
        c = Counter(str(p[key]) for p in chosen)
        top, cnt = c.most_common(1)[0]
        share = cnt / len(chosen) * 100
        line = ", ".join(f"{k}:{v}" for k, v in sorted(c.items()))
        flag = "" if share >= 50 else "   <- скачет"
        print(f"    {key:<20} {line:<40} чаще всего {top} ({share:.0f}%){flag}")

    section("ВЫВОД")
    print(f"  Одиночный train/test в optimize.py дал Calmar 14.55 — но это одна граница")
    print(f"  и с подглядыванием в тест. Честная оценка по {len(oos_scores)} независимым")
    print(f"  окнам: Calmar {total / dd if dd else 0:.2f}, PnL {rub(total)} руб.")
    print("  Ориентируйся на неё, а не на первую цифру.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
