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
    return f"{x:,.0f}"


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
    ap.add_argument("--csv", required=True)
    ap.add_argument("--config", default="config.optimized.yaml")
    ap.add_argument("--train", type=int, default=3000, help="баров в обучающем окне")
    ap.add_argument("--test", type=int, default=1200, help="баров в тестовом окне")
    ap.add_argument("--min-trades", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=max(1, os.cpu_count() or 2))
    args = ap.parse_args()

    cfg = yaml.safe_load(open(pick_config(args.config), encoding="utf-8"))
    df = pd.read_csv(args.csv, parse_dates=["time"]).set_index("time").sort_index()
    grid = combos(SEARCH)

    folds: List[Tuple[int, int, int, int]] = []
    start = 0
    while start + args.train + args.test <= len(df):
        folds.append((start, start + args.train,
                      start + args.train, start + args.train + args.test))
        start += args.test
    if not folds:
        print("Not enough data for walk-forward.")
        return 1

    print(f"Bars: {len(df)} | windows: {len(folds)} | "
          f"train {args.train} / test {args.test} | combos {len(grid)}")
    print(f"Total runs: {len(folds) * len(grid) + len(folds)}")

    section("WINDOWS")
    print(f"  {'#':>2} {'test period':<26} {'chosen parameters':<52} "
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
                print(f"  {k:>2} - no combination on the training window reached {args.min_trades}+ trades")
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
        print("\nNot enough out-of-sample trades.")
        return 1

    # ------------------------------------------------------------------
    section("STITCHED OUT-OF-SAMPLE CURVE")
    allj = pd.concat(oos_journals).sort_values("close_time")
    pnl = allj["pnl"].values
    eq = np.cumsum(pnl)
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    total = float(pnl.sum())
    wins = int((pnl > 0).sum())
    gp = float(pnl[pnl > 0].sum())
    gl = float(-pnl[pnl < 0].sum())
    print(f"  trades            : {len(pnl)}")
    print(f"  PnL               : {rub(total)}")
    print(f"  drawdown          : {rub(dd)}")
    print(f"  Calmar            : {total / dd if dd else 0:.2f}")
    print(f"  profit factor     : {gp / gl if gl else 0:.2f}")
    print(f"  win rate          : {wins / len(pnl) * 100:.1f}%")

    section("WALK-FORWARD EFFICIENCY (WFE)")
    med_is, med_oos = float(np.median(is_scores)), float(np.median(oos_scores))
    wfe = med_oos / med_is if med_is else 0
    print(f"  median Calmar in-sample     : {med_is:.2f}")
    print(f"  median Calmar out-of-sample : {med_oos:.2f}")
    print(f"  WFE                         : {wfe:.2f}")
    print()
    if wfe >= 0.5:
        print("  Parameter selection transfers forward. This is a good result:")
        print("  you can re-optimise every few months and trust the process.")
    elif wfe >= 0.3:
        print("  Selection partly works. Expect roughly half of what")
        print("  the backtest shows.")
    else:
        print("  !! Parameter selection does NOT transfer. What was best on the past")
        print("     fails on the next window - the optimum is noise, not a market property.")
    neg = sum(1 for s in oos_scores if s <= 0)
    print(f"\n  losing windows: {neg} of {len(oos_scores)}")

    section("PARAMETER STABILITY")
    print("  If every window picks something different, there is no optimum.\n")
    for key in SEARCH:
        c = Counter(str(p[key]) for p in chosen)
        top, cnt = c.most_common(1)[0]
        share = cnt / len(chosen) * 100
        line = ", ".join(f"{k}:{v}" for k, v in sorted(c.items()))
        flag = "" if share >= 50 else "   <- unstable"
        print(f"    {key:<20} {line:<40} most often {top} ({share:.0f}%){flag}")

    section("CONCLUSION")
    print(f"  A single train/test split gives one boundary and lets the test set leak")
    print(f"  into the choice. Honest estimate across {len(oos_scores)} independent")
    print(f"  windows: Calmar {total / dd if dd else 0:.2f}, PnL {rub(total)}.")
    print("  Trust that number, not the first one.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
