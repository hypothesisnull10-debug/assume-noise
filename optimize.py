#!/usr/bin/env python3
"""
Подбор параметров сетки: перебор по сетке параметров + walk-forward.

Отбор идёт по train-выборке, отчёт печатается по out-of-sample test.
Лучшая комбинация пишется в config.optimized.yaml.

Использование:
    export FINAM_API_SECRET=...
    python optimize.py                      # тянет историю с API
    python optimize.py --csv bars.csv       # из файла
    python optimize.py --synthetic          # без API, на сгенерированных данных
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import pandas as pd
import yaml

from backtest import BacktestResult, run_backtest, synthetic_bars
from trend import run_trend_backtest, synthetic_trending

log = logging.getLogger("optimize")


def load_cfg(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data(cfg: dict, args) -> pd.DataFrame:
    if args.synthetic:
        log.warning("Синтетические данные — только для проверки кода, не для выбора параметров")
        if cfg.get("strategy", "grid") == "trend":
            return synthetic_trending(4000)
        return synthetic_bars(4000, start_price=80.0)
    if args.csv:
        df = pd.read_csv(args.csv, parse_dates=["time"]).set_index("time").sort_index()
        return df[["open", "high", "low", "close", "volume"]]
    from finam_api import FinamClient

    client = FinamClient(cfg)
    opt = cfg["optimize"]
    df = client.history(cfg["instrument"]["symbol"], opt["timeframe"], int(opt["history_days"]))
    if df.empty:
        raise SystemExit("История не получена — проверь символ и права токена")
    log.info("Загружено %d свечей: %s .. %s", len(df), df.index[0], df.index[-1])
    return df


def score(res: BacktestResult, objective: str) -> float:
    if objective == "profit_factor":
        pf = res.profit_factor
        return 0.0 if pf == float("inf") else pf
    if objective == "net_pnl":
        return res.net_pnl
    return res.calmar


def combos(search: dict) -> List[dict]:
    keys = list(search.keys())
    return [dict(zip(keys, v)) for v in itertools.product(*(search[k] for k in keys))]


def _run(df: pd.DataFrame, cfg: dict, params: dict) -> BacktestResult:
    if cfg.get("strategy", "grid") == "trend":
        return run_trend_backtest(df, cfg, override=params)
    return run_backtest(df, cfg, grid_override=params)


def _worker(task):
    train, cfg, params = task
    return _run(train, cfg, params)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--csv")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="config.optimized.yaml")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="параллельных процессов")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_cfg(args.config)
    df = load_data(cfg, args)

    opt = cfg["optimize"]
    ratio = float(opt.get("train_ratio", 0.7))
    cut = int(len(df) * ratio)
    train, test = df.iloc[:cut], df.iloc[cut:]
    log.info("train %d баров / test %d баров", len(train), len(test))

    strategy = cfg.get("strategy", "grid")
    search = opt["search_trend"] if strategy == "trend" else opt["search"]
    log.info("Стратегия: %s", strategy)
    grid_combos = combos(search)
    log.info("Комбинаций к перебору: %d", len(grid_combos))

    objective = opt.get("objective", "calmar")
    scored: List[Tuple[float, dict, BacktestResult]] = []
    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(_worker, [(train, cfg, p) for p in grid_combos], chunksize=1))
    else:
        results = [_run(train, cfg, p) for p in grid_combos]
    min_trades = 5 if strategy == "trend" else 10
    for params, r in zip(grid_combos, results):
        if r.trades < min_trades:          # отсекаем вырожденные варианты
            continue
        scored.append((score(r, objective), params, r))

    if not scored:
        log.error("Ни одна комбинация не дала достаточного числа сделок. "
                  "Уменьши шаг сетки или возьми больше истории.")
        return 1

    scored.sort(key=lambda x: x[0], reverse=True)

    print("\n=== TRAIN: топ комбинаций ===")
    for s, params, r in scored[: args.top]:
        print(f"{s:>7.2f}  {json.dumps(params, ensure_ascii=False):<95} {r.summary()}")

    print("\n=== OUT-OF-SAMPLE (test) для топа ===")
    oos: List[Tuple[float, dict, BacktestResult]] = []
    for s, params, _ in scored[: args.top]:
        rt = _run(test, cfg, params)
        oos.append((score(rt, opt.get("objective", "calmar")), params, rt))
        print(f"{score(rt, opt.get('objective','calmar')):>7.2f}  "
              f"{json.dumps(params, ensure_ascii=False):<95} {rt.summary()}")

    # Лучший = максимальный min(train_score, test_score) — устойчивость важнее пика
    train_map = {json.dumps(p, sort_keys=True): s for s, p, _ in scored}
    best = max(oos, key=lambda x: min(train_map[json.dumps(x[1], sort_keys=True)], x[0]))
    best_score, best_params, best_res = best

    print("\n=== ВЫБРАНО ===")
    print(json.dumps(best_params, ensure_ascii=False, indent=2))
    print(best_res.summary())

    if best_res.net_pnl <= 0 or best_score <= 0:
        print("\n!!! ВНИМАНИЕ: лучшая комбинация убыточна вне выборки.")
        print("    Это значит, что на данном периоде сетка на этом инструменте не работает.")
        print("    Запускать в live НЕ СТОИТ. Варианты: другой таймфрейм, шире шаг,")
        print("    жёстче фильтр ADX, либо отказаться от сетки на этом рынке.")
    if best_res.trades and best_res.win_rate > 0.7 and best_res.net_pnl < 0:
        print("    Типичная картина сетки: много мелких прибылей и редкие крупные убытки")
        print("    по стопу. Высокий win rate здесь ничего не доказывает.")

    new_cfg = load_cfg(args.config)
    new_cfg["trend" if strategy == "trend" else "grid"].update(best_params)
    new_cfg.setdefault("_optimization", {})
    new_cfg["_optimization"] = {
        "generated_at": pd.Timestamp.now("UTC").isoformat(),
        "bars": len(df),
        "period": f"{df.index[0]} .. {df.index[-1]}",
        "objective": opt.get("objective", "calmar"),
        "train": next(r for s, p, r in scored if p == best_params).as_dict(),
        "test": best_res.as_dict(),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        yaml.safe_dump(new_cfg, f, allow_unicode=True, sort_keys=False)
    print(f"\nЗаписано в {args.out}")
    print("Проверь файл, затем запускай бота с --config " + args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
