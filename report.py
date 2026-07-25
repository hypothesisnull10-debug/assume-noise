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
    return f"{x:,.0f}".replace(",", " ")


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.optimized.yaml")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--split", type=float, default=0.7, help="граница train/test как в optimize")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    df = pd.read_csv(args.csv, parse_dates=["time"]).set_index("time").sort_index()
    res = run(df, cfg)
    j = res.journal

    print(f"Конфиг: {args.config} | стратегия: {cfg.get('strategy')}")
    print(f"Данные: {len(df)} баров, {df.index[0]:%Y-%m-%d} .. {df.index[-1]:%Y-%m-%d}")
    print(f"\n{res.summary()}")

    if j is None or j.empty:
        print("\nСделок нет — разбирать нечего.")
        return 1

    j = j.copy()
    j["close_time"] = pd.to_datetime(j["close_time"])

    # ---------------------------------------------------------------
    section("КОНЦЕНТРАЦИЯ ПРИБЫЛИ — главный тест на случайность")
    pnl = j["pnl"].sort_values(ascending=False)
    total = pnl.sum()
    for n in (1, 3, 5, 10):
        if n > len(pnl):
            break
        top = pnl.head(n).sum()
        rest = total - top
        print(f"  топ-{n:<2} сделок дают {rub(top):>10} руб; без них остаётся {rub(rest):>10} руб"
              f"  ({'ПРИБЫЛЬ' if rest > 0 else 'УБЫТОК'})")
    top3_share = pnl.head(3).sum() / total if total else 0
    print(f"\n  доля топ-3 в итоге: {top3_share * 100:.0f}%")
    if top3_share > 0.7:
        print("  !! результат держится на трёх сделках. Это не стратегия, это везение —")
        print("     на следующем отрезке этих трёх движений может не быть")
    elif top3_share > 0.5:
        print("  !! половина прибыли в трёх сделках. Для трендовых систем это норма,")
        print("     но означает высокую зависимость от редких больших движений")
    else:
        print("  прибыль распределена приемлемо")

    # ---------------------------------------------------------------
    section("РАСПРЕДЕЛЕНИЕ ПО ВРЕМЕНИ")
    monthly = j.set_index("close_time")["pnl"].resample("ME").sum()
    pos = int((monthly > 0).sum())
    print(f"  месяцев всего     : {len(monthly)}")
    print(f"  прибыльных        : {pos} ({pos / len(monthly) * 100:.0f}%)")
    print(f"  лучший / худший   : {rub(monthly.max())} / {rub(monthly.min())} руб")
    yearly = j.set_index("close_time")["pnl"].resample("YE").agg(["sum", "count"])
    print("\n  по годам:")
    for ts, row in yearly.iterrows():
        flag = "" if row["sum"] > 0 else "   <- убыточный год"
        print(f"    {ts.year}: {rub(row['sum']):>10} руб, сделок {int(row['count']):>3}{flag}")
    if (yearly["sum"] <= 0).any():
        print("\n  !! есть убыточный год — стратегия не работает всегда, это нормально,")
        print("     но просадка по времени может тянуться месяцами")

    # ---------------------------------------------------------------
    section("ЛОНГИ ПРОТИВ ШОРТОВ")
    for d, g in j.groupby("dir"):
        wr = (g["pnl"] > 0).mean() * 100
        print(f"  {d:<6}: сделок {len(g):>3}, PnL {rub(g['pnl'].sum()):>10} руб, "
              f"win {wr:.0f}%, средняя {rub(g['pnl'].mean()):>7} руб")
    by_dir = j.groupby("dir")["pnl"].sum()
    if len(by_dir) == 2 and (by_dir < 0).any():
        loser = by_dir.idxmin()
        print(f"\n  !! сторона '{loser}' убыточна. Возможно, весь результат — это одно")
        print("     направленное движение рынка, а не работающая логика")

    # ---------------------------------------------------------------
    section("ПРОСАДКА ПО ВРЕМЕНИ")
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
        print(f"  максимальная просадка : {rub(res.max_drawdown)} руб")
        print(f"  самая долгая          : {longest.days} дней"
              + (f", с {worst_start:%Y-%m-%d}" if worst_start is not None else ""))
        if longest.days > 180:
            print("  !! больше полугода под водой. Выдержать такое психологически тяжело —")
            print("     оцени честно, не выключишь ли бота на середине")

    print(f"\n  средняя длительность сделки: {j['bars_held'].median():.0f} баров")
    print(f"  причины выхода: {dict(j['reason'].value_counts())}")

    # ---------------------------------------------------------------
    section("СТРЕСС-ТЕСТ: проскальзывание на гэпах")
    base_slip = float(cfg["optimize"].get("slippage_points", 0.002))
    print(f"  базовое проскальзывание в бэктесте: {base_slip} цены")
    print("  Стопы в модели исполняются точно по цене. На гэпах — хуже.\n")
    for mult in (1, 2, 3, 5):
        c2 = yaml.safe_load(open(args.config, encoding="utf-8"))
        c2["optimize"]["slippage_points"] = base_slip * mult
        r2 = run(df, c2)
        verdict = "" if r2.net_pnl > 0 else "   <- в минус"
        print(f"    x{mult}  ({base_slip * mult:.4f}): PnL {rub(r2.net_pnl):>10} руб, "
              f"PF {r2.profit_factor:.2f}{verdict}")
    print("\n  Если стратегия ломается уже при x2-x3 — запаса прочности нет.")


    # ---------------------------------------------------------------
    section("МОНТЕ-КАРЛО: насколько просадка была везением")
    print("  Порядок сделок пересобирается случайно 2000 раз. Набор сделок тот же,")
    print("  меняется только последовательность — то есть кучность убытков.\n")
    rng = np.random.default_rng(0)
    pnls = j["pnl"].values
    dds, finals = [], []
    for _ in range(2000):
        seq = rng.permutation(pnls)
        eqc = np.cumsum(seq)
        dds.append(float(np.max(np.maximum.accumulate(eqc) - eqc)))
        finals.append(float(eqc[-1]))
    dds = np.array(dds)
    print(f"  фактическая просадка : {rub(res.max_drawdown)} руб")
    print(f"  медиана по симуляциям: {rub(np.median(dds))} руб")
    for q in (50, 75, 90, 95, 99):
        print(f"    {q}-й перцентиль : {rub(np.percentile(dds, q)):>10} руб")
    ratio = np.percentile(dds, 95) / max(res.max_drawdown, 1)
    print(f"\n  95-й перцентиль в {ratio:.1f} раза больше фактической просадки")
    if ratio > 2:
        print("  !! фактическая просадка оказалась удачной. Планируй капитал")
        print(f"     под {rub(np.percentile(dds, 95))} руб, а не под {rub(res.max_drawdown)}")
    pct_bad = float((dds > res.max_drawdown * 1.5).mean()) * 100
    print(f"  вероятность просадки в 1.5 раза хуже фактической: {pct_bad:.0f}%")

    # ---------------------------------------------------------------
    section("БУТСТРЭП: разброс итогового результата")
    boot = []
    for _ in range(2000):
        seq = rng.choice(pnls, size=len(pnls), replace=True)
        boot.append(float(seq.sum()))
    boot = np.array(boot)
    print("  Сделки берутся с возвращением — имитация 'другой такой же выборки'.\n")
    for q in (5, 25, 50, 75, 95):
        print(f"    {q:>2}-й перцентиль : {rub(np.percentile(boot, q)):>10} руб")
    p_loss = float((boot < 0).mean()) * 100
    print(f"\n  вероятность убытка на такой же выборке: {p_loss:.1f}%")
    if p_loss > 10:
        print("  !! каждый десятый сценарий убыточен — край слабее, чем кажется")

    # ---------------------------------------------------------------
    section("ИТОГ")
    checks = []
    checks.append(("прибыль не в трёх сделках", top3_share <= 0.6))
    checks.append(("нет убыточных лет", not (yearly["sum"] <= 0).any()))
    checks.append(("обе стороны прибыльны", not (len(by_dir) == 2 and (by_dir < 0).any())))
    checks.append(("сделок больше 50", res.trades > 50))
    checks.append(("просадка по времени < 180 дней",
                   len(eq) == 0 or longest.days <= 180))
    checks.append(("просадка не была везением (95-й перцентиль < 2x факта)", ratio <= 2))
    checks.append(("вероятность убытка на бутстрэпе < 10%", p_loss < 10))
    for name, ok in checks:
        print(f"  [{'v' if ok else 'x'}] {name}")
    passed = sum(ok for _, ok in checks)
    print(f"\n  пройдено {passed} из {len(checks)}")
    if passed < len(checks):
        print("  Проваленные пункты — не приговор, но каждый из них означает, что")
        print("  реальный результат может сильно отличаться от бэктеста.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
