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
    print("ИЗДЕРЖКИ: какой тейк вообще окупается")
    print("=" * 72)
    print(f"  цена 1.0 движения : {pt:,.0f} руб на контракт".replace(",", " "))
    print(f"  комиссия туда-обратно: {2 * comm:.1f} руб = {(2 * comm) / pt:.5f} цены")
    print(f"  спред {'(из стакана)' if measured else '(ПРЕДПОЛОЖЕН, не измерен!)'}"
          f": {sp:.5f} цены")
    if not measured:
        print("    -> при --csv стакана нет. Перемерь в сессии, иначе запас к издержкам фиктивный")
    print(f"  ТОЧКА БЕЗУБЫТКА   : тейк минимум {breakeven:.5f} = "
          f"{breakeven / atr_med:.2f} ATR")
    tp_cfg = float(cfg["grid"]["take_profit_atr_mult"])
    print(f"  в конфиге         : take_profit_atr_mult = {tp_cfg}")
    if tp_cfg < breakeven / atr_med * 1.5:
        print(f"  !! тейк не окупает издержки с запасом. Нужно минимум "
              f"{breakeven / atr_med * 2:.1f} ATR, иначе комиссия съест стратегию")
    else:
        print(f"  запас к издержкам : x{tp_cfg / (breakeven / atr_med):.1f}")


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
        print("ДАННЫЕ: синтетика (проверка кода)")
    elif args.csv:
        df = pd.read_csv(args.csv, parse_dates=["time"]).set_index("time").sort_index()
        print(f"ДАННЫЕ: {args.csv}")
    else:
        from finam_api import FinamAPIError, FinamClient
        client = FinamClient(cfg)
        print("=" * 72)
        print("ПОДКЛЮЧЕНИЕ")
        print("=" * 72)
        print(f"  счёт             : {client.resolve_account_id()}")
        try:
            asset = client.get_asset(symbol)
            print(f"  инструмент       : {symbol} — {asset.get('name', '?')}")
        except FinamAPIError as e:
            print(f"  ОШИБКА: {symbol} не найден: {e}")
            print("  Посмотри точный символ: GET /v1/assets (формат ticker@mic)")
            return 1
        try:
            p = client.asset_params(symbol)
            step = p.get("price_step") or p.get("min_step")
            if step:
                price_step = float(step["value"] if isinstance(step, dict) else step)
            print(f"  шаг цены (API)   : {price_step}")
            print(f"  в конфиге        : {cfg['instrument']['price_step']}"
                  f"{'  <-- ИСПРАВЬ' if abs(price_step - float(cfg['instrument']['price_step'])) > 1e-12 else '  ok'}")
            if not p.get("tradeable", True):
                print("  ВНИМАНИЕ: инструмент недоступен для торговли на этом счёте")
        except FinamAPIError as e:
            print(f"  параметры не получены: {e}")
        try:
            ob = client.orderbook(symbol)
            rows = ob.get("orderbook", ob).get("rows", [])
            bids = [float(r["price"]["value"]) for r in rows if r.get("buy_size")]
            asks = [float(r["price"]["value"]) for r in rows if r.get("sell_size")]
            if bids and asks:
                spread = min(asks) - max(bids)
                spread_est = spread
                print(f"  спред в стакане  : {spread:.4f} ({spread / price_step:.0f} шагов цены)")
        except Exception:
            pass
        eq = None
        try:
            eq = client.equity()
        except FinamAPIError:
            pass
        print(f"  эквити           : {eq if eq else 'н/д'}")
        print()
        df = client.history(symbol, tf, days)
        if df.empty:
            print("История пуста — проверь права токена на маркет-дату")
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
        tf = f"{detected} (определён по данным)"
    print()

    print("=" * 72)
    print(f"ХАРАКТЕР РЫНКА — {symbol}, {tf}")
    print("=" * 72)
    print(f"  баров            : {len(df)}  ({df.index[0]:%Y-%m-%d} .. {df.index[-1]:%Y-%m-%d})")
    print(f"  баров в дне      : ~{bars_per_day} (по медианному шагу {bar_sec / 60:.0f} мин)")
    px = float(df["close"].iloc[-1])
    print(f"  последняя цена   : {px:.4f}")

    atr_s = data["atr"].dropna()
    atr_med = float(atr_s.median())
    print(f"  ATR(14) медиана  : {atr_med:.4f}  ({atr_med / px * 100:.3f}% от цены)")
    print(f"  ATR мин/макс     : {atr_s.min():.4f} / {atr_s.max():.4f}")

    daily = df["close"].resample("1D").agg(["max", "min"]).dropna()
    dr = (daily["max"] - daily["min"])
    print(f"  дневной диапазон : медиана {dr.median():.4f}, макс {dr.max():.4f}")

    # --- шаг сетки, который получится ---
    step_mult = float(cfg["grid"]["step_atr_mult"])
    step = max(step_mult * atr_med, float(cfg["grid"]["min_step_points"]))
    levels = int(cfg["grid"]["levels_per_side"])
    print()
    print(f"  шаг сетки выйдет : {step:.4f}  ({step / price_step:.0f} шагов цены)")
    print(f"  охват {levels} уровней : {step * levels:.4f} "
          f"({step * levels / atr_med:.1f} ATR, {step * levels / dr.median() * 100:.0f}% дневного диапазона)")
    if step < 3 * price_step:
        print("  !! шаг сетки почти равен шагу цены — комиссия съест всё")
    if step * levels < dr.median() * 0.5:
        print("  !! сетка уже половины дневного диапазона — цена будет её постоянно пробивать")

    # --- ADX: не встанет ли бот навсегда в паузу ---
    print()
    print("=" * 72)
    print("ФИЛЬТРЫ БОТА НА ЭТИХ ДАННЫХ")
    print("=" * 72)
    if "adx" in data:
        a = data["adx"].dropna()
        thr = float(cfg["indicators"]["adx"]["trend_threshold"])
        share = float((a > thr).mean())
        print(f"  ADX медиана      : {a.median():.1f}")
        print(f"  ADX > {thr:.0f}          : {share * 100:.1f}% времени -> сетка на паузе")
        if share > 0.5:
            print("  !! бот будет стоять больше половины времени. Подними порог до "
                  f"{a.quantile(0.75):.0f} или откажись от сетки здесь")
        elif share < 0.05:
            print("  !! фильтр почти никогда не срабатывает — защиты от тренда фактически нет. "
                  f"Опусти порог до ~{a.quantile(0.85):.0f}")
        else:
            print("  порог выглядит разумно")

    if "rsi" in data:
        r = data["rsi"].dropna()
        ob = float(cfg["indicators"]["rsi"]["overbought"])
        os_ = float(cfg["indicators"]["rsi"]["oversold"])
        print(f"  RSI > {ob:.0f}          : {(r > ob).mean() * 100:.1f}% времени (лонги off)")
        print(f"  RSI < {os_:.0f}          : {(r < os_).mean() * 100:.1f}% времени (шорты off)")

    if "bb_upper" in data:
        d = data.dropna(subset=["bb_upper", "bb_lower"])
        out = ((d["close"] > d["bb_upper"]) | (d["close"] < d["bb_lower"])).mean()
        print(f"  цена вне BB      : {out * 100:.1f}% времени")

    # --- пригодность для сетки ---
    print()
    print("=" * 72)
    print("ПРИГОДНОСТЬ ДЛЯ СЕТКИ")
    print("=" * 72)
    print("  Variance Ratio по горизонтам (VR<0.9 - сетке хорошо, >1.1 - опасно):")
    best_q, best_vr = None, 1.0
    for q in (2, 3, 4, 6, 8, 12, 24, 48, 96):
        v = variance_ratio(df["close"], q=q)
        if not np.isfinite(v):
            continue
        mark = "  <- возврат к среднему" if v < 0.9 else ("  <- трендовость" if v > 1.1 else "")
        bar = "#" * int(min(v, 2.0) * 25)
        print(f"    q={q:>3}  VR={v:5.3f}  {bar}{mark}")
        if v < best_vr:
            best_q, best_vr = q, v
    vr = variance_ratio(df["close"], q=12)

    hl = half_life(df["close"])
    print(f"  период полураспада: {hl:.1f} баров"
          if np.isfinite(hl) else "  период полураспада: нет возврата к среднему")
    if np.isfinite(hl) and hl > 0:
        print(f"    -> естественный горизонт удержания уровня ~{hl:.0f} баров")

    if best_q and best_vr < 0.9:
        print(f"  ЛУЧШИЙ ГОРИЗОНТ  : q={best_q} (VR={best_vr:.3f}) — "
              f"стоит попробовать таймфрейм примерно в {best_q} раз крупнее")
    else:
        print("  Ни на одном горизонте возврата к среднему нет — "
              "источника прибыли у сетки на этих данных не существует")

    mae = max_adverse_run(df, data["atr"], window=bars_per_day)
    print(f"  ход без отката (99-й перцентиль, окно {bars_per_day} баров = 1 день): {mae:.1f} ATR")
    covered = step * levels / atr_med
    print(f"  сетка держит      : {covered:.1f} ATR")
    if np.isfinite(mae) and mae > covered:
        print(f"  !! рынок регулярно проходит {mae:.1f} ATR — сетку пробьёт насквозь.")
        print(f"     Нужно ~{int(np.ceil(mae / (step / atr_med)))} уровней "
              f"или шаг {mae / levels:.2f} ATR вместо {step_mult}")
    else:
        print("  покрытие достаточное")

    # --- сколько стоит пробой ---
    step_cost = float(cfg["instrument"]["price_step_cost"])
    pt = step_cost / price_step
    qty = int(cfg["grid"]["base_qty"])
    worst = sum(step * i for i in range(1, levels + 1)) * pt * qty
    def rub(x: float) -> str:
        return f"{x:,.0f}".replace(",", " ") + " руб"

    print()
    print(f"  убыток, если пробьёт всю сетку насквозь (base_qty={qty}): ~{rub(worst)}")
    print(f"  лимит дневного убытка в конфиге: {rub(float(cfg['risk']['max_daily_loss_rub']))}")
    if worst > float(cfg["risk"]["max_daily_loss_rub"]):
        print("  !! один пробой сетки превышает дневной лимит — kill switch сработает "
              "раньше, чем сетка отработает. Уменьши уровни/объём или подними лимит осознанно")

    cost_analysis(cfg, price_step, atr_med, spread_est)

    print()
    print("Итог: если VR > 1.1, или ADX-фильтр держит паузу больше половины времени,")
    print("или ход без отката больше покрытия сетки — в live не идти.")
    print("Дальше: python optimize.py, и смотреть out-of-sample.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
