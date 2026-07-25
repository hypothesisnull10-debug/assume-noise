"""
Трендовая стратегия: пробой канала Дончиана с ATR-трейлингом.

Почему именно так, по результатам диагностики USDRUBF:
  VR(24) = 1.25 при 5 сигмах — на горизонте 1-2 суток движение продолжается,
  а не откатывает. Стратегия покупает продолжение и режет откаты.

Логика зеркальна сетке. В сетке ADX > порога был запретом; здесь высокий ADX -
условие входа. Индикаторы те же, знаки противоположные.

Вход:
  * close пробивает максимум/минимум последних `channel_period` баров
  * ADX выше `adx_min` (движение направленное, а не пила)
  * MACD-гистограмма подтверждает сторону
  * EMA fast/slow задаёт разрешённое направление (если включён режим filter)

Выход:
  * ATR-трейлинг (Chandelier): от экстремума с момента входа минус k*ATR
  * либо противоположный сигнал - тогда переворот
  * стартовый стоп = вход -/+ initial_stop_atr * ATR

Размер позиции считается от риска на сделку в рублях, а не «на глаз»:
  контрактов = risk_per_trade_rub / (дистанция до стопа * стоимость пункта)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

import indicators as ind


# --------------------------------------------------------------------------
def donchian(df: pd.DataFrame, period: int) -> pd.DataFrame:
    """Канал Дончиана по ПРЕДЫДУЩИМ барам — текущий бар в расчёт не входит."""
    return pd.DataFrame(
        {
            "dc_high": df["high"].rolling(period, min_periods=period).max().shift(1),
            "dc_low": df["low"].rolling(period, min_periods=period).min().shift(1),
        }
    )


def compute_trend_features(df: pd.DataFrame, cfg: dict, tcfg: dict) -> pd.DataFrame:
    out = ind.compute_all(df, cfg["indicators"])
    out = out.join(donchian(df, int(tcfg.get("channel_period", 48))))

    if tcfg.get("channel_type", "donchian") == "keltner":
        kc = ind.keltner(df, int(tcfg.get("channel_period", 48)),
                         float(tcfg.get("keltner_mult", 2.0)))
        out = out.join(kc)
        out["dc_high"] = kc["kc_upper"].shift(1)
        out["dc_low"] = kc["kc_lower"].shift(1)

    if tcfg.get("use_efficiency", False):
        out["er"] = ind.efficiency_ratio(df["close"], int(tcfg.get("efficiency_period", 20)))
    if tcfg.get("use_choppiness", False):
        out["chop"] = ind.choppiness(df, int(tcfg.get("choppiness_period", 14)))
    if tcfg.get("use_supertrend", False):
        out = out.join(ind.supertrend(df, int(tcfg.get("supertrend_period", 10)),
                                      float(tcfg.get("supertrend_mult", 3.0))))
    return out


@dataclass
class TrendSignal:
    direction: int = 0            # +1 лонг, -1 шорт, 0 нет сигнала
    price: float = 0.0
    atr: float = 0.0
    stop: Optional[float] = None
    qty: int = 0
    reasons: List[str] = field(default_factory=list)

    def describe(self) -> str:
        d = {1: "LONG", -1: "SHORT", 0: "—"}[self.direction]
        s = [f"{d} px={self.price:.4f} atr={self.atr:.4f}"]
        if self.stop:
            s.append(f"stop={self.stop:.4f}")
        if self.qty:
            s.append(f"qty={self.qty}")
        if self.reasons:
            s.append("| " + "; ".join(self.reasons))
        return " ".join(s)


def position_size(risk_rub: float, stop_distance: float, pt_value: float,
                  max_contracts: int) -> int:
    """Контрактов столько, чтобы срабатывание стопа стоило ровно risk_rub."""
    if stop_distance <= 0 or pt_value <= 0:
        return 0
    raw = risk_rub / (stop_distance * pt_value)
    return int(max(0, min(max_contracts, np.floor(raw))))


def evaluate_trend(df: pd.DataFrame, cfg: dict, tcfg: dict,
                   pt_value: float, max_contracts: int) -> TrendSignal:
    """Решение по ПОСЛЕДНЕЙ строке df (её надо подавать уже закрытой)."""
    row = df.iloc[-1]
    sig = TrendSignal(price=float(row["close"]), atr=float(row.get("atr", np.nan)))

    if not np.isfinite(sig.atr) or sig.atr <= 0:
        sig.reasons.append("ATR не готов")
        return sig
    if not np.isfinite(row.get("dc_high", np.nan)) or not np.isfinite(row.get("dc_low", np.nan)):
        sig.reasons.append("канал не готов")
        return sig

    up = sig.price > float(row["dc_high"])
    down = sig.price < float(row["dc_low"])
    if not (up or down):
        sig.reasons.append("внутри канала")
        return sig
    direction = 1 if up else -1
    sig.reasons.append("пробой " + ("вверх" if up else "вниз"))

    # --- ADX: нужен именно тренд ---
    adx_min = float(tcfg.get("adx_min", 20))
    if tcfg.get("use_adx", True) and "adx" in df.columns and np.isfinite(row["adx"]):
        if float(row["adx"]) < adx_min:
            sig.reasons.append(f"ADX {row['adx']:.0f} < {adx_min:.0f} — пила, пропуск")
            return sig
        sig.reasons.append(f"ADX {row['adx']:.0f}")

    # --- MACD подтверждает сторону ---
    if tcfg.get("use_macd", True) and "macd_hist" in df.columns and np.isfinite(row["macd_hist"]):
        if np.sign(row["macd_hist"]) != direction:
            sig.reasons.append("MACD против пробоя — пропуск")
            return sig
        sig.reasons.append("MACD +")

    # --- EMA-режим ---
    if tcfg.get("use_ema_filter", True) and {"ema_fast", "ema_slow"} <= set(df.columns):
        f, s = row["ema_fast"], row["ema_slow"]
        if np.isfinite(f) and np.isfinite(s):
            regime = 1 if f > s else -1
            if regime != direction:
                sig.reasons.append("EMA-режим против — пропуск")
                return sig
            sig.reasons.append("EMA +")

    # --- Efficiency Ratio: движение должно быть прямым, а не пилой ---
    if tcfg.get("use_efficiency", False) and "er" in df.columns and np.isfinite(row.get("er", np.nan)):
        er = float(row["er"])
        if er < float(tcfg.get("efficiency_min", 0.3)):
            sig.reasons.append(f"ER {er:.2f} — движение рваное, пропуск")
            return sig
        sig.reasons.append(f"ER {er:.2f}")

    # --- Choppiness: боковик отсекаем ---
    if tcfg.get("use_choppiness", False) and "chop" in df.columns and np.isfinite(row.get("chop", np.nan)):
        ch = float(row["chop"])
        if ch > float(tcfg.get("choppiness_max", 55)):
            sig.reasons.append(f"CHOP {ch:.0f} — боковик, пропуск")
            return sig

    # --- Supertrend: направление должно совпадать ---
    if tcfg.get("use_supertrend", False) and "st_dir" in df.columns:
        if int(row["st_dir"]) != direction:
            sig.reasons.append("Supertrend против — пропуск")
            return sig
        sig.reasons.append("ST +")

    # --- RSI: не входить в уже вытянутое движение ---
    if tcfg.get("use_rsi_guard", True) and "rsi" in df.columns and np.isfinite(row["rsi"]):
        r = float(row["rsi"])
        cap = float(tcfg.get("rsi_extreme", 85))
        if (direction > 0 and r > cap) or (direction < 0 and r < 100 - cap):
            sig.reasons.append(f"RSI {r:.0f} — вход слишком поздно")
            return sig

    sig.direction = direction
    stop_atr = float(tcfg.get("initial_stop_atr", 2.0))
    dist = stop_atr * sig.atr
    sig.stop = sig.price - dist if direction > 0 else sig.price + dist

    # Размер считаем по РАСШИРЕННОЙ дистанции: стоп может быть перепрыгнут гэпом,
    # и тогда фактический убыток окажется больше задуманного риска.
    # gap_buffer_atr - запас на это. Сам стоп при этом не сдвигается.
    buffer_atr = float(tcfg.get("gap_buffer_atr", 0.0))
    sizing_dist = (stop_atr + buffer_atr) * sig.atr
    sig.qty = position_size(float(tcfg.get("risk_per_trade_rub", 2000)), sizing_dist,
                            pt_value, max_contracts)
    if sig.qty == 0:
        sig.reasons.append("размер позиции вышел 0 — риск на сделку меньше одного контракта")
        sig.direction = 0
    return sig


def chandelier_stop(direction: int, extreme: float, atr: float, k: float) -> float:
    """Трейлинг от экстремума с момента входа."""
    return extreme - k * atr if direction > 0 else extreme + k * atr


# --------------------------------------------------------------------------
#  Бэктест трендовой стратегии
# --------------------------------------------------------------------------
def run_trend_backtest(df: pd.DataFrame, cfg: dict, override: Optional[dict] = None):
    """
    Модель исполнения:
      * сигнал считается по закрытому бару i-1, вход по открытию бара i
      * стоп проверяется внутри бара i по low/high
      * если бар накрыл и стоп, и цель — считаем стоп (консервативно)
      * комиссия и проскальзывание на каждой ноге
    """
    from backtest import BacktestResult

    tcfg = dict(cfg.get("trend", {}))
    if override:
        tcfg.update(override)

    opt = cfg.get("optimize", {})
    comm = float(opt.get("commission_per_contract", 2.0))
    slip = float(opt.get("slippage_points", 0.002))

    instr = cfg["instrument"]
    price_step = float(instr.get("price_step", 0.001))
    pt_value = float(instr.get("price_step_cost", 1.0)) / price_step
    max_contracts = int(cfg["risk"].get("max_position_contracts", 10))

    data = compute_trend_features(df, cfg, tcfg)
    warm = max(ind.warmup_bars(cfg["indicators"]), int(tcfg.get("channel_period", 48)) + 5)
    if len(data) <= warm + 10:
        return BacktestResult()

    res = BacktestResult()
    trail_k = float(tcfg.get("trail_atr", 3.0))
    allow_reverse = bool(tcfg.get("allow_reverse", True))

    pos_dir, pos_qty, pos_entry, pos_stop, extreme = 0, 0, 0.0, 0.0, 0.0
    pos_open_i = 0
    realized, peak = 0.0, 0.0
    eq_vals, eq_idx = [], []
    journal: List[dict] = []

    def close_position(px: float, why: str, i: int) -> None:
        nonlocal realized, pos_dir, pos_qty, pos_entry, pos_stop, extreme
        if not pos_dir:
            return
        pts = (px - pos_entry) * pos_dir
        pnl = pts * pt_value * pos_qty - 2 * comm * pos_qty - slip * pt_value * pos_qty
        realized += pnl
        res.trades += 1
        res.commission += 2 * comm * pos_qty
        if why == "stop":
            res.stops_hit += 1
        if pnl > 0:
            res.gross_profit += pnl
            res.wins += 1
        else:
            res.gross_loss += abs(pnl)
        journal.append({
            "open_time": data.index[pos_open_i], "close_time": data.index[i],
            "dir": "long" if pos_dir > 0 else "short", "qty": pos_qty,
            "entry": pos_entry, "exit": px, "pnl": pnl, "reason": why,
            "bars_held": i - pos_open_i,
        })
        pos_dir, pos_qty, pos_entry, pos_stop, extreme = 0, 0, 0.0, 0.0, 0.0

    for i in range(warm, len(data)):
        bar = data.iloc[i]
        high, low, close, open_ = (float(bar["high"]), float(bar["low"]),
                                   float(bar["close"]), float(bar["open"]))
        atr_prev = float(data["atr"].iloc[i - 1])
        if not np.isfinite(atr_prev) or atr_prev <= 0:
            continue

        # --- 1. сопровождение открытой позиции: стоп проверяем первым ---
        if pos_dir:
            hit = (pos_dir > 0 and low <= pos_stop) or (pos_dir < 0 and high >= pos_stop)
            if hit:
                # Если бар ОТКРЫЛСЯ уже за стопом — стоп перепрыгнут гэпом,
                # исполнение будет по открытию, а не по цене стопа.
                if pos_dir > 0:
                    fill = min(pos_stop, open_)
                else:
                    fill = max(pos_stop, open_)
                close_position(fill, "gap" if fill != pos_stop else "stop", i)
            else:
                extreme = max(extreme, high) if pos_dir > 0 else min(extreme, low)
                new_stop = chandelier_stop(pos_dir, extreme, atr_prev, trail_k)
                pos_stop = max(pos_stop, new_stop) if pos_dir > 0 else min(pos_stop, new_stop)

        # --- 2. сигнал по закрытому предыдущему бару ---
        # evaluate_trend читает только последнюю строку -> срез из одного бара (O(1)).
        # Бар i-1 = последний закрытый, заглядывания вперёд нет.
        sig = evaluate_trend(data.iloc[i - 1 : i], cfg, tcfg, pt_value, max_contracts)

        if sig.direction and sig.qty:
            if pos_dir == 0:
                entry = open_ + slip * sig.direction
                pos_dir, pos_qty, pos_entry = sig.direction, sig.qty, entry
                pos_stop = entry - sig.direction * float(tcfg.get("initial_stop_atr", 2.0)) * atr_prev
                extreme, pos_open_i = entry, i
                res.max_position = max(res.max_position, pos_qty)
            elif pos_dir != sig.direction and allow_reverse:
                close_position(open_, "reverse", i)
                entry = open_ + slip * sig.direction
                pos_dir, pos_qty, pos_entry = sig.direction, sig.qty, entry
                pos_stop = entry - sig.direction * float(tcfg.get("initial_stop_atr", 2.0)) * atr_prev
                extreme, pos_open_i = entry, i
                res.max_position = max(res.max_position, pos_qty)

        # --- 3. эквити ---
        unreal = ((close - pos_entry) * pos_dir * pt_value * pos_qty) if pos_dir else 0.0
        eq = realized + unreal
        peak = max(peak, eq)
        res.max_drawdown = max(res.max_drawdown, peak - eq)
        eq_vals.append(eq)
        eq_idx.append(data.index[i])

    if pos_dir:
        close_position(float(data["close"].iloc[-1]), "eod", len(data) - 1)

    res.net_pnl = realized
    res.equity = pd.Series(eq_vals, index=pd.DatetimeIndex(eq_idx)) if eq_idx else pd.Series(dtype=float)
    res.journal = pd.DataFrame(journal)
    return res


def synthetic_trending(n: int = 4000, start: float = 78.0, seed: int = 5) -> pd.DataFrame:
    """Ряд с выраженными трендовыми участками — для проверки, что логика ловит тренд."""
    rng = np.random.default_rng(seed)
    regime = np.repeat(rng.choice([-1, 0, 1], size=n // 200 + 1), 200)[:n]
    drift = regime * 0.0004
    ret = rng.normal(0, 0.0015, n) + drift
    close = start * np.exp(np.cumsum(ret))
    sp = np.abs(rng.normal(0, 0.0010, n)) * close
    open_ = np.r_[close[0], close[:-1]]
    idx = pd.date_range("2023-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {"open": open_, "high": np.maximum(close + sp, np.maximum(open_, close)),
         "low": np.minimum(close - sp, np.minimum(open_, close)),
         "close": close, "volume": rng.integers(10, 500, n)},
        index=idx,
    )
