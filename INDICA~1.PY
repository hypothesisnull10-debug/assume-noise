"""
Индикаторы для Finam Grid Bot.
Чистый pandas/numpy, без TA-Lib.

Соглашение: DataFrame с колонками open, high, low, close, volume и
DatetimeIndex (UTC), отсортированный по возрастанию.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
#  Базовые индикаторы
# --------------------------------------------------------------------------
def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period, min_periods=period).mean()


def rma(series: pd.Series, period: int) -> pd.Series:
    """Сглаживание Уайлдера - используется в RSI/ATR/ADX."""
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = rma(gain, period)
    avg_loss = rma(loss, period)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    out = out.where(avg_loss != 0.0, 100.0)   # нет убытков -> 100
    out = out.where(avg_gain != 0.0, 0.0)     # нет прибыли -> 0
    return out.where(avg_gain.notna())


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    return pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    return rma(true_range(df), period)


def bollinger(close: pd.Series, period: int = 20, std: float = 2.0) -> pd.DataFrame:
    mid = sma(close, period)
    sd = close.rolling(period, min_periods=period).std(ddof=0)
    return pd.DataFrame(
        {
            "bb_mid": mid,
            "bb_upper": mid + std * sd,
            "bb_lower": mid - std * sd,
            "bb_width": (2 * std * sd) / mid.replace(0.0, np.nan),
        }
    )


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame(
        {
            "macd": macd_line,
            "macd_signal": signal_line,
            "macd_hist": macd_line - signal_line,
        }
    )


def adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Классический ADX по Уайлдеру: +DI, -DI, ADX."""
    up_move = df["high"].diff()
    down_move = -df["low"].diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index
    )

    tr_rma = rma(true_range(df), period)
    plus_di = 100.0 * rma(plus_dm, period) / tr_rma.replace(0.0, np.nan)
    minus_di = 100.0 * rma(minus_dm, period) / tr_rma.replace(0.0, np.nan)

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return pd.DataFrame({"plus_di": plus_di, "minus_di": minus_di, "adx": rma(dx, period)})


# --------------------------------------------------------------------------
#  Дополнительные индикаторы для трендовой логики
# --------------------------------------------------------------------------
def efficiency_ratio(close: pd.Series, period: int = 20) -> pd.Series:
    """
    Коэффициент эффективности Кауфмана: чистый ход / суммарный путь.
    1.0 - идеальная прямая, 0.0 - топтание на месте.
    Отвечает на вопрос, которого нет у ADX: насколько движение ПРЯМОЕ.
    """
    direction = (close - close.shift(period)).abs()
    volatility = close.diff().abs().rolling(period, min_periods=period).sum()
    return direction / volatility.replace(0.0, np.nan)


def choppiness(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Индекс запиленности: 100*log10(sum(TR)/range) / log10(period).
    Выше ~60 - боковик, ниже ~40 - тренд.
    """
    tr_sum = true_range(df).rolling(period, min_periods=period).sum()
    rng = (df["high"].rolling(period, min_periods=period).max()
           - df["low"].rolling(period, min_periods=period).min())
    val = 100 * np.log10((tr_sum / rng.replace(0.0, np.nan))) / np.log10(period)
    return val


def keltner(df: pd.DataFrame, period: int = 20, mult: float = 2.0) -> pd.DataFrame:
    """Канал Кельтнера: EMA +/- mult*ATR. Альтернатива Дончиану — гладче."""
    mid = ema(df["close"], period)
    a = atr(df, period)
    return pd.DataFrame({"kc_mid": mid, "kc_upper": mid + mult * a, "kc_lower": mid - mult * a})


def supertrend(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> pd.DataFrame:
    """
    Supertrend: ATR-полоса, переключающаяся по пробою. Даёт бинарное
    направление тренда без запаздывания скользящих.
    """
    a = atr(df, period)
    hl2 = (df["high"] + df["low"]) / 2.0
    upper = hl2 + mult * a
    lower = hl2 - mult * a

    close = df["close"].values
    up, lo = upper.values.copy(), lower.values.copy()
    dirn = np.ones(len(df))
    for i in range(1, len(df)):
        if not np.isfinite(up[i]) or not np.isfinite(up[i - 1]):
            continue
        up[i] = min(up[i], up[i - 1]) if close[i - 1] <= up[i - 1] else up[i]
        lo[i] = max(lo[i], lo[i - 1]) if close[i - 1] >= lo[i - 1] else lo[i]
        if close[i] > up[i - 1]:
            dirn[i] = 1
        elif close[i] < lo[i - 1]:
            dirn[i] = -1
        else:
            dirn[i] = dirn[i - 1]
    return pd.DataFrame({"st_dir": dirn, "st_upper": up, "st_lower": lo}, index=df.index)


# --------------------------------------------------------------------------
#  Сборка всего набора по конфигу
# --------------------------------------------------------------------------
def compute_all(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """cfg - секция `indicators` из config.yaml."""
    out = df.copy()
    ind = cfg or {}

    if ind.get("ema", {}).get("enabled", False):
        c = ind["ema"]
        out["ema_fast"] = ema(out["close"], int(c.get("fast", 21)))
        out["ema_slow"] = ema(out["close"], int(c.get("slow", 89)))

    if ind.get("rsi", {}).get("enabled", False):
        out["rsi"] = rsi(out["close"], int(ind["rsi"].get("period", 14)))

    # ATR нужен всегда: шаг сетки, TP, стопы
    out["atr"] = atr(out, int(ind.get("atr", {}).get("period", 14)))

    if ind.get("bollinger", {}).get("enabled", False):
        c = ind["bollinger"]
        out = out.join(bollinger(out["close"], int(c.get("period", 20)), float(c.get("std", 2.0))))

    if ind.get("macd", {}).get("enabled", False):
        c = ind["macd"]
        out = out.join(
            macd(out["close"], int(c.get("fast", 12)), int(c.get("slow", 26)), int(c.get("signal", 9)))
        )

    if ind.get("adx", {}).get("enabled", False):
        out = out.join(adx(out, int(ind["adx"].get("period", 14))))

    return out


def warmup_bars(cfg: dict) -> int:
    """Сколько свечей нужно, чтобы все включённые индикаторы были готовы."""
    ind = cfg or {}
    need = [50]
    if ind.get("ema", {}).get("enabled"):
        need.append(int(ind["ema"].get("slow", 89)) * 2)
    if ind.get("macd", {}).get("enabled"):
        need.append(int(ind["macd"].get("slow", 26)) + int(ind["macd"].get("signal", 9)))
    if ind.get("adx", {}).get("enabled"):
        need.append(int(ind["adx"].get("period", 14)) * 3)
    if ind.get("bollinger", {}).get("enabled"):
        need.append(int(ind["bollinger"].get("period", 20)) + 5)
    need.append(int(ind.get("atr", {}).get("period", 14)) * 3)
    return max(need)


# --------------------------------------------------------------------------
#  Решение на основе индикаторов
# --------------------------------------------------------------------------
@dataclass
class MarketView:
    """Свод индикаторов на последней закрытой свече."""

    price: float
    atr: float
    allow_long: bool = True
    allow_short: bool = True
    pause_grid: bool = False
    center: float = 0.0
    reasons: list = field(default_factory=list)

    def describe(self) -> str:
        s = [f"px={self.price:.2f}", f"atr={self.atr:.2f}", f"center={self.center:.2f}",
             f"L={'Y' if self.allow_long else 'N'}", f"S={'Y' if self.allow_short else 'N'}"]
        if self.pause_grid:
            s.append("PAUSE")
        if self.reasons:
            s.append("| " + "; ".join(self.reasons))
        return " ".join(s)


def evaluate(df: pd.DataFrame, cfg: dict, trend_df: Optional[pd.DataFrame] = None) -> MarketView:
    """
    df       - рабочий ТФ после compute_all
    trend_df - старший ТФ после compute_all (опционально)
    cfg      - секция `indicators`
    """
    row = df.iloc[-1]
    view = MarketView(price=float(row["close"]), atr=float(row.get("atr", np.nan)))
    view.center = view.price

    if not np.isfinite(view.atr) or view.atr <= 0:
        view.pause_grid = True
        view.reasons.append("ATR not ready (not enough history)")
        return view

    # --- EMA ---
    ema_cfg = cfg.get("ema", {})
    if ema_cfg.get("enabled") and {"ema_fast", "ema_slow"} <= set(df.columns):
        fast, slow = row["ema_fast"], row["ema_slow"]
        if np.isfinite(fast) and np.isfinite(slow):
            if ema_cfg.get("mode", "bias") == "filter":
                view.allow_long = bool(fast > slow)
                view.allow_short = bool(fast < slow)
            else:
                view.center = float(fast)
            view.reasons.append("EMA " + ("up" if fast > slow else "down"))

    # --- Старший ТФ ---
    if trend_df is not None and len(trend_df) and {"ema_fast", "ema_slow"} <= set(trend_df.columns):
        t = trend_df.iloc[-1]
        if np.isfinite(t["ema_fast"]) and np.isfinite(t["ema_slow"]):
            view.reasons.append("H1 " + ("up" if t["ema_fast"] > t["ema_slow"] else "down"))

    # --- RSI: не доливать в перегретую сторону ---
    rsi_cfg = cfg.get("rsi", {})
    if rsi_cfg.get("enabled") and "rsi" in df.columns and np.isfinite(row["rsi"]):
        r = float(row["rsi"])
        if r > float(rsi_cfg.get("overbought", 70)):
            view.allow_long = False
            view.reasons.append(f"RSI {r:.0f} overbought -> longs off")
        elif r < float(rsi_cfg.get("oversold", 30)):
            view.allow_short = False
            view.reasons.append(f"RSI {r:.0f} oversold -> shorts off")

    # --- MACD ---
    if cfg.get("macd", {}).get("enabled") and "macd_hist" in df.columns:
        h = row["macd_hist"]
        if np.isfinite(h):
            view.reasons.append("MACD " + ("+" if h > 0 else "-"))

    # --- ADX: сильный тренд ломает сетку ---
    adx_cfg = cfg.get("adx", {})
    if adx_cfg.get("enabled") and "adx" in df.columns and np.isfinite(row["adx"]):
        a = float(row["adx"])
        if a > float(adx_cfg.get("trend_threshold", 30)):
            view.pause_grid = True
            view.reasons.append(f"ADX {a:.0f} - strong trend, pausing entries")
            if {"plus_di", "minus_di"} <= set(df.columns):
                if row["plus_di"] > row["minus_di"]:
                    view.allow_short = False
                else:
                    view.allow_long = False

    # --- Bollinger: сетка внутри канала ---
    if cfg.get("bollinger", {}).get("enabled") and {"bb_upper", "bb_lower"} <= set(df.columns):
        up, lo = row["bb_upper"], row["bb_lower"]
        if np.isfinite(up) and np.isfinite(lo):
            if view.price > up:
                view.allow_long = False
                view.reasons.append("price above BB - upside breakout")
            elif view.price < lo:
                view.allow_short = False
                view.reasons.append("price below BB - downside breakout")

    return view
