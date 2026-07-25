"""
Бар-бэктест сеточной стратегии.

Модель исполнения (консервативная):
  * лимит на покупку исполняется, если low бара <= цена уровня;
  * лимит на продажу - если high бара >= цены уровня;
  * TP считается достижимым внутри того же бара только если бар его прошёл;
    при одновременном касании входа и TP в одном баре сделка НЕ закрывается
    (не знаем порядок тиков) - переносим на следующий бар;
  * решения принимаются по индикаторам ПРЕДЫДУЩЕГО бара (без заглядывания вперёд);
  * комиссия и проскальзывание вычитаются на каждой ноге.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import indicators as ind
from grid import GridPlan, build_grid, needs_recenter, round_to_step


@dataclass
class OpenLot:
    side: str          # buy | sell
    entry: float
    qty: int
    tp: float
    opened_i: int


@dataclass
class BacktestResult:
    net_pnl: float = 0.0
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    commission: float = 0.0
    trades: int = 0
    wins: int = 0
    max_drawdown: float = 0.0
    max_position: int = 0
    equity: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    stops_hit: int = 0
    recenters: int = 0
    journal: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def profit_factor(self) -> float:
        return self.gross_profit / self.gross_loss if self.gross_loss > 0 else (
            float("inf") if self.gross_profit > 0 else 0.0
        )

    @property
    def win_rate(self) -> float:
        return self.wins / self.trades if self.trades else 0.0

    @property
    def calmar(self) -> float:
        """Доход на единицу просадки. Главная метрика отбора сетки."""
        if self.max_drawdown <= 0:
            return self.net_pnl if self.net_pnl > 0 else 0.0
        return self.net_pnl / self.max_drawdown

    def summary(self) -> str:
        return (
            f"PnL {self.net_pnl:>10.0f} | PF {self.profit_factor:>5.2f} | "
            f"DD {self.max_drawdown:>9.0f} | Calmar {self.calmar:>6.2f} | "
            f"сделок {self.trades:>4d} | win {self.win_rate*100:>5.1f}% | "
            f"макс.поз {self.max_position:>3d} | стопов {self.stops_hit}"
        )

    def as_dict(self) -> dict:
        return {
            "net_pnl": round(self.net_pnl, 2),
            "profit_factor": round(self.profit_factor, 3),
            "max_drawdown": round(self.max_drawdown, 2),
            "calmar": round(self.calmar, 3),
            "trades": self.trades,
            "win_rate": round(self.win_rate, 3),
            "max_position": self.max_position,
            "stops_hit": self.stops_hit,
        }


def run_backtest(df: pd.DataFrame, cfg: dict, grid_override: Optional[dict] = None) -> BacktestResult:
    """
    df  - сырые свечи (open/high/low/close/volume), DatetimeIndex.
    cfg - весь конфиг.
    grid_override - словарь, перекрывающий секцию grid (для оптимизатора).
    """
    grid_cfg = dict(cfg["grid"])
    if grid_override:
        grid_cfg.update(grid_override)

    opt = cfg.get("optimize", {})
    comm = float(opt.get("commission_per_contract", 2.0))
    slip_pts = float(opt.get("slippage_points", 1.0))

    instr = cfg["instrument"]
    price_step = float(instr.get("price_step", 1.0))
    step_cost = float(instr.get("price_step_cost", 1.0))
    pt_value = step_cost / price_step if price_step else 1.0   # руб на 1 пункт цены

    risk_cfg = cfg["risk"]
    max_pos = int(risk_cfg.get("max_position_contracts", 10))
    sl_mult = float(risk_cfg.get("stop_loss_atr_mult", 3.0))

    data = ind.compute_all(df, cfg["indicators"])
    warm = min(ind.warmup_bars(cfg["indicators"]), max(10, len(data) // 4))

    res = BacktestResult()
    lots: List[OpenLot] = []
    plan: Optional[GridPlan] = None
    realized = 0.0
    peak = 0.0
    equity_pts: List[float] = []
    idx: List[pd.Timestamp] = []

    cols = data.columns
    for i in range(warm, len(data)):
        bar = data.iloc[i]
        prev = data.iloc[i - 1]
        high, low, close = float(bar["high"]), float(bar["low"]), float(bar["close"])
        atr_prev = float(prev.get("atr", np.nan))
        if not np.isfinite(atr_prev) or atr_prev <= 0:
            continue

        # ---- 1. взгляд на рынок по ПРЕДЫДУЩЕМУ бару ----
        # evaluate использует только последнюю строку -> передаём срез из 1 бара (O(1))
        view = ind.evaluate(data.iloc[i - 1 : i], cfg["indicators"])

        # ---- 2. пересборка сетки ----
        if needs_recenter(plan, float(prev["close"]), atr_prev, grid_cfg):
            plan = build_grid(view, grid_cfg, price_step)
            res.recenters += 1

        net = sum(l.qty if l.side == "buy" else -l.qty for l in lots)

        # ---- 3. закрытие по TP (сначала, как более консервативно) ----
        still: List[OpenLot] = []
        for lot in lots:
            hit = (lot.side == "buy" and high >= lot.tp) or (lot.side == "sell" and low <= lot.tp)
            if hit and lot.opened_i < i:          # не закрываем в баре открытия
                pnl_pts = (lot.tp - lot.entry) if lot.side == "buy" else (lot.entry - lot.tp)
                pnl = pnl_pts * pt_value * lot.qty - 2 * comm * lot.qty - slip_pts * pt_value * lot.qty
                realized += pnl
                res.trades += 1
                res.commission += 2 * comm * lot.qty
                if pnl > 0:
                    res.gross_profit += pnl
                    res.wins += 1
                else:
                    res.gross_loss += abs(pnl)
            else:
                still.append(lot)
        lots = still

        # ---- 4. аварийный стоп по всей позиции ----
        net = sum(l.qty if l.side == "buy" else -l.qty for l in lots)
        if lots and net:
            total_qty = sum(l.qty for l in lots)
            avg = sum(l.entry * l.qty for l in lots) / total_qty
            sl = avg - sl_mult * atr_prev if net > 0 else avg + sl_mult * atr_prev
            breached = (net > 0 and low <= sl) or (net < 0 and high >= sl)
            if breached:
                for lot in lots:
                    pnl_pts = (sl - lot.entry) if lot.side == "buy" else (lot.entry - sl)
                    pnl = pnl_pts * pt_value * lot.qty - 2 * comm * lot.qty - slip_pts * pt_value * lot.qty
                    realized += pnl
                    res.trades += 1
                    res.commission += 2 * comm * lot.qty
                    if pnl > 0:
                        res.gross_profit += pnl
                        res.wins += 1
                    else:
                        res.gross_loss += abs(pnl)
                lots = []
                res.stops_hit += 1
                plan = None
                continue

        # ---- 5. исполнение лимитов сетки ----
        if plan is not None:
            occupied = {round(l.entry, 6) for l in lots}
            net = sum(l.qty if l.side == "buy" else -l.qty for l in lots)
            for lvl in plan.levels:
                if round(lvl.price, 6) in occupied:
                    continue
                filled = (lvl.side == "buy" and low <= lvl.price) or (
                    lvl.side == "sell" and high >= lvl.price
                )
                if not filled:
                    continue
                delta = lvl.qty if lvl.side == "buy" else -lvl.qty
                if abs(net + delta) > max_pos:
                    continue
                lots.append(
                    OpenLot(side=lvl.side, entry=lvl.price, qty=lvl.qty,
                            tp=lvl.tp_price, opened_i=i)
                )
                occupied.add(round(lvl.price, 6))
                net += delta
                res.max_position = max(res.max_position, abs(int(net)))

        # ---- 6. эквити ----
        unreal = sum(
            ((close - l.entry) if l.side == "buy" else (l.entry - close)) * pt_value * l.qty
            for l in lots
        )
        eq = realized + unreal
        peak = max(peak, eq)
        res.max_drawdown = max(res.max_drawdown, peak - eq)
        equity_pts.append(eq)
        idx.append(data.index[i])

    # закрываем остатки по последней цене
    if lots:
        last = float(data["close"].iloc[-1])
        for lot in lots:
            pnl_pts = (last - lot.entry) if lot.side == "buy" else (lot.entry - last)
            pnl = pnl_pts * pt_value * lot.qty - 2 * comm * lot.qty
            realized += pnl
            res.trades += 1
            if pnl > 0:
                res.gross_profit += pnl
                res.wins += 1
            else:
                res.gross_loss += abs(pnl)

    res.net_pnl = realized
    res.equity = pd.Series(equity_pts, index=pd.DatetimeIndex(idx)) if idx else pd.Series(dtype=float)
    return res


# --------------------------------------------------------------------------
def synthetic_bars(n: int = 3000, start_price: float = 80.0, seed: int = 7) -> pd.DataFrame:
    """Синтетические M5-свечи для проверки кода без доступа к API."""
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, 0.0015, n) + 0.00002 * np.sin(np.arange(n) / 120.0)
    close = start_price * np.exp(np.cumsum(ret))
    spread = np.abs(rng.normal(0, 0.0012, n)) * close
    high = close + spread
    low = close - spread
    open_ = np.r_[close[0], close[:-1]]
    idx = pd.date_range("2026-06-01", periods=n, freq="5min", tz="UTC")
    return pd.DataFrame(
        {"open": open_, "high": np.maximum(high, np.maximum(open_, close)),
         "low": np.minimum(low, np.minimum(open_, close)),
         "close": close, "volume": rng.integers(10, 500, n)},
        index=idx,
    )
