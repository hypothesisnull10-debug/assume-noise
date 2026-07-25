"""
Сеточный движок и риск-менеджмент.

Логика сетки (одинаковая в бэктесте и в бою):
  * центр = цена (или EMA fast, если ema.mode == bias);
  * шаг   = max(step_atr_mult * ATR, min_step_points), округлённый к шагу цены;
  * ниже центра ставим BUY-лимиты, выше - SELL-лимиты (mode both);
  * на каждый исполненный уровень сразу вешаем встречный TP-лимит
    на расстоянии take_profit_atr_mult * ATR;
  * индикаторы могут запретить сторону (allow_long/allow_short)
    или поставить набор на паузу (pause_grid) - старые TP при этом живут.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, time as dtime, timezone, timedelta
from typing import List, Optional

from indicators import MarketView

MSK = timezone(timedelta(hours=3))


# --------------------------------------------------------------------------
@dataclass
class GridLevel:
    price: float          # цена входа
    side: str             # "buy" | "sell"
    qty: int
    index: int            # 1 = ближайший к центру
    tp_price: float
    entry_order_id: Optional[str] = None
    tp_order_id: Optional[str] = None
    filled: bool = False
    closed: bool = False

    @property
    def client_id(self) -> str:
        return f"g{self.side[0]}{self.index}_{int(self.price * 100)}"


@dataclass
class GridPlan:
    center: float
    step: float
    atr: float
    levels: List[GridLevel] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def buys(self) -> List[GridLevel]:
        return [l for l in self.levels if l.side == "buy"]

    def sells(self) -> List[GridLevel]:
        return [l for l in self.levels if l.side == "sell"]

    def describe(self) -> str:
        b = sorted((l.price for l in self.buys()), reverse=True)
        s = sorted(l.price for l in self.sells())
        return (
            f"центр {self.center:.2f}, шаг {self.step:.2f}, ATR {self.atr:.2f}\n"
            f"  BUY : {', '.join(f'{p:.2f}' for p in b) or '-'}\n"
            f"  SELL: {', '.join(f'{p:.2f}' for p in s) or '-'}"
        )


# --------------------------------------------------------------------------
def round_to_step(price: float, price_step: float) -> float:
    if price_step <= 0:
        return round(price, 4)
    return round(round(price / price_step) * price_step, 6)


def level_qty(index: int, cfg: dict) -> int:
    base = int(cfg.get("base_qty", 1))
    prog = cfg.get("qty_progression", "flat")
    k = float(cfg.get("qty_progression_k", 1.3))
    if prog == "linear":
        return max(1, int(round(base * (1 + (index - 1) * (k - 1)))))
    if prog == "martingale":
        return max(1, int(round(base * (k ** (index - 1)))))
    return base


def build_grid(view: MarketView, grid_cfg: dict, price_step: float) -> GridPlan:
    """Строит план сетки от центра. Не отправляет заявки."""
    if grid_cfg.get("mode", "atr") == "fixed":
        step = float(grid_cfg.get("step_fixed", 50.0))
    else:
        step = float(grid_cfg.get("step_atr_mult", 0.5)) * view.atr
    step = max(step, float(grid_cfg.get("min_step_points", 5.0)))
    step = round_to_step(step, price_step) or price_step

    tp_dist = max(
        float(grid_cfg.get("take_profit_atr_mult", 0.5)) * view.atr,
        float(grid_cfg.get("min_step_points", 5.0)),
    )
    tp_dist = round_to_step(tp_dist, price_step) or price_step

    n = int(grid_cfg.get("levels_per_side", 5))
    side_mode = grid_cfg.get("side", "both")
    center = round_to_step(view.center, price_step)

    plan = GridPlan(center=center, step=step, atr=view.atr)

    want_long = side_mode in ("both", "long") and view.allow_long and not view.pause_grid
    want_short = side_mode in ("both", "short") and view.allow_short and not view.pause_grid

    for i in range(1, n + 1):
        if want_long:
            p = round_to_step(center - i * step, price_step)
            plan.levels.append(
                GridLevel(price=p, side="buy", qty=level_qty(i, grid_cfg), index=i,
                          tp_price=round_to_step(p + tp_dist, price_step))
            )
        if want_short:
            p = round_to_step(center + i * step, price_step)
            plan.levels.append(
                GridLevel(price=p, side="sell", qty=level_qty(i, grid_cfg), index=i,
                          tp_price=round_to_step(p - tp_dist, price_step))
            )
    return plan


def needs_recenter(plan: Optional[GridPlan], price: float, atr: float, grid_cfg: dict) -> bool:
    if plan is None or not plan.levels:
        return True
    limit = float(grid_cfg.get("recenter_atr_mult", 2.0)) * max(atr, 1e-9)
    return abs(price - plan.center) > limit


# --------------------------------------------------------------------------
#  Риск-менеджмент
# --------------------------------------------------------------------------
class RiskBreach(Exception):
    """Сработал жёсткий лимит - торговлю нужно остановить."""


@dataclass
class RiskState:
    day: str = ""
    day_start_equity: Optional[float] = None
    peak_equity: Optional[float] = None
    halted: bool = False
    halt_reason: str = ""


class RiskManager:
    def __init__(self, cfg: dict):
        self.cfg = cfg["risk"]
        self.state = RiskState()

    # ---- время ----
    @staticmethod
    def _in_window(now_msk: datetime, window) -> bool:
        start = dtime(*map(int, str(window[0]).split(":")))
        end = dtime(*map(int, str(window[1]).split(":")))
        t = now_msk.time()
        return start <= t <= end if start <= end else (t >= start or t <= end)

    def market_open(self, now_utc: Optional[datetime] = None) -> bool:
        now = (now_utc or datetime.now(timezone.utc)).astimezone(MSK)
        if now.weekday() >= 5:
            return False
        maint = self.cfg.get("maintenance")
        if maint and self._in_window(now, maint):
            return False
        return any(self._in_window(now, w) for w in self.cfg.get("sessions", []))

    def near_session_close(self, now_utc: Optional[datetime] = None) -> bool:
        now = (now_utc or datetime.now(timezone.utc)).astimezone(MSK)
        buf = int(self.cfg.get("no_new_orders_before_close_min", 10))
        for w in self.cfg.get("sessions", []):
            end = dtime(*map(int, str(w[1]).split(":")))
            end_dt = now.replace(hour=end.hour, minute=end.minute, second=0, microsecond=0)
            if 0 <= (end_dt - now).total_seconds() <= buf * 60:
                return True
        return False

    # ---- деньги ----
    def update_equity(self, equity: Optional[float], now_utc: Optional[datetime] = None) -> None:
        if equity is None:
            return
        now = (now_utc or datetime.now(timezone.utc)).astimezone(MSK)
        day = now.strftime("%Y-%m-%d")
        if self.state.day != day:
            self.state.day = day
            self.state.day_start_equity = equity
            self.state.peak_equity = equity
        self.state.peak_equity = max(self.state.peak_equity or equity, equity)

        daily_loss = (self.state.day_start_equity or equity) - equity
        drawdown = (self.state.peak_equity or equity) - equity

        if daily_loss > float(self.cfg.get("max_daily_loss_rub", 1e12)):
            self.halt(f"дневной убыток {daily_loss:.0f} руб превысил лимит "
                      f"{self.cfg['max_daily_loss_rub']}")
        if drawdown > float(self.cfg.get("max_drawdown_rub", 1e12)):
            self.halt(f"просадка от пика {drawdown:.0f} руб превысила лимит "
                      f"{self.cfg['max_drawdown_rub']}")

    def check_position(self, net_position: float) -> None:
        cap = float(self.cfg.get("max_position_contracts", 10))
        if abs(net_position) > cap:
            self.halt(f"позиция {net_position:+.0f} превысила лимит {cap:.0f} контрактов")

    def can_add(self, net_position: float, add_qty: int, side: str) -> bool:
        cap = float(self.cfg.get("max_position_contracts", 10))
        delta = add_qty if side == "buy" else -add_qty
        return abs(net_position + delta) <= cap

    def halt(self, reason: str) -> None:
        if not self.state.halted:
            self.state.halted = True
            self.state.halt_reason = reason
        raise RiskBreach(reason)

    @property
    def halted(self) -> bool:
        return self.state.halted

    def stop_loss_price(self, avg_price: float, net_position: float, atr: float) -> Optional[float]:
        if not net_position or not math.isfinite(atr) or atr <= 0:
            return None
        dist = float(self.cfg.get("stop_loss_atr_mult", 3.0)) * atr
        return avg_price - dist if net_position > 0 else avg_price + dist
