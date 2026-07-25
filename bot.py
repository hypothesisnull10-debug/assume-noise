#!/usr/bin/env python3
"""
Finam Grid Bot — сеточный робот на USDRUBF с индикаторным фильтром.

Запуск:
    export FINAM_API_SECRET=...        # обязателен
    export FINAM_ACCOUNT_ID=...        # опционально, иначе берётся первый из токена

    python bot.py                      # PAPER: считает и логирует, заявок не шлёт
    python bot.py --config config.optimized.yaml
    python bot.py --live --i-understand-the-risk    # РЕАЛЬНЫЕ заявки

Остановка — Ctrl+C: бот снимает свои заявки и (по настройке) закрывает позицию.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import time
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

import indicators as ind
from backtest import run_backtest
from finam_api import TIMEFRAME_SECONDS, FinamAPIError, FinamClient
from grid import GridLevel, GridPlan, RiskBreach, RiskManager, build_grid, needs_recenter
from trend import TrendSignal, chandelier_stop, compute_trend_features, evaluate_trend

log = logging.getLogger("bot")


# --------------------------------------------------------------------------
class OrderRouter:
    """Единая точка отправки заявок. В paper-режиме только пишет в лог."""

    def __init__(self, client: FinamClient, symbol: str, live: bool):
        self.client = client
        self.symbol = symbol
        self.live = live
        self._paper_seq = 0

    def place_limit(self, side: str, qty: int, price: float, tag: str) -> Optional[str]:
        api_side = "SIDE_BUY" if side == "buy" else "SIDE_SELL"
        if not self.live:
            self._paper_seq += 1
            oid = f"PAPER-{self._paper_seq}"
            log.info("[PAPER] LIMIT %s %d @ %.2f (%s) -> %s", api_side, qty, price, tag, oid)
            return oid
        try:
            resp = self.client.place_order(
                symbol=self.symbol,
                side=api_side,
                quantity=qty,
                order_type="ORDER_TYPE_LIMIT",
                limit_price=price,
                time_in_force="TIME_IN_FORCE_DAY",
                client_order_id=tag,
                comment="grid-bot",
            )
            oid = resp.get("order_id") or (resp.get("order") or {}).get("order_id")
            log.info("LIMIT %s %d @ %.2f (%s) -> order_id=%s", api_side, qty, price, tag, oid)
            return oid
        except FinamAPIError as e:
            log.error("Не удалось выставить %s %d @ %.2f: %s", api_side, qty, price, e)
            return None

    def place_market(self, side: str, qty: int, tag: str) -> Optional[str]:
        api_side = "SIDE_BUY" if side == "buy" else "SIDE_SELL"
        if not self.live:
            log.info("[PAPER] MARKET %s %d (%s)", api_side, qty, tag)
            return "PAPER-MKT"
        try:
            resp = self.client.place_order(
                symbol=self.symbol,
                side=api_side,
                quantity=qty,
                order_type="ORDER_TYPE_MARKET",
                time_in_force="TIME_IN_FORCE_IOC",
                client_order_id=tag,
                comment="grid-bot-flatten",
            )
            return resp.get("order_id")
        except FinamAPIError as e:
            log.error("MARKET %s %d не прошла: %s", api_side, qty, e)
            return None

    def place_stop(self, side: str, qty: int, stop_price: float, tag: str) -> Optional[str]:
        """Защитный стоп. LAST_DOWN для стопа под лонгом, LAST_UP — над шортом."""
        api_side = "SIDE_BUY" if side == "buy" else "SIDE_SELL"
        cond = "STOP_CONDITION_LAST_DOWN" if side == "sell" else "STOP_CONDITION_LAST_UP"
        if not self.live:
            self._paper_seq += 1
            log.info("[PAPER] STOP %s %d @ %.4f (%s)", api_side, qty, stop_price, tag)
            return f"PAPER-STOP-{self._paper_seq}"
        try:
            resp = self.client.place_order(
                symbol=self.symbol, side=api_side, quantity=qty,
                order_type="ORDER_TYPE_STOP", stop_price=stop_price, stop_condition=cond,
                time_in_force="TIME_IN_FORCE_GOOD_TILL_CANCEL",
                client_order_id=tag, comment="trend-stop",
            )
            oid = resp.get("order_id") or (resp.get("order") or {}).get("order_id")
            log.info("STOP %s %d @ %.4f -> %s", api_side, qty, stop_price, oid)
            return oid
        except FinamAPIError as e:
            log.error("СТОП НЕ ВЫСТАВЛЕН (%s %d @ %.4f): %s — позиция без защиты!",
                      api_side, qty, stop_price, e)
            return None

    def cancel(self, order_id: str) -> None:
        if not self.live or str(order_id).startswith("PAPER"):
            log.info("[PAPER] cancel %s", order_id)
            return
        try:
            self.client.cancel_order(order_id)
            log.info("cancel %s", order_id)
        except FinamAPIError as e:
            log.warning("Отмена %s не удалась: %s", order_id, e)


# --------------------------------------------------------------------------
class GridBot:
    def __init__(self, cfg: dict, live: bool):
        self.cfg = cfg
        self.symbol = cfg["instrument"]["symbol"]
        self.tf = cfg["instrument"]["timeframe"]
        self.trend_tf = cfg["instrument"].get("trend_timeframe")
        self.client = FinamClient(cfg)
        self.live = live
        self.router = OrderRouter(self.client, self.symbol, live)
        self.risk = RiskManager(cfg)
        self.plan: Optional[GridPlan] = None
        self.active: Dict[str, GridLevel] = {}      # order_id -> уровень (вход)
        self.tp_orders: Dict[str, GridLevel] = {}   # order_id -> уровень (тейк)
        self.price_step = float(cfg["instrument"].get("price_step", 1.0))
        self.running = True
        self.state_file = cfg["engine"].get("state_file", "state.json")

    # ---------- подготовка ----------
    def preflight(self) -> None:
        acc_id = self.client.resolve_account_id()
        log.info("Счёт: %s", acc_id)

        try:
            asset = self.client.get_asset(self.symbol)
            log.info("Инструмент: %s (%s)", asset.get("name", self.symbol), self.symbol)
        except FinamAPIError as e:
            raise SystemExit(
                f"Инструмент {self.symbol} недоступен: {e}\n"
                "Проверь символ в формате ticker@mic (напр. USDRUBF@RTSX) через GET /v1/assets"
            )

        try:
            p = self.client.asset_params(self.symbol)
            if not p.get("tradeable", True):
                log.warning("Инструмент помечен как недоступный для торговли на этом счёте")
            step = p.get("price_step") or p.get("min_step")
            if step:
                val = float(step["value"] if isinstance(step, dict) else step)
                if val > 0:
                    self.price_step = val
                    log.info("Шаг цены из API: %s", val)
        except FinamAPIError as e:
            log.warning("Параметры инструмента не получены (%s), беру значения из конфига", e)

        eq = None
        try:
            eq = self.client.equity()
        except FinamAPIError:
            pass
        log.info("Эквити: %s", f"{eq:.2f}" if eq else "н/д")
        self.risk.update_equity(eq)

        pos = self.client.net_position(self.symbol)
        if pos:
            log.warning("На старте уже есть позиция %+.0f контрактов — учитываю её в лимитах", pos)

        mode = "LIVE (реальные заявки)" if self.live else "PAPER (заявки не отправляются)"
        log.info("Режим: %s", mode)

    # ---------- данные ----------
    def fetch_frames(self):
        need = ind.warmup_bars(self.cfg["indicators"]) + 50
        sec = TIMEFRAME_SECONDS.get(self.tf, 300)
        days = max(2, int(need * sec / 86400) + 2)
        df = self.client.history(self.symbol, self.tf, days)
        if len(df) < 30:
            return None, None
        work = ind.compute_all(df, self.cfg["indicators"])

        trend = None
        if self.trend_tf:
            try:
                tdf = self.client.history(self.symbol, self.trend_tf, 30)
                if len(tdf) > 30:
                    trend = ind.compute_all(tdf, self.cfg["indicators"])
            except FinamAPIError as e:
                log.debug("Старший ТФ не загружен: %s", e)
        return work, trend

    # ---------- работа с заявками ----------
    def cancel_all_entries(self) -> None:
        for oid in list(self.active.keys()):
            self.router.cancel(oid)
            self.active.pop(oid, None)

    def place_plan(self, plan: GridPlan, net_pos: float) -> None:
        max_orders = int(self.cfg["risk"].get("max_open_orders", 30))
        placed = 0
        for lvl in plan.levels:
            if len(self.active) + len(self.tp_orders) >= max_orders:
                log.warning("Достигнут лимит открытых заявок (%d)", max_orders)
                break
            if not self.risk.can_add(net_pos, lvl.qty, lvl.side):
                continue
            oid = self.router.place_limit(lvl.side, lvl.qty, lvl.price, lvl.client_id)
            if oid:
                lvl.entry_order_id = oid
                self.active[oid] = lvl
                placed += 1
        log.info("Сетка выставлена: %d заявок\n%s", placed, plan.describe())

    def reconcile(self) -> None:
        """Смотрим, какие наши заявки исполнились, и вешаем на них TP."""
        if not self.live:
            return
        try:
            open_orders = {o.get("order_id") for o in self.client.get_orders()}
        except FinamAPIError as e:
            log.warning("Не удалось получить список заявок: %s", e)
            return

        for oid in list(self.active.keys()):
            if oid in open_orders:
                continue
            lvl = self.active.pop(oid)
            try:
                info = self.client.get_order(oid)
            except FinamAPIError:
                continue
            status = (info.get("status") or "").upper()
            if "FILL" not in status and "EXECUT" not in status:
                log.info("Заявка %s ушла со статусом %s — TP не ставим", oid, status)
                continue
            lvl.filled = True
            tp_side = "sell" if lvl.side == "buy" else "buy"
            tp_id = self.router.place_limit(tp_side, lvl.qty, lvl.tp_price, "tp_" + lvl.client_id)
            if tp_id:
                lvl.tp_order_id = tp_id
                self.tp_orders[tp_id] = lvl
            log.info("Уровень %s исполнен @ %.2f, TP @ %.2f", lvl.client_id, lvl.price, lvl.tp_price)

        for oid in list(self.tp_orders.keys()):
            if oid not in open_orders:
                lvl = self.tp_orders.pop(oid)
                log.info("TP %s закрыт (уровень %s)", oid, lvl.client_id)

    def flatten(self) -> None:
        pos = 0.0
        try:
            pos = self.client.net_position(self.symbol)
        except FinamAPIError as e:
            log.error("Позицию не получить: %s", e)
        if not pos:
            return
        side = "sell" if pos > 0 else "buy"
        log.warning("Закрываю позицию %+.0f рыночной заявкой", pos)
        self.router.place_market(side, int(abs(pos)), "flatten")

    def shutdown(self, reason: str = "") -> None:
        log.warning("Остановка: %s", reason or "по команде")
        for oid in list(self.active) + list(self.tp_orders):
            self.router.cancel(oid)
        self.active.clear()
        self.tp_orders.clear()
        if self.cfg["risk"].get("flatten_on_stop", True) and self.risk.halted:
            self.flatten()
        self.save_state()

    def save_state(self) -> None:
        try:
            with open(self.state_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "symbol": self.symbol,
                        "live": self.live,
                        "risk": asdict(self.risk.state),
                        "active_orders": list(self.active),
                        "tp_orders": list(self.tp_orders),
                        "plan_center": self.plan.center if self.plan else None,
                        "plan_step": self.plan.step if self.plan else None,
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
        except OSError as e:
            log.warning("Состояние не сохранено: %s", e)

    # ---------- главный цикл ----------
    def run(self) -> int:
        self.preflight()
        poll = int(self.cfg["engine"].get("poll_interval_sec", 5))
        last_bar_ts = None

        while self.running:
            try:
                if not self.risk.market_open():
                    log.debug("Вне торговой сессии, жду")
                    time.sleep(30)
                    continue

                self.reconcile()

                try:
                    self.risk.update_equity(self.client.equity())
                    net = self.client.net_position(self.symbol)
                    self.risk.check_position(net)
                except FinamAPIError as e:
                    log.warning("Не удалось обновить состояние счёта: %s", e)
                    net = 0.0

                work, trend = self.fetch_frames()
                if work is None:
                    time.sleep(poll)
                    continue

                bar_ts = work.index[-1]
                view = ind.evaluate(work, self.cfg["indicators"], trend)

                if bar_ts != last_bar_ts:
                    log.info("[%s] %s", bar_ts, view.describe())
                    last_bar_ts = bar_ts

                if self.risk.near_session_close():
                    if self.active:
                        log.info("Скоро клиринг — снимаю невыставленные уровни")
                        self.cancel_all_entries()
                    time.sleep(poll)
                    continue

                if view.pause_grid:
                    if self.active:
                        log.info("Пауза набора (%s) — снимаю входные заявки, TP оставляю",
                                 "; ".join(view.reasons))
                        self.cancel_all_entries()
                    time.sleep(poll)
                    continue

                if needs_recenter(self.plan, view.price, view.atr, self.cfg["grid"]):
                    if self.active:
                        log.info("Цена ушла от центра — пересобираю сетку")
                        self.cancel_all_entries()
                    self.plan = build_grid(view, self.cfg["grid"], self.price_step)
                    if self.plan.levels:
                        self.place_plan(self.plan, net)
                    else:
                        log.info("Индикаторы запретили обе стороны — сетка пустая")

                self.save_state()
                time.sleep(poll)

            except RiskBreach as e:
                log.error("RISK: %s", e)
                self.shutdown(str(e))
                return 2
            except KeyboardInterrupt:
                self.shutdown("Ctrl+C")
                return 0
            except FinamAPIError as e:
                log.error("Ошибка API: %s", e)
                time.sleep(10)
            except Exception:
                log.exception("Непредвиденная ошибка — пауза 15 с")
                time.sleep(15)

        self.shutdown()
        return 0


# --------------------------------------------------------------------------
class TrendBot:
    """Пробой канала + ATR-трейлинг. Переиспользует клиент, индикаторы и риск-менеджер."""

    def __init__(self, cfg: dict, live: bool):
        self.cfg = cfg
        self.tcfg = cfg["trend"]
        self.symbol = cfg["instrument"]["symbol"]
        self.tf = cfg["instrument"]["timeframe"]
        self.client = FinamClient(cfg)
        self.live = live
        self.router = OrderRouter(self.client, self.symbol, live)
        self.risk = RiskManager(cfg)
        self.price_step = float(cfg["instrument"].get("price_step", 0.001))
        self.pt_value = float(cfg["instrument"].get("price_step_cost", 1.0)) / self.price_step
        self.running = True
        self.state_file = cfg["engine"].get("state_file", "state_trend.json")
        self.stop_order_id: Optional[str] = None
        self.pos_dir = 0
        self.pos_qty = 0
        self.pos_entry = 0.0
        self.pos_stop = 0.0
        self.extreme = 0.0
        self.last_bar = None

    def preflight(self) -> None:
        log.info("Счёт: %s", self.client.resolve_account_id())
        try:
            asset = self.client.get_asset(self.symbol)
            log.info("Инструмент: %s (%s)", asset.get("name", self.symbol), self.symbol)
        except FinamAPIError as e:
            raise SystemExit(f"Инструмент {self.symbol} недоступен: {e}")
        try:
            p = self.client.asset_params(self.symbol)
            step = p.get("price_step") or p.get("min_step")
            if step:
                v = float(step["value"] if isinstance(step, dict) else step)
                if v > 0:
                    self.price_step = v
                    self.pt_value = float(self.cfg["instrument"]["price_step_cost"]) / v
                    log.info("Шаг цены из API: %s (пункт = %.0f руб)", v, self.pt_value)
        except FinamAPIError as e:
            log.warning("Параметры инструмента не получены: %s", e)

        eq = None
        try:
            eq = self.client.equity()
        except FinamAPIError:
            pass
        log.info("Эквити: %s", f"{eq:.2f}" if eq else "н/д")
        self.risk.update_equity(eq)

        pos = self.client.net_position(self.symbol)
        if pos:
            self.pos_dir = 1 if pos > 0 else -1
            self.pos_qty = int(abs(pos))
            self.pos_entry = self.client.average_price(self.symbol) or 0.0
            self.extreme = self.pos_entry
            log.warning("На старте позиция %+.0f по %.4f — подхватываю и ставлю трейлинг",
                        pos, self.pos_entry)
        log.info("Режим: %s | риск на сделку %s руб",
                 "LIVE" if self.live else "PAPER", self.tcfg["risk_per_trade_rub"])

    def closed_bars(self) -> Optional[pd.DataFrame]:
        """История без последнего, ещё формирующегося бара."""
        need = max(ind.warmup_bars(self.cfg["indicators"]),
                   int(self.tcfg["channel_period"])) + 60
        sec = TIMEFRAME_SECONDS.get(self.tf, 3600)
        days = max(3, int(need * sec / 86400) + 3)
        df = self.client.history(self.symbol, self.tf, days)
        if df.empty:
            return None
        # последний бар считается закрытым, только если его интервал уже прошёл
        last_open = df.index[-1].to_pydatetime()
        if (datetime.now(timezone.utc) - last_open).total_seconds() < sec:
            df = df.iloc[:-1]
        return df if len(df) > 30 else None

    def sync_stop(self) -> None:
        """Переставить защитный стоп, только если он двигается в нашу пользу."""
        if not self.pos_dir:
            return
        side = "sell" if self.pos_dir > 0 else "buy"
        if self.stop_order_id:
            self.router.cancel(self.stop_order_id)
        self.stop_order_id = self.router.place_stop(
            side, self.pos_qty, round(self.pos_stop / self.price_step) * self.price_step,
            f"trail_{int(time.time())}")

    def enter(self, sig: TrendSignal, atr: float) -> None:
        side = "buy" if sig.direction > 0 else "sell"
        log.info("ВХОД %s %d контрактов, стоп %.4f (риск %.0f руб)",
                 side.upper(), sig.qty, sig.stop,
                 abs(sig.price - sig.stop) * self.pt_value * sig.qty)
        if self.router.place_market(side, sig.qty, f"entry_{int(time.time())}"):
            self.pos_dir, self.pos_qty = sig.direction, sig.qty
            self.pos_entry = sig.price
            self.pos_stop = sig.stop
            self.extreme = sig.price
            self.sync_stop()

    def exit_position(self, why: str) -> None:
        if not self.pos_dir:
            return
        log.info("ВЫХОД (%s): %+d контрактов", why, self.pos_dir * self.pos_qty)
        if self.stop_order_id:
            self.router.cancel(self.stop_order_id)
            self.stop_order_id = None
        self.router.place_market("sell" if self.pos_dir > 0 else "buy", self.pos_qty, "exit")
        self.pos_dir, self.pos_qty, self.pos_entry, self.pos_stop = 0, 0, 0.0, 0.0

    def save_state(self) -> None:
        try:
            with open(self.state_file, "w", encoding="utf-8") as f:
                json.dump({"ts": datetime.now(timezone.utc).isoformat(),
                           "symbol": self.symbol, "live": self.live,
                           "pos_dir": self.pos_dir, "pos_qty": self.pos_qty,
                           "pos_entry": self.pos_entry, "pos_stop": self.pos_stop,
                           "stop_order_id": self.stop_order_id,
                           "risk": asdict(self.risk.state)}, f, ensure_ascii=False, indent=2)
        except OSError as e:
            log.warning("Состояние не сохранено: %s", e)

    def shutdown(self, reason: str = "") -> None:
        log.warning("Остановка: %s", reason or "по команде")
        if self.risk.halted and self.cfg["risk"].get("flatten_on_stop", True):
            self.exit_position("kill switch")
        elif self.pos_dir:
            log.warning("Позиция %+d остаётся открытой, защитный стоп %s на бирже",
                        self.pos_dir * self.pos_qty,
                        "выставлен" if self.stop_order_id else "НЕ ВЫСТАВЛЕН")
        self.save_state()

    def run(self) -> int:
        self.preflight()
        poll = max(10, int(self.cfg["engine"].get("poll_interval_sec", 5)))
        while self.running:
            try:
                if not self.risk.market_open():
                    time.sleep(60)
                    continue

                try:
                    self.risk.update_equity(self.client.equity())
                    live_pos = self.client.net_position(self.symbol)
                    self.risk.check_position(live_pos)
                except FinamAPIError as e:
                    log.warning("Состояние счёта не обновлено: %s", e)
                    live_pos = self.pos_dir * self.pos_qty

                # стоп мог сработать на бирже — сверяемся с реальной позицией
                if self.pos_dir and live_pos == 0:
                    log.info("Позиция закрыта на бирже (сработал стоп)")
                    self.pos_dir, self.pos_qty, self.stop_order_id = 0, 0, None

                df = self.closed_bars()
                if df is None:
                    time.sleep(poll)
                    continue
                data = compute_trend_features(df, self.cfg, self.tcfg)
                bar_ts = data.index[-1]
                new_bar = bar_ts != self.last_bar
                atr = float(data["atr"].iloc[-1])

                if self.pos_dir and new_bar and np.isfinite(atr):
                    px = float(data["close"].iloc[-1])
                    self.extreme = (max(self.extreme, float(data["high"].iloc[-1]))
                                    if self.pos_dir > 0
                                    else min(self.extreme, float(data["low"].iloc[-1])))
                    new_stop = chandelier_stop(self.pos_dir, self.extreme, atr,
                                               float(self.tcfg["trail_atr"]))
                    better = (new_stop > self.pos_stop if self.pos_dir > 0
                              else new_stop < self.pos_stop)
                    if better:
                        log.info("Трейлинг: %.4f -> %.4f (цена %.4f)",
                                 self.pos_stop, new_stop, px)
                        self.pos_stop = new_stop
                        self.sync_stop()

                if new_bar:
                    sig = evaluate_trend(data, self.cfg, self.tcfg, self.pt_value,
                                         int(self.cfg["risk"]["max_position_contracts"]))
                    log.info("[%s] %s", bar_ts, sig.describe())
                    self.last_bar = bar_ts

                    if sig.direction and sig.qty and not self.risk.near_session_close():
                        if self.pos_dir == 0:
                            self.enter(sig, atr)
                        elif self.pos_dir != sig.direction and self.tcfg.get("allow_reverse", True):
                            log.info("Встречный сигнал — переворот")
                            self.exit_position("reverse")
                            self.enter(sig, atr)

                self.save_state()
                time.sleep(poll)

            except RiskBreach as e:
                log.error("RISK: %s", e)
                self.shutdown(str(e))
                return 2
            except KeyboardInterrupt:
                self.shutdown("Ctrl+C")
                return 0
            except FinamAPIError as e:
                log.error("Ошибка API: %s", e)
                time.sleep(15)
            except Exception:
                log.exception("Непредвиденная ошибка — пауза 20 с")
                time.sleep(20)

        self.shutdown()
        return 0


# --------------------------------------------------------------------------
def setup_logging(cfg: dict) -> None:
    level = getattr(logging, cfg["engine"].get("log_level", "INFO").upper(), logging.INFO)
    fmt = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    logfile = cfg["engine"].get("log_file")
    if logfile:
        handlers.append(logging.FileHandler(logfile, encoding="utf-8"))
    logging.basicConfig(level=level, format=fmt, handlers=handlers)


def main() -> int:
    ap = argparse.ArgumentParser(description="Finam Grid Bot — USDRUBF")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--live", action="store_true", help="отправлять реальные заявки")
    ap.add_argument("--i-understand-the-risk", action="store_true",
                    help="обязателен вместе с --live")
    ap.add_argument("--selftest", action="store_true",
                    help="прогнать бэктест на синтетике и выйти")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    setup_logging(cfg)

    if args.selftest:
        if cfg.get("strategy", "grid") == "trend":
            from trend import run_trend_backtest, synthetic_trending
            from backtest import synthetic_bars
            print("тренд на трендовом ряде :", run_trend_backtest(synthetic_trending(3000), cfg).summary())
            print("тренд на блуждании      :", run_trend_backtest(synthetic_bars(3000, 78.0, 42), cfg).summary())
        else:
            from backtest import synthetic_bars
            print(run_backtest(synthetic_bars(3000), cfg).summary())
        return 0

    if args.live and not args.i_understand_the_risk:
        print("Флаг --live требует также --i-understand-the-risk.\n"
              "Реальные заявки на срочном рынке могут привести к потере средств, "
              "превышающей депозит. Сначала прогони paper-режим.")
        return 1
    live = bool(args.live)
    if live and not cfg.get("mode", {}).get("live", False):
        print("В config.yaml стоит mode.live: false. Поставь true, если действительно "
              "хочешь торговать реальными заявками.")
        return 1
    if live:
        log.warning("=" * 60)
        log.warning("LIVE-РЕЖИМ: бот будет отправлять реальные заявки на счёт")
        log.warning("Лимиты: позиция %s, дневной убыток %s руб, просадка %s руб",
                    cfg["risk"]["max_position_contracts"],
                    cfg["risk"]["max_daily_loss_rub"],
                    cfg["risk"]["max_drawdown_rub"])
        log.warning("=" * 60)

    strategy = cfg.get("strategy", "grid")
    log.info("Стратегия: %s", strategy)
    bot = TrendBot(cfg, live) if strategy == "trend" else GridBot(cfg, live)

    def _sig(signum, frame):
        bot.running = False
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    return bot.run()


if __name__ == "__main__":
    sys.exit(main())
