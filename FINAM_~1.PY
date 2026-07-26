"""
Тонкий REST-клиент Finam Trade API v1 (https://api.finam.ru).

Аутентификация: POST /v1/sessions {"secret": ...} -> JWT,
который дальше кладём в заголовок Authorization (без "Bearer").

Реализовано ровно то, что нужно боту:
  сессии, счёт, свечи, стакан, последняя котировка, заявки, параметры инструмента.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

log = logging.getLogger("finam.api")

TIMEFRAME_SECONDS = {
    "TIME_FRAME_M1": 60,
    "TIME_FRAME_M5": 300,
    "TIME_FRAME_M15": 900,
    "TIME_FRAME_M30": 1800,
    "TIME_FRAME_H1": 3600,
    "TIME_FRAME_H2": 7200,
    "TIME_FRAME_H4": 14400,
    "TIME_FRAME_H8": 28800,
    "TIME_FRAME_D": 86400,
}

# Максимальная глубина истории по ТФ (из документации)
TIMEFRAME_MAX_DAYS = {
    "TIME_FRAME_M1": 7,
    "TIME_FRAME_M5": 30,
    "TIME_FRAME_M15": 30,
    "TIME_FRAME_M30": 30,
    "TIME_FRAME_H1": 30,
    "TIME_FRAME_H2": 30,
    "TIME_FRAME_H4": 30,
    "TIME_FRAME_H8": 30,
    "TIME_FRAME_D": 365,
}


class FinamAPIError(RuntimeError):
    def __init__(self, status: int, body: str, url: str = ""):
        super().__init__(f"HTTP {status} {url}: {body[:400]}")
        self.status = status
        self.body = body


class RateLimiter:
    """Скользящее окно: не больше N запросов в минуту."""

    def __init__(self, per_minute: int):
        self.per_minute = max(1, per_minute)
        self._calls: deque = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                while self._calls and now - self._calls[0] > 60.0:
                    self._calls.popleft()
                if len(self._calls) < self.per_minute:
                    self._calls.append(now)
                    return
                sleep_for = 60.0 - (now - self._calls[0]) + 0.01
            time.sleep(max(0.01, sleep_for))


def _dec(x) -> Optional[float]:
    """Finam отдаёт числа как {"value": "123.45"} либо строкой/числом."""
    if x is None:
        return None
    if isinstance(x, dict):
        x = x.get("value")
    if x is None or x == "":
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


@dataclass
class Quote:
    symbol: str
    last: Optional[float]
    bid: Optional[float]
    ask: Optional[float]
    ts: datetime


class FinamClient:
    def __init__(self, cfg: dict):
        api = cfg["api"]
        self.base = api.get("base_url", "https://api.finam.ru").rstrip("/")
        self.secret = os.environ.get(api.get("secret_env", "FINAM_API_SECRET"), "").strip()
        self.account_id = os.environ.get(api.get("account_id_env", "FINAM_ACCOUNT_ID"), "").strip()
        self.source_app_id = api.get("source_app_id", "finam-grid-bot")
        self.jwt_refresh_sec = int(api.get("jwt_refresh_sec", 600))

        if not self.secret:
            raise RuntimeError(
                f"Environment variable {api.get('secret_env', 'FINAM_API_SECRET')} is not set "
                "with the Finam API secret"
            )

        self.limiter = RateLimiter(int(api.get("requests_per_minute", 180)))
        self.session = requests.Session()
        self._jwt: Optional[str] = None
        self._jwt_ts: float = 0.0
        self._lock = threading.Lock()

    # ---------------- низкий уровень ----------------
    def _token(self) -> str:
        with self._lock:
            if self._jwt and (time.monotonic() - self._jwt_ts) < self.jwt_refresh_sec:
                return self._jwt
            self.limiter.acquire()
            r = self.session.post(
                f"{self.base}/v1/sessions",
                json={"secret": self.secret, "source_app_id": self.source_app_id},
                timeout=15,
            )
            if r.status_code != 200:
                raise FinamAPIError(r.status_code, r.text, "/v1/sessions")
            data = r.json()
            token = data.get("token") or data.get("jwt") or data.get("access_token")
            if not token:
                raise FinamAPIError(200, f"no token in response: {data}", "/v1/sessions")
            self._jwt, self._jwt_ts = token, time.monotonic()
            log.info("JWT obtained / refreshed")
            return self._jwt

    def _request(self, method: str, path: str, *, params=None, json=None, retries: int = 3) -> dict:
        url = f"{self.base}{path}"
        last_err: Optional[Exception] = None
        for attempt in range(retries):
            self.limiter.acquire()
            try:
                r = self.session.request(
                    method,
                    url,
                    params=params,
                    json=json,
                    headers={"Authorization": self._token()},
                    timeout=20,
                )
            except requests.RequestException as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
                continue

            if r.status_code == 200:
                return r.json() if r.text else {}
            if r.status_code == 401:                # токен протух — обновить и повторить
                with self._lock:
                    self._jwt = None
                last_err = FinamAPIError(401, r.text, path)
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = FinamAPIError(r.status_code, r.text, path)
                time.sleep(2.0 * (attempt + 1))
                continue
            raise FinamAPIError(r.status_code, r.text, path)   # 400/404 - не ретраим
        raise last_err if last_err else FinamAPIError(0, "unknown", path)

    # ---------------- сессия / счёт ----------------
    def session_details(self) -> dict:
        self.limiter.acquire()
        r = self.session.post(
            f"{self.base}/v1/sessions/details", json={"token": self._token()}, timeout=15
        )
        if r.status_code != 200:
            raise FinamAPIError(r.status_code, r.text, "/v1/sessions/details")
        return r.json()

    def resolve_account_id(self) -> str:
        if self.account_id:
            return self.account_id
        details = self.session_details()
        accounts = details.get("account_ids") or details.get("accounts") or []
        if not accounts:
            raise RuntimeError("No accounts available in the token")
        first = accounts[0]
        self.account_id = first if isinstance(first, str) else first.get("account_id")
        log.info("Account resolved automatically: %s", self.account_id)
        return self.account_id

    def get_account(self) -> dict:
        return self._request("GET", f"/v1/accounts/{self.resolve_account_id()}")

    def equity(self) -> Optional[float]:
        acc = self.get_account()
        return _dec(acc.get("equity")) or _dec(acc.get("portfolio_value"))

    def net_position(self, symbol: str) -> float:
        """Нетто-позиция в контрактах (+ лонг, - шорт)."""
        acc = self.get_account()
        for p in acc.get("positions", []) or []:
            if p.get("symbol") == symbol:
                return _dec(p.get("quantity")) or 0.0
        return 0.0

    def average_price(self, symbol: str) -> Optional[float]:
        acc = self.get_account()
        for p in acc.get("positions", []) or []:
            if p.get("symbol") == symbol:
                return _dec(p.get("average_price"))
        return None

    # ---------------- рыночные данные ----------------
    def asset_params(self, symbol: str) -> dict:
        return self._request(
            "GET", f"/v1/assets/{symbol}/params", params={"account_id": self.resolve_account_id()}
        )

    def get_asset(self, symbol: str) -> dict:
        return self._request(
            "GET", f"/v1/assets/{symbol}", params={"account_id": self.resolve_account_id()}
        )

    def clock(self) -> datetime:
        data = self._request("GET", "/v1/assets/clock")
        ts = data.get("timestamp") or data.get("time")
        return _parse_ts(ts) or datetime.now(timezone.utc)

    def bars(self, symbol: str, timeframe: str, start: datetime, end: datetime) -> pd.DataFrame:
        data = self._request(
            "GET",
            f"/v1/instruments/{symbol}/bars",
            params={
                "timeframe": timeframe,
                "interval.start_time": _iso(start),
                "interval.end_time": _iso(end),
            },
        )
        rows = []
        for b in data.get("bars", []) or []:
            ts = _parse_ts(b.get("timestamp") or b.get("time"))
            rows.append(
                {
                    "time": ts,
                    "open": _dec(b.get("open")),
                    "high": _dec(b.get("high")),
                    "low": _dec(b.get("low")),
                    "close": _dec(b.get("close")),
                    "volume": _dec(b.get("volume")) or 0.0,
                }
            )
        if not rows:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df = pd.DataFrame(rows).dropna(subset=["time", "close"])
        return df.set_index("time").sort_index()

    def history(self, symbol: str, timeframe: str, days: int) -> pd.DataFrame:
        """История с учётом лимита глубины по ТФ, чанками по 7 дней."""
        max_days = TIMEFRAME_MAX_DAYS.get(timeframe, 30)
        days = min(days, max_days)
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=days)
        chunks: List[pd.DataFrame] = []
        cur = start
        while cur < end:
            nxt = min(cur + timedelta(days=7), end)
            try:
                chunks.append(self.bars(symbol, timeframe, cur, nxt))
            except FinamAPIError as e:
                log.warning("History chunk %s..%s failed: %s", cur, nxt, e)
            cur = nxt
        if not chunks:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df = pd.concat(chunks)
        return df[~df.index.duplicated(keep="last")].sort_index()

    def last_quote(self, symbol: str) -> Quote:
        data = self._request("GET", f"/v1/instruments/{symbol}/quotes/latest")
        q = data.get("quote", data) or {}
        return Quote(
            symbol=symbol,
            last=_dec(q.get("last")),
            bid=_dec(q.get("bid")),
            ask=_dec(q.get("ask")),
            ts=_parse_ts(q.get("timestamp")) or datetime.now(timezone.utc),
        )

    def orderbook(self, symbol: str) -> dict:
        return self._request("GET", f"/v1/instruments/{symbol}/orderbook")

    # ---------------- заявки ----------------
    def place_order(
        self,
        symbol: str,
        side: str,               # SIDE_BUY | SIDE_SELL
        quantity: float,
        order_type: str = "ORDER_TYPE_LIMIT",
        limit_price: Optional[float] = None,
        stop_price: Optional[float] = None,
        stop_condition: Optional[str] = None,
        time_in_force: str = "TIME_IN_FORCE_DAY",
        client_order_id: Optional[str] = None,
        comment: str = "",
    ) -> dict:
        body: Dict[str, Any] = {
            "symbol": symbol,
            "quantity": {"value": str(quantity)},
            "side": side,
            "type": order_type,
            "time_in_force": time_in_force,
        }
        if limit_price is not None:
            body["limit_price"] = {"value": f"{limit_price}"}
        if stop_price is not None:
            body["stop_price"] = {"value": f"{stop_price}"}
        if stop_condition:
            body["stop_condition"] = stop_condition
        if client_order_id:
            body["client_order_id"] = client_order_id[:40]
        if comment:
            body["comment"] = comment[:100]
        return self._request(
            "POST", f"/v1/accounts/{self.resolve_account_id()}/orders", json=body
        )

    def cancel_order(self, order_id: str) -> dict:
        return self._request(
            "DELETE", f"/v1/accounts/{self.resolve_account_id()}/orders/{order_id}"
        )

    def get_orders(self) -> List[dict]:
        data = self._request("GET", f"/v1/accounts/{self.resolve_account_id()}/orders")
        return data.get("orders", []) or []

    def get_order(self, order_id: str) -> dict:
        return self._request(
            "GET", f"/v1/accounts/{self.resolve_account_id()}/orders/{order_id}"
        )

    def trades(self, limit: int = 100, since: Optional[datetime] = None) -> List[dict]:
        params: Dict[str, Any] = {"limit": limit}
        if since:
            params["interval.start_time"] = _iso(since)
            params["interval.end_time"] = _iso(datetime.now(timezone.utc))
        data = self._request(
            "GET", f"/v1/accounts/{self.resolve_account_id()}/trades", params=params
        )
        return data.get("trades", []) or []


# --------------------------------------------------------------------------
def _iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_ts(value) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    try:
        return pd.Timestamp(value).tz_convert("UTC").to_pydatetime()
    except (TypeError, ValueError):
        try:
            return pd.Timestamp(value).tz_localize("UTC").to_pydatetime()
        except Exception:
            return None
