#!/usr/bin/env python3
"""
Загрузка длинной истории с MOEX ISS (публичный API, без токена).

Trade API Финама отдаёт максимум 30 дней по M5/H1 — этого мало,
чтобы делать выводы о характере рынка. ISS отдаёт годы.

    python fetch_moex.py --ticker USDRUBF --interval 60 --years 3
    python fetch_moex.py --ticker USDRUBF --interval 1 --months 6 --resample 5min
    python diagnose.py --csv USDRUBF_60.csv
    python optimize.py --csv USDRUBF_60.csv

ISS отдаёт интервалы 1, 10, 60 минут и 24 (день). Пятиминутки получаются
ресемплом из минуток (--resample 5min).
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta

import pandas as pd
import requests

ISS = "https://iss.moex.com/iss"
# Вечные фьючерсы и квартальники живут на рынке forts движка futures
URL = ISS + "/engines/futures/markets/forts/securities/{sec}/candles.json"

VALID = {1: "минутки", 10: "10 минут", 60: "час", 24: "день", 7: "неделя", 31: "месяц"}


def fetch(sec: str, interval: int, start_date: date, end_date: date) -> pd.DataFrame:
    rows, start, page = [], 0, 0
    session = requests.Session()
    while True:
        r = session.get(
            URL.format(sec=sec),
            params={"from": start_date.isoformat(), "till": end_date.isoformat(),
                    "interval": interval, "start": start},
            timeout=30,
        )
        if r.status_code == 404:
            raise SystemExit(f"Инструмент {sec} на forts не найден. "
                             f"Проверь тикер: https://iss.moex.com/iss/securities.json?q={sec}")
        r.raise_for_status()
        block = r.json().get("candles", {})
        cols, data = block.get("columns", []), block.get("data", [])
        if not data:
            break
        rows.extend(data)
        start += len(data)
        page += 1
        if page % 10 == 0:
            print(f"  ...{start} свечей", flush=True)
        if len(data) < 500:
            break
        time.sleep(0.15)          # вежливость к ISS
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=cols)
    df["time"] = pd.to_datetime(df["begin"])
    out = df[["time", "open", "high", "low", "close", "volume"]].copy()
    return out.set_index("time").sort_index()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="USDRUBF")
    ap.add_argument("--interval", type=int, default=60, choices=sorted(VALID))
    ap.add_argument("--years", type=float)
    ap.add_argument("--months", type=float)
    ap.add_argument("--resample", help="например 5min — пересобрать из более мелкого интервала")
    ap.add_argument("--out")
    args = ap.parse_args()

    days = int((args.years or 0) * 365 + (args.months or 0) * 30) or 365
    end = date.today()
    start = end - timedelta(days=days)
    print(f"MOEX ISS: {args.ticker}, интервал {VALID[args.interval]}, "
          f"{start} .. {end}")

    # ISS отдаёт минутки кусками — тянем по кварталам, иначе обрежет
    frames, cur = [], start
    while cur < end:
        nxt = min(cur + timedelta(days=90 if args.interval <= 10 else 365), end)
        part = fetch(args.ticker, args.interval, cur, nxt)
        if not part.empty:
            frames.append(part)
        cur = nxt
    if not frames:
        print("Данных нет. Возможно, инструмент молодой или тикер другой.")
        return 1

    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()

    if args.resample:
        df = df.resample(args.resample).agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        ).dropna(subset=["close"])
        print(f"Ресемпл в {args.resample}")

    name = args.out or f"{args.ticker}_{args.resample or args.interval}.csv"
    df.to_csv(name, index_label="time")
    print(f"\nСохранено: {name}")
    print(f"  свечей : {len(df)}")
    print(f"  период : {df.index[0]} .. {df.index[-1]}")
    print(f"\nДальше: python diagnose.py --csv {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
