"""Проверка индикаторов и движка сетки. Запуск: python -m pytest -q  (или python test_indicators.py)"""
import numpy as np
import pandas as pd

import indicators as ind
from backtest import run_backtest, synthetic_bars
from grid import build_grid, level_qty, needs_recenter, round_to_step, RiskManager, RiskBreach


def _bars(n=300, seed=1):
    return synthetic_bars(n, start_price=80.0, seed=seed)


def test_rsi_bounds_and_extremes():
    df = _bars(500)
    r = ind.rsi(df["close"], 14).dropna()
    assert (r >= 0).all() and (r <= 100).all()
    # монотонный рост -> RSI = 100
    up = pd.Series(np.arange(1, 100, dtype=float))
    assert ind.rsi(up, 14).iloc[-1] == 100.0
    down = pd.Series(np.arange(100, 1, -1, dtype=float))
    assert ind.rsi(down, 14).iloc[-1] == 0.0


def test_atr_positive_and_matches_manual():
    df = _bars(200)
    a = ind.atr(df, 14).dropna()
    assert (a > 0).all()
    # независимая рекурсивная реализация сглаживания Уайлдера
    tr = ind.true_range(df).values
    period, alpha = 14, 1.0 / 14
    manual = [tr[0] if np.isfinite(tr[0]) else 0.0]
    for x in tr[1:]:
        manual.append(manual[-1] + alpha * ((x if np.isfinite(x) else manual[-1]) - manual[-1]))
    assert abs(ind.rma(ind.true_range(df), period).iloc[-1] - manual[-1]) < 1e-9


def test_ema_vs_pandas():
    s = pd.Series(np.random.default_rng(0).normal(80, 1, 300))
    assert np.allclose(
        ind.ema(s, 21).dropna(), s.ewm(span=21, adjust=False).mean().iloc[20:], atol=1e-9
    )


def test_bollinger_ordering():
    df = _bars(300)
    bb = ind.bollinger(df["close"], 20, 2.0).dropna()
    assert (bb["bb_upper"] >= bb["bb_mid"]).all()
    assert (bb["bb_mid"] >= bb["bb_lower"]).all()


def test_adx_range():
    df = _bars(600)
    a = ind.adx(df, 14).dropna()
    assert (a["adx"] >= 0).all() and (a["adx"] <= 100).all()
    # у ярко трендового ряда ADX должен быть высоким
    n = 400
    idx = pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC")
    close = pd.Series(np.linspace(80, 95, n), index=idx)
    trend = pd.DataFrame({"open": close, "high": close + 0.05, "low": close - 0.05,
                          "close": close, "volume": 1}, index=idx)
    assert ind.adx(trend, 14)["adx"].iloc[-1] > 40


def test_macd_hist_identity():
    df = _bars(300)
    m = ind.macd(df["close"]).dropna()
    assert np.allclose(m["macd_hist"], m["macd"] - m["macd_signal"])


def test_no_lookahead_in_compute_all():
    """Значения индикатора на баре i не должны меняться от будущих данных."""
    df = _bars(400)
    cfg = {"ema": {"enabled": True, "fast": 21, "slow": 89}, "rsi": {"enabled": True, "period": 14},
           "atr": {"period": 14}, "adx": {"enabled": True, "period": 14}}
    full = ind.compute_all(df, cfg)
    part = ind.compute_all(df.iloc[:300], cfg)
    for col in ["ema_fast", "rsi", "atr", "adx"]:
        a, b = full[col].iloc[299], part[col].iloc[299]
        assert np.isclose(a, b, rtol=1e-9, atol=1e-9), col


def test_grid_geometry():
    view = ind.MarketView(price=80.0, atr=1.0, center=80.0)
    gcfg = {"mode": "atr", "step_atr_mult": 0.5, "levels_per_side": 4, "side": "both",
            "base_qty": 1, "qty_progression": "flat", "take_profit_atr_mult": 0.5,
            "min_step_points": 0.01}
    plan = build_grid(view, gcfg, price_step=0.01)
    assert len(plan.buys()) == 4 and len(plan.sells()) == 4
    buys = sorted(l.price for l in plan.buys())
    assert np.allclose(np.diff(buys), plan.step)
    assert all(l.price < view.center for l in plan.buys())
    assert all(l.price > view.center for l in plan.sells())
    # TP всегда в сторону прибыли
    assert all(l.tp_price > l.price for l in plan.buys())
    assert all(l.tp_price < l.price for l in plan.sells())


def test_grid_respects_indicator_veto():
    view = ind.MarketView(price=80.0, atr=1.0, center=80.0, allow_long=False)
    gcfg = {"mode": "atr", "step_atr_mult": 0.5, "levels_per_side": 3, "side": "both",
            "base_qty": 1, "take_profit_atr_mult": 0.5, "min_step_points": 0.01}
    plan = build_grid(view, gcfg, 0.01)
    assert not plan.buys() and len(plan.sells()) == 3

    paused = ind.MarketView(price=80.0, atr=1.0, center=80.0, pause_grid=True)
    assert not build_grid(paused, gcfg, 0.01).levels


def test_qty_progression():
    assert [level_qty(i, {"base_qty": 1, "qty_progression": "flat"}) for i in range(1, 4)] == [1, 1, 1]
    lin = [level_qty(i, {"base_qty": 2, "qty_progression": "linear", "qty_progression_k": 2.0})
           for i in range(1, 4)]
    assert lin == [2, 4, 6]
    mart = [level_qty(i, {"base_qty": 1, "qty_progression": "martingale", "qty_progression_k": 2.0})
            for i in range(1, 4)]
    assert mart == [1, 2, 4]


def test_round_to_step():
    assert round_to_step(80.017, 0.01) == 80.02
    assert round_to_step(1234.6, 1.0) == 1235.0


def test_recenter_trigger():
    view = ind.MarketView(price=80.0, atr=1.0, center=80.0)
    gcfg = {"mode": "atr", "step_atr_mult": 0.5, "levels_per_side": 3, "side": "both",
            "base_qty": 1, "take_profit_atr_mult": 0.5, "min_step_points": 0.01,
            "recenter_atr_mult": 2.0}
    plan = build_grid(view, gcfg, 0.01)
    assert not needs_recenter(plan, 81.0, 1.0, gcfg)
    assert needs_recenter(plan, 83.0, 1.0, gcfg)
    assert needs_recenter(None, 80.0, 1.0, gcfg)


def test_risk_limits():
    cfg = {"risk": {"max_position_contracts": 5, "max_daily_loss_rub": 1000,
                    "max_drawdown_rub": 2000, "sessions": [["10:00", "23:50"]],
                    "maintenance": ["05:00", "06:15"]}}
    rm = RiskManager(cfg)
    rm.update_equity(100000)
    assert not rm.halted
    assert rm.can_add(0, 3, "buy")
    assert not rm.can_add(4, 3, "buy")
    try:
        rm.update_equity(98500)   # -1500 за день
        assert False, "должен был сработать kill switch"
    except RiskBreach:
        assert rm.halted


def test_session_windows():
    from datetime import datetime, timezone
    cfg = {"risk": {"sessions": [["10:00", "18:45"], ["19:05", "23:50"]],
                    "maintenance": ["05:00", "06:15"], "no_new_orders_before_close_min": 10}}
    rm = RiskManager(cfg)
    # среда 12:00 MSK = 09:00 UTC
    assert rm.market_open(datetime(2026, 7, 22, 9, 0, tzinfo=timezone.utc))
    # среда 03:00 MSK = 00:00 UTC -> закрыто
    assert not rm.market_open(datetime(2026, 7, 22, 0, 0, tzinfo=timezone.utc))
    # суббота -> закрыто
    assert not rm.market_open(datetime(2026, 7, 25, 9, 0, tzinfo=timezone.utc))
    # 18:40 MSK = 15:40 UTC -> близко к закрытию
    assert rm.near_session_close(datetime(2026, 7, 22, 15, 40, tzinfo=timezone.utc))


def test_backtest_runs_and_is_consistent():
    import yaml
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    df = synthetic_bars(2000, seed=3)
    res = run_backtest(df, cfg)
    assert res.trades > 0
    assert res.max_drawdown >= 0
    assert abs(res.net_pnl - (res.gross_profit - res.gross_loss)) < 1e-6
    assert res.max_position <= cfg["risk"]["max_position_contracts"]


def test_backtest_deterministic():
    import yaml
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    df = synthetic_bars(1200, seed=11)
    a = run_backtest(df, cfg).net_pnl
    b = run_backtest(df, cfg).net_pnl
    assert a == b




# ==========================================================================
#  Трендовая стратегия
# ==========================================================================
def test_donchian_no_lookahead():
    """Канал строится по предыдущим барам — текущий бар в него входить не должен."""
    from trend import donchian
    df = _bars(200)
    dc = donchian(df, 20)
    for i in range(30, 60):
        assert dc["dc_high"].iloc[i] == df["high"].iloc[i - 20 : i].max()
        assert dc["dc_low"].iloc[i] == df["low"].iloc[i - 20 : i].min()


def test_position_size_matches_risk():
    from trend import position_size
    # риск 2000 руб, стоп 0.2 цены, пункт = 1000 руб/1.0 -> 2000/(0.2*1000) = 10
    assert position_size(2000, 0.2, 1000, 50) == 10
    assert position_size(2000, 0.2, 1000, 4) == 4        # упирается в лимит
    assert position_size(2000, 5.0, 1000, 50) == 0       # стоп широкий - не входим
    assert position_size(2000, 0.0, 1000, 50) == 0       # деление на ноль


def test_chandelier_direction():
    from trend import chandelier_stop
    assert chandelier_stop(1, 80.0, 0.5, 3.0) == 78.5    # стоп под лонгом
    assert chandelier_stop(-1, 80.0, 0.5, 3.0) == 81.5   # стоп над шортом


def test_trend_signal_requires_breakout():
    import yaml
    from trend import compute_trend_features, evaluate_trend, synthetic_trending
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    df = synthetic_trending(600)
    data = compute_trend_features(df, cfg, cfg["trend"])
    # внутри канала сигнала быть не может
    for i in range(200, 400):
        row = data.iloc[i]
        if not (np.isfinite(row.get("dc_high", np.nan))):
            continue
        s = evaluate_trend(data.iloc[: i + 1], cfg, cfg["trend"], 1000.0, 10)
        if s.direction == 0:
            continue
        if s.direction > 0:
            assert row["close"] > row["dc_high"], "лонг без пробоя вверх"
        else:
            assert row["close"] < row["dc_low"], "шорт без пробоя вниз"


def test_trend_adx_filter_blocks():
    import yaml
    from trend import compute_trend_features, evaluate_trend, synthetic_trending
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    strict = dict(cfg["trend"]); strict["adx_min"] = 99      # невыполнимый порог
    df = synthetic_trending(800)
    data = compute_trend_features(df, cfg, strict)
    hits = sum(evaluate_trend(data.iloc[: i + 1], cfg, strict, 1000.0, 10).direction != 0
               for i in range(300, 500))
    assert hits == 0, "ADX-фильтр не блокирует входы"


def test_trend_loses_on_random_walk_wins_on_trend():
    """Контроль здравого смысла: стратегия должна зависеть от характера ряда."""
    import yaml
    from trend import run_trend_backtest, synthetic_trending
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    trending = run_trend_backtest(synthetic_trending(3000), cfg)
    rw = run_trend_backtest(synthetic_bars(3000, 78.0, 42), cfg)
    assert trending.trades > 5 and rw.trades > 5
    assert trending.net_pnl > rw.net_pnl, "тренд-логика не отличает тренд от блуждания"


def test_trend_backtest_accounting():
    import yaml
    from trend import run_trend_backtest, synthetic_trending
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    r = run_trend_backtest(synthetic_trending(2000), cfg)
    assert abs(r.net_pnl - (r.gross_profit - r.gross_loss)) < 1e-6
    assert r.max_drawdown >= 0
    assert r.max_position <= cfg["risk"]["max_position_contracts"]




def test_gap_buffer_shrinks_size_not_stop():
    """Буфер на гэп уменьшает объём, но не двигает сам стоп."""
    import yaml
    from trend import compute_trend_features, evaluate_trend, synthetic_trending
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    df = synthetic_trending(1200)
    no_buf = dict(cfg["trend"]); no_buf["gap_buffer_atr"] = 0.0
    with_buf = dict(cfg["trend"]); with_buf["gap_buffer_atr"] = 1.0
    data = compute_trend_features(df, cfg, no_buf)
    found = 0
    for i in range(300, 900):
        a = evaluate_trend(data.iloc[: i + 1], cfg, no_buf, 1000.0, 100)
        b = evaluate_trend(data.iloc[: i + 1], cfg, with_buf, 1000.0, 100)
        if not (a.direction and b.direction):
            continue
        found += 1
        assert abs(a.stop - b.stop) < 1e-9, "буфер не должен двигать стоп"
        assert b.qty <= a.qty, "буфер должен уменьшать объём"
    assert found > 3, "не нашлось сигналов для проверки"


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  ok   {name}")
            except AssertionError as e:
                failed += 1
                print(f"  FAIL {name}: {e}")
            except Exception as e:
                failed += 1
                print(f"  ERR  {name}: {type(e).__name__}: {e}")
    print("\nпровалено:", failed)
    raise SystemExit(1 if failed else 0)
