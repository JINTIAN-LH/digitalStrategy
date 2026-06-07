"""Regression tests for backtest engine trading mechanics."""
import pandas as pd

from backtest.engine import BacktestEngine
from risk.manager import RiskDecision


class DummyStrategy:
    params = {}


def _one_price_data(price=10.0):
    date = pd.Timestamp("2024-01-02")
    return date, {
        "510001": pd.DataFrame({"close": [price]}, index=[date])
    }


def _engine():
    return BacktestEngine(DummyStrategy(), {
        "initial_capital": 10000,
        "commission_rate": 0.0,
        "slippage_rate": 0.0,
        "min_lot_size": 100,
    })


def test_rebalance_flips_long_position_to_short():
    date, price_data = _one_price_data()
    engine = _engine()
    engine.cash = 5000
    engine.positions["510001"] = 500
    engine.entry_prices["510001"] = 10.0
    engine.risk_manager.entry_prices["510001"] = 10.0

    engine._rebalance(
        price_data,
        date,
        {"510001": -0.20},
        RiskDecision(max_total_position_pct=1.0, max_single_position_pct=1.0),
    )

    assert engine.positions["510001"] < 0
    assert [t.direction for t in engine.trades] == ["sell", "sell_short"]


def test_rebalance_flips_short_position_to_long():
    date, price_data = _one_price_data()
    engine = _engine()
    engine.cash = 15000
    engine.positions["510001"] = -500
    engine.short_entry_prices["510001"] = 10.0
    engine._short_margin_per_code["510001"] = 2500.0
    engine.short_margin_reserve = 2500.0

    engine._rebalance(
        price_data,
        date,
        {"510001": 0.20},
        RiskDecision(max_total_position_pct=1.0, max_single_position_pct=1.0),
    )

    assert engine.positions["510001"] > 0
    assert [t.direction for t in engine.trades] == ["buy_to_cover", "buy"]
