"""
test_risk_manager.py — CVaR风控管理器单元测试
"""
import numpy as np
import pandas as pd
import pytest
from risk.manager import RiskManager, RiskDecision
from config import RISK


def _make_params(**overrides):
    """Create params dict with defaults filled in"""
    p = dict(RISK)
    p.update(overrides)
    return p


class TestRiskManagerInit:

    def test_default_params(self):
        rm = RiskManager()
        assert rm.params is not None
        assert "max_drawdown_pct" in rm.params
        assert "daily_loss_circuit_breaker" in rm.params
        assert rm.peak_value == 0.0

    def test_custom_params(self):
        p = _make_params(max_drawdown_pct=0.15, max_single_etf_pct=0.20)
        rm = RiskManager(p)
        assert rm.params["max_drawdown_pct"] == 0.15
        assert rm.params["max_single_etf_pct"] == 0.20


class TestMarketVolatility:

    def test_compute_market_volatility_normal(self, multi_etf_data):
        rm = RiskManager()
        date = list(multi_etf_data.values())[0].index[-1]
        vol = rm._compute_market_volatility(multi_etf_data, date)
        assert vol is not None
        assert vol > 0

    def test_compute_market_volatility_empty(self):
        rm = RiskManager()
        vol = rm._compute_market_volatility({}, pd.Timestamp("2024-01-01"))
        assert vol is None

    def test_volatility_percentile_with_data(self):
        rm = RiskManager()
        # Need 20+ values in history
        rm.market_vol_history.extend([0.10 + i * 0.005 for i in range(30)])
        pct = rm._compute_volatility_percentile()
        assert pct is not None
        assert 0 <= pct <= 1


class TestDrawdownProtection:

    def test_drawdown_triggers_protection(self):
        # Disable daily circuit breaker to test drawdown in isolation
        # max_drawdown_pct=0.15 → need >15% drawdown to trigger
        rm = RiskManager(_make_params(daily_loss_circuit_breaker=0.99))
        rm.last_total_value = 20000
        rm.peak_value = 20000
        decision = rm.update_daily(16800, {}, pd.Timestamp("2024-06-01"))  # -16%
        assert decision.allow_new_positions is False
        assert decision.max_total_position_pct == 0.0
        assert rm._drawdown_protection_active is True

    def test_drawdown_recovery_clears_protection(self):
        rm = RiskManager(_make_params(daily_loss_circuit_breaker=0.99))
        rm.last_total_value = 20000
        rm.peak_value = 20000
        rm.update_daily(16800, {}, pd.Timestamp("2024-06-01"))
        assert rm._drawdown_protection_active is True
        rm.last_total_value = 19500
        rm.peak_value = 20000
        rm.update_daily(19500, {}, pd.Timestamp("2024-06-02"))
        assert rm._drawdown_protection_active is False

    def test_drawdown_below_threshold_no_trigger(self):
        rm = RiskManager(_make_params(daily_loss_circuit_breaker=0.99))
        rm.last_total_value = 20000
        rm.peak_value = 20000
        decision = rm.update_daily(18200, {}, pd.Timestamp("2024-06-01"))
        assert decision.allow_new_positions is True


class TestCircuitBreaker:

    def test_daily_loss_triggers_circuit_breaker(self):
        rm = RiskManager()
        rm.last_total_value = 20000
        rm.peak_value = 20000
        decision = rm.update_daily(18800, {}, pd.Timestamp("2024-06-01"))  # -6% > 5% threshold
        assert decision.circuit_breaker_active is True
        assert decision.max_total_position_pct == 0.30

    def test_daily_gain_no_circuit_breaker(self):
        rm = RiskManager()
        rm.last_total_value = 20000
        rm.peak_value = 20000
        decision = rm.update_daily(21000, {}, pd.Timestamp("2024-06-01"))
        assert decision.circuit_breaker_active is False


class TestVolPositionSizing:

    def test_high_vol_reduces_position(self):
        rm = RiskManager()
        # 190 low + 10 high -> current=0.40, percentile=190/200=0.95 > 90th
        rm.market_vol_history.extend([0.08] * 190 + [0.40] * 10)
        decision = rm.update_daily(20000, {}, pd.Timestamp("2024-06-01"))
        assert decision.max_total_position_pct <= 0.55

    def test_low_vol_allows_higher_position(self):
        rm = RiskManager()
        rm.market_vol_history.extend([0.08] * 200)
        decision = rm.update_daily(20000, {}, pd.Timestamp("2024-06-01"))
        assert decision.max_total_position_pct >= 0.50


class TestPreTradeConstraints:

    def test_constrains_total_position(self):
        rm = RiskManager()
        weights = {"A": 0.6, "B": 0.4, "C": 0.3}
        filtered = rm.apply_pre_trade_constraints(weights, 20000, {}, pd.Timestamp("2024-01-01"))
        total = sum(filtered.values())
        # Default max is 0.75 (vol_below_50_pct_max_position)
        assert total <= 0.75 + 0.01

    def test_constrains_single_position(self):
        rm = RiskManager()
        weights = {"A": 0.30, "B": 0.20, "C": 0.10}
        filtered = rm.apply_pre_trade_constraints(weights, 20000, {}, pd.Timestamp("2024-01-01"))
        for w in filtered.values():
            assert w <= 0.18 + 0.01  # max_single_etf_pct

    def test_constrains_max_etfs(self):
        rm = RiskManager()
        weights = {str(i): 0.1 for i in range(10)}  # 10 ETFs each 10%
        filtered = rm.apply_pre_trade_constraints(weights, 20000, {}, pd.Timestamp("2024-01-01"))
        assert len(filtered) <= 5  # max_etfs_held

    def test_constrains_short_position_by_absolute_weight(self):
        rm = RiskManager()
        weights = {"A": -0.30, "B": 0.10}
        filtered = rm.apply_pre_trade_constraints(weights, 20000, {}, pd.Timestamp("2024-01-01"))
        assert filtered["A"] == pytest.approx(-RISK["max_single_etf_pct"])

    def test_constrains_long_short_gross_exposure(self):
        rm = RiskManager()
        weights = {"A": 0.50, "B": -0.50, "C": 0.20}
        filtered = rm.apply_pre_trade_constraints(weights, 20000, {}, pd.Timestamp("2024-01-01"))
        gross = sum(abs(w) for w in filtered.values())
        assert gross <= RISK["vol_below_50_pct_max_position"] + 0.01

    def test_max_etfs_keeps_largest_absolute_weights(self):
        rm = RiskManager()
        weights = {
            "large_short": -0.17,
            "large_long": 0.16,
            "mid_short": -0.15,
            "mid_long": 0.14,
            "small_long": 0.13,
            "tiny_long": 0.01,
        }
        filtered = rm.apply_pre_trade_constraints(weights, 20000, {}, pd.Timestamp("2024-01-01"))
        assert "large_short" in filtered
        assert "tiny_long" not in filtered


class TestStopLoss:

    def test_stop_loss_triggered(self):
        rm = RiskManager()
        triggered, stop_pct = rm.check_position_stop_loss("510001", 1.0, 0.92, 0.20)
        assert triggered is True

    def test_stop_loss_not_triggered(self):
        rm = RiskManager()
        triggered, stop_pct = rm.check_position_stop_loss("510001", 1.0, 0.96, 0.20)
        assert triggered is False

    def test_high_vol_higher_stop_threshold(self):
        rm = RiskManager()
        triggered, stop_pct = rm.check_position_stop_loss("510002", 1.0, 0.92, 0.35)
        assert triggered is False
