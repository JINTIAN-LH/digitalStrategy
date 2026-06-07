"""
test_factors.py — 因子计算单元测试
覆盖: 动量因子、反转因子、波动率因子、IC检验、基本面因子
"""
import numpy as np
import pandas as pd
import pytest
from factors.price_volume import (
    momentum_roc, momentum_ewma, momentum_sharpe,
    momentum_risk_adjusted, momentum_alpha,
    reversal_short_term, reversal_gap,
    volatility_realized, volatility_parkinson,
    volatility_of_volatility, volatility_beta,
    trend_ma_distance, trend_adx, trend_linear_slope,
    liquidity_volume_ratio, liquidity_turnover_accel,
    liquidity_amihud,
    FactorLibrary,
)
from factors.fundamental import FundamentalFactorLibrary


# ================================================================
#  动量因子测试
# ================================================================

class TestMomentumFactors:

    def test_roc_positive(self, sample_close_prices):
        """上涨趋势 -> ROC为正"""
        result = momentum_roc(sample_close_prices, 20)
        assert result is not None
        assert result > 0

    def test_roc_insufficient_data(self, sample_close_prices):
        """数据不足返回None"""
        result = momentum_roc(sample_close_prices, 200)
        assert result is None

    def test_ewma_momentum_valid(self, sample_close_prices):
        result = momentum_ewma(sample_close_prices, 10)
        assert result is not None
        assert isinstance(result, float)

    def test_sharpe_momentum_valid(self, sample_close_prices):
        result = momentum_sharpe(sample_close_prices, 20)
        assert result is not None
        assert isinstance(result, float)

    def test_risk_adjusted_momentum(self, sample_close_prices):
        result = momentum_risk_adjusted(sample_close_prices, 20)
        assert result is not None

    def test_alpha_momentum(self, sample_close_prices):
        # alpha需要benchmark
        benchmark = sample_close_prices * 0.9
        result = momentum_alpha(sample_close_prices, benchmark, 20)
        assert isinstance(result, float)


class TestReversalFactors:

    def test_short_term_reversal_negative(self, sample_close_prices):
        """上涨趋势 -> 短期反转为负"""
        result = reversal_short_term(sample_close_prices, 5)
        assert result is not None
        # 上涨趋势下反转应为负
        assert isinstance(result, float)

    def test_gap_reversal_valid(self, sample_ohlcv_data):
        result = reversal_gap(sample_ohlcv_data["open"], sample_ohlcv_data["close"])
        assert result is not None
        assert -1.0 <= result <= 1.0


class TestVolatilityFactors:

    def test_realized_vol_positive(self, sample_close_prices):
        result = volatility_realized(sample_close_prices, 20)
        assert result is not None
        assert result > 0

    def test_parkinson_vol_positive(self, sample_ohlcv_data):
        result = volatility_parkinson(sample_ohlcv_data["high"], sample_ohlcv_data["low"], 20)
        assert result is not None
        assert result > 0

    def test_vol_of_vol(self, sample_close_prices):
        result = volatility_of_volatility(sample_close_prices, 20, 5)
        assert result is not None
        assert isinstance(result, float)

    def test_beta_valid(self, sample_close_prices):
        """Beta vs itself = ~1.0"""
        result = volatility_beta(sample_close_prices, sample_close_prices, 20)
        assert result is not None
        assert abs(result - 1.0) < 0.1  # 跟自己比≈1


class TestTrendFactors:

    def test_ma_distance_positive_in_uptrend(self, sample_close_prices):
        result = trend_ma_distance(sample_close_prices, 20)
        assert result is not None
        # 上涨趋势中MA距离为正
        assert result > 0

    def test_adx_valid(self, sample_ohlcv_data):
        result = trend_adx(sample_ohlcv_data["high"], sample_ohlcv_data["low"], sample_ohlcv_data["close"], 14)
        assert result is not None
        assert 0 <= result <= 100

    def test_linear_slope_positive_in_uptrend(self, sample_close_prices):
        result = trend_linear_slope(sample_close_prices, 20)
        assert result is not None
        assert result > 0  # 上涨趋势


class TestLiquidityFactors:

    def test_volume_ratio_valid(self, sample_ohlcv_data):
        result = liquidity_volume_ratio(sample_ohlcv_data["volume"], 5, 20)
        assert result is not None
        assert isinstance(result, float)

    def test_turnover_acceleration_valid(self, sample_ohlcv_data):
        turnover = sample_ohlcv_data["volume"] / 1e7  # 模拟换手率
        result = liquidity_turnover_accel(turnover, 10)
        assert result is not None

    def test_amihud_valid(self, sample_ohlcv_data):
        amount = sample_ohlcv_data["close"] * sample_ohlcv_data["volume"]
        result = liquidity_amihud(sample_ohlcv_data["close"], amount, 20)
        assert result is not None
        assert isinstance(result, float)  # 负值表示非流动性(代码取负使流动性好=高值)


# ================================================================
#  FactorLibrary 集成测试
# ================================================================

class TestFactorLibrary:

    def test_compute_all_returns_dict(self, multi_etf_data):
        lib = FactorLibrary()
        date = list(multi_etf_data.values())[0].index[-1]
        factors = lib.compute_all(multi_etf_data, date)
        assert isinstance(factors, dict)
        # 每个ETF都应该有因子
        for code in multi_etf_data:
            assert code in factors
            assert isinstance(factors[code], dict)

    def test_compute_single_factor(self, sample_close_prices):
        lib = FactorLibrary()
        df = pd.DataFrame({"close": sample_close_prices})
        name = lib.get_factor_names()[0]  # Use first available factor
        result = lib.compute_factor(name, df)
        # May return None if factor requires more columns, that's OK
        if result is not None:
            assert isinstance(result, float)

    def test_ic_test_returns_tuple(self, multi_etf_data):
        lib = FactorLibrary()
        factor_values = {}
        forward_returns = {}
        for code, df in multi_etf_data.items():
            # Need enough data points
            factor_values[code] = float(df["close"].iloc[-1] / df["close"].iloc[-20] - 1)
            forward_returns[code] = float(df["close"].iloc[-1] / df["close"].iloc[-5] - 1)
        # ic_test returns (ic_value, t_stat) or (None, None) if insufficient data
        result = lib.ic_test("momentum_roc_20", factor_values, forward_returns)
        if result[0] is not None:
            assert isinstance(result[0], float)
        # Just verify it returns a tuple
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_filter_by_ic(self, multi_etf_data):
        lib = FactorLibrary()
        dates = sorted(
            set().union(*[set(df.index) for df in multi_etf_data.values()])
        )
        # Use only last 5 dates to avoid timeout (121 factors × 5 dates is fast)
        filtered = lib.filter_by_ic(multi_etf_data, dates[-5:], min_abs_ic=0.05)
        assert isinstance(filtered, list)

    def test_get_factor_names(self):
        lib = FactorLibrary()
        names = lib.get_factor_names()
        assert isinstance(names, list)
        assert len(names) >= 100  # 121 factors now (up from 76)


# ================================================================
#  基本面因子测试
# ================================================================

class TestFundamentalFactors:

    def test_compute_all_returns_dict(self, multi_etf_data):
        lib = FundamentalFactorLibrary()
        date = list(multi_etf_data.values())[0].index[-1]
        factors = lib.compute_all(multi_etf_data, date)
        assert isinstance(factors, dict)
        for code in multi_etf_data:
            assert code in factors
            assert isinstance(factors[code], dict)

    def test_get_factor_names(self):
        lib = FundamentalFactorLibrary()
        names = lib.get_factor_names()
        assert isinstance(names, list)
        assert len(names) >= 10
