"""
test_config.py — 配置文件验证
确保所有必需的配置项存在且格式正确
"""
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestETFUniverse:

    def test_all_etfs_have_required_fields(self):
        from config import ETF_UNIVERSE
        required = {"code", "name", "sector", "listed_date", "category"}
        for etf in ETF_UNIVERSE:
            missing = required - set(etf.keys())
            assert not missing, f"{etf.get('code', '?')} missing: {missing}"

    def test_etf_codes_are_unique(self):
        from config import ETF_UNIVERSE
        codes = [e["code"] for e in ETF_UNIVERSE]
        assert len(codes) == len(set(codes)), "ETF codes must be unique"

    def test_etf_codes_are_strings(self):
        from config import ETF_UNIVERSE
        for etf in ETF_UNIVERSE:
            assert isinstance(etf["code"], str)
            assert len(etf["code"]) == 6

    def test_listed_dates_are_valid(self):
        from config import ETF_UNIVERSE
        for etf in ETF_UNIVERSE:
            date_str = etf["listed_date"]
            assert len(date_str) == 8, f"Date format YYYYMMDD: {date_str}"
            year = int(date_str[:4])
            assert 2000 <= year <= 2026


class TestStrategyConfigs:

    def test_strategy_params_have_required_keys(self):
        from config import STRATEGY, STRATEGY_ENHANCE
        assert "lookback_days" in STRATEGY
        assert "top_k" in STRATEGY
        assert "use_dual_momentum" in STRATEGY_ENHANCE

    def test_mean_reversion_params(self):
        from config import MEAN_REVERSION
        assert "rsi_period" in MEAN_REVERSION
        assert MEAN_REVERSION["oversold_threshold"] < MEAN_REVERSION["exit_threshold"]

    def test_trend_following_params(self):
        from config import TREND_FOLLOWING
        assert TREND_FOLLOWING["ma_fast"] < TREND_FOLLOWING["ma_slow"]

    def test_fundamental_rotation_weights(self):
        from config import FUNDAMENTAL_ROTATION
        weights = (
            FUNDAMENTAL_ROTATION["momentum_weight"]
            + FUNDAMENTAL_ROTATION["fundamental_weight"]
            + FUNDAMENTAL_ROTATION["valuation_weight"]
        )
        assert abs(weights - 1.0) < 0.01, "Weights must sum to 1.0"


class TestRiskConfig:

    def test_risk_params_complete(self):
        from config import RISK
        required = [
            "volatility_lookback", "max_single_etf_pct", "max_etfs_held",
            "stop_loss_low_vol", "stop_loss_high_vol",
            "daily_loss_circuit_breaker", "max_drawdown_pct",
        ]
        for key in required:
            assert key in RISK, f"Missing risk param: {key}"

    def test_stop_loss_thresholds_sane(self):
        from config import RISK
        assert RISK["stop_loss_low_vol"] < RISK["stop_loss_high_vol"]
        assert 0 < RISK["max_drawdown_pct"] < 1
        assert 0 < RISK["max_single_etf_pct"] < 0.5


class TestBacktestConfig:

    def test_backtest_params(self):
        from config import BACKTEST
        assert "initial_capital" in BACKTEST
        assert BACKTEST["initial_capital"] > 0
        assert 0 < BACKTEST["commission_rate"] < 0.01
        assert "start_date" in BACKTEST
        assert "end_date" in BACKTEST


class TestETFilters:

    def test_filter_config_sane(self):
        from config import ETF_FILTERS
        assert ETF_FILTERS["min_listed_months"] > 0
        assert ETF_FILTERS["min_daily_turnover_cny"] > 0


class TestNLPConfig:

    def test_nlp_config_complete(self):
        from config import NLP_CONFIG
        assert "engine" in NLP_CONFIG
        assert NLP_CONFIG["engine"] in ("keyword", "deepseek", "openai")
        assert "deepseek_model" in NLP_CONFIG
        assert "use_llm_fallback" in NLP_CONFIG


class TestBrokerConfig:

    def test_broker_config_complete(self):
        from config import BROKER_CONFIG
        assert "broker" in BROKER_CONFIG
        assert BROKER_CONFIG["broker"] in ("paper", "huatai", "eastmoney")
        assert "commission_rate" in BROKER_CONFIG
        assert "slippage_rate" in BROKER_CONFIG


class TestDataConfig:

    def test_data_config(self):
        from config import DATA
        assert "cache_dir" in DATA
        assert DATA["retry_times"] > 0
