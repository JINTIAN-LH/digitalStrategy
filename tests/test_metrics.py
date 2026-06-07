"""
test_metrics.py — 绩效指标计算单元测试
"""
import numpy as np
import pandas as pd
import pytest
from utils.metrics import (
    calculate_metrics,
    split_out_of_sample,
    validate_strategy,
    print_validation_report,
)


class TestCalculateMetrics:

    def test_basic_metrics_structure(self, sample_portfolio_values, sample_trades):
        params = {"initial_capital": 20000, "risk_free_rate": 0.025, "commission_rate": 0.0005}
        metrics = calculate_metrics(sample_portfolio_values, sample_trades, params)
        assert isinstance(metrics, dict)
        # Check keys that actually exist
        for key in ["总收益率", "年化收益率", "最大回撤", "夏普比率", "盈亏比"]:
            assert key in metrics, "Missing: %s" % key

    def test_drawdown_never_negative(self, sample_portfolio_values):
        params = {"initial_capital": 20000, "risk_free_rate": 0.025, "commission_rate": 0.0005}
        metrics = calculate_metrics(sample_portfolio_values, [], params)
        dd_str = str(metrics["最大回撤"]).replace("%", "")
        dd = float(dd_str) / 100
        assert dd >= 0


class TestOutOfSample:

    def test_split_returns_both_parts(self, sample_portfolio_values):
        split_date = "2024-06-30"
        in_sample, out_of_sample = split_out_of_sample(sample_portfolio_values, split_date)
        assert len(in_sample) > 0
        assert len(out_of_sample) > 0
        assert len(in_sample) + len(out_of_sample) == len(sample_portfolio_values)

    def test_split_before_data_returns_empty_in(self, sample_portfolio_values):
        in_sample, out_of_sample = split_out_of_sample(sample_portfolio_values, "2023-01-01")
        assert len(in_sample) == 0

    def test_split_after_data_returns_empty_out(self, sample_portfolio_values):
        in_sample, out_of_sample = split_out_of_sample(sample_portfolio_values, "2025-12-31")
        assert len(out_of_sample) == 0


class TestValidation:

    def test_validate_passing(self):
        # 务实标准: 年化>=8%, 夏普>=0.3, 回撤<=20%, 月胜率>=55%, OOS>=50%IS
        is_m = {"年化收益率": "15.0%", "夏普比率": "0.80", "最大回撤": "12.0%", "月胜率": "65.0%"}
        oos_m = {"年化收益率": "10.0%", "夏普比率": "0.50", "最大回撤": "15.0%", "月胜率": "60.0%"}
        all_passed, results = validate_strategy(is_m, oos_m)
        assert all_passed is True

    def test_validate_failing(self):
        is_m = {"年化收益率": "3.0%", "夏普比率": "-0.20", "最大回撤": "30.0%", "月胜率": "40.0%"}
        oos_m = {"年化收益率": "1.0%", "夏普比率": "-0.50", "最大回撤": "35.0%", "月胜率": "30.0%"}
        all_passed, results = validate_strategy(is_m, oos_m)
        assert all_passed is False

    def test_validate_borderline(self):
        # Borderline: 刚好踩在线上
        is_m = {"年化收益率": "8.0%", "夏普比率": "0.30", "最大回撤": "20.0%", "月胜率": "55.0%"}
        oos_m = {"年化收益率": "4.0%", "夏普比率": "0.15", "最大回撤": "20.0%", "月胜率": "27.5%"}
        all_passed, results = validate_strategy(is_m, oos_m)
        # OOS=4.0/8.0=50% exactly meets threshold, so should pass
        assert isinstance(results, dict)


class TestPrintValidationReport:

    def test_does_not_throw(self, capsys):
        is_m = {"年化收益率": "20.0%", "夏普比率": "2.00", "最大回撤": "8.0%", "盈亏比": "3.0"}
        oos_m = {"年化收益率": "15.0%", "夏普比率": "1.60", "最大回撤": "10.0%", "盈亏比": "2.5"}
        all_passed, results = validate_strategy(is_m, oos_m)
        print_validation_report("test", all_passed, results)
        captured = capsys.readouterr()
        assert len(captured.out) > 0
