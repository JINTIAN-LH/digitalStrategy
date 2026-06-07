"""
端到端验证脚本 — 行业ETF轮动5项务实验收标准
年化≥8% | 夏普≥0.3 | 回撤≤20% | 月胜率≥55% | 样本外≥样本内50%

用法:
    python run_validation.py                    # 全部策略
    python run_validation.py --strategy momentum  # 单策略
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    BACKTEST, STRATEGY, STRATEGY_ENHANCE,
    MEAN_REVERSION, TREND_FOLLOWING, SECTOR_ROTATION, FUNDAMENTAL_ROTATION,
    MARKET_ADAPTIVE, MULTI_FACTOR, LONG_SHORT,
)
from data.fetcher import ETFFetcher
from strategy.momentum_rotation import MomentumRotation
from strategy.mean_reversion import MeanReversion
from strategy.trend_following import TrendFollowing
from strategy.sector_rotation import SectorRotation
from strategy.fundamental_rotation import FundamentalRotation
from strategy.market_adaptive import MarketAdaptive
from strategy.multi_factor import MultiFactor
from strategy.long_short import LongShort
from backtest.engine import BacktestEngine
from strategy.eliminator import StrategyEliminator
from utils.metrics import (
    calculate_metrics, split_out_of_sample,
    validate_strategy, print_validation_report,
)


def run_validation(name, strategy_instance, price_data, split_date):
    """对单个策略运行完整验证"""
    engine = BacktestEngine(strategy_instance, BACKTEST)
    results = engine.run(price_data, verbose=False)
    if not results:
        return None

    values = results["portfolio_values"]
    trades = results["trades"]

    # 切分样本内/样本外
    in_sample, out_sample = split_out_of_sample(values, split_date)

    if len(in_sample) == 0 or len(out_sample) == 0:
        print(f"  [WARN] {name}: 样本内或样本外数据不足")
        return None

    # 分别计算指标
    is_metrics = calculate_metrics(in_sample, trades, BACKTEST)
    oos_metrics = calculate_metrics(out_sample, trades, BACKTEST)

    # 5项验收
    all_passed, criteria = validate_strategy(is_metrics, oos_metrics)

    return {
        "name": name,
        "values": values,
        "in_sample": in_sample,
        "out_sample": out_sample,
        "is_metrics": is_metrics,
        "oos_metrics": oos_metrics,
        "all_passed": all_passed,
        "criteria": criteria,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="行业ETF轮动 5项务实验收标准验证")
    parser.add_argument("--strategy", type=str, default="all",
                        choices=["all", "momentum", "mean_rev", "trend", "sector",
                                 "fundamental", "adaptive", "multifactor", "longshort"])
    args = parser.parse_args()

    print("=" * 60)
    print("  行业ETF轮动 5项务实验收标准")
    print("  年化≥8% | 夏普≥0.3 | 回撤≤20% | 月胜率≥55% | OOS≥IS×50%")
    print("=" * 60)

    # 数据
    print("\n[1/3] 获取数据...")
    fetcher = ETFFetcher()
    price_data = fetcher.get_all_etf_history(
        BACKTEST["start_date"], BACKTEST["end_date"], apply_filters=True
    )
    if not price_data:
        print("[ERROR] 无数据")
        return

    # 样本外切分点: 最近2年
    split_date = "20240601"
    print(f"  样本外切分日期: {split_date} (近2年)")
    print(f"  ETF数量: {len(price_data)}")

    # 策略
    all_strategies = {
        "动量轮动": MomentumRotation(STRATEGY, STRATEGY_ENHANCE),
        "均值回归": MeanReversion(MEAN_REVERSION),
        "趋势跟踪": TrendFollowing(TREND_FOLLOWING),
        "行业轮动+资金流": SectorRotation(SECTOR_ROTATION),
        "景气轮动": FundamentalRotation(FUNDAMENTAL_ROTATION),
        "市场自适应": MarketAdaptive(MARKET_ADAPTIVE),
        "多因子打分": MultiFactor(MULTI_FACTOR),
        "多空轮动": LongShort(LONG_SHORT),
    }

    if args.strategy != "all":
        key_map = {
            "momentum": "动量轮动",
            "mean_rev": "均值回归",
            "trend": "趋势跟踪",
            "sector": "行业轮动+资金流",
            "fundamental": "景气轮动",
            "adaptive": "市场自适应",
            "multifactor": "多因子打分",
            "longshort": "多空轮动",
        }
        target = key_map[args.strategy]
        all_strategies = {target: all_strategies[target]}

    # 运行验证
    print("\n[2/3] 运行验证...")
    eliminator = StrategyEliminator()
    validation_results = {}

    for name, strategy in all_strategies.items():
        print(f"\n  [{name}] 回测中...")
        result = run_validation(name, strategy, price_data, split_date)
        if result:
            validation_results[name] = result
            eliminator.record_monthly_returns(name, result["values"])

    # 打印结果
    print("\n\n[3/3] 验证报告")
    for name, result in validation_results.items():
        print_validation_report(name, result["all_passed"], result["criteria"])

        # 打印详细指标对比
        print(f"\n  --- 样本内 vs 样本外 ---")
        key_metrics = ["总收益率", "年化收益率", "最大回撤", "夏普比率", "盈亏比", "交易胜率"]
        header = f"  {'指标':14s}  {'样本内':>16s}  {'样本外':>16s}"
        print(header)
        print("  " + "-" * 48)
        for mk in key_metrics:
            is_val = result["is_metrics"].get(mk, "-")
            oos_val = result["oos_metrics"].get(mk, "-")
            print(f"  {mk:12s}  {str(is_val):>16s}  {str(oos_val):>16s}")

    # 策略淘汰检查
    print(f"\n{'='*60}")
    print("  策略淘汰检查 (近2月连续回撤>8%)")
    print(f"{'='*60}")
    elim_results = eliminator.run_elimination_check()
    for name, (eliminated, reason) in elim_results.items():
        if eliminated:
            print(f"  [淘汰] {name}: {reason}")
        else:
            print(f"  [存活] {name}")

    print("\nDone.")


if __name__ == "__main__":
    main()
