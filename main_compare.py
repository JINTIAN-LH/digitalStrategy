"""
多策略对比运行器
运行所有策略并输出对比报告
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
from utils.metrics import calculate_metrics, plot_comparison


def run_strategy(name, strategy_instance, price_data, output_dir):
    """运行单个策略的回测"""
    print(f"\n{'─' * 50}")
    print(f"  [{name}]")
    print(f"{'─' * 50}")

    engine = BacktestEngine(strategy_instance, BACKTEST)
    results = engine.run(price_data)

    if not results:
        print(f"  [ERROR] {name} 回测失败")
        return None

    metrics = calculate_metrics(results["portfolio_values"], results["trades"], BACKTEST)

    # 保存交易记录
    if results["trades"]:
        safe_name = name.replace(" ", "_").replace("+", "")
        trades_df = pd.DataFrame([
            {
                "日期": t.date,
                "代码": t.etf_code,
                "名称": t.etf_name,
                "方向": t.direction,
                "数量": t.shares,
                "价格": f"{t.price:.3f}",
                "金额": f"{t.amount:.2f}",
                "手续费": f"{t.commission:.2f}",
            }
            for t in results["trades"]
        ])
        trades_df.to_csv(
            output_dir / f"trades_{safe_name}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    return {
        "name": name,
        "values": results["portfolio_values"],
        "metrics": metrics,
        "trades": results["trades"],
    }


def main():
    print("=" * 60)
    print("  A股板块ETF量化交易系统 — 多策略对比")
    print("=" * 60)

    # 1. 获取数据（只获取一次，所有策略共用）
    print("\n[1/3] 获取ETF历史数据...")
    fetcher = ETFFetcher()
    price_data = fetcher.get_all_etf_history(
        BACKTEST["start_date"], BACKTEST["end_date"]
    )
    if not price_data:
        print("[ERROR] 未获取到任何数据")
        return
    print(f"\n成功获取 {len(price_data)} 只ETF数据")

    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    # 2. 定义所有策略
    strategies = [
        ("动量轮动", MomentumRotation(STRATEGY, STRATEGY_ENHANCE)),
        ("均值回归", MeanReversion(MEAN_REVERSION)),
        ("趋势跟踪", TrendFollowing(TREND_FOLLOWING)),
        ("行业轮动+资金流", SectorRotation(SECTOR_ROTATION)),
        ("景气轮动", FundamentalRotation(FUNDAMENTAL_ROTATION)),
        ("市场自适应", MarketAdaptive(MARKET_ADAPTIVE)),
        ("多因子打分", MultiFactor(MULTI_FACTOR)),
        ("多空轮动", LongShort(LONG_SHORT)),
    ]

    # 3. 逐个运行
    print("\n[2/3] 运行各策略回测...")
    all_results = {}
    for name, strategy in strategies:
        result = run_strategy(name, strategy, price_data, output_dir)
        if result:
            all_results[name] = result

    if not all_results:
        print("[ERROR] 所有策略回测均失败")
        return

    # 4. 对比报告
    print("\n\n" + "=" * 80)
    print("  多策略对比报告")
    print("=" * 80)

    # 表头
    key_metrics = ["总收益率", "年化收益率", "最大回撤", "夏普比率", "年化波动率", "交易次数", "总手续费", "最终资金"]
    header = f"{'指标':14s}"
    for name in all_results.keys():
        header += f"  {name:>16s}"
    print(header)
    print("-" * 80)

    for metric_key in key_metrics:
        row = f"{metric_key:12s}"
        best_val = None
        best_name = None
        values_for_metric = {}

        for name, result in all_results.items():
            val = result["metrics"].get(metric_key, "-")
            row += f"  {str(val):>16s}"
            # 解析数值用于比较
            try:
                num_val = float(str(val).replace(",", "").replace("%", ""))
                values_for_metric[name] = num_val
            except (ValueError, AttributeError):
                pass

        # 标注最佳
        best_str = ""
        if values_for_metric and metric_key not in ("交易次数", "总手续费"):
            # 收益率类指标越大越好
            if metric_key in ("最大回撤", "年化波动率"):
                best_name = min(values_for_metric, key=values_for_metric.get)
                best_str = f"  <- best ({best_name})"
            else:
                best_name = max(values_for_metric, key=values_for_metric.get)
                best_str = f"  <- best ({best_name})"

        print(row + best_str)

    print("-" * 80)

    # 5. 绘制对比图
    print("\n[3/3] 生成对比图表...")
    plot_comparison(
        {name: r["values"] for name, r in all_results.items()},
        save_path=output_dir / "comparison.png",
    )

    print(f"\n所有结果已保存到 output/ 目录")
    print(f"  - comparison.png  (多策略资金曲线对比)")
    for name in all_results.keys():
        safe_name = name.replace(" ", "_").replace("+", "")
        print(f"  - trades_{safe_name}.csv  ({name} 交易记录)")


if __name__ == "__main__":
    main()
