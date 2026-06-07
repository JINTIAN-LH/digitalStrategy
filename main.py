"""
A股板块ETF量化交易系统 - 主程序
运行完整回测流程
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from config import BACKTEST, STRATEGY, STRATEGY_ENHANCE
from data.fetcher import ETFFetcher
from strategy.momentum_rotation import MomentumRotation
from backtest.engine import BacktestEngine
from utils.metrics import calculate_metrics, plot_equity_curve, plot_monthly_returns


def main():
    print("=" * 60)
    print("  A股板块ETF量化交易系统")
    print("  策略: 动量轮动 (Momentum Rotation)")
    print("=" * 60)

    # 1. 获取数据
    print("\n[1/4] 获取ETF历史数据...")
    fetcher = ETFFetcher()
    price_data = fetcher.get_all_etf_history(
        BACKTEST["start_date"], BACKTEST["end_date"]
    )
    if not price_data:
        print("[ERROR] 未获取到任何数据，请检查网络连接")
        return
    print(f"\n成功获取 {len(price_data)} 只ETF数据")

    # 2. 初始化策略
    print("\n[2/4] 初始化动量轮动策略...")
    strategy = MomentumRotation(STRATEGY, STRATEGY_ENHANCE)
    print(f"  回看周期: {STRATEGY['lookback_days']}天")
    print(f"  持有数量: Top {STRATEGY['top_k']}")
    print(f"  调仓周期: 每{STRATEGY['rebalance_days']}个交易日")

    # 3. 运行回测
    print("\n[3/4] 运行回测...")
    engine = BacktestEngine(strategy, BACKTEST)
    results = engine.run(price_data)
    if not results:
        print("[ERROR] 回测失败")
        return

    # 4. 生成报告
    print("\n[4/4] 生成绩效报告...")
    metrics = calculate_metrics(results["portfolio_values"], results["trades"], BACKTEST)

    print("\n" + "=" * 40)
    print("  绩效报告")
    print("=" * 40)
    for key, value in metrics.items():
        print(f"  {key:12s}: {value}")

    # 绘制图表
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    plot_equity_curve(
        results["portfolio_values"], save_path=output_dir / "equity_curve.png"
    )
    plot_monthly_returns(
        results["portfolio_values"], save_path=output_dir / "monthly_returns.png"
    )

    # 保存交易记录
    if results["trades"]:
        trades_df = pd.DataFrame(
            [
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
            ]
        )
        trades_df.to_csv(output_dir / "trades.csv", index=False, encoding="utf-8-sig")
        print(f"\n交易记录已保存: output/trades.csv ({len(results['trades'])} 笔交易)")

    print(f"\n图表已保存到 output/ 目录")


if __name__ == "__main__":
    main()

