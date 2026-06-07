"""
每日自动化运行器 — 对标幻方全自动量化闭环
用法:
    python scheduler.py                    # 运行一次完整日终流程
    python scheduler.py --loop             # 持续运行 (每60分钟检查一次)

可配合 Windows Task Scheduler / Linux cron 定时执行:
    每周一至周五 18:00 (收盘后)
"""
import sys
import time
from pathlib import Path
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    BACKTEST, STRATEGY, STRATEGY_ENHANCE,
    MEAN_REVERSION, TREND_FOLLOWING, SECTOR_ROTATION, FUNDAMENTAL_ROTATION,
    MARKET_ADAPTIVE, MULTI_FACTOR, LONG_SHORT,
    RISK, NLP_CONFIG,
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
from risk.manager import RiskManager
from strategy.eliminator import StrategyEliminator
from factors.price_volume import FactorLibrary
from factors.selector import FactorSelector
from factors.nlp_sentiment import NLPFactorLibrary


def run_daily_pipeline():
    """执行一次完整的日终量化流程
    对标幻方: 更新因子 → 运行策略 → 风控检查 → 输出信号 → 归档
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    print(f"\n{'='*60}")
    print(f"  日终量化流程 — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*60}")

    # Step 1: 获取数据
    print("\n[Step 1/5] 获取最新行情...")
    fetcher = ETFFetcher()
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")
    price_data = fetcher.get_all_etf_history(start, end, use_cache=True, apply_filters=True)
    if not price_data:
        print("[ERROR] 获取数据失败，流程终止")
        return None

    dates = sorted(set().union(*[set(df.index) for df in price_data.values()]))
    latest_date = dates[-1]
    print(f"  最新日期: {latest_date.date()}, ETF数: {len(price_data)}")

    # Step 2: 更新因子
    print("\n[Step 2/5] 更新因子库...")
    pv_lib = FactorLibrary()
    selector = FactorSelector(min_ic=0.03)
    selector.register_factors(pv_lib.get_factor_names())

    # 快速IC检验 (最近30个交易日)
    recent_dates = dates[-35:-5] if len(dates) > 40 else dates[:-5]
    if len(recent_dates) > 10:
        survivors = selector.weekly_update(pv_lib, price_data, recent_dates, verbose=True)
        print(f"  有效因子: {len(survivors)}/{len(pv_lib.get_factor_names())}")
    else:
        print("  数据不足，跳过因子更新")

    # Step 2.5: NLP舆情因子
    print("\n[Step 2.5/5] NLP舆情因子...")
    nlp_lib = NLPFactorLibrary(config=NLP_CONFIG)
    nlp_sentiments = nlp_lib.update_news()
    if nlp_sentiments:
        bullish = [(s, v) for s, v in nlp_sentiments.items() if v > 0.2]
        bearish = [(s, v) for s, v in nlp_sentiments.items() if v < -0.2]
        if bullish:
            print(f"  看多: {', '.join(f'{s}({v:+.2f})' for s, v in sorted(bullish, key=lambda x: -x[1])[:5])}")
        if bearish:
            print(f"  看空: {', '.join(f'{s}({v:+.2f})' for s, v in sorted(bearish, key=lambda x: x[1])[:5])}")
        print(f"  共 {len(nlp_sentiments)} 个板块有舆情信号")
    else:
        print("  (无新闻/NLP数据)")

    # Step 3: 运行策略
    print("\n[Step 3/5] 运行策略信号...")
    strategies = {
        "动量轮动": MomentumRotation(STRATEGY, STRATEGY_ENHANCE),
        "均值回归": MeanReversion(MEAN_REVERSION),
        "趋势跟踪": TrendFollowing(TREND_FOLLOWING),
        "行业轮动+资金流": SectorRotation(SECTOR_ROTATION),
        "景气轮动": FundamentalRotation(FUNDAMENTAL_ROTATION),
        "市场自适应": MarketAdaptive(MARKET_ADAPTIVE),
        "多因子打分": MultiFactor(MULTI_FACTOR),
        "多空轮动": LongShort(LONG_SHORT),
    }

    all_signals = {}
    for name, strategy in strategies.items():
        signals = strategy.generate_signals(price_data, latest_date)
        all_signals[name] = signals
        if signals:
            longs = sum(1 for w in signals.values() if w > 0)
            shorts = sum(1 for w in signals.values() if w < 0)
            parts = []
            if longs: parts.append(f"{longs}多")
            if shorts: parts.append(f"{shorts}空")
            print(f"  [{name}]: {', '.join(parts)}")
        else:
            print(f"  [{name}]: 空仓")

    # Step 4: 风控检查
    print("\n[Step 4/5] 风控检查...")
    risk_mgr = RiskManager(RISK)
    total_value = BACKTEST["initial_capital"]
    risk_decision = risk_mgr.update_daily(total_value, price_data, latest_date)

    print(f"  允许开仓: {risk_decision.allow_new_positions}")
    print(f"  总仓位上限: {risk_decision.max_total_position_pct:.0%}")
    if risk_decision.warnings:
        for w in risk_decision.warnings:
            print(f"  {w}")

    # Step 5: 输出和归档
    print("\n[Step 5/5] 输出信号报告...")
    output_dir = Path("output") / "daily" / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存NLP舆情报告
    nlp_report_path = output_dir / "nlp_sentiment.txt"
    with open(nlp_report_path, "w", encoding="utf-8") as f:
        f.write(nlp_lib.get_sector_sentiment_report())
    print(f"  NLP舆情: {nlp_report_path}")

    for name, signals in all_signals.items():
        if signals:
            safe_name = name.replace(" ", "_")
            with open(output_dir / f"signals_{safe_name}.txt", "w", encoding="utf-8") as f:
                f.write(f"策略: {name}\n")
                f.write(f"日期: {latest_date.date()}\n")
                f.write(f"信号数: {len(signals)}\n")
                for code, weight in signals.items():
                    f.write(f"  {code}: {weight:.2%}\n")

    print(f"  报告已保存至: {output_dir}")
    return {"signals": all_signals, "risk": risk_decision, "date": latest_date}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="每日自动化量化流程")
    parser.add_argument("--loop", action="store_true", help="持续运行模式")
    parser.add_argument("--interval", type=int, default=3600, help="循环间隔(秒)")
    args = parser.parse_args()

    if args.loop:
        print("持续运行模式 (按 Ctrl+C 停止)")
        while True:
            try:
                run_daily_pipeline()
                print(f"\n下次运行: {args.interval}秒后...")
                time.sleep(args.interval)
            except KeyboardInterrupt:
                print("\n停止")
                break
            except Exception as e:
                print(f"[ERROR] {e}")
                time.sleep(60)
    else:
        run_daily_pipeline()


if __name__ == "__main__":
    main()
