"""
每日信号生成 — 多策略版 (对标幻方全自动量化闭环)
运行: python daily_signal.py
"""
import sys
from pathlib import Path
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    BACKTEST, STRATEGY, STRATEGY_ENHANCE,
    MEAN_REVERSION, TREND_FOLLOWING, SECTOR_ROTATION, FUNDAMENTAL_ROTATION,
    MARKET_ADAPTIVE, MULTI_FACTOR, LONG_SHORT,
    ETF_UNIVERSE, RISK, NLP_CONFIG,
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
from factors.nlp_sentiment import NLPFactorLibrary


def main():
    print("=" * 60)
    print(f"  每日信号 — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  对标幻方全量化闭环")
    print("=" * 60)

    # 数据窗口
    calendar_days = 365  # 取1年数据确保足够
    start = (datetime.now() - timedelta(days=calendar_days)).strftime("%Y%m%d")
    end = datetime.now().strftime("%Y%m%d")

    print("\n[1] 获取最新数据...")
    fetcher = ETFFetcher()
    price_data = fetcher.get_all_etf_history(start, end, use_cache=True, apply_filters=False)
    if not price_data:
        print("[ERROR] 获取数据失败")
        return

    # 最新日期
    latest_date = None
    for df in price_data.values():
        if latest_date is None or df.index[-1] > latest_date:
            latest_date = df.index[-1]
    print(f"  最新数据日期: {latest_date.date()}")
    print(f"  ETF数量: {len(price_data)}")

    # 风控状态
    risk_mgr = RiskManager(RISK)
    total_value = BACKTEST["initial_capital"]
    risk_decision = risk_mgr.update_daily(total_value, price_data, latest_date)

    print(f"\n[2] 风控状态")
    print(f"  允许新开仓: {risk_decision.allow_new_positions}")
    print(f"  总仓位上限: {risk_decision.max_total_position_pct:.0%}")
    print(f"  单ETF上限:  {risk_decision.max_single_position_pct:.0%}")
    print(f"  最大持仓数: {risk_decision.max_etfs_held}")
    if risk_decision.warnings:
        for w in risk_decision.warnings:
            print(f"  [风控] {w}")

    # NLP舆情
    print(f"\n[2.5] NLP舆情因子...")
    nlp_lib = NLPFactorLibrary(config=NLP_CONFIG)
    nlp_report = nlp_lib.get_sector_sentiment_report()
    if nlp_report:
        nlp_sentiments = nlp_lib.update_news()
        if nlp_sentiments:
            bullish = [(s, v) for s, v in nlp_sentiments.items() if v > 0.2]
            bearish = [(s, v) for s, v in nlp_sentiments.items() if v < -0.2]
            if bullish:
                print(f"  看多板块: {', '.join(f'{s}({v:+.2f})' for s, v in sorted(bullish, key=lambda x: -x[1])[:5])}")
            if bearish:
                print(f"  看空板块: {', '.join(f'{s}({v:+.2f})' for s, v in sorted(bearish, key=lambda x: x[1])[:5])}")
            if not bullish and not bearish:
                print(f"  市场情绪中性, 无明显方向")
        else:
            print("  (今日无新闻数据)")
    else:
        print("  (NLP引擎初始化失败)")

    # 策略信号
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

    print(f"\n[3] 策略信号")
    name_map = {etf["code"]: etf["name"] for etf in ETF_UNIVERSE}

    for sname, strategy in strategies.items():
        print(f"\n  {'─'*50}")
        print(f"  [{sname}]")
        print(f"  {'─'*50}")

        signals = strategy.generate_signals(price_data, latest_date)
        if not signals:
            print("    无信号 — 建议空仓")
        else:
            longs = [(c, w) for c, w in signals.items() if w > 0]
            shorts = [(c, w) for c, w in signals.items() if w < 0]
            if longs:
                print(f"    【做多】")
                for code, weight in sorted(longs, key=lambda x: x[1], reverse=True):
                    etf_name = name_map.get(code, code)
                    amount = total_value * abs(weight) if total_value > 0 else 0
                    print(f"      {code} {etf_name}: +{weight:.1%} (~{amount:,.0f} CNY)")
            if shorts:
                print(f"    【做空】")
                for code, weight in sorted(shorts, key=lambda x: x[1]):
                    etf_name = name_map.get(code, code)
                    amount = total_value * abs(weight) if total_value > 0 else 0
                    print(f"      {code} {etf_name}: {weight:.1%} (~{amount:,.0f} CNY)")
        print()

    print(f"\n{'='*60}")
    print("  免责声明: 以上信号仅供研究参考，不构成投资建议。")
    print("  量化交易有风险，实盘请自行决策。")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
