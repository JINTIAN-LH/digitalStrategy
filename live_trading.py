"""
实盘交易运行器 — 8策略独立账户 + 多空支持
============================================
每个策略独立运行, 各自初始资金2万, 无法互相影响。
支持做空: 正权重=做多, 负权重=做空。

用法:
    # 模拟交易 (默认, 无需实盘账户)
    python live_trading.py

    # 指定券商
    python live_trading.py --broker paper

    # 持续运行 (每N分钟检查一次)
    python live_trading.py --loop --interval 60

    # 仅打印信号不执行交易 (dry-run)
    python live_trading.py --dry-run

流程:
    1. 获取最新行情数据
    2. 运行8个策略生成信号 (独立账户)
    3. CVaR风控检查 (每个账户独立)
    4. 生成调仓订单 (多空双向)
    5. 提交订单到各策略券商
    6. 每日归档: 持仓 + 信号 + 净值
"""
import sys
import time
import json
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    BACKTEST, STRATEGY, STRATEGY_ENHANCE,
    MEAN_REVERSION, TREND_FOLLOWING, SECTOR_ROTATION, FUNDAMENTAL_ROTATION,
    MARKET_ADAPTIVE, MULTI_FACTOR, LONG_SHORT,
    ETF_UNIVERSE, RISK, BROKER_CONFIG,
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
from broker import create_broker, OrderSide, OrderType


def create_strategies():
    """创建全部8个策略实例"""
    return {
        "动量轮动": MomentumRotation(STRATEGY, STRATEGY_ENHANCE),
        "均值回归": MeanReversion(MEAN_REVERSION),
        "趋势跟踪": TrendFollowing(TREND_FOLLOWING),
        "行业轮动+资金流": SectorRotation(SECTOR_ROTATION),
        "景气轮动": FundamentalRotation(FUNDAMENTAL_ROTATION),
        "市场自适应": MarketAdaptive(MARKET_ADAPTIVE),
        "多因子打分": MultiFactor(MULTI_FACTOR),
        "多空轮动": LongShort(LONG_SHORT),
    }


def create_brokers(broker_type, initial_capital, fetcher):
    """为每个策略创建独立的PaperBroker实例"""
    brokers = {}
    for sname in create_strategies().keys():
        config = dict(BROKER_CONFIG)
        config["initial_capital"] = initial_capital
        config["strategy_name"] = sname
        config["save_path"] = f"output/paper_trading/{sname.replace(' ', '_').replace('+', '')}/"
        broker = create_broker(broker_type, config, data_fetcher=fetcher)
        brokers[sname] = broker
    return brokers


def run_live_cycle(brokers, fetcher, strategies, risk_mgrs, dry_run=False):
    """执行一次完整的实盘交易周期 — 每个策略独立账户运行"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n{'='*60}")
    print(f"  实盘交易周期 — {timestamp}")
    print(f"  策略数: {len(strategies)} | 独立账户各 {BROKER_CONFIG.get('initial_capital', 20000):,} CNY")
    print(f"  模式: {'DRY-RUN (仅打印)' if dry_run else 'LIVE (模拟执行)'}")
    print(f"{'='*60}")

    # ================================================================
    # Step 1: 获取数据
    # ================================================================
    print("\n[Step 1/5] 获取最新行情...")
    end = datetime.now().strftime("%Y%m%d")
    # 至少需要500天数据 (12月*21交易日过滤 + 60日因子回看 + 安全边际)
    start = (datetime.now() - timedelta(days=730)).strftime("%Y%m%d")
    price_data = fetcher.get_all_etf_history(start, end, use_cache=True, apply_filters=True)
    if not price_data:
        print("[ERROR] 获取数据失败, 终止本轮")
        return

    dates = sorted(set().union(*[set(df.index) for df in price_data.values()]))
    latest_date = dates[-1]
    print(f"  最新日期: {latest_date.date()} | ETF数: {len(price_data)}")

    # ================================================================
    # Step 2: 风控检查 (每个账户独立)
    # ================================================================
    print("\n[Step 2/5] 风控检查 (独立账户)...")
    risk_decisions = {}
    for sname, broker in brokers.items():
        account = broker.get_account_info()
        total_value = account.total_assets
        risk_decision = risk_mgrs[sname].update_daily(total_value, price_data, latest_date)
        risk_decisions[sname] = risk_decision

    # 打印有告警的账户
    for sname, rd in risk_decisions.items():
        if rd.warnings:
            print(f"  [{sname}] 风控告警:")
            for w in rd.warnings:
                print(f"    {w}")
        if not rd.allow_new_positions:
            print(f"  [{sname}] 禁止开仓 (熔断/观察期)")

    # ================================================================
    # Step 3: 运行策略生成信号
    # ================================================================
    print("\n[Step 3/5] 运行策略信号...")
    name_map = {etf["code"]: etf["name"] for etf in ETF_UNIVERSE}

    all_signals = {}
    for sname, strategy in strategies.items():
        try:
            signals = strategy.generate_signals(price_data, latest_date)
            all_signals[sname] = signals

            if signals:
                longs = {c: w for c, w in signals.items() if w > 0}
                shorts = {c: w for c, w in signals.items() if w < 0}
                parts = []
                if longs:
                    parts.append(f"{len(longs)}多")
                if shorts:
                    parts.append(f"{len(shorts)}空")
                print(f"  [{sname}]: {', '.join(parts)}")
                for code, weight in sorted(signals.items(), key=lambda x: x[1], reverse=True):
                    etf_name = name_map.get(code, code)
                    direction = "做多" if weight > 0 else "做空"
                    print(f"    {code} {etf_name}: {direction} {abs(weight):.1%}")
            else:
                print(f"  [{sname}]: 空仓")
        except Exception as e:
            print(f"  [{sname}]: 错误 - {e}")
            all_signals[sname] = {}

    # ================================================================
    # Step 4: 生成调仓订单 (每个策略独立)
    # ================================================================
    print("\n[Step 4/5] 生成调仓订单...")
    all_orders = defaultdict(list)

    for sname, strategy in strategies.items():
        broker = brokers[sname]
        signals = all_signals.get(sname, {})
        risk = risk_decisions[sname]

        if not risk.allow_new_positions:
            # 熔断中: 强制减仓, 不执行策略信号
            print(f"  [{sname}] 熔断状态, 跳过信号执行")
            continue

        if not signals:
            continue

        account = broker.get_account_info()
        total_value = account.total_assets

        # Apply risk constraints
        max_total = risk.max_total_position_pct
        max_single = risk.max_single_position_pct

        # Scale signals to respect risk limits
        total_signal_weight = sum(abs(w) for w in signals.values())
        if total_signal_weight > max_total and total_signal_weight > 0:
            scale = max_total / total_signal_weight
            signals = {k: v * scale for k, v in signals.items()}
        for _code in list(signals.keys()):
            if abs(signals[_code]) > max_single:
                signals[_code] = max_single if signals[_code] >= 0 else -max_single

        # Get current positions
        current_positions = {
            p.code: p for p in broker.get_positions()
        }
        current_codes = set(current_positions.keys())
        signal_codes = set(signals.keys())

        # Close positions not in signals (多空双向)
        for code in current_codes - signal_codes:
            if code in current_positions:
                pos = current_positions[code]
                if pos.quantity > 0:
                    # Close long
                    if not dry_run:
                        try:
                            broker.submit_order(
                                code=code, name=name_map.get(code, code),
                                side=OrderSide.SELL, order_type=OrderType.MARKET,
                                quantity=pos.quantity, strategy_name=sname,
                            )
                            all_orders[sname].append(f"清多 {code}")
                        except Exception as e:
                            print(f"    [ERROR] {sname} 清多 {code}: {e}")
                elif pos.quantity < 0:
                    # Close short (buy to cover)
                    if not dry_run:
                        try:
                            broker.submit_order(
                                code=code, name=name_map.get(code, code),
                                side=OrderSide.BUY_TO_COVER, order_type=OrderType.MARKET,
                                quantity=abs(pos.quantity), strategy_name=sname,
                            )
                            all_orders[sname].append(f"清空 {code}")
                        except Exception as e:
                            print(f"    [ERROR] {sname} 清空 {code}: {e}")

        # Close positions that need direction reversal
        for code, target_weight in list(signals.items()):
            if code in current_positions:
                pos = current_positions[code]
                if (pos.quantity > 0 and target_weight < 0) or (pos.quantity < 0 and target_weight > 0):
                    price = broker.get_realtime_quote(code).get("price", 0)
                    if price <= 0:
                        continue
                    try:
                        if pos.quantity > 0:
                            broker.submit_order(
                                code=code, name=name_map.get(code, code),
                                side=OrderSide.SELL, order_type=OrderType.MARKET,
                                quantity=abs(pos.quantity), strategy_name=sname,
                            )
                        else:
                            broker.submit_order(
                                code=code, name=name_map.get(code, code),
                                side=OrderSide.BUY_TO_COVER, order_type=OrderType.MARKET,
                                quantity=abs(pos.quantity), strategy_name=sname,
                            )
                        all_orders[sname].append(f"方向反转平仓 {code}")
                    except Exception as e:
                        print(f"    [ERROR] {sname} 方向反转平仓 {code}: {e}")
        current_positions = {p.code: p for p in broker.get_positions()}

        # Adjust / open positions
        for code, target_weight in signals.items():
            target_value = total_value * target_weight
            current_pos = current_positions.get(code)
            current_shares = current_pos.quantity if current_pos else 0
            price = broker.get_realtime_quote(code).get("price", 0)
            if price <= 0:
                continue

            current_value = current_shares * price
            diff_value = target_value - current_value
            diff_shares = int(diff_value / price / 100) * 100  # round to lots

            if abs(diff_shares) < 100:
                continue

            if diff_shares > 0:
                # Need to increase position (buy for long, sell_short for short if target_weight < 0)
                if target_weight > 0:
                    side = OrderSide.BUY
                else:
                    side = OrderSide.SELL_SHORT
                qty = abs(diff_shares)
            else:
                # Need to decrease position
                if target_weight >= 0 and current_shares > 0:
                    side = OrderSide.SELL
                    qty = min(abs(diff_shares), current_shares)
                elif target_weight <= 0 and current_shares < 0:
                    side = OrderSide.BUY_TO_COVER
                    qty = min(abs(diff_shares), abs(current_shares))
                elif target_weight < 0 and current_shares == 0:
                    side = OrderSide.SELL_SHORT
                    qty = abs(diff_shares)
                else:
                    continue

            side_labels = {
                OrderSide.BUY: "买多", OrderSide.SELL: "卖多",
                OrderSide.SELL_SHORT: "卖空", OrderSide.BUY_TO_COVER: "回补",
            }

            if not dry_run:
                try:
                    broker.submit_order(
                        code=code, name=name_map.get(code, code),
                        side=side, order_type=OrderType.MARKET,
                        quantity=qty, strategy_name=sname,
                    )
                    all_orders[sname].append(f"{side_labels[side]} {code} x{qty}")
                except Exception as e:
                    print(f"    [ERROR] {sname} {side_labels[side]} {code} x{qty}: {e}")

        if all_orders[sname]:
            print(f"  [{sname}]: {len(all_orders[sname])} 笔订单")
        elif signals:
            print(f"  [{sname}]: 持仓已与目标一致")

    # ================================================================
    # Step 5: 归档
    # ================================================================
    print("\n[Step 5/5] 归档...")
    archive_dir = Path("output") / "live" / datetime.now().strftime("%Y%m%d_%H%M")
    archive_dir.mkdir(parents=True, exist_ok=True)

    # Per-strategy archives
    summary_rows = []
    for sname, broker in brokers.items():
        account = broker.get_account_info()
        signals = all_signals.get(sname, {})

        # Save per-strategy log
        strategy_log = {
            "timestamp": timestamp,
            "strategy": sname,
            "account": {
                "initial_capital": broker.initial_capital,
                "total_assets": account.total_assets,
                "available_cash": account.available_cash,
                "total_market_value": account.total_market_value,
                "short_margin_reserve": broker.short_margin_reserve,
                "total_pnl": account.total_pnl,
                "total_pnl_pct": account.total_pnl_pct,
                "total_pnl_realized": broker.total_pnl_realized,
                "total_commission": broker.total_commission,
                "total_trades": broker.total_trades,
            },
            "positions": {
                code: {
                    "name": p.name, "quantity": p.quantity,
                    "avg_cost": p.avg_cost, "current_price": p.current_price,
                    "market_value": p.market_value,
                    "unrealized_pnl": p.unrealized_pnl,
                    "short_entry_price": p.short_entry_price,
                    "short_margin": p.short_margin,
                }
                for code, p in broker.get_positions()
            },
            "signals": {code: round(w, 4) for code, w in signals.items()},
            "risk": {
                "allow_new_positions": risk_decisions.get(sname, RiskManager(RISK)).allow_new_positions,
                "warnings": risk_decisions.get(sname, RiskManager(RISK)).warnings if sname in risk_decisions else [],
                "max_total_position_pct": risk_decisions.get(sname, RiskManager(RISK)).max_total_position_pct if sname in risk_decisions else 0,
            },
            "orders": all_orders.get(sname, []),
        }

        safe_name = sname.replace(" ", "_").replace("+", "")
        with open(archive_dir / f"account_{safe_name}.json", "w", encoding="utf-8") as f:
            json.dump(strategy_log, f, indent=2, ensure_ascii=False)

        summary_rows.append({
            "策略": sname,
            "总资产": f"{account.total_assets:,.0f}",
            "可用现金": f"{account.available_cash:,.0f}",
            "保证金": f"{broker.short_margin_reserve:,.0f}",
            "累计盈亏": f"{account.total_pnl:+,.0f}",
            "累计盈亏%": f"{account.total_pnl_pct:+.2f}%",
            "已实现盈亏": f"{broker.total_pnl_realized:+,.0f}",
            "持仓数": len(broker.get_positions()),
            "交易笔数": broker.total_trades,
            "信号数": len(signals),
        })

    # Print aggregate summary
    print(f"\n{'='*80}")
    print(f"  多策略独立账户汇总 — {timestamp}")
    print(f"{'='*80}")
    header = f"{'策略':16s} {'总资产':>10s} {'累计盈亏':>12s} {'盈亏%':>8s} {'持仓':>5s} {'交易':>5s} {'信号':>5s}"
    print(header)
    print("-" * 80)
    for row in summary_rows:
        print(f"{row['策略']:14s} {row['总资产']:>10s} {row['累计盈亏']:>12s} "
              f"{row['累计盈亏%']:>8s} {str(row['持仓数']):>5s} {str(row['交易笔数']):>5s} {str(row['信号数']):>5s}")

    total_assets = sum(
        brokers[s].get_account_info().total_assets for s in brokers
    )
    total_pnl = total_assets - len(brokers) * BACKTEST.get("initial_capital", 20000)
    print("-" * 80)
    print(f"  全部账户总资产: {total_assets:,.0f} CNY | 总盈亏: {total_pnl:+,.0f} CNY")
    print(f"  归档目录: {archive_dir}")
    print(f"{'='*80}")

    return {
        "signals": all_signals,
        "orders": dict(all_orders),
        "risk_decisions": risk_decisions,
        "summary": summary_rows,
        "archive_dir": str(archive_dir),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="实盘交易运行器 — 8策略独立账户")
    parser.add_argument("--broker", type=str, default=None, help="券商类型 (paper/huatai/eastmoney)")
    parser.add_argument("--dry-run", action="store_true", help="仅打印信号, 不实际下单")
    parser.add_argument("--loop", action="store_true", help="持续运行模式")
    parser.add_argument("--interval", type=int, default=3600, help="循环间隔(秒), 默认3600")
    parser.add_argument("--capital", type=int, default=None, help="每个策略的初始资金 (默认从config读取)")
    args = parser.parse_args()

    broker_type = args.broker or BROKER_CONFIG.get("broker", "paper")
    initial_capital = args.capital or BACKTEST.get("initial_capital", 20000)

    if args.dry_run:
        broker_type = "paper"

    print(f"实时交易系统启动")
    print(f"  券商: {broker_type}")
    print(f"  模式: {'DRY-RUN (仅打印)' if args.dry_run else 'LIVE (模拟执行)'}")
    print(f"  策略: 8个 (动量/均值回归/趋势/行业/景气/市场自适应/多因子/多空)")
    print(f"  每策略初始资金: {initial_capital:,} CNY")
    print(f"  总资金池: {initial_capital * 8:,} CNY")

    # 初始化
    print("\n[初始化] 连接数据源...")
    fetcher = ETFFetcher()

    strategies = create_strategies()

    print("\n[初始化] 创建独立账户...")
    brokers = create_brokers(broker_type, initial_capital, fetcher)
    for sname, broker in brokers.items():
        broker.connect()
    print(f"  已创建 {len(brokers)} 个独立账户")

    print("\n[初始化] 风控管理器...")
    risk_mgrs = {sname: RiskManager(RISK) for sname in strategies.keys()}

    # 同步风控状态
    for sname, broker in brokers.items():
        account = broker.get_account_info()
        risk_mgrs[sname].update_daily(account.total_assets, {}, datetime.now())

    print(f"\n[就绪] 所有组件初始化完成")

    if args.loop:
        print(f"持续运行模式 (间隔={args.interval}s, 按 Ctrl+C 停止)")
        while True:
            try:
                run_live_cycle(brokers, fetcher, strategies, risk_mgrs, dry_run=args.dry_run)
                print(f"\n等待 {args.interval}s 后下一次检查...")
                time.sleep(args.interval)
            except KeyboardInterrupt:
                print("\n[停止] 用户中断")
                break
            except Exception as e:
                print(f"\n[ERROR] {e}")
                import traceback
                traceback.print_exc()
                print(f"60s 后重试...")
                time.sleep(60)
    else:
        result = run_live_cycle(brokers, fetcher, strategies, risk_mgrs, dry_run=args.dry_run)
        if result:
            total_orders = sum(len(v) for v in result["orders"].values())
            print(f"\n{'='*60}")
            print(f"  执行完毕 | 总订单: {total_orders} 笔")
            print(f"{'='*60}")

    for broker in brokers.values():
        broker.disconnect()


if __name__ == "__main__":
    main()
