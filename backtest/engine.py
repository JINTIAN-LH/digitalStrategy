"""
回测引擎 - 模拟真实交易环境 (CVaR风控集成)
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass
from config import BACKTEST, RISK, ETF_UNIVERSE
from risk.manager import RiskManager


@dataclass
class Trade:
    date: str
    etf_code: str
    etf_name: str
    direction: str  # 'buy' or 'sell'
    shares: int
    price: float
    amount: float
    commission: float
    pnl: float = 0.0  # 实现盈亏 (仅sell时有意义)


@dataclass
class DailySnapshot:
    date: str
    cash: float
    market_value: float
    total_value: float
    positions: dict
    weights: dict


class BacktestEngine:
    """回测引擎"""

    def __init__(self, strategy, params=None):
        self.strategy = strategy
        self.params = params or BACKTEST
        self.name_map = {etf["code"]: etf["name"] for etf in ETF_UNIVERSE}

        # 风控管理器 (CVaR框架)
        self.risk_manager = RiskManager(RISK)

        # 状态
        self.cash = self.params["initial_capital"]
        self.positions = {}        # {code: shares} (+=long, -=short)
        self.entry_prices = {}     # {code: weighted_avg_entry_price for longs}
        self.short_entry_prices = {}  # {code: weighted_avg_entry_price for shorts}
        self.trades = []
        self.snapshots = []
        self.peak_value = self.params["initial_capital"]
        self.in_drawdown_protection = False
        self.short_margin_reserve = 0.0  # total cash reserved as collateral for shorts
        self._short_margin_per_code = {}  # {code: reserved_amount}

    def _get_price(self, price_data, code, date):
        df = price_data.get(code)
        if df is None or date not in df.index:
            return None
        return float(df.loc[date, "close"])

    def _calc_commission(self, amount):
        commission = abs(amount) * self.params["commission_rate"]
        slippage = abs(amount) * self.params["slippage_rate"]
        return commission + slippage

    def _calc_etf_volatility(self, price_data, code, date):
        """计算单只ETF的20日年化波动率"""
        df = price_data.get(code)
        if df is None:
            return 0.0
        mask = df.index <= date
        close = df.loc[mask, "close"]
        lookback = RISK.get("stop_loss_lookback", 20)
        if len(close) < lookback + 1:
            return 0.0
        returns = close.pct_change().dropna().iloc[-lookback:]
        if len(returns) < 5:
            return 0.0
        return float(returns.std() * np.sqrt(252))

    def _round_lots(self, shares):
        lot = self.params["min_lot_size"]
        return int(shares // lot) * lot

    def _portfolio_value(self, price_data, date):
        market_value = 0.0
        short_liability = 0.0
        for code, shares in self.positions.items():
            price = self._get_price(price_data, code, date)
            if price:
                if shares > 0:
                    market_value += shares * price
                else:
                    # Short position: liability = |shares| * price
                    # Current value = cash_received - current_liability
                    short_liability += abs(shares) * price
        # Net liquidation value = cash + long_value - short_liability
        return self.cash + market_value - short_liability

    def _execute_sell(self, code, shares, price, date):
        """Execute sell: close long or open short.
        If current position is positive, this closes/reduces the long.
        If current position is 0 or negative, this opens/increases a short.
        """
        amount = shares * price
        cost = self._calc_commission(amount)
        existing_shares = self.positions.get(code, 0)
        is_short_open = existing_shares <= 0

        if is_short_open:
            # Opening/increasing a short: receive cash for borrowed shares
            self.cash += amount - cost

            # Reserve 50% of short value as margin collateral (per-code tracking)
            margin = amount * 0.50
            self.short_margin_reserve += margin
            self._short_margin_per_code[code] = self._short_margin_per_code.get(code, 0.0) + margin

            new_shares = existing_shares - shares  # e.g., 0 - 500 = -500

            # Track weighted average short entry price
            if code in self.short_entry_prices:
                old_entry = self.short_entry_prices[code]
                old_shares = abs(existing_shares)
                new_total = old_shares + shares
                self.short_entry_prices[code] = (old_entry * old_shares + price * shares) / new_total
            else:
                self.short_entry_prices[code] = price

            self.positions[code] = new_shares

            self.trades.append(Trade(
                date=str(date.date()), etf_code=code,
                etf_name=self.name_map.get(code, ""),
                direction="sell_short", shares=shares, price=price,
                amount=amount, commission=cost, pnl=0.0,
            ))
        else:
            # Normal sell to close/reduce long
            pnl = 0.0
            if code in self.entry_prices and self.entry_prices[code] > 0:
                entry_price = self.entry_prices[code]
                pnl = (price - entry_price) * shares - cost

            self.cash += amount - cost
            new_shares = existing_shares - shares

            if new_shares <= 0:
                del self.positions[code]
                self.risk_manager.remove_entry_price(code)
                self.entry_prices.pop(code, None)
            else:
                self.positions[code] = new_shares

            self.trades.append(Trade(
                date=str(date.date()), etf_code=code,
                etf_name=self.name_map.get(code, ""),
                direction="sell", shares=shares, price=price,
                amount=amount, commission=cost, pnl=pnl,
            ))

    def _execute_buy(self, code, shares, price, date):
        """Execute buy: open long or cover short.
        If current position is negative (short), buying reduces/covers the short.
        """
        amount = abs(shares) * price
        cost = self._calc_commission(amount)
        existing_shares = self.positions.get(code, 0)
        is_short_cover = existing_shares < 0

        if is_short_cover:
            # Covering a short: buy back shares to reduce/close short position
            actual_cost = amount + cost
            if actual_cost > self.cash:
                affordable = (self.cash * 0.99) / (
                    price * (1 + self.params["commission_rate"] + self.params["slippage_rate"])
                )
                shares = self._round_lots(affordable)
                if shares <= 0:
                    return
                amount = shares * price
                cost = self._calc_commission(amount)
                actual_cost = amount + cost

            # Short P&L: (short_entry - cover_price) * shares
            if code in self.short_entry_prices:
                pnl = (self.short_entry_prices[code] - price) * shares - cost
            else:
                pnl = 0.0

            # Release margin reserve for the covered portion
            if code in self._short_margin_per_code:
                covered_fraction = min(1.0, shares / abs(existing_shares))
                margin_released = self._short_margin_per_code[code] * covered_fraction
                self.short_margin_reserve = max(0, self.short_margin_reserve - margin_released)
                self._short_margin_per_code[code] -= margin_released
                if self._short_margin_per_code[code] <= 0:
                    self._short_margin_per_code.pop(code, None)

            self.cash -= actual_cost
            new_shares = existing_shares + shares  # e.g., -500 + 500 = 0

            if new_shares >= 0:
                # Short fully covered
                del self.positions[code]
                self.short_entry_prices.pop(code, None)
                self.risk_manager.remove_entry_price(code)
            else:
                self.positions[code] = new_shares

            self.trades.append(Trade(
                date=str(date.date()), etf_code=code,
                etf_name=self.name_map.get(code, ""),
                direction="buy_to_cover", shares=shares, price=price,
                amount=amount, commission=cost, pnl=pnl,
            ))
        else:
            # Normal buy to open/increase long
            total_cost = amount + cost
            if total_cost > self.cash - self.short_margin_reserve:
                available = max(0, self.cash - self.short_margin_reserve)
                affordable = (available * 0.99) / (
                    price * (1 + self.params["commission_rate"] + self.params["slippage_rate"])
                )
                shares = self._round_lots(affordable)
                if shares <= 0:
                    return
                amount = shares * price
                cost = self._calc_commission(amount)
                total_cost = amount + cost

            self.cash -= total_cost
            self.risk_manager.update_entry_price(code, shares, price, existing_shares)
            self.entry_prices[code] = self.risk_manager.entry_prices.get(code, price)
            self.positions[code] = existing_shares + shares

            self.trades.append(Trade(
                date=str(date.date()), etf_code=code,
                etf_name=self.name_map.get(code, ""),
                direction="buy", shares=shares, price=price,
                amount=amount, commission=cost, pnl=0.0,
            ))

    def _rebalance(self, price_data, date, target_weights, risk_decision):
        total_value = self._portfolio_value(price_data, date)

        # Step 1: 熔断/观察期 → 强制减仓
        if not risk_decision.allow_new_positions:
            if risk_decision.circuit_breaker_active or risk_decision.observation_mode:
                target_weights = self.risk_manager.get_circuit_breaker_weights(
                    self.positions, price_data, date
                )

        # Step 2: 总仓位波动率自适应上限
        max_pos = risk_decision.max_total_position_pct
        total_target_weight = sum(abs(w) for w in target_weights.values())
        if total_target_weight > max_pos:
            scale = max_pos / total_target_weight
            target_weights = {k: v * scale for k, v in target_weights.items()}

        # Step 3: 单ETF上限18% + 最大持仓数5只
        target_weights = self.risk_manager.apply_pre_trade_constraints(
            target_weights, total_value, price_data, date
        )

        # Step 4: 波动率自适应止损检查
        for code in list(self.positions.keys()):
            if code in self.entry_prices:
                price = self._get_price(price_data, code, date)
                if price:
                    etf_vol = self._calc_etf_volatility(price_data, code, date)
                    triggered, stop_pct = self.risk_manager.check_position_stop_loss(
                        code, self.entry_prices[code], price, etf_vol
                    )
                    if triggered:
                        if code in target_weights:
                            del target_weights[code]
                        if code in self.positions:
                            self._execute_sell(code, self.positions[code], price, date)

        # Phase 0: Close positions needing direction reversal (long<->short)
        for code in list(self.positions.keys()):
            if code not in target_weights:
                continue
            cur_shares = self.positions.get(code, 0)
            tw = target_weights[code]
            if cur_shares == 0:
                continue
            if (cur_shares > 0 and tw < 0) or (cur_shares < 0 and tw > 0):
                price = self._get_price(price_data, code, date)
                if price:
                    if cur_shares > 0:
                        self._execute_sell(code, cur_shares, price, date)
                    else:
                        self._execute_buy(code, abs(cur_shares), price, date)

        # ================================================================
        #  执行交易
        # ================================================================

        # 先清掉不在目标中的持仓 (多空双向)
        for code in list(self.positions.keys()):
            if code not in target_weights:
                price = self._get_price(price_data, code, date)
                if price:
                    shares = self.positions[code]
                    if shares > 0:
                        self._execute_sell(code, shares, price, date)
                    elif shares < 0:
                        # Close short by buying back
                        self._execute_buy(code, abs(shares), price, date)

        # 调整 / 新建持仓 (支持多空双向)
        for code, target_weight in target_weights.items():
            price = self._get_price(price_data, code, date)
            if not price:
                continue

            target_value = total_value * target_weight  # + for long, - for short
            current_shares = self.positions.get(code, 0)
            current_value = current_shares * price
            diff_value = target_value - current_value
            diff_shares = diff_value / price

            min_trade = self.params["min_lot_size"] * price
            if abs(diff_value) < min_trade:
                continue

            # Determine action based on direction
            if target_weight > 0:
                # Target is LONG
                if diff_shares > 0:
                    # Need to buy more
                    buy_shares = self._round_lots(diff_shares)
                    if buy_shares > 0:
                        self._execute_buy(code, buy_shares, price, date)
                elif diff_shares < 0 and current_shares > 0:
                    # Need to sell some long
                    sell_shares = min(self._round_lots(abs(diff_shares)), current_shares)
                    if sell_shares > 0:
                        self._execute_sell(code, sell_shares, price, date)
            elif target_weight < 0:
                # Target is SHORT
                target_short_shares = -int(target_value / price)
                current_short_shares = -current_shares if current_shares < 0 else 0
                if target_short_shares > current_short_shares:
                    # Need to short more
                    short_more = self._round_lots(target_short_shares - current_short_shares)
                    if short_more > 0:
                        self._execute_sell(code, short_more, price, date)
                elif target_short_shares < current_short_shares:
                    # Need to cover some short
                    cover_shares = self._round_lots(current_short_shares - target_short_shares)
                    if cover_shares > 0:
                        self._execute_buy(code, cover_shares, price, date)

    def run(self, price_data, verbose=True):
        """运行回测"""
        # 使用日期并集（而非交集），ETF上市前自动不可交易
        all_dates = set()
        for df in price_data.values():
            all_dates.update(df.index)
        trading_days = sorted(all_dates)

        warmup = self.strategy.lookback + 5
        if len(trading_days) <= warmup:
            if verbose:
                print("[ERROR] 数据不足，无法回测")
            return None

        if verbose:
            print(f"回测区间: {trading_days[warmup].date()} ~ {trading_days[-1].date()}")
            print(f"交易日数: {len(trading_days) - warmup}")
            print(f"初始资金: {self.params['initial_capital']:,.0f}")
            print("-" * 50)

        day_count = 0
        for i, date in enumerate(trading_days):
            if i < warmup:
                continue
            total_value = self._portfolio_value(price_data, date)
            weights = {}
            for code, shares in self.positions.items():
                price = self._get_price(price_data, code, date)
                if price and total_value > 0:
                    weights[code] = (shares * price) / total_value
            self.snapshots.append(
                DailySnapshot(
                    date=str(date.date()),
                    cash=self.cash,
                    market_value=total_value - self.cash,
                    total_value=total_value,
                    positions=dict(self.positions),
                    weights=weights,
                )
            )

            # 每日风控更新 (每个交易日都执行，跟踪每日P&L、熔断检查)
            risk_decision = self.risk_manager.update_daily(total_value, price_data, date)

            if self.strategy.should_rebalance(day_count):
                signals = self.strategy.generate_signals(price_data, date, self.positions)
                self._rebalance(price_data, date, signals, risk_decision)
                # 仅在调仓日打印风控告警
                if verbose and risk_decision.warnings:
                    for w in risk_decision.warnings:
                        print(f"  [{date.date()}] {w}")
            day_count += 1

        if verbose:
            print(f"回测完成，共 {day_count} 个交易日")
        return self._compile_results()

    def _compile_results(self):
        if not self.snapshots:
            return None
        values = pd.Series(
            [s.total_value for s in self.snapshots],
            index=pd.to_datetime([s.date for s in self.snapshots]),
        )
        return {
            "portfolio_values": values,
            "trades": self.trades,
            "snapshots": self.snapshots,
            "params": self.params,
            "strategy_params": self.strategy.params,
        }

