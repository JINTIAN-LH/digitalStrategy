"""
CVaR风控管理器 — 对标幻方第三层风控架构
全量化硬性风控，模型自动执行，无主观干预
"""
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from config import RISK


@dataclass
class RiskDecision:
    """风控决策 — 每次调仓前由RiskManager生成"""
    allow_new_positions: bool = True
    max_total_position_pct: float = 0.75       # 总仓位上限
    max_single_position_pct: float = 0.18      # 单ETF仓位上限
    max_etfs_held: int = 5                     # 最大持仓数
    stop_losses_triggered: list = field(default_factory=list)  # 触发止损的ETF代码
    circuit_breaker_active: bool = False
    observation_mode: bool = False
    warnings: list = field(default_factory=list)


class RiskManager:
    """CVaR风控管理器 — 对标幻方第三层"""

    def __init__(self, params=None):
        self.params = params or RISK

        # 账户状态追踪
        self.peak_value = 0.0
        self.last_total_value = 0.0
        self.daily_pnl_history = deque(maxlen=5)  # 保留5天用于3日累计计算
        self.daily_values_history = deque(maxlen=252)  # 用于波动率分位计算

        # 熔断 / 观察状态
        self.in_circuit_breaker = False
        self.circuit_breaker_days_remaining = 0
        self.in_observation = False
        self.observation_days_remaining = 0
        self._drawdown_protection_active = False

        # 市场波动率历史 (用于分位计算)
        self.market_vol_history = deque(maxlen=252)

        # 单ETF入场价追踪 (用于止损)
        self.entry_prices = {}   # {code: weighted_avg_entry_price}
        self.entry_dates = {}    # {code: entry_date_str}

        # 风控日志
        self.alerts = []
        self.daily_log = []
        self._last_warnings = set()  # 用于去重

    # ================================================================
    #  每日更新 (每个交易日收盘后调用)
    # ================================================================

    def update_daily(self, total_value, price_data, date):
        """每日收盘后更新风控状态，返回RiskDecision"""
        date_str = str(date.date()) if hasattr(date, 'date') else str(date)

        # 初始化
        if self.last_total_value == 0:
            self.last_total_value = total_value
            self.peak_value = total_value

        # 计算日收益率
        daily_return = (total_value - self.last_total_value) / self.last_total_value if self.last_total_value > 0 else 0
        self.daily_pnl_history.append(daily_return)
        self.daily_values_history.append(total_value)

        # 更新峰值
        if total_value > self.peak_value:
            self.peak_value = total_value

        # 计算当前回撤
        drawdown = (self.peak_value - total_value) / self.peak_value if self.peak_value > 0 else 0

        # 更新市场波动率历史
        market_vol = self._compute_market_volatility(price_data, date)
        if market_vol is not None and not np.isnan(market_vol):
            self.market_vol_history.append(market_vol)

        # 检查熔断条件
        decision = RiskDecision()

        # 1. 最大回撤清仓保护 (含恢复机制)
        if drawdown >= self.params["max_drawdown_pct"]:
            decision.allow_new_positions = False
            decision.max_total_position_pct = 0.0
            self._drawdown_protection_active = True
            decision.warnings.append(f"[风控] 最大回撤{drawdown:.2%}触发清仓保护")
            self.alerts.append(f"[{date_str}] 清仓保护触发: 回撤{drawdown:.2%}")
        elif self._drawdown_protection_active and drawdown < self.params["max_drawdown_pct"] * 0.5:
            # 回撤恢复到阈值一半以下 → 解除保护
            self._drawdown_protection_active = False
            decision.warnings.append(f"[风控] 回撤恢复至{drawdown:.2%}, 解除清仓保护")

        # 2. 单日熔断检查
        if abs(daily_return) >= self.params["daily_loss_circuit_breaker"] and daily_return < 0:
            decision.allow_new_positions = False
            decision.max_total_position_pct = self.params["circuit_breaker_reduce_to"]
            decision.circuit_breaker_active = True
            self.in_circuit_breaker = True
            self.circuit_breaker_days_remaining = 1
            decision.warnings.append(
                f"[风控] 单日回撤{daily_return:.2%}触发熔断! 总仓位降至{decision.max_total_position_pct:.0%}"
            )
            self.alerts.append(f"[{date_str}] 熔断触发: 日回撤{daily_return:.2%}")

        # 3. 连续3日累计回撤检查
        if len(self.daily_pnl_history) >= 3:
            cum_3d = (1 + np.array(list(self.daily_pnl_history)[-3:])).prod() - 1
            if cum_3d <= -self.params["cumulative_loss_3day"]:
                decision.allow_new_positions = False
                decision.max_total_position_pct = self.params["observation_reduce_to"]
                decision.observation_mode = True
                self.in_observation = True
                self.observation_days_remaining = self.params["observation_days"]
                decision.warnings.append(
                    f"[风控] 连续3日累计回撤{cum_3d:.2%}触发观察期! 仓位降至{decision.max_total_position_pct:.0%}"
                )
                self.alerts.append(f"[{date_str}] 观察期触发: 3日累计回撤{cum_3d:.2%}")

        # 4. 熔断/观察期持续
        if self.in_circuit_breaker and not decision.circuit_breaker_active:
            self.circuit_breaker_days_remaining -= 1
            if self.circuit_breaker_days_remaining <= 0:
                self.in_circuit_breaker = False
            else:
                decision.allow_new_positions = False
                decision.max_total_position_pct = self.params["circuit_breaker_reduce_to"]
                decision.circuit_breaker_active = True

        if self.in_observation and not decision.observation_mode:
            self.observation_days_remaining -= 1
            if self.observation_days_remaining <= 0:
                self.in_observation = False
            else:
                decision.allow_new_positions = False
                decision.max_total_position_pct = self.params["observation_reduce_to"]
                decision.observation_mode = True

        # 5. 波动率分位 → 仓位上限
        vol_pct = self._compute_volatility_percentile()
        if vol_pct is not None:
            if vol_pct > 0.90:
                vol_cap = self.params["vol_90th_pct_max_position"]
            elif vol_pct > 0.50:
                vol_cap = self.params["vol_50_90_pct_max_position"]
            else:
                vol_cap = self.params["vol_below_50_pct_max_position"]
            # 取波动率上限和当前决策上限的更严格值
            decision.max_total_position_pct = min(decision.max_total_position_pct, vol_cap)

        # 6. 单ETF上限 & 最大持仓数
        decision.max_single_position_pct = self.params["max_single_etf_pct"]
        decision.max_etfs_held = self.params["max_etfs_held"]

        # 记录日志
        self.daily_log.append({
            "date": date_str,
            "total_value": total_value,
            "daily_return": daily_return,
            "drawdown": drawdown,
            "market_vol_percentile": vol_pct,
            "allow_new": decision.allow_new_positions,
            "max_position": decision.max_total_position_pct,
            "circuit_breaker": decision.circuit_breaker_active,
            "observation": decision.observation_mode,
        })

        # 去重: 只在状态变化时报告
        current_warnings = set(decision.warnings)
        decision.warnings = [w for w in decision.warnings if w not in self._last_warnings]
        self._last_warnings = current_warnings

        self.last_total_value = total_value
        return decision

    # ================================================================
    #  调仓前约束 (apply_pre_trade_constraints)
    # ================================================================

    def apply_pre_trade_constraints(self, target_weights, total_value, price_data, date):
        """Apply CVaR pre-trade constraints. Supports long-short: uses absolute weight."""
        if not target_weights:
            return {}

        # 1. Single ETF cap (by absolute weight, preserves sign)
        max_single = self.params["max_single_etf_pct"]
        constrained = {}
        for code, weight in target_weights.items():
            if abs(weight) > max_single:
                constrained[code] = max_single if weight >= 0 else -max_single
            else:
                constrained[code] = weight

        # 2. Max 5 ETFs (sort by absolute weight)
        if len(constrained) > self.params["max_etfs_held"]:
            sorted_codes = sorted(constrained, key=lambda c: abs(constrained[c]), reverse=True)
            constrained = {c: constrained[c] for c in sorted_codes[:self.params["max_etfs_held"]]}

        # 3. Total gross exposure cap
        total_weight = sum(abs(w) for w in constrained.values())
        max_position = self.params["vol_below_50_pct_max_position"]
        if self.in_circuit_breaker:
            max_position = self.params["circuit_breaker_reduce_to"]
        elif self.in_observation:
            max_position = self.params["observation_reduce_to"]

        if total_weight > max_position:
            scale = max_position / total_weight
            constrained = {k: v * scale for k, v in constrained.items()}

        return constrained

    # ================================================================
    #  止损检查 (每个持仓在调仓前检查)
    # ================================================================

    def check_position_stop_loss(self, code, entry_price, current_price, etf_volatility):
        """检查单只ETF是否触发波动率自适应止损
        Returns: (triggered: bool, stop_pct: float)
        """
        if entry_price <= 0 or current_price <= 0:
            return False, 0.0

        # 波动率自适应止损阈值
        if etf_volatility < self.params["vol_low_threshold"]:
            stop_pct = self.params["stop_loss_low_vol"]
        elif etf_volatility > self.params["vol_high_threshold"]:
            stop_pct = self.params["stop_loss_high_vol"]
        else:
            # 线性插值
            ratio = (etf_volatility - self.params["vol_low_threshold"]) / (
                self.params["vol_high_threshold"] - self.params["vol_low_threshold"]
            )
            stop_pct = self.params["stop_loss_low_vol"] + ratio * (
                self.params["stop_loss_high_vol"] - self.params["stop_loss_low_vol"]
            )

        loss_pct = (current_price - entry_price) / entry_price
        triggered = loss_pct <= -stop_pct

        if triggered:
            self.alerts.append(
                f"[止损] {code} 亏损{loss_pct:.2%} (阈值{stop_pct:.2%}, 波动率{etf_volatility:.2%})"
            )

        return triggered, stop_pct

    def update_entry_price(self, code, new_shares, price, existing_shares=0):
        """更新加权平均入场价"""
        if existing_shares > 0 and code in self.entry_prices:
            old_entry = self.entry_prices[code]
            old_total = existing_shares
            new_total = old_total + new_shares
            self.entry_prices[code] = (old_entry * old_total + price * new_shares) / new_total
        else:
            self.entry_prices[code] = price

    def remove_entry_price(self, code):
        """清仓时移除入场价记录"""
        self.entry_prices.pop(code, None)
        self.entry_dates.pop(code, None)

    # ================================================================
    #  内部计算
    # ================================================================

    def _compute_market_volatility(self, price_data, date):
        """计算全市场等权平均年化波动率"""
        volatilities = []
        for code, df in price_data.items():
            if df is None or df.empty:
                continue
            mask = df.index <= date
            close = df.loc[mask, "close"]
            if len(close) < self.params["volatility_lookback"] + 1:
                continue
            returns = close.pct_change().dropna().iloc[-self.params["volatility_lookback"]:]
            if len(returns) < 5:
                continue
            vol = returns.std() * np.sqrt(252)
            if not np.isnan(vol) and vol > 0:
                volatilities.append(vol)

        if not volatilities:
            return None
        return np.mean(volatilities)

    def _compute_volatility_percentile(self):
        """计算当前市场波动率在历史中的分位数"""
        if len(self.market_vol_history) < 20:
            return None
        current_vol = self.market_vol_history[-1]
        if current_vol is None or np.isnan(current_vol):
            return None
        percentile = (np.array(self.market_vol_history) < current_vol).mean()
        return float(percentile)

    # ================================================================
    #  状态查询
    # ================================================================

    def get_circuit_breaker_weights(self, positions, price_data, date):
        """熔断期间：返回强制减仓后的权重
        等比例缩减所有持仓至目标仓位
        """
        if not positions:
            return {}

        if self.in_observation:
            target_total_pct = self.params["observation_reduce_to"]
        elif self.in_circuit_breaker:
            target_total_pct = self.params["circuit_breaker_reduce_to"]
        else:
            return {}

        # 等比例缩减
        total_value = sum(
            shares * self._get_price(price_data, code, date)
            for code, shares in positions.items()
        )
        reduced = {}
        for code, shares in positions.items():
            price = self._get_price(price_data, code, date)
            if price and total_value > 0:
                reduced[code] = (shares * price / total_value) * target_total_pct
        return reduced

    def _get_price(self, price_data, code, date):
        df = price_data.get(code)
        if df is None or date not in df.index:
            return None
        return float(df.loc[date, "close"])

    def get_status_report(self):
        """风控状态报告"""
        return {
            "peak_value": self.peak_value,
            "last_value": self.last_total_value,
            "circuit_breaker_active": self.in_circuit_breaker,
            "observation_mode": self.in_observation,
            "market_vol_percentile": self._compute_volatility_percentile(),
            "alerts": list(self.alerts[-20:]),  # 最近20条
        }
