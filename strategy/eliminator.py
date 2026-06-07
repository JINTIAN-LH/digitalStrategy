"""
策略自动淘汰机制 — 对标幻方策略熔断前置逻辑
- 近2月连续回撤>8% → 自动剔除失效策略
- 每月检查，自动标记淘汰状态
"""
import numpy as np
import pandas as pd


class StrategyEliminator:
    """策略熔断淘汰器 — 对标幻方"""

    def __init__(self, threshold_drawdown=0.08, consecutive_months=2):
        self.threshold = threshold_drawdown
        self.consecutive_months = consecutive_months
        self.eliminated = {}      # {strategy_name: elimination_date}
        self.monthly_returns = {}  # {strategy_name: pd.Series}

    def record_monthly_returns(self, name, portfolio_values):
        """记录策略的月度收益序列"""
        daily_returns = portfolio_values.pct_change().dropna()
        monthly = daily_returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
        self.monthly_returns[name] = monthly

    def check_elimination(self, name):
        """检查策略是否应被淘汰
        Returns: (should_eliminate: bool, reason: str)
        """
        if name not in self.monthly_returns:
            return False, ""

        monthly = self.monthly_returns[name]
        if len(monthly) < self.consecutive_months:
            return False, ""

        # 检查所有滚动N月窗口
        for i in range(len(monthly) - self.consecutive_months + 1):
            window = monthly.iloc[i:i + self.consecutive_months]
            cum_return = (1 + window).prod() - 1
            if cum_return < -self.threshold:
                reason = (f"近{self.consecutive_months}月累计回撤{cum_return:.2%} "
                          f"(阈值{self.threshold:.0%}) — 期间: {window.index[0].date()}~{window.index[-1].date()}")
                return True, reason

        return False, ""

    def run_elimination_check(self):
        """对所有已记录策略运行淘汰检查
        Returns: dict[name -> (eliminated, reason)]
        """
        results = {}
        for name in self.monthly_returns:
            should_elim, reason = self.check_elimination(name)
            if should_elim:
                self.eliminated[name] = reason
            results[name] = (should_elim, reason)
        return results

    def get_active_strategies(self, all_strategies):
        """返回尚未被淘汰的策略列表"""
        return [s for s in all_strategies if s not in self.eliminated]

    def get_status_report(self):
        """淘汰状态报告"""
        report = {
            "total_tracked": len(self.monthly_returns),
            "eliminated": len(self.eliminated),
            "active": len(self.monthly_returns) - len(self.eliminated),
            "eliminated_details": dict(self.eliminated),
        }
        return report
