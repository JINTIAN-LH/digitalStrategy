"""
趋势跟踪策略 (Trend Following)
- MA均线金叉/死叉 + 趋势强度过滤
- 买入: MA快 > MA慢 且 价格 > MA快 且 趋势强度 > min_trend_strength
- 卖出: MA快 < MA慢
"""
import numpy as np
import pandas as pd
from config import TREND_FOLLOWING, ETF_UNIVERSE


class TrendFollowing:
    """趋势跟踪策略"""

    def __init__(self, params=None):
        default = TREND_FOLLOWING.copy()
        if params:
            default.update(params)
        self.params = default
        self.ma_fast = self.params["ma_fast"]
        self.ma_slow = self.params["ma_slow"]
        self.min_trend_strength = self.params["min_trend_strength"]
        self.top_k = self.params["top_k"]
        self.rebalance_days = self.params["rebalance_days"]
        self.lookback = self.ma_slow  # warmup

    # ================================================================
    #  趋势指标
    # ================================================================

    def _calc_trend(self, close_series):
        """计算趋势方向和强度

        Returns:
            (trend_up: bool, trend_strength: float, ma_fast_val: float, ma_slow_val: float)
        """
        if len(close_series) < self.ma_slow:
            return False, 0.0, np.nan, np.nan

        ma_fast_val = close_series.iloc[-self.ma_fast:].mean()
        ma_slow_val = close_series.iloc[-self.ma_slow:].mean()

        if np.isnan(ma_fast_val) or np.isnan(ma_slow_val) or ma_slow_val == 0:
            return False, 0.0, ma_fast_val, ma_slow_val

        trend_up = ma_fast_val > ma_slow_val
        trend_strength = abs(ma_fast_val - ma_slow_val) / ma_slow_val

        return trend_up, trend_strength, ma_fast_val, ma_slow_val

    def _prev_trend_up(self, close_series):
        """检查前一日的趋势方向（用于检测交叉）"""
        if len(close_series) < self.ma_slow + 1:
            return None
        prev_close = close_series.iloc[:-1]
        trend_up, _, _, _ = self._calc_trend(prev_close)
        return trend_up

    # ================================================================
    #  排名与信号
    # ================================================================

    def rank_etfs(self, price_data, current_date):
        """按趋势强度排名（上升趋势 + 强度越高越好）"""
        results = []

        for code, df in price_data.items():
            mask = df.index <= current_date
            close = df.loc[mask, "close"]

            if len(close) < self.ma_slow:
                continue

            trend_up, strength, ma_f, ma_s = self._calc_trend(close)
            current_price = close.iloc[-1]

            # 评分: 趋势方向 * 强度
            score = strength if trend_up else -strength

            results.append((code, score, {
                "trend_up": trend_up,
                "strength": strength,
                "ma_fast": ma_f,
                "ma_slow": ma_s,
                "price": current_price,
            }))

        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def generate_signals(self, price_data, current_date, holdings=None):
        """生成信号

        买入: 上升趋势 + 强度达标 + 价格在快线上方
        卖出: 趋势转空
        """
        holdings = holdings or {}
        ranked = self.rank_etfs(price_data, current_date)

        # 检查现有持仓的趋势
        for code in list(holdings.keys()):
            if code not in price_data:
                continue
            mask = price_data[code].index <= current_date
            close = price_data[code].loc[mask, "close"]
            trend_up, _, _, _ = self._calc_trend(close)
            if not trend_up:
                # 趋势转空 → 卖出
                holdings.pop(code, None)

        # 选出符合条件的新标的
        candidates = [
            (code, score, detail)
            for code, score, detail in ranked
            if detail["trend_up"]
            and detail["strength"] >= self.min_trend_strength
            and detail["price"] >= detail["ma_fast"]
        ]

        if not candidates:
            return {}

        selected = candidates[: self.top_k]
        weight = 1.0 / len(selected)
        signals = {code: weight for code, _, _ in selected}

        return signals

    def should_rebalance(self, trading_day_index):
        return trading_day_index % self.rebalance_days == 0

    # ================================================================
    #  排名报告
    # ================================================================

    def get_ranking_report(self, price_data, current_date, top_n=10):
        ranked = self.rank_etfs(price_data, current_date)
        name_map = {etf["code"]: etf["name"] for etf in ETF_UNIVERSE}

        report = []
        for i, (code, score, detail) in enumerate(ranked[:top_n]):
            trend_up = detail["trend_up"]
            strength = detail["strength"]

            if trend_up and strength >= self.min_trend_strength:
                signal = "买入" if i < self.top_k else "关注"
            elif trend_up:
                signal = "趋势弱"
            else:
                signal = "观望"

            report.append({
                "排名": i + 1,
                "代码": code,
                "名称": name_map.get(code, "未知"),
                "趋势": "↑" if trend_up else "↓",
                "强度": f"{strength:.2%}",
                "快线": f"{detail['ma_fast']:.3f}",
                "慢线": f"{detail['ma_slow']:.3f}",
                "信号": signal,
            })

        return pd.DataFrame(report)
