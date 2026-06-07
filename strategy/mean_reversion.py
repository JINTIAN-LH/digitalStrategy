"""
均值回归策略 (Strategy C) — 对标幻方第二层: 超跌均值修复
- 双条件触发: 近10日板块跌幅>18% + RSI14<28
- 分批入场: 首次信号40%仓位, 再跌5%补至满仓
- 波动率自适应止损 (通过RiskManager)
- 5日反弹>8%止盈
- 最长持有20天
"""
import numpy as np
import pandas as pd
from config import MEAN_REVERSION, ETF_UNIVERSE


class MeanReversion:
    """超跌均值修复策略 — 幻方Strategy C规范"""

    def __init__(self, params=None):
        base = MEAN_REVERSION.copy()
        if params:
            base.update(params)
        self.params = base

        # 触发条件 (幻方规范)
        self.drop_threshold = -0.18       # 10日跌幅超过18%
        self.drop_days = 10
        self.rsi_period = 14
        self.rsi_threshold = 28           # RSI低于28

        # 分批入场
        self.first_entry_pct = 0.40       # 首次入场40%
        self.second_entry_drop = 0.05     # 再跌5%触发补仓

        # 退出条件
        self.bounce_exit = 0.08           # 5日反弹>8%止盈
        self.max_hold_days = 20           # 最长持有

        # 便捷属性
        self.lookback = max(self.drop_days, self.rsi_period, 20) + 5
        self.rebalance_days = self.params["rebalance_days"]

        # 持仓跟踪
        self._hold_days = {}              # {code: days_held}
        self._position_stage = {}         # {code: 0=无仓位, 1=首次入场, 2=满仓}
        self._entry_prices = {}           # {code: weighted_avg_price}

    def reset(self):
        """Reset mutable state — call before re-running backtests to avoid leakage."""
        self._hold_days.clear()
        self._position_stage.clear()
        self._entry_prices.clear()

    # ================================================================
    #  RSI计算
    # ================================================================

    def _calc_rsi(self, close):
        """Wilder's RSI"""
        if len(close) < self.rsi_period + 1:
            return np.nan
        delta = close.diff()
        gains = delta.clip(lower=0).iloc[-self.rsi_period:]
        losses = -delta.clip(upper=0).iloc[-self.rsi_period:]
        avg_gain = gains.mean()
        avg_loss = losses.mean()
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return float(100 - 100 / (1 + rs))

    # ================================================================
    #  排名和信号
    # ================================================================

    def rank_etfs(self, price_data, current_date):
        """按超跌程度排名: 跌幅越大 + RSI越低 → 分数越高"""
        results = []
        for code, df in price_data.items():
            mask = df.index <= current_date
            close = df.loc[mask, "close"]
            if len(close) < self.drop_days + 1:
                continue

            drop_10d = close.iloc[-1] / close.iloc[-self.drop_days-1] - 1
            rsi = self._calc_rsi(close)

            detail = {
                "code": code,
                "drop_10d": drop_10d,
                "rsi": rsi,
            }

            if np.isnan(rsi):
                results.append((code, np.nan, detail))
                continue

            score = -drop_10d * 100 + (30 - rsi) / 10
            results.append((code, score, detail))

        ranked = [(c, s, d) for c, s, d in results if not np.isnan(s)]
        ranked.sort(key=lambda x: x[1], reverse=True)
        excluded = [(c, s, d) for c, s, d in results if np.isnan(s)]
        return ranked + excluded

    def generate_signals(self, price_data, current_date, holdings=None):
        """生成交易信号:
        - 新入场: 10日跌幅>18% AND RSI<28 → 首批40%
        - 已持仓补仓: 首次入场后再跌5% → 补至满仓
        - 止盈: 5日涨幅>8%
        - 超时: 持有>20天
        """
        holdings = holdings or {}
        signals = {}

        # 先处理已持仓
        for code in list(holdings.keys()):
            if code not in self._hold_days:
                self._hold_days[code] = 0
                self._position_stage[code] = 1

            self._hold_days[code] += 1
            df = price_data.get(code)
            if df is None:
                continue

            mask = df.index <= current_date
            close = df.loc[mask, "close"]
            if len(close) < 6:
                continue

            # 止盈检查: 5日反弹>8%
            bounce_5d = close.iloc[-1] / close.iloc[-6] - 1
            if bounce_5d > self.bounce_exit:
                self._hold_days.pop(code, None)
                self._position_stage.pop(code, None)
                self._entry_prices.pop(code, None)
                continue

            # 超时检查
            if self._hold_days.get(code, 0) >= self.max_hold_days:
                self._hold_days.pop(code, None)
                self._position_stage.pop(code, None)
                self._entry_prices.pop(code, None)
                continue

            # 补仓检查: Stage 1 + 再跌5% → Stage 2
            if self._position_stage.get(code, 0) == 1:
                if code in self._entry_prices and self._entry_prices[code] > 0:
                    drop_from_entry = close.iloc[-1] / self._entry_prices[code] - 1
                    if drop_from_entry < -self.second_entry_drop:
                        self._position_stage[code] = 2
                        signals[code] = 0.33
                        continue

            # 保持现有仓位
            stage = self._position_stage.get(code, 1)
            weight = 0.33 * self.first_entry_pct if stage == 1 else 0.33
            signals[code] = weight

        # 新入场候选 (只选top_k=3只)
        candidates = []
        for code, df in price_data.items():
            if code in signals or code in holdings:
                continue

            mask = df.index <= current_date
            close = df.loc[mask, "close"]
            if len(close) < self.drop_days + 1:
                continue

            drop_10d = close.iloc[-1] / close.iloc[-self.drop_days-1] - 1
            rsi = self._calc_rsi(close)

            if drop_10d < self.drop_threshold and not np.isnan(rsi) and rsi < self.rsi_threshold:
                score = -drop_10d * 100 + (30 - rsi) / 10
                candidates.append((code, score))

        candidates.sort(key=lambda x: x[1], reverse=True)
        available_slots = self.params["top_k"] - len(signals)
        for code, _ in candidates[:max(0, available_slots)]:
            signals[code] = 0.33 * self.first_entry_pct
            self._hold_days[code] = 0
            self._position_stage[code] = 1
            # entry price tracked by engine's risk_manager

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
            is_valid = not np.isnan(score)
            drop = detail.get("drop_10d", np.nan)
            rsi = detail.get("rsi", np.nan)

            if is_valid and drop < self.drop_threshold and rsi < self.rsi_threshold:
                signal = "超跌买入"
            elif is_valid and drop < 0:
                signal = "观察(下跌中)"
            else:
                signal = "观望"

            row = {
                "排名": i + 1,
                "代码": code,
                "名称": name_map.get(code, "未知"),
                "10日跌幅": f"{drop:.2%}" if not np.isnan(drop) else "-",
                "RSI": f"{rsi:.1f}" if not np.isnan(rsi) else "-",
                "信号": signal,
            }
            report.append(row)

        return pd.DataFrame(report)
