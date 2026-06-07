"""
行业轮动 + 资金流向策略 (Sector Rotation + Capital Flow)
- 相对强度: ETF vs 等权基准的超额收益
- 资金流向: 基于典型价格×成交量的资金流入比例
- 综合得分 = RS权重 × 相对强度 + MF权重 × 资金流
"""
import numpy as np
import pandas as pd
from config import SECTOR_ROTATION, ETF_UNIVERSE


class SectorRotation:
    """行业轮动 + 资金流向策略"""

    def __init__(self, params=None):
        default = SECTOR_ROTATION.copy()
        if params:
            default.update(params)
        self.params = default
        self.rs_lookback = self.params["rs_lookback"]
        self.mf_lookback = self.params["mf_lookback"]
        self.rs_weight = self.params["rs_weight"]
        self.mf_weight = self.params["mf_weight"]
        self.top_k = self.params["top_k"]
        self.rebalance_days = self.params["rebalance_days"]
        self.lookback = max(self.rs_lookback, self.mf_lookback)

    # ================================================================
    #  相对强度
    # ================================================================

    def _calc_relative_strength(self, etf_close, benchmark_close):
        """计算ETF相对于基准的强度

        rs > 0 → ETF跑赢基准; rs < 0 → ETF跑输基准
        """
        if len(etf_close) < self.rs_lookback + 1:
            return np.nan
        if len(benchmark_close) < self.rs_lookback + 1:
            return np.nan

        etf_ret = (etf_close.iloc[-1] / etf_close.iloc[-self.rs_lookback - 1]) - 1
        bm_ret = (benchmark_close.iloc[-1] / benchmark_close.iloc[-self.rs_lookback - 1]) - 1

        return etf_ret - bm_ret  # 超额收益

    # ================================================================
    #  资金流向 (Money Flow)
    # ================================================================

    def _calc_money_flow(self, df):
        """计算资金流向指标

        正资金流占比 = 上涨日资金流 / 总资金流
        > 0.5 → 资金净流入; < 0.5 → 资金净流出
        """
        if len(df) < self.mf_lookback + 1:
            return np.nan

        recent = df.iloc[-self.mf_lookback:]

        if "high" not in recent.columns or "low" not in recent.columns:
            return np.nan

        typical_price = (recent["high"] + recent["low"] + recent["close"]) / 3
        money_flow = typical_price * recent["volume"]

        up_days = recent["close"].diff() > 0
        positive_mf = money_flow[up_days].sum()
        total_mf = money_flow.sum()

        if total_mf <= 0:
            return 0.5

        return positive_mf / total_mf

    # ================================================================
    #  构建等权基准
    # ================================================================

    def _build_benchmark(self, price_data, current_date):
        """用所有ETF的等权平均作为基准"""
        all_closes = []
        for df in price_data.values():
            mask = df.index <= current_date
            close = df.loc[mask, "close"]
            if len(close) >= self.rs_lookback + 1:
                # 归一化到同一起点
                all_closes.append(close / close.iloc[0])
        if not all_closes:
            return None
        benchmark = pd.concat(all_closes, axis=1).mean(axis=1)
        return benchmark

    # ================================================================
    #  排名与信号
    # ================================================================

    def rank_etfs(self, price_data, current_date):
        """按综合得分排名"""
        benchmark = self._build_benchmark(price_data, current_date)
        results = []

        for code, df in price_data.items():
            mask = df.index <= current_date
            close = df.loc[mask, "close"]

            if len(close) < self.lookback + 1:
                continue

            # 相对强度
            rs = np.nan
            if benchmark is not None:
                # 对齐 benchmark 的日期
                bm_aligned = benchmark[benchmark.index <= current_date]
                if len(bm_aligned) >= self.rs_lookback + 1:
                    rs = self._calc_relative_strength(close, bm_aligned)

            # 资金流向
            mf_data = df.loc[mask]
            mf = self._calc_money_flow(mf_data)

            # 综合评分
            rs_val = rs if not np.isnan(rs) else 0
            mf_val = (mf - 0.5) * 2 if not np.isnan(mf) else 0  # 归一化到 [-1, 1]

            score = rs_val * self.rs_weight + mf_val * self.mf_weight

            results.append((code, score, {
                "rs": rs_val,
                "mf_pct": mf if not np.isnan(mf) else 0.5,
            }))

        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def generate_signals(self, price_data, current_date, holdings=None):
        """生成信号: 买入综合得分最高的 Top K"""
        ranked = self.rank_etfs(price_data, current_date)

        if not ranked:
            return {}

        # 只买得分为正的标的
        positive = [
            (code, score, detail)
            for code, score, detail in ranked
            if score > 0
        ]

        if not positive:
            return {}

        selected = positive[: self.top_k]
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
            if score > 0 and i < self.top_k:
                signal = "买入"
            elif score > 0:
                signal = "关注"
            else:
                signal = "观望"

            report.append({
                "排名": i + 1,
                "代码": code,
                "名称": name_map.get(code, "未知"),
                "综合得分": f"{score:.4f}",
                "相对强度": f"{detail['rs']:.2%}",
                "资金流": f"{detail['mf_pct']:.2%}",
                "信号": signal,
            })

        return pd.DataFrame(report)
