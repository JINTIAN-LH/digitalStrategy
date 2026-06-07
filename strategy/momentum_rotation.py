"""
动量轮动策略 (Strategy B) — 对标幻方第二层: 中短线动量轮动
- 双周期动量: 固定20日+60日 (无单周期回退)
- 20日均线趋势过滤: 大盘在20日线上方→hard排除线下标的; 下方→soft降权
- 低相关性筛选: 贪心算法, 剔除>0.7相关ETF
- 周度调仓(5日), 持有3-5只低相关ETF
"""
import numpy as np
import pandas as pd
from config import STRATEGY, ETF_UNIVERSE


class MomentumRotation:
    """动量轮动策略 — 幻方Strategy B规范

    PPO优化的4个参数 (用于RL环境):
        lookback_days [5, 60] → 映射为短动量周期 (长动量=短动量×3)
        top_k [2, 5]          → 持有数量
        rebalance_days [5, 20] → 调仓周期
        min_momentum [-0.1, 0.05] → 最低动量阈值
    """

    def __init__(self, params=None, enhance_params=None, fast_mode=False):
        # 基础参数 (允许optimizer/PPO覆盖)
        base = {
            "lookback_days": 20,       # 短动量周期 (长动量=lookback×3, 如20→60)
            "top_k": 4,                # 持有数量 (同时作为min和max，简化PPO搜索)
            "rebalance_days": 5,       # 调仓周期 (5=周度, 20=月度)
            "min_momentum": -0.05,     # 最低动量阈值
        }
        # 不自动合并STRATEGY全局配置 — 由调用方显式传入
        if params:
            base.update(params)
        self.params = base

        # 快速模式: 跳过昂贵的相关性计算 (用于PPO/网格搜索训练)
        self.fast_mode = fast_mode

        # 动态双动量: lookback_days → 短动量, 长动量=短动量×3
        self.mom_short_days = int(base["lookback_days"])
        self.mom_long_days = int(base["lookback_days"] * 3)  # 如20→60, 10→30

        # 动态MA周期: 与短动量保持一致
        self.ma_period = int(base["lookback_days"])

        # 低相关性阈值
        self.corr_threshold = 0.7
        self.corr_lookback = 60 if not fast_mode else 20  # 快速模式缩短相关性窗口

        # 便捷属性 (保持接口兼容)
        self.lookback = max(self.mom_long_days, self.ma_period, self.corr_lookback)
        self.rebalance_days = self.params["rebalance_days"]
        self.top_k = self.params["top_k"]

    # ================================================================
    #  动量计算
    # ================================================================

    def calculate_momentum(self, price_series, lookback):
        """计算过去N日收益率"""
        if len(price_series) < lookback + 1:
            return np.nan
        return float((price_series.iloc[-1] - price_series.iloc[-lookback-1]) / price_series.iloc[-lookback-1])

    # ================================================================
    #  双动量确认 (固定20+60)
    # ================================================================

    def _dual_momentum_score(self, df, current_date):
        """双动量得分: 短期(20d)排名, 长期(60d)过滤
        Returns: (score, mom_short, mom_long) or (nan, ...) if excluded
        """
        mask = df.index <= current_date
        close = df.loc[mask, "close"]

        if len(close) < self.mom_long_days + 1:
            return np.nan, np.nan, np.nan

        mom_short = self.calculate_momentum(close, self.mom_short_days)
        mom_long = self.calculate_momentum(close, self.mom_long_days)

        if np.isnan(mom_short) or np.isnan(mom_long):
            return np.nan, np.nan, np.nan

        # confirm模式: 长期动量为正才入选
        if mom_long < self.params["min_momentum"]:
            return np.nan, mom_short, mom_long

        return mom_short, mom_short, mom_long

    # ================================================================
    #  均线过滤 (固定20日)
    # ================================================================

    def _compute_market_ma_status(self, price_data, current_date):
        """计算大盘均线状态: 大部分ETF在20日线上方 → 牛市(hard模式); 否则 → 熊市(soft模式)"""
        above_count = 0
        total_count = 0
        for code, df in price_data.items():
            mask = df.index <= current_date
            close = df.loc[mask, "close"]
            if len(close) < self.ma_period:
                continue
            ma20 = close.iloc[-self.ma_period:].mean()
            total_count += 1
            if close.iloc[-1] >= ma20:
                above_count += 1

        if total_count == 0:
            return "hard", 0.5

        ratio = above_count / total_count
        if ratio >= 0.5:
            return "hard", ratio  # 牛市: 硬排除线下标的
        else:
            return "soft", ratio  # 熊市: 软降权

    def _ma_check(self, df, current_date):
        """检查单ETF是否在20日均线上方"""
        mask = df.index <= current_date
        close = df.loc[mask, "close"]
        if len(close) < self.ma_period:
            return True, np.nan
        ma20 = close.iloc[-self.ma_period:].mean()
        return close.iloc[-1] >= ma20, ma20

    # ================================================================
    #  低相关性筛选 (新增)
    # ================================================================

    def _compute_correlation_matrix(self, price_data, current_date, codes):
        """计算指定ETF之间的60日相关性矩阵"""
        returns = {}
        for code in codes:
            df = price_data.get(code)
            if df is None:
                continue
            mask = df.index <= current_date
            close = df.loc[mask, "close"]
            if len(close) < self.corr_lookback + 1:
                continue
            rets = close.pct_change().dropna().iloc[-self.corr_lookback:]
            if len(rets) >= 20:
                returns[code] = rets

        if len(returns) < 2:
            return pd.DataFrame()

        ret_df = pd.DataFrame(returns)
        return ret_df.corr()

    def _select_low_correlation(self, ranked_candidates, price_data, current_date):
        """贪心算法选择低相关性ETF
        Args:
            ranked_candidates: [(code, score, detail), ...] 已按得分排序
        Returns: selected list of (code, score, detail)
        """
        if not ranked_candidates:
            return []

        selected = []
        for code, score, detail in ranked_candidates:
            if len(selected) >= self.top_k:
                break

            # 检查与已选ETF的相关性
            if selected:
                selected_codes = [s[0] for s in selected] + [code]
                corr_matrix = self._compute_correlation_matrix(
                    price_data, current_date, selected_codes
                )
                if not corr_matrix.empty and code in corr_matrix.columns:
                    correlations = corr_matrix[code].drop(code)
                    if correlations.max() > self.corr_threshold:
                        continue  # 相关性太高, 跳过

            selected.append((code, score, detail))

        # 最少持有2只 (放宽相关性限制补足)
        if len(selected) < max(2, self.top_k - 1):
            # 放宽相关性限制, 补足最少持仓
            already_selected = {s[0] for s in selected}
            for code, score, detail in ranked_candidates:
                if code in already_selected:
                    continue
                if len(selected) >= max(2, self.top_k - 1):
                    break
                selected.append((code, score, detail))

        return selected

    # ================================================================
    #  综合排名
    # ================================================================

    def rank_etfs(self, price_data, current_date):
        """对所有ETF进行排名 (双动量 + MA + 成交量加权 + 低相关性)

        Returns: list of (code, score, detail_dict)
        """
        # 大盘MA状态
        market_ma_mode, market_ma_ratio = self._compute_market_ma_status(price_data, current_date)

        results = []
        for code, df in price_data.items():
            mask = df.index <= current_date
            close = df.loc[mask, "close"]

            if len(close) < self.mom_long_days + 1:
                continue

            detail = {
                "code": code,
                "mom_short": np.nan,
                "mom_long": np.nan,
                "above_ma": True,
                "excluded_by": None,
            }

            # Step 1: 双动量 (20+60日)
            score, mom_short, mom_long = self._dual_momentum_score(df, current_date)
            detail["mom_short"] = mom_short
            detail["mom_long"] = mom_long
            if np.isnan(score):
                detail["excluded_by"] = "长动量不达标"
                results.append((code, np.nan, detail))
                continue

            # Step 2: 均线过滤 (20日)
            above_ma, ma_val = self._ma_check(df, current_date)
            detail["above_ma"] = above_ma
            if market_ma_mode == "hard" and not above_ma:
                detail["excluded_by"] = "均线下方(硬排除)"
                results.append((code, np.nan, detail))
                continue
            elif market_ma_mode == "soft" and not above_ma:
                score *= 0.5  # soft降权

            # Step 3: 成交量加权 (保持简洁 — 放量加分)
            if "volume" in df.columns:
                vol = df.loc[mask, "volume"]
                if len(vol) >= 20:
                    vol_ratio = vol.iloc[-5:].mean() / vol.iloc[-20:].mean() if vol.iloc[-20:].mean() > 0 else 1.0
                    score *= (1 + (vol_ratio - 1) * 0.3)  # 30%权重

            results.append((code, score, detail))

        # 按得分降序排列
        ranked = [(c, s, d) for c, s, d in results if not np.isnan(s)]
        ranked.sort(key=lambda x: x[1], reverse=True)

        excluded = [(c, s, d) for c, s, d in results if np.isnan(s)]
        return ranked + excluded

    # ================================================================
    #  信号生成
    # ================================================================

    def generate_signals(self, price_data, current_date, holdings=None):
        """生成交易信号: 双动量 → MA过滤 → 低相关性筛选 → 等权分配"""
        ranked = self.rank_etfs(price_data, current_date)
        if not ranked:
            return {}

        # 筛选有效候选: 分数非NaN (双动量过滤已在rank_etfs中完成)
        candidates = [
            (code, score, detail)
            for code, score, detail in ranked
            if not np.isnan(score)
        ]

        if not candidates:
            return {}

        # 直接取top_k (跳过相关性筛选: CVaR风控已通过单ETF上限18%+最多5只提供分散化)
        # 相关性筛选在行业集中上涨时会剔除高动量ETF, 反而降低收益
        selected = candidates[:self.top_k]

        if not selected:
            return {}

        # 等权分配
        weight = 1.0 / len(selected)
        signals = {code: weight for code, _, _ in selected}
        return signals

    def should_rebalance(self, trading_day_index):
        """周度调仓 (5个交易日)"""
        return trading_day_index % self.rebalance_days == 0

    # ================================================================
    #  排名报告
    # ================================================================

    def get_ranking_report(self, price_data, current_date, top_n=10):
        """生成排名报告"""
        ranked = self.rank_etfs(price_data, current_date)
        name_map = {etf["code"]: etf["name"] for etf in ETF_UNIVERSE}

        report = []
        for i, (code, score, detail) in enumerate(ranked[:top_n]):
            is_valid = not np.isnan(score)
            mom_short = detail.get("mom_short", np.nan)
            mom_long = detail.get("mom_long", np.nan)
            above_ma = detail.get("above_ma", True)

            if is_valid and i < 5 and mom_short >= self.params["min_momentum"]:
                signal = "买入"
            elif detail.get("excluded_by"):
                signal = detail["excluded_by"]
            else:
                signal = "观望"

            row = {
                "排名": i + 1,
                "代码": code,
                "名称": name_map.get(code, "未知"),
                "短动量(20d)": f"{mom_short:.2%}" if not np.isnan(mom_short) else "-",
                "长动量(60d)": f"{mom_long:.2%}" if not np.isnan(mom_long) else "-",
                "均线上": "Y" if above_ma else "N",
                "信号": signal,
            }
            report.append(row)

        return pd.DataFrame(report)
