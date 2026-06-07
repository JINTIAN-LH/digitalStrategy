"""
宏观敏感度因子库 (Macro Sensitivity Factor Pool)
~10个因子: 利率敏感度/期限利差/汇率敏感度/商品敏感度
基于价格-成交量代理计算 (无需外部宏观数据)
"""
import numpy as np
import pandas as pd


# ================================================================
#  宏观敏感度原始函数
# ================================================================

def macro_rate_sensitivity(close, lookback):
    """利率敏感度代理: 高估值(高PE)板块对利率更敏感
    使用滚动波动率与收益的比率作为利率敏感度代理
    """
    if len(close) < lookback + 2:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    # 负收益波动率 / 总波动率 = 利率敏感度代理
    down_rets = rets[rets < 0]
    if len(down_rets) < 5 or rets.std() == 0:
        return None
    return float(down_rets.std() / rets.std())


def macro_term_spread_sensitivity(close, lookback):
    """期限利差敏感度代理: 趋势强度vs波动率的比率
    强趋势+低波动=对期限利差不敏感 (短久期特征)
    弱趋势+高波动=对期限利差敏感 (长久期特征)
    """
    if len(close) < lookback + 2:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    if rets.std() == 0:
        return None
    # 负自相关程度 = 久期代理
    ac = rets.autocorr(1) if len(rets) > 1 else 0
    # 正自相关=趋势, 负自相关=均值回归(长久期)
    return float(-ac)  # 正值=长久期特征


def macro_dollar_sensitivity(close, market_close, lookback):
    """汇率敏感度代理: 相对市场的超额波动
    非大盘板块通常对汇率更敏感
    """
    if len(close) < lookback + 2 or len(market_close) < lookback + 2:
        return None
    etf_rets = close.pct_change().dropna().iloc[-lookback:]
    mkt_rets = market_close.pct_change().dropna().iloc[-lookback:]
    common_idx = etf_rets.index.intersection(mkt_rets.index)
    if len(common_idx) < lookback // 2:
        return None
    etf = etf_rets.loc[common_idx]
    mkt = mkt_rets.loc[common_idx]
    # 残差波动率 = 汇率敏感度代理
    if mkt.std() == 0:
        return None
    beta = etf.cov(mkt) / mkt.var()
    residual = etf - beta * mkt
    return float(residual.std() * np.sqrt(252))


def macro_commodity_sensitivity(close, lookback):
    """商品敏感度代理: 价格趋势中的跳跃成分
    资源类ETF容易受商品价格跳空影响
    """
    if len(close) < lookback + 2:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    if rets.std() == 0:
        return None
    # 异常大波动日的占比
    threshold = rets.std() * 2.0
    jump_days = (rets.abs() > threshold).sum()
    return float(jump_days / len(rets))


def macro_inflation_sensitivity(close, volume, lookback):
    """通胀敏感度代理: 量价同时扩张=通胀预期驱动"""
    if len(close) < lookback + 2:
        return None
    price_chg = close.pct_change().dropna().iloc[-lookback:]
    vol_chg = volume.pct_change().dropna()
    common_idx = price_chg.index.intersection(vol_chg.index)
    if len(common_idx) < lookback // 2:
        return None
    p = price_chg.loc[common_idx]
    v = vol_chg.loc[common_idx]
    # 量价同向程度=通胀敏感度
    both_positive = ((p > 0) & (v > 0)).sum()
    both_negative = ((p < 0) & (v < 0)).sum()
    total = len(p)
    return float((both_positive + both_negative) / total)


def macro_regime_indicator(close, lookback):
    """宏观区间指标: 滚动夏普的稳定性
    夏普稳定=宏观平稳, 夏普剧烈变化=宏观拐点
    """
    if len(close) < lookback * 2 + 2:
        return None
    # 滚动夏普的变化
    rets = close.pct_change().dropna()
    n_windows = min(12, len(rets) // (lookback // 2))
    if n_windows < 2:
        return None
    sharpes = []
    step = lookback // 2
    for i in range(n_windows):
        start = max(0, len(rets) - (i + 1) * step)
        end = max(0, len(rets) - i * step)
        w_rets = rets.iloc[start:end] if start < end else rets.iloc[end:start]
        if len(w_rets) > 5 and w_rets.std() > 0:
            sharpes.append(w_rets.mean() / w_rets.std())
    if len(sharpes) < 2:
        return None
    return float(np.std(sharpes))  # 夏普波动=宏观不确定性


def macro_growth_value_rotation(close, lookback):
    """成长/价值轮动代理: 长周期动量vs短周期反转的差异
    正值=成长风格占优, 负值=价值风格占优
    """
    if len(close) < lookback * 2 + 2:
        return None
    long_mom = close.iloc[-1] / close.iloc[-lookback - 1] - 1
    short_rev = -(close.iloc[-1] / close.iloc[-lookback // 3 - 1] - 1)
    return float(long_mom - short_rev)


# ================================================================
#  MacroFactorLibrary
# ================================================================

class MacroFactorLibrary:
    """宏观敏感度因子库"""

    def __init__(self):
        self.factors = self._register_factors()

    def _register_factors(self):
        """注册 ~10个宏观敏感度因子"""
        factors = {}

        for lb in [20, 60]:
            factors[f"macro_rate_sens_{lb}d"] = (
                lambda df, lb=lb: macro_rate_sensitivity(df["close"], lb),
                f"利率敏感度 {lb}日",
            )
            factors[f"macro_term_sens_{lb}d"] = (
                lambda df, lb=lb: macro_term_spread_sensitivity(df["close"], lb),
                f"期限利差敏感度 {lb}日",
            )
            factors[f"macro_commodity_sens_{lb}d"] = (
                lambda df, lb=lb: macro_commodity_sensitivity(df["close"], lb),
                f"商品敏感度 {lb}日",
            )

        for lb in [20, 60]:
            factors[f"macro_inflation_sens_{lb}d"] = (
                lambda df, lb=lb: macro_inflation_sensitivity(df["close"], df["volume"], lb),
                f"通胀敏感度 {lb}日",
            )

        factors["macro_regime_20d"] = (
            lambda df: macro_regime_indicator(df["close"], 20),
            "宏观区间指标",
        )
        factors["macro_regime_60d"] = (
            lambda df: macro_regime_indicator(df["close"], 60),
            "宏观区间指标 60日",
        )

        for lb in [20, 60]:
            factors[f"macro_growth_value_{lb}d"] = (
                lambda df, lb=lb: macro_growth_value_rotation(df["close"], lb),
                f"成长/价值轮动 {lb}日",
            )

        return factors

    def get_factor_names(self):
        return list(self.factors.keys())

    def get_factor_count(self):
        return len(self.factors)

    def compute_factor(self, name, df, benchmark_df=None):
        """计算单个宏观因子"""
        if name not in self.factors:
            return None
        func, desc = self.factors[name]
        try:
            if "dollar" in name:
                if benchmark_df is not None:
                    return func(df, benchmark_df)
                return None
            return func(df)
        except Exception:
            return None

    def compute_all(self, price_data, current_date, benchmark_code=None):
        """计算所有宏观因子"""
        result = {}

        bm_df = None
        if benchmark_code and benchmark_code in price_data:
            bm_full = price_data[benchmark_code]
            bm_mask = bm_full.index <= current_date
            bm_df = bm_full.loc[bm_mask]

        for code, df in price_data.items():
            if df is None or len(df) < 65:
                continue
            mask = df.index <= current_date
            df_cut = df.loc[mask]
            if len(df_cut) < 65:
                continue

            factors = {}
            for name in self.factors:
                val = self.compute_factor(name, df_cut, bm_df)
                if val is not None and np.isfinite(val):
                    factors[name] = float(val)

            # 汇率敏感度需要benchmark
            if bm_df is not None:
                for lb in [20, 60]:
                    val = macro_dollar_sensitivity(df_cut["close"], bm_df["close"], lb)
                    if val is not None and np.isfinite(val):
                        factors[f"macro_dollar_sens_{lb}d"] = float(val)

            if factors:
                result[code] = factors

        return result
