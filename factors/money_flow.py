"""
资金流因子库 (Money Flow Factor Pool)
~12个因子: 主力资金流/北向南向/ETF份额变化/大单分析
基于价格-成交量数据代理计算 (无需外部资金流数据)
"""
import numpy as np
import pandas as pd


# ================================================================
#  资金流原始函数
# ================================================================

def mf_chaikin(high, low, close, volume, lookback):
    """Chaikin资金流: A/D线变化率, 正值=资金流入"""
    if len(close) < lookback + 2:
        return None
    mfm = ((close - low) - (high - close)) / (high - low + 1e-10)
    mfv = mfm * volume
    ad_line = mfv.cumsum()
    ad_slice = ad_line.iloc[-lookback:]
    if ad_slice.iloc[0] == 0:
        return 0.0
    return float((ad_slice.iloc[-1] - ad_slice.iloc[0]) / abs(ad_slice.iloc[0]))


def mf_force_index(close, volume, lookback):
    """强力指标: 价格变动×成交量, EMA平滑"""
    if len(close) < lookback + 2:
        return None
    raw_force = close.diff() * volume
    force_ema = raw_force.ewm(span=lookback).mean()
    return float(force_ema.iloc[-1] / volume.iloc[-lookback:].mean())


def mf_ease_of_movement(high, low, volume, lookback):
    """Ease of Movement: 单位成交量的价格位移"""
    if len(high) < lookback + 2:
        return None
    # Midpoint change
    mid = (high + low) / 2
    mid_chg = mid.diff()
    # Box ratio
    box_ratio = volume / (high - low + 1e-10) / 1e6
    emv = mid_chg / (box_ratio + 1e-10)
    return float(emv.iloc[-lookback:].mean())


def mf_herrick_payoff(high, low, close, volume, lookback):
    """Herrick Payoff Index代理: 量价趋势一致性"""
    if len(close) < lookback + 2:
        return None
    mid = (high + low) / 2
    mid_chg = mid.diff()
    sign = np.sign(mid_chg)
    signed_vol = volume * sign
    return float(signed_vol.iloc[-lookback:].mean() / volume.iloc[-lookback:].mean())


def mf_large_order_proxy(close, volume, lookback):
    """大单代理: 大成交量日vs小成交量日的收益差异"""
    if len(close) < lookback + 2:
        return None
    vol_threshold = volume.iloc[-lookback:].quantile(0.7)
    rets = close.pct_change().dropna().iloc[-lookback:]
    vol_slice = volume.iloc[-len(rets):]
    common = min(len(rets), len(vol_slice))
    rets = rets.iloc[-common:]
    vol_slice = vol_slice.iloc[-common:]
    high_vol_ret = rets[vol_slice >= vol_threshold].mean()
    low_vol_ret = rets[vol_slice < vol_threshold].mean()
    return float(high_vol_ret - low_vol_ret)


def mf_on_balance_volume_roc(close, volume, lookback):
    """OBV变化率: OBV的ROC"""
    if len(close) < lookback + 2:
        return None
    direction = np.sign(close.diff())
    obv = (direction * volume).cumsum()
    obv_slice = obv.iloc[-lookback - 1:]
    if obv_slice.iloc[0] == 0:
        return 0.0
    return float((obv_slice.iloc[-1] - obv_slice.iloc[0]) / abs(obv_slice.iloc[0]))


def mf_accumulation_distribution_roc(high, low, close, volume, lookback):
    """A/D线加速度: A/D线变化率的二阶差分"""
    if len(close) < lookback + 3:
        return None
    clv = ((close - low) - (high - close)) / (high - low + 1e-10)
    adv = (clv * volume).cumsum()
    # 二阶变化
    first = adv.iloc[-1] - adv.iloc[-lookback]
    second = adv.iloc[-lookback] - adv.iloc[-2 * lookback]
    if abs(second) < 1e-10:
        return 0.0
    return float((first - second) / abs(second))


def mf_net_flow_intensity(close, high, low, volume, lookback):
    """净流强度: (上涨日成交-下跌日成交)/总成交"""
    if len(close) < lookback + 2:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    vol = volume.iloc[-len(rets):]
    common = min(len(rets), len(vol))
    rets = rets.iloc[-common:]
    vol = vol.iloc[-common:]
    up_vol = vol[rets > 0].sum()
    down_vol = vol[rets < 0].sum()
    total = up_vol + down_vol
    if total == 0:
        return 0.0
    return float((up_vol - down_vol) / total)


def mf_volume_price_trend_roc(close, volume, lookback):
    """VPT(量价趋势)变化率"""
    if len(close) < lookback + 2:
        return None
    rets = close.pct_change()
    vpt = (rets * volume).cumsum()
    vpt_slice = vpt.iloc[-lookback - 1:]
    if vpt_slice.iloc[0] == 0:
        return 0.0
    return float((vpt_slice.iloc[-1] - vpt_slice.iloc[0]) / abs(vpt_slice.iloc[0]))


def mf_twap_deviation(close, volume):
    """TWAP偏离: 收盘价相对时间加权均价"""
    if len(close) < 5:
        return None
    twap = close.mean()
    if twap == 0:
        return 0.0
    return float((close.iloc[-1] - twap) / twap)


def mf_buy_sell_pressure(high, low, close, volume, lookback):
    """买卖压力: (高点成交占比 - 低点成交占比)"""
    if len(close) < lookback + 1:
        return None
    # 简化: 使用价格位置作为买卖压力代理
    price_position = (close - low) / (high - low + 1e-10)
    weighted_pressure = (price_position * volume).iloc[-lookback:].mean()
    avg_vol = volume.iloc[-lookback:].mean()
    if avg_vol == 0:
        return 0.0
    return float(weighted_pressure / avg_vol) - 0.5  # 中心化


# ================================================================
#  MoneyFlowFactorLibrary
# ================================================================

class MoneyFlowFactorLibrary:
    """资金流因子库"""

    def __init__(self):
        self.factors = self._register_factors()

    def _register_factors(self):
        """注册 ~12个资金流因子"""
        factors = {}

        for lb in [10, 20]:
            factors[f"mf_chaikin_{lb}d"] = (
                lambda df, lb=lb: mf_chaikin(df["high"], df["low"], df["close"], df["volume"], lb),
                f"Chaikin资金流 {lb}日",
            )
            factors[f"mf_force_index_{lb}d"] = (
                lambda df, lb=lb: mf_force_index(df["close"], df["volume"], lb),
                f"强力指标 {lb}日",
            )
            factors[f"mf_ease_of_mov_{lb}d"] = (
                lambda df, lb=lb: mf_ease_of_movement(df["high"], df["low"], df["volume"], lb),
                f"Ease of Movement {lb}日",
            )
            factors[f"mf_herrick_{lb}d"] = (
                lambda df, lb=lb: mf_herrick_payoff(df["high"], df["low"], df["close"], df["volume"], lb),
                f"Herrick Payoff {lb}日",
            )
            factors[f"mf_large_order_{lb}d"] = (
                lambda df, lb=lb: mf_large_order_proxy(df["close"], df["volume"], lb),
                f"大单代理 {lb}日",
            )
            factors[f"mf_obv_roc_{lb}d"] = (
                lambda df, lb=lb: mf_on_balance_volume_roc(df["close"], df["volume"], lb),
                f"OBV变化率 {lb}日",
            )

        for lb in [10, 20]:
            factors[f"mf_ad_accel_{lb}d"] = (
                lambda df, lb=lb: mf_accumulation_distribution_roc(
                    df["high"], df["low"], df["close"], df["volume"], lb),
                f"A/D线加速度 {lb}日",
            )
            factors[f"mf_net_flow_{lb}d"] = (
                lambda df, lb=lb: mf_net_flow_intensity(
                    df["close"], df["high"], df["low"], df["volume"], lb),
                f"净流强度 {lb}日",
            )
            factors[f"mf_vpt_roc_{lb}d"] = (
                lambda df, lb=lb: mf_volume_price_trend_roc(df["close"], df["volume"], lb),
                f"VPT变化率 {lb}日",
            )
            factors[f"mf_buy_sell_pressure_{lb}d"] = (
                lambda df, lb=lb: mf_buy_sell_pressure(
                    df["high"], df["low"], df["close"], df["volume"], lb),
                f"买卖压力 {lb}日",
            )

        factors["mf_twap_dev"] = (
            lambda df: mf_twap_deviation(df["close"], df["volume"]),
            "TWAP偏离",
        )

        return factors

    def get_factor_names(self):
        return list(self.factors.keys())

    def get_factor_count(self):
        return len(self.factors)

    def compute_factor(self, name, df):
        """计算单个资金流因子"""
        if name not in self.factors:
            return None
        func, desc = self.factors[name]
        try:
            if "close" not in df.columns or "volume" not in df.columns:
                return None
            if "high" not in df.columns or "low" not in df.columns:
                # 需要high/low的因子会在这里失败, 但大多数因子需要
                return None
            return func(df)
        except Exception:
            return None

    def compute_all(self, price_data, current_date):
        """计算所有资金流因子"""
        result = {}
        for code, df in price_data.items():
            if df is None or len(df) < 65:
                continue
            mask = df.index <= current_date
            df_cut = df.loc[mask]
            if len(df_cut) < 65:
                continue

            factors = {}
            for name in self.factors:
                val = self.compute_factor(name, df_cut)
                if val is not None and np.isfinite(val):
                    factors[name] = float(val)

            if factors:
                result[code] = factors

        return result
