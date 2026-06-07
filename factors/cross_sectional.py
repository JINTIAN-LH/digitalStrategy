"""
横截面因子库 (Cross-Sectional Factor Pool)
~20个因子: 跨ETF排名/百分位数/Z-score/分散度
对标幻方因子底座横截面维度
"""
import numpy as np
import pandas as pd
from scipy import stats


# ================================================================
#  横截面排名因子
# ================================================================

def cs_percentile(values, code, higher_is_better=True):
    """计算code在values中的百分位 (0-1)"""
    if code not in values or len(values) < 3:
        return None
    val = values[code]
    sorted_vals = sorted(values.values())
    rank = sum(1 for v in sorted_vals if v < val)
    pct = rank / (len(sorted_vals) - 1) if len(sorted_vals) > 1 else 0.5
    if not higher_is_better:
        pct = 1.0 - pct
    return float(pct)


def cs_zscore(values, code):
    """计算code在values中的Z-score"""
    if code not in values or len(values) < 3:
        return None
    val = values[code]
    vals_list = list(values.values())
    mu = np.mean(vals_list)
    sigma = np.std(vals_list)
    if sigma < 1e-10:
        return 0.0
    return float((val - mu) / sigma)


def cs_rank(values, code):
    """计算code在values中的排名 (0=最差, 1=最好)"""
    if code not in values or len(values) < 2:
        return None
    val = values[code]
    sorted_vals = sorted(values.values())
    rank = sum(1 for v in sorted_vals if v < val)
    return float(rank / (len(sorted_vals) - 1)) if len(sorted_vals) > 1 else 0.5


def cs_dispersion(values):
    """横截面离散度: 截面标准差/截面均值绝对值"""
    if len(values) < 3:
        return None
    vals = list(values.values())
    mu = np.mean(vals)
    sigma = np.std(vals)
    if abs(mu) < 1e-10:
        return float(sigma)
    return float(sigma / abs(mu))


def cs_spread(values):
    """横截面极差: top20% - bottom20%"""
    if len(values) < 5:
        return None
    sorted_vals = sorted(values.values())
    n = len(sorted_vals)
    top_idx = int(n * 0.8)
    bot_idx = int(n * 0.2)
    top_mean = np.mean(sorted_vals[top_idx:])
    bot_mean = np.mean(sorted_vals[:bot_idx + 1])
    return float(top_mean - bot_mean)


# ================================================================
#  横截面因子计算 (需要全panel)
# ================================================================

def cs_momentum_percentile(returns, code):
    """横截面动量百分位: 高动量=高值"""
    return cs_percentile(returns, code, higher_is_better=True)


def cs_momentum_zscore(returns, code):
    """横截面动量Z-score"""
    return cs_zscore(returns, code)


def cs_volatility_percentile(volatilities, code):
    """横截面波动率百分位: 低波动=高值 (波动率低通常更好)"""
    return cs_percentile(volatilities, code, higher_is_better=False)


def cs_volatility_zscore(volatilities, code):
    """横截面波动率Z-score (取负: 低波动=高值)"""
    z = cs_zscore(volatilities, code)
    return -z if z is not None else None


def cs_liquidity_percentile(liquidities, code):
    """横截面流动性百分位: 高流动性=高值"""
    return cs_percentile(liquidities, code, higher_is_better=True)


def cs_liquidity_zscore(liquidities, code):
    """横截面流动性Z-score"""
    return cs_zscore(liquidities, code)


def cs_reversal_potential(returns, code):
    """横截面超跌修复潜力: 低收益=高潜力"""
    return cs_percentile(returns, code, higher_is_better=False)


def cs_momentum_reversal_combo(momentum_vals, reversal_vals, code, mom_weight=0.7):
    """横截面动量+反转组合分数"""
    mom_pct = cs_percentile(momentum_vals, code, higher_is_better=True)
    rev_pct = cs_percentile(reversal_vals, code, higher_is_better=False)
    if mom_pct is None or rev_pct is None:
        return None
    return float(mom_weight * mom_pct + (1 - mom_weight) * rev_pct)


def cs_quality_composite(momentum_vals, liquidity_vals, volatility_vals, code,
                          weights=(0.5, 0.25, 0.25)):
    """横截面质量综合: 动量+流动性+低波动"""
    mom = cs_percentile(momentum_vals, code, higher_is_better=True)
    liq = cs_percentile(liquidity_vals, code, higher_is_better=True)
    vol = cs_percentile(volatility_vals, code, higher_is_better=False)
    if any(v is None for v in (mom, liq, vol)):
        return None
    return float(weights[0] * mom + weights[1] * liq + weights[2] * vol)


def cs_value_momentum_spread(momentum_vals, value_vals, code):
    """横截面价值-动量价差: 高动量高价值=高分"""
    mom = cs_zscore(momentum_vals, code)
    val = cs_zscore(value_vals, code)
    if mom is None or val is None:
        return None
    return float(0.6 * mom + 0.4 * val)


def cs_turnover_decile(volume_vals, code):
    """横截面换手率十分位"""
    if code not in volume_vals or len(volume_vals) < 3:
        return None
    val = volume_vals[code]
    sorted_vals = sorted(volume_vals.values())
    rank = sum(1 for v in sorted_vals if v < val)
    decile = int(rank / len(sorted_vals) * 10)
    return float(min(decile, 9))  # 0-9


# ================================================================
#  CrossSectionalFactorLibrary
# ================================================================

class CrossSectionalFactorLibrary:
    """横截面因子库: 跨ETF排名/百分位/Z-score"""

    def __init__(self):
        self.factors = self._register_factors()

    def _register_factors(self):
        """注册 ~20个横截面因子"""
        factors = {}

        # 横截面动量
        factors["cs_momentum_pct"] = (
            "横截面动量百分位",
            lambda returns, code: cs_momentum_percentile(returns, code),
        )
        factors["cs_momentum_z"] = (
            "横截面动量Z-score",
            lambda returns, code: cs_momentum_zscore(returns, code),
        )

        # 横截面波动率
        factors["cs_volatility_pct"] = (
            "横截面波动率百分位 (低波=高值)",
            lambda vols, code: cs_volatility_percentile(vols, code),
        )
        factors["cs_volatility_z"] = (
            "横截面波动率Z-score (低波=高值)",
            lambda vols, code: cs_volatility_zscore(vols, code),
        )

        # 横截面流动性
        factors["cs_liquidity_pct"] = (
            "横截面流动性百分位",
            lambda liqs, code: cs_liquidity_percentile(liqs, code),
        )
        factors["cs_liquidity_z"] = (
            "横截面流动性Z-score",
            lambda liqs, code: cs_liquidity_zscore(liqs, code),
        )

        # 横截面反转
        factors["cs_reversal_potential"] = (
            "横截面超跌修复潜力 (低收益=高分)",
            lambda rets, code: cs_reversal_potential(rets, code),
        )

        # 综合因子
        factors["cs_momentum_reversal_combo"] = (
            "横截面动量+反转组合",
            lambda mom_vals, code, rev_vals: cs_momentum_reversal_combo(mom_vals, rev_vals, code),
        )
        factors["cs_quality_composite"] = (
            "横截面质量综合 (动量+流动性+低波)",
            lambda mom_vals, code, liq_vals=None, vol_vals=None:
                cs_quality_composite(mom_vals, liq_vals or {}, vol_vals or {}, code),
        )
        factors["cs_value_momentum_spread"] = (
            "横截面价值-动量价差",
            lambda mom_vals, code, val_vals=None:
                cs_value_momentum_spread(mom_vals, val_vals or {}, code),
        )
        factors["cs_turnover_decile"] = (
            "横截面换手率十分位",
            lambda vol_vals, code: cs_turnover_decile(vol_vals, code),
        )

        # 分散度指标 (截面级别, 非per-ETF)
        factors["cs_return_dispersion"] = (
            "横截面收益离散度",
            lambda rets, code=None: cs_dispersion(rets),
        )
        factors["cs_return_spread"] = (
            "横截面收益极差 (top20%-bottom20%)",
            lambda rets, code=None: cs_spread(rets),
        )
        factors["cs_volatility_dispersion"] = (
            "横截面波动率离散度",
            lambda vols, code=None: cs_dispersion(vols),
        )

        return factors

    def get_factor_names(self):
        return list(self.factors.keys())

    def get_factor_count(self):
        return len(self.factors)

    def compute_factor(self, name, factor_values, code=None):
        """计算单个横截面因子
        Args:
            name: 因子名称
            factor_values: dict[code -> float] 底层因子值
            code: 当前ETF代码 (None表示截面级别因子)
        Returns: float | None
        """
        if name not in self.factors:
            return None

        desc, func = self.factors[name]
        try:
            return func(factor_values, code)
        except Exception:
            return None

    def compute_all(self, price_data, current_date, factor_library=None):
        """计算所有横截面因子
        需要先通过FactorLibrary计算底层因子, 再进行截面排名

        Args:
            price_data: dict[code -> DataFrame] ETF价格数据
            current_date: 当前日期
            factor_library: FactorLibrary实例 (用于计算底层因子)

        Returns: dict[code -> dict[factor_name -> float]]
        """
        result = {}

        # 计算底层因子 (如果没有传入factor_library就创建一个)
        if factor_library is None:
            from factors.price_volume import FactorLibrary
            factor_library = FactorLibrary()

        base_factors = factor_library.compute_all(price_data, current_date)

        if not base_factors:
            return result

        codes = list(base_factors.keys())

        # 为每个ETF计算横截面因子
        for target_code in codes:
            cs_factors = {}

            # 提取底层层面的截面值
            momentum_vals = {}
            volatility_vals = {}
            liquidity_vals = {}

            for code in codes:
                bf = base_factors.get(code, {})

                # 动量截面值: 使用momentum_roc_20d
                if "momentum_roc_20d" in bf:
                    momentum_vals[code] = bf["momentum_roc_20d"]

                # 波动率截面值: 使用vol_realized_20d
                if "vol_realized_20d" in bf:
                    volatility_vals[code] = bf["vol_realized_20d"]

                # 流动性截面值: 使用liquidity_vol_ratio_5_20
                if "liquidity_vol_ratio_5_20" in bf:
                    liquidity_vals[code] = bf["liquidity_vol_ratio_5_20"]

            # 动量截面因子
            v = cs_momentum_percentile(momentum_vals, target_code)
            if v is not None:
                cs_factors["cs_momentum_pct"] = v
            v = cs_momentum_zscore(momentum_vals, target_code)
            if v is not None:
                cs_factors["cs_momentum_z"] = v

            # 波动率截面因子
            v = cs_volatility_percentile(volatility_vals, target_code)
            if v is not None:
                cs_factors["cs_volatility_pct"] = v
            v = cs_volatility_zscore(volatility_vals, target_code)
            if v is not None:
                cs_factors["cs_volatility_z"] = v

            # 流动性截面因子
            v = cs_liquidity_percentile(liquidity_vals, target_code)
            if v is not None:
                cs_factors["cs_liquidity_pct"] = v
            v = cs_liquidity_zscore(liquidity_vals, target_code)
            if v is not None:
                cs_factors["cs_liquidity_z"] = v

            # 反转潜力
            v = cs_reversal_potential(momentum_vals, target_code)
            if v is not None:
                cs_factors["cs_reversal_potential"] = v

            # 动量+反转组合
            v = cs_momentum_reversal_combo(momentum_vals, momentum_vals, target_code)
            if v is not None:
                cs_factors["cs_momentum_reversal_combo"] = v

            # 质量综合
            v = cs_quality_composite(momentum_vals, liquidity_vals, volatility_vals, target_code)
            if v is not None:
                cs_factors["cs_quality_composite"] = v

            # 动量-价值
            v = cs_value_momentum_spread(momentum_vals, volatility_vals, target_code)
            if v is not None:
                cs_factors["cs_value_momentum_spread"] = v

            # 换手率十分位
            v = cs_turnover_decile(liquidity_vals, target_code)
            if v is not None:
                cs_factors["cs_turnover_decile"] = v

            if cs_factors:
                result[target_code] = cs_factors

        # 截面级别因子 (对所有ETF相同)
        return_disp = cs_dispersion(momentum_vals)
        vol_disp = cs_dispersion(volatility_vals)
        return_spread = cs_spread(momentum_vals)

        for code in result:
            if return_disp is not None:
                result[code]["cs_return_dispersion"] = return_disp
            if vol_disp is not None:
                result[code]["cs_volatility_dispersion"] = vol_disp
            if return_spread is not None:
                result[code]["cs_return_spread"] = return_spread

        return result

    def get_status_report(self):
        """因子状态报告"""
        names = self.get_factor_names()
        return {
            "total_factors": len(names),
            "factor_names": names,
        }
