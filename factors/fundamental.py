"""
基本面/景气因子池 (Fundamental Factor Pool) — 对标幻方因子底座 30%权重
~20个因子: 基于akshare免费数据的代理基本面指标
PE/PB分位、ETF折溢价、板块资金流、ETF规模增速等
"""
import numpy as np
import pandas as pd


# ================================================================
#  ETF自身指标因子
# ================================================================

def fundamental_discount_premium(close, nav=None):
    """ETF折溢价率: 现价相对净值 (nav不可得时用短期MA偏离代理)"""
    if len(close) < 20:
        return None
    # 使用20日均值替代NAV
    ma20 = close.iloc[-20:].mean()
    if ma20 == 0:
        return None
    premium = (close.iloc[-1] - ma20) / ma20
    # 折价(负值) = 买入信号; 取负值使其符合"越大越好"
    return float(-premium)


def fundamental_aum_growth(close, volume, lookback=60):
    """ETF规模增速代理: N日平均成交额变化率"""
    if len(close) < lookback + 1 or "amount" in locals():
        pass
    # 使用 volume * price 的均值变化作为资金流入代理
    dollar_vol = (close * volume).dropna()
    if len(dollar_vol) < lookback + 20:
        return None
    # 分两段: 近20日 vs 前20-60日
    recent = dollar_vol.iloc[-20:].mean()
    earlier = dollar_vol.iloc[-lookback:-20].mean()
    if earlier == 0:
        return None
    return float(recent / earlier - 1)


def fundamental_price_momentum_3m(close):
    """3个月价格动量 (中期趋势代理)"""
    if len(close) < 65:
        return None
    return float(close.iloc[-1] / close.iloc[-63] - 1)


def fundamental_price_momentum_6m(close):
    """6个月价格动量 (长期趋势代理)"""
    if len(close) < 130:
        return None
    return float(close.iloc[-1] / close.iloc[-126] - 1)


def fundamental_streak(close, lookback=20):
    """连涨/连跌天数 (方向×连续天数, 反映趋势惯性)"""
    if len(close) < lookback + 1:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    if len(rets) < 2:
        return None

    streak = 0
    for r in rets.iloc[::-1]:
        if r > 0 and streak >= 0:
            streak += 1
        elif r < 0 and streak <= 0:
            streak -= 1
        else:
            break
    # 标准化到[-1, 1]
    return float(streak / lookback)


def fundamental_relative_strength(close, benchmark_close, lookback=60):
    """相对强度: ETF收益 - 基准收益"""
    if len(close) < lookback + 1 or len(benchmark_close) < lookback + 1:
        return None
    etf_ret = close.iloc[-1] / close.iloc[-lookback-1] - 1
    bm_ret = benchmark_close.iloc[-1] / benchmark_close.iloc[-lookback-1] - 1
    return float(etf_ret - bm_ret)


# ================================================================
#  板块资金流因子 (用成交额+价格变化代理)
# ================================================================

def fundamental_money_flow_ratio(close, volume, lookback=20):
    """资金流向比率: 上涨日成交额 / 总成交额"""
    if len(close) < lookback + 1:
        return None
    recent_close = close.iloc[-lookback:]
    recent_vol = volume.iloc[-lookback:]
    if len(recent_close) < 2:
        return None

    up_days = recent_close.pct_change() > 0
    up_amount = (recent_close * recent_vol).loc[up_days.index[1:]].sum()  # skip first NaN
    total_amount = (recent_close * recent_vol).iloc[1:].sum()

    if total_amount == 0:
        return None
    return float(up_amount / total_amount - 0.5) * 2  # 标准化到[-1,1]


def fundamental_obv_divergence(close, volume, lookback=20):
    """OBV背离: 价格跌但OBV升 = 看涨背离"""
    if len(close) < lookback + 1:
        return None
    recent_close = close.iloc[-lookback:]
    recent_vol = volume.iloc[-lookback:]

    # 计算OBV
    obv = 0
    obv_series = []
    for i in range(1, len(recent_close)):
        if recent_close.iloc[i] > recent_close.iloc[i-1]:
            obv += recent_vol.iloc[i]
        elif recent_close.iloc[i] < recent_close.iloc[i-1]:
            obv -= recent_vol.iloc[i]
        obv_series.append(obv)

    if len(obv_series) < 10:
        return None

    price_change = recent_close.iloc[-1] / recent_close.iloc[0] - 1
    obv_change = (obv_series[-1] - obv_series[0]) / (abs(obv_series[0]) + 1)

    # 价格跌 OBV升 = 背离买入信号
    return float(-price_change * obv_change)


def fundamental_volume_price_trend(close, volume, lookback=20):
    """VPT (Volume Price Trend): 量价趋势累积"""
    if len(close) < lookback + 1:
        return None
    recent_close = close.iloc[-lookback:]
    recent_vol = volume.iloc[-lookback:]

    vpt = 0
    for i in range(1, len(recent_close)):
        ret = (recent_close.iloc[i] - recent_close.iloc[i-1]) / recent_close.iloc[i-1]
        vpt += ret * recent_vol.iloc[i]

    # 标准化
    avg_vol = recent_vol.mean()
    if avg_vol == 0:
        return None
    return float(vpt / (avg_vol * lookback))


def fundamental_smart_money(high, low, close, volume, lookback=20):
    """聪明钱指标: 高价区成交 vs 低价区成交的差异"""
    if len(close) < lookback:
        return None

    recent = close.iloc[-lookback:]
    h = high.iloc[-lookback:]
    l = low.iloc[-lookback:]
    v = volume.iloc[-lookback:]

    smart_buy = 0
    smart_sell = 0
    for i in range(len(recent)):
        range_hl = h.iloc[i] - l.iloc[i]
        if range_hl == 0:
            continue
        buy_zone = (close.iloc[i] - l.iloc[i]) / range_hl
        smart_buy += v.iloc[i] * buy_zone
        smart_sell += v.iloc[i] * (1 - buy_zone)

    total = smart_buy + smart_sell
    if total == 0:
        return None
    return float((smart_buy - smart_sell) / total)


# ================================================================
#  波动率与风险因子
# ================================================================

def fundamental_volatility_regime(close, short_lb=10, long_lb=60):
    """波动率区间: 短期波动率/长期波动率"""
    if len(close) < long_lb + 1:
        return None
    rets = close.pct_change().dropna()
    short_vol = rets.iloc[-short_lb:].std()
    long_vol = rets.iloc[-long_lb:].std()
    if long_vol == 0:
        return None
    return float(short_vol / long_vol)


def fundamental_cvar_proxy(close, lookback=60, confidence=0.95):
    """CVaR代理: 尾部条件期望损失"""
    if len(close) < lookback + 1:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    var_threshold = np.percentile(rets, (1 - confidence) * 100)
    cvar = rets[rets <= var_threshold].mean()
    return float(-cvar)  # 取负: 值越大风险越小


def fundamental_max_dd_current(close, lookback=60):
    """当前回撤深度: 相对N日峰值的回撤"""
    if len(close) < lookback:
        return None
    window = close.iloc[-lookback:]
    peak = window.max()
    if peak == 0:
        return None
    dd = (peak - window.iloc[-1]) / peak
    return float(-dd)  # 取负: 大回撤=负值(买入信号)


def fundamental_sharpe_1m(close):
    """近1月夏普比率"""
    if len(close) < 22:
        return None
    rets = close.pct_change().dropna().iloc[-21:]
    if rets.std() == 0:
        return 0.0
    return float(rets.mean() / rets.std() * np.sqrt(252))


def fundamental_sharpe_3m(close):
    """近3月夏普比率"""
    if len(close) < 65:
        return None
    rets = close.pct_change().dropna().iloc[-63:]
    if rets.std() == 0:
        return 0.0
    return float(rets.mean() / rets.std() * np.sqrt(252))


# ================================================================
#  估值与成长代理因子 (扩展)
# ================================================================

def fundamental_earnings_yield_proxy(close, lookback=120):
    """盈利收益率代理: 长期收益/波动率 (高值=高收益低风险)"""
    if len(close) < lookback:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    if rets.std() == 0:
        return None
    ann_ret = (close.iloc[-1] / close.iloc[-lookback] - 1) * (252 / lookback)
    ann_vol = rets.std() * np.sqrt(252)
    if ann_vol == 0:
        return None
    return float(ann_ret / ann_vol)


def fundamental_pb_proxy(close, lookback=120):
    """PB估值代理: 价格相对历史区间位置 (0=低位=便宜, 1=高位=贵)"""
    if len(close) < lookback:
        return None
    window = close.iloc[-lookback:]
    hh = window.max()
    ll = window.min()
    if hh == ll:
        return 0.5
    # 取负: 低位=高值(便宜)=买入信号
    position = (close.iloc[-1] - ll) / (hh - ll)
    return float(1.0 - position)


def fundamental_roe_proxy(close, lookback=60):
    """ROE代理: 价格趋势效率 (收益/波动率, 类似信息比率)"""
    if len(close) < lookback:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    if rets.std() == 0:
        return 0.0
    # 正收益的持续性 = ROE代理
    win_rate = (rets > 0).mean()
    mean_win = rets[rets > 0].mean() if (rets > 0).any() else 0
    mean_loss = abs(rets[rets < 0].mean()) if (rets < 0).any() else 0
    if mean_loss == 0:
        return float(win_rate)
    return float(win_rate * mean_win / mean_loss)


def fundamental_momentum_acceleration(close, lookback=20):
    """动量加速度: 动量的二阶导数 (加速=正值, 减速=负值)"""
    if len(close) < lookback * 2 + 2:
        return None
    recent_mom = close.iloc[-1] / close.iloc[-lookback - 1] - 1
    earlier_mom = close.iloc[-lookback - 1] / close.iloc[-2 * lookback - 1] - 1
    return float(recent_mom - earlier_mom)


def fundamental_dividend_yield_proxy(close, lookback=60):
    """股息率代理: 低波动+稳定收益=高股息特征"""
    if len(close) < lookback:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    # 低波动 + 正收益 = 股息特征
    vol = rets.std()
    mean_ret = rets.mean()
    if vol == 0:
        return 0.0
    # 稳定性 = 1/CV
    stability = mean_ret / vol
    return float(stability)


def fundamental_price_to_volume(close, volume, lookback=60):
    """价格-成交量比: 单位成交量的价格水平 (估值+流动性综合)"""
    if len(close) < lookback:
        return None
    avg_price = close.iloc[-lookback:].mean()
    avg_volume = volume.iloc[-lookback:].mean()
    if avg_volume == 0:
        return None
    ratio = avg_price * avg_volume / 1e8
    # 取倒数并标准化: 高比率=低流动性=负信号
    return float(1.0 / (1.0 + ratio))


def fundamental_consecutive_direction(close, lookback=10):
    """连续方向: 连续阳线/阴线天数 (带方向)"""
    if len(close) < lookback + 1:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    pos_count = (rets > 0).sum()
    neg_count = (rets < 0).sum()
    total = len(rets)
    return float((pos_count - neg_count) / total)


def fundamental_returns_consistency(close, lookback=60):
    """收益一致性: 滚动收益的标准差 (越小越稳定)"""
    if len(close) < lookback + 20:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    # 分5段计算子期收益
    n_segments = 5
    seg_len = len(rets) // n_segments
    if seg_len < 5:
        return None
    seg_rets = []
    for i in range(n_segments):
        start = i * seg_len
        end = (i + 1) * seg_len
        seg_rets.append((1 + rets.iloc[start:end]).prod() - 1)
    std_seg = np.std(seg_rets)
    if std_seg == 0:
        return 2.0  # 完全稳定
    return float(1.0 / std_seg)  # 取倒数: 越稳定值越大


def fundamental_alpha_consistency(close, market_close, lookback=60):
    """Alpha稳定性: 超额收益的信息比率"""
    if len(close) < lookback + 2 or len(market_close) < lookback + 2:
        return None
    etf_rets = close.pct_change().dropna().iloc[-lookback:]
    mkt_rets = market_close.pct_change().dropna().iloc[-lookback:]
    common_idx = etf_rets.index.intersection(mkt_rets.index)
    if len(common_idx) < lookback // 2:
        return None
    etf = etf_rets.loc[common_idx]
    mkt = mkt_rets.loc[common_idx]
    if mkt.std() == 0:
        return None
    beta = etf.cov(mkt) / mkt.var()
    alpha_rets = etf - beta * mkt
    if alpha_rets.std() == 0:
        return 0.0
    ir = alpha_rets.mean() / alpha_rets.std() * np.sqrt(252)
    return float(ir)



# ================================================================
#  FundamentalFactorLibrary
# ================================================================

class FundamentalFactorLibrary:
    """基本面/景气代理因子库"""

    def __init__(self):
        self.factors = self._register_factors()

    def _register_factors(self):
        factors = {}

        # ETF自身指标
        factors["fund_discount_premium"] = (
            lambda df: fundamental_discount_premium(df["close"]),
            "ETF折溢价代理"
        )
        factors["fund_aum_growth_60d"] = (
            lambda df: fundamental_aum_growth(df["close"], df["volume"], 60),
            "规模增速代理 60日"
        )
        factors["fund_price_mom_3m"] = (
            lambda df: fundamental_price_momentum_3m(df["close"]),
            "3月价格动量"
        )
        factors["fund_price_mom_6m"] = (
            lambda df: fundamental_price_momentum_6m(df["close"]),
            "6月价格动量"
        )
        factors["fund_streak_20d"] = (
            lambda df: fundamental_streak(df["close"], 20),
            "连涨连跌 20日"
        )
        factors["fund_rel_strength_60d"] = (
            lambda df, bm: fundamental_relative_strength(df["close"], bm["close"], 60) if bm is not None else None,
            "相对强度 60日"
        )
        factors["fund_rel_strength_20d"] = (
            lambda df, bm: fundamental_relative_strength(df["close"], bm["close"], 20) if bm is not None else None,
            "相对强度 20日"
        )

        # 资金流
        factors["fund_money_flow_20d"] = (
            lambda df: fundamental_money_flow_ratio(df["close"], df["volume"], 20),
            "资金流向比率 20日"
        )
        factors["fund_obv_div_20d"] = (
            lambda df: fundamental_obv_divergence(df["close"], df["volume"], 20),
            "OBV背离 20日"
        )
        factors["fund_vpt_20d"] = (
            lambda df: fundamental_volume_price_trend(df["close"], df["volume"], 20),
            "VPT量价趋势 20日"
        )
        factors["fund_smart_money_20d"] = (
            lambda df: fundamental_smart_money(df["high"], df["low"], df["close"], df["volume"], 20),
            "聪明钱指标 20日"
        )

        # 波动率与风险
        factors["fund_vol_regime"] = (
            lambda df: fundamental_volatility_regime(df["close"], 10, 60),
            "波动率区间"
        )
        factors["fund_cvar_60d"] = (
            lambda df: fundamental_cvar_proxy(df["close"], 60),
            "CVaR代理 60日"
        )
        factors["fund_max_dd_current_60d"] = (
            lambda df: fundamental_max_dd_current(df["close"], 60),
            "当前回撤深度 60日"
        )
        factors["fund_sharpe_1m"] = (
            lambda df: fundamental_sharpe_1m(df["close"]),
            "近1月夏普"
        )
        factors["fund_sharpe_3m"] = (
            lambda df: fundamental_sharpe_3m(df["close"]),
            "近3月夏普"
        )

        # 估值代理
        factors["fund_valuation_ma_deviation"] = (
            lambda df: _valuation_ma_deviation(df["close"]),
            "估值代理: MA偏离度"
        )

        # 估值与成长 (新增 ~10)
        factors["fund_earnings_yield_120d"] = (
            lambda df: fundamental_earnings_yield_proxy(df["close"], 120),
            "盈利收益率代理 120日"
        )
        factors["fund_earnings_yield_60d"] = (
            lambda df: fundamental_earnings_yield_proxy(df["close"], 60),
            "盈利收益率代理 60日"
        )
        factors["fund_pb_proxy_120d"] = (
            lambda df: fundamental_pb_proxy(df["close"], 120),
            "PB估值代理 120日"
        )
        factors["fund_roe_proxy_60d"] = (
            lambda df: fundamental_roe_proxy(df["close"], 60),
            "ROE代理 60日"
        )
        factors["fund_mom_accel_20d"] = (
            lambda df: fundamental_momentum_acceleration(df["close"], 20),
            "动量加速度 20日"
        )
        factors["fund_dividend_yield_proxy_60d"] = (
            lambda df: fundamental_dividend_yield_proxy(df["close"], 60),
            "股息率代理 60日"
        )
        factors["fund_price_to_vol_60d"] = (
            lambda df: fundamental_price_to_volume(df["close"], df["volume"], 60),
            "价格-成交量比 60日"
        )
        factors["fund_consecutive_dir_10d"] = (
            lambda df: fundamental_consecutive_direction(df["close"], 10),
            "连续方向 10日"
        )
        factors["fund_returns_consistency_60d"] = (
            lambda df: fundamental_returns_consistency(df["close"], 60),
            "收益一致性 60日"
        )
        factors["fund_alpha_consistency_60d"] = (
            lambda df, bm: fundamental_alpha_consistency(df["close"], bm["close"], 60) if bm is not None else None,
            "Alpha稳定性 60日"
        )

        # 资金流扩展 (新增 ~4个变体)
        factors["fund_money_flow_60d"] = (
            lambda df: fundamental_money_flow_ratio(df["close"], df["volume"], 60),
            "资金流向比率 60日"
        )
        factors["fund_smart_money_60d"] = (
            lambda df: fundamental_smart_money(df["high"], df["low"], df["close"], df["volume"], 60),
            "聪明钱指标 60日"
        )
        factors["fund_obv_div_60d"] = (
            lambda df: fundamental_obv_divergence(df["close"], df["volume"], 60),
            "OBV背离 60日"
        )
        factors["fund_vpt_60d"] = (
            lambda df: fundamental_volume_price_trend(df["close"], df["volume"], 60),
            "VPT量价趋势 60日"
        )

        # 风险扩展
        factors["fund_vol_regime_short"] = (
            lambda df: fundamental_volatility_regime(df["close"], 5, 20),
            "波动率区间 (5/20日)"
        )
        factors["fund_max_dd_current_120d"] = (
            lambda df: fundamental_max_dd_current(df["close"], 120),
            "当前回撤深度 120日"
        )

        return factors

    def get_factor_names(self):
        return list(self.factors.keys())

    def get_factor_count(self):
        return len(self.factors)

    def compute_factor(self, name, df, benchmark_df=None):
        if name not in self.factors:
            return None
        func, desc = self.factors[name]
        try:
            if "rel_strength" in name or "alpha_consistency" in name:
                if benchmark_df is None:
                    return None
                return func(df, benchmark_df)
            return func(df)
        except Exception:
            return None

    def compute_all(self, price_data, current_date, benchmark_code=None):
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

            if factors:
                result[code] = factors

        return result


def _valuation_ma_deviation(close):
    """估值代理: 价格相对120日均线的偏离度 (负值=低估)"""
    if len(close) < 120:
        return None
    ma120 = close.iloc[-120:].mean()
    if ma120 == 0:
        return None
    return float(-(close.iloc[-1] - ma120) / ma120)  # 取负: 低估=正值
