"""
量价因子池 (Price-Volume Factor Pool) — 对标幻方因子底座 40%权重
~120个因子: 动量22, 反转12, 流动性16, 波动率26, 趋势27, 高阶矩8, 相关性6, 量价互动7
每个因子: f(price_df, date, params) -> float | None
"""
import numpy as np
import pandas as pd
from scipy import stats


# ================================================================
#  动量因子 (Momentum) — 15个
# ================================================================

def momentum_roc(close, lookback):
    """Rate of Change: (price[t] - price[t-N]) / price[t-N]"""
    if len(close) < lookback + 1:
        return None
    return float((close.iloc[-1] - close.iloc[-lookback-1]) / close.iloc[-lookback-1])


def momentum_ewma(close, span):
    """指数加权动量: (price / ewma - 1)"""
    if len(close) < span:
        return None
    ewma = close.ewm(span=span).mean().iloc[-1]
    return float(close.iloc[-1] / ewma - 1)


def momentum_sharpe(close, lookback):
    """动量夏普: 过去N日年化收益率/年化波动率"""
    if len(close) < lookback + 1:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    if rets.std() == 0:
        return 0.0
    return float(rets.mean() / rets.std() * np.sqrt(252))


def momentum_alpha(close, benchmark_close, lookback):
    """相对基准超额动量"""
    if len(close) < lookback + 1 or len(benchmark_close) < lookback + 1:
        return None
    etf_ret = close.iloc[-1] / close.iloc[-lookback-1] - 1
    bm_ret = benchmark_close.iloc[-1] / benchmark_close.iloc[-lookback-1] - 1
    return float(etf_ret - bm_ret)


def momentum_risk_adjusted(close, lookback):
    """风险调整动量: 收益率/最大回撤"""
    if len(close) < lookback + 1:
        return None
    ret = close.iloc[-1] / close.iloc[-lookback-1] - 1
    window = close.iloc[-lookback-1:]
    cummax = window.cummax()
    dd = (cummax - window) / cummax
    max_dd = dd.max()
    if max_dd == 0:
        return float(ret)
    return float(ret / max_dd)


# ================================================================
#  反转因子 (Reversal) — 12个
# ================================================================

def reversal_short_term(close, lookback):
    """短期反转: -1 * 过去N日收益 (正数=跌多了该反弹)"""
    if len(close) < lookback + 1:
        return None
    ret = close.iloc[-1] / close.iloc[-lookback-1] - 1
    return float(-ret)


def reversal_gap(open_price, close_price):
    """缺口反转: -(今日开盘相对昨日收盘的跳空)"""
    if len(open_price) < 2:
        return None
    gap = open_price.iloc[-1] / close_price.iloc[-2] - 1
    return float(-gap)


def reversal_intraday(open_price, high, low, close_price):
    """日内反转: (收盘-最低) / (最高-最低) 偏离 — 越高越接近最低反弹"""
    if len(close_price) < 1:
        return None
    h, l, c = high.iloc[-1], low.iloc[-1], close_price.iloc[-1]
    if h == l:
        return 0.0
    return float((c - l) / (h - l))


def reversal_rsi_divergence(close, lookback):
    """RSI背离度: 价格下跌但RSI上升 = 背离"""
    if len(close) < lookback + 1:
        return None
    price_delta = close.diff()
    gains = price_delta.clip(lower=0).iloc[-lookback:]
    losses = -price_delta.clip(upper=0).iloc[-lookback:]
    avg_gain = gains.mean()
    avg_loss = losses.mean()
    if avg_loss == 0:
        rsi_current = 100.0
    else:
        rsi_current = 100 - 100 / (1 + avg_gain / avg_loss)

    # 前半段RSI
    gains_half = price_delta.clip(lower=0).iloc[-2*lookback:-lookback]
    losses_half = -price_delta.clip(upper=0).iloc[-2*lookback:-lookback]
    avg_gain_h = gains_half.mean()
    avg_loss_h = losses_half.mean()
    if avg_loss_h == 0:
        rsi_half = 100.0
    else:
        rsi_half = 100 - 100 / (1 + avg_gain_h / avg_loss_h)

    price_half = close.iloc[-lookback-1]
    price_now = close.iloc[-1]
    price_change = price_now / price_half - 1
    rsi_change = rsi_current - rsi_half

    # 价格跌 + RSI升 = 正背离信号
    return float(-price_change * rsi_change)


def reversal_max_drawdown_recovery(close, lookback):
    """最大回撤恢复率: 从近期低点反弹了多少"""
    if len(close) < lookback:
        return None
    window = close.iloc[-lookback:]
    trough_idx = window.idxmin()
    trough = window.min()
    if trough == 0:
        return 0.0
    recovery = (close.iloc[-1] - trough) / trough
    return float(recovery)


# ================================================================
#  流动性因子 (Liquidity) — 16个
# ================================================================

def liquidity_volume_ratio(volume, short, long):
    """量比: 短期均量 / 长期均量"""
    if len(volume) < long + 1:
        return None
    short_avg = volume.iloc[-short:].mean()
    long_avg = volume.iloc[-long:].mean()
    if long_avg == 0:
        return 0.0
    return float(short_avg / long_avg)


def liquidity_turnover_accel(turnover, lookback):
    """换手率加速度: 近期换手率变化斜率"""
    if len(turnover) < lookback:
        return None
    recent = turnover.iloc[-lookback:].dropna()
    if len(recent) < 5:
        return None
    x = np.arange(len(recent))
    slope, _, _, _, _ = stats.linregress(x, recent.values)
    return float(slope)


def liquidity_amihud(close, amount, lookback):
    """Amihud非流动性指标: |return| / amount (越高流动性越差)"""
    if len(close) < lookback + 1:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    amounts = amount.iloc[-lookback:]
    ratios = []
    for r, a in zip(rets, amounts):
        if a > 0:
            ratios.append(abs(r) / a)
    if not ratios:
        return None
    return float(-np.mean(ratios) * 1e8)  # 取负: 流动性越好值越高


def liquidity_dollar_volume_percentile(close, volume, lookback):
    """成交额分位数: 当期成交额在历史N日中的分位"""
    if len(close) < lookback:
        return None
    dollar_vol = (close * volume).iloc[-lookback:]
    current = dollar_vol.iloc[-1]
    if current <= 0:
        return None
    pct = (dollar_vol < current).mean()
    return float(pct)


def liquidity_turnover_breakout(turnover, lookback):
    """换手率突破: 当前换手率 / 历史最大换手率"""
    if len(turnover) < lookback:
        return None
    current = turnover.iloc[-1]
    hist_max = turnover.iloc[-lookback:].max()
    if hist_max == 0:
        return 0.0
    return float(current / hist_max)


def liquidity_volume_stability(volume, lookback):
    """成交量稳定性: 1 - 变异系数 (越稳定越好)"""
    if len(volume) < lookback:
        return None
    recent = volume.iloc[-lookback:]
    if recent.mean() == 0:
        return 0.0
    cv = recent.std() / recent.mean()
    return float(1 - min(cv, 1.0))


# ================================================================
#  波动率因子 (Volatility) — 20个
# ================================================================

def volatility_realized(close, lookback):
    """已实现波动率: 年化标准差"""
    if len(close) < lookback + 1:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    if len(rets) < 5:
        return None
    return float(rets.std() * np.sqrt(252))


def volatility_parkinson(high, low, lookback):
    """Parkinson波动率: 基于日内高低价"""
    if len(high) < lookback:
        return None
    hl = np.log(high.iloc[-lookback:] / low.iloc[-lookback:])
    return float(np.sqrt((hl**2).mean() / (4 * np.log(2))) * np.sqrt(252))


def volatility_of_volatility(close, short_lb, long_lb):
    """波动率的波动率: 短期vol / 长期vol - 1"""
    if len(close) < long_lb + 1:
        return None
    short_vol = close.pct_change().dropna().iloc[-short_lb:].std()
    long_vol = close.pct_change().dropna().iloc[-long_lb:].std()
    if long_vol == 0:
        return 0.0
    return float(short_vol / long_vol - 1)


def volatility_high_low_range(high, low, close, lookback):
    """高低价振幅: mean((high-low)/close)"""
    if len(close) < lookback:
        return None
    ranges = (high.iloc[-lookback:] - low.iloc[-lookback:]) / close.iloc[-lookback:]
    return float(ranges.mean())


def volatility_beta(close, benchmark_close, lookback):
    """Beta系数: 相对基准的敏感度"""
    if len(close) < lookback + 1:
        return None
    etf_rets = close.pct_change().dropna().iloc[-lookback:]
    bm_rets = benchmark_close.pct_change().dropna().iloc[-lookback:]

    # 对齐长度
    min_len = min(len(etf_rets), len(bm_rets))
    if min_len < 5:
        return None
    etf_rets = etf_rets.iloc[-min_len:]
    bm_rets = bm_rets.iloc[-min_len:]

    if bm_rets.std() == 0:
        return 0.0
    cov = np.cov(etf_rets, bm_rets)[0, 1]
    var = bm_rets.var()
    if var == 0:
        return 0.0
    return float(cov / var)


def volatility_downside_ratio(close, lookback):
    """下行波动率占比: 下行标准差/总标准差"""
    if len(close) < lookback + 1:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    if len(rets) < 5:
        return None
    total_std = rets.std()
    down_std = rets[rets < 0].std()
    if total_std == 0:
        return 0.0
    return float(down_std / total_std)


def volatility_tail_risk(close, lookback, threshold=0.05):
    """尾部风险: 超过threshold的负收益天数占比"""
    if len(close) < lookback + 1:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    tail_count = (rets < -threshold).sum()
    return float(-tail_count / len(rets))  # 取负: 越高(接近0)越好


def volatility_garch_proxy(close, lookback):
    """GARCH代理: 自回归条件异方差 — 近半段vs远半段波动率比"""
    if len(close) < lookback + 1:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    half = len(rets) // 2
    if half < 5:
        return None
    recent_vol = rets.iloc[-half:].std()
    older_vol = rets.iloc[:half].std()
    if older_vol == 0:
        return 0.0
    return float(recent_vol / older_vol - 1)


# ================================================================
#  趋势因子 (Trend) — 17个
# ================================================================

def trend_ma_distance(close, ma_period):
    """均线偏离度: (price - MA) / MA"""
    if len(close) < ma_period:
        return None
    ma = close.iloc[-ma_period:].mean()
    if ma == 0:
        return 0.0
    return float((close.iloc[-1] - ma) / ma)


def trend_ma_crossover(close, fast, slow):
    """均线交叉信号: (快线/慢线 - 1) 正值=金叉区域"""
    if len(close) < slow:
        return None
    fast_ma = close.iloc[-fast:].mean()
    slow_ma = close.iloc[-slow:].mean()
    if slow_ma == 0:
        return 0.0
    return float(fast_ma / slow_ma - 1)


def trend_adx(high, low, close, lookback):
    """简易ADX: 趋势强度 (方向性移动平均)"""
    if len(close) < lookback + 1:
        return None
    high_s = high.iloc[-lookback:]
    low_s = low.iloc[-lookback:]
    close_s = close.iloc[-lookback:]

    tr_list = []
    plus_dm_list = []
    minus_dm_list = []
    for i in range(1, len(high_s)):
        tr = max(
            high_s.iloc[i] - low_s.iloc[i],
            abs(high_s.iloc[i] - close_s.iloc[i-1]),
            abs(low_s.iloc[i] - close_s.iloc[i-1])
        )
        tr_list.append(tr)
        up_move = high_s.iloc[i] - high_s.iloc[i-1]
        down_move = low_s.iloc[i-1] - low_s.iloc[i]
        plus_dm_list.append(up_move if up_move > down_move and up_move > 0 else 0)
        minus_dm_list.append(down_move if down_move > up_move and down_move > 0 else 0)

    atr = np.mean(tr_list) if tr_list else 0
    if atr == 0:
        return 0.0
    plus_di = np.mean(plus_dm_list) / atr * 100
    minus_di = np.mean(minus_dm_list) / atr * 100
    dx = abs(plus_di - minus_di) / (plus_di + minus_di) * 100 if (plus_di + minus_di) > 0 else 0
    # 正值=上升趋势, 负值=下降趋势
    sign = 1 if plus_di > minus_di else -1
    return float(sign * dx / 100)


def trend_linear_slope(close, lookback):
    """线性回归斜率 / 均值"""
    if len(close) < lookback:
        return None
    recent = close.iloc[-lookback:]
    x = np.arange(len(recent))
    slope, _, _, _, _ = stats.linregress(x, recent.values)
    mean_price = recent.mean()
    if mean_price == 0:
        return 0.0
    return float(slope * lookback / mean_price)


def trend_hurst(close, lookback):
    """Hurst指数估计: >0.5趋势持续, <0.5均值回归"""
    if len(close) < lookback * 2:
        return None
    rets = np.log(close.iloc[-lookback*2:] / close.iloc[-lookback*2:].shift(1)).dropna()
    if len(rets) < 30:
        return None

    lags = [10, 20, 40, 80]
    lag_vals = []
    for lag in lags:
        if lag > len(rets) // 2:
            break
        diff = rets.rolling(lag).sum().dropna()
        if len(diff) > 0:
            lag_vals.append(np.log(max(diff.std(), 1e-10)))

    if len(lag_vals) < 2:
        return None
    x = np.log([l for l in lags[:len(lag_vals)]])
    slope, _, _, _, _ = stats.linregress(x, lag_vals)
    # 标准化到[-1, 1]: Hurst=0.5 -> 0, Hurst>0.5 -> 正值
    return float((slope - 0.5) * 2)


def trend_ma_slope(close, ma_period):
    """均线斜率: MA的5日变化率"""
    if len(close) < ma_period + 5:
        return None
    ma_series = close.rolling(ma_period).mean().dropna()
    if len(ma_series) < 6:
        return None
    ma_5d_ago = ma_series.iloc[-6]
    ma_now = ma_series.iloc[-1]
    if ma_5d_ago == 0:
        return 0.0
    return float((ma_now - ma_5d_ago) / ma_5d_ago)


def trend_ichimoku(close, high, low, conversion=9, base=26):
    """一目均衡简化: 价格相对云层位置"""
    if len(close) < base * 2:
        return None
    # 转换线
    conv = (high.iloc[-conversion:].max() + low.iloc[-conversion:].min()) / 2
    # 基准线
    base_line = (high.iloc[-base:].max() + low.iloc[-base:].min()) / 2
    # 价格相对云层
    cloud = (conv + base_line) / 2
    if cloud == 0:
        return 0.0
    return float((close.iloc[-1] - cloud) / cloud)


# ================================================================
#  高阶矩因子 (Higher Moments) — 偏度/峰度/尾部
# ================================================================

def distribution_skewness(close, lookback):
    """滚动收益偏度"""
    if len(close) < lookback + 2:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    if rets.std() == 0:
        return 0.0
    return float(rets.skew())


def distribution_kurtosis(close, lookback):
    """滚动收益峰度 (excess kurtosis)"""
    if len(close) < lookback + 2:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    if rets.std() == 0:
        return 0.0
    return float(rets.kurtosis())


def distribution_tail_index(close, lookback, tail_pct=0.05):
    """Hill尾部指数估计: 值越大尾部越薄"""
    if len(close) < lookback + 2:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    if len(rets) < 20:
        return None
    neg_rets = -rets[rets < 0]
    if len(neg_rets) < 5:
        return None
    threshold = np.quantile(neg_rets, 1 - tail_pct)
    exceedances = neg_rets[neg_rets >= threshold]
    if len(exceedances) < 3 or threshold <= 0:
        return None
    hill = 1.0 / (np.mean(np.log(exceedances / threshold)))
    return float(hill)


def distribution_var_cvar_ratio(close, lookback, confidence=0.95):
    """VaR/CVaR比率: 值越大风险越集中"""
    if len(close) < lookback + 2:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    var = np.quantile(rets, 1 - confidence)
    cvar = rets[rets <= var].mean()
    if abs(cvar) < 1e-10:
        return 0.0
    return float(abs(var / cvar))


# ================================================================
#  相关性因子 (Correlation) — 跨ETF相关性结构
# ================================================================

def correlation_market_beta(close, market_close, lookback):
    """滚动市场相关性beta"""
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
    return float(etf.corr(mkt))


def correlation_autocorr(close, lag, lookback):
    """收益自相关: 反转效应检测"""
    if len(close) < lookback + lag + 2:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    if len(rets) < lag + 2:
        return None
    return float(rets.autocorr(lag))


def correlation_r_squared(close, market_close, lookback):
    """市场R²: 独立行情的程度"""
    if len(close) < lookback + 2 or len(market_close) < lookback + 2:
        return None
    etf_rets = close.pct_change().dropna().iloc[-lookback:]
    mkt_rets = market_close.pct_change().dropna().iloc[-lookback:]
    common_idx = etf_rets.index.intersection(mkt_rets.index)
    if len(common_idx) < lookback // 2:
        return None
    etf = etf_rets.loc[common_idx]
    mkt = mkt_rets.loc[common_idx]
    slope, intercept, r, p, std_err = stats.linregress(mkt, etf)
    return float(r ** 2)


# ================================================================
#  量价互动因子 (Volume-Price Interaction)
# ================================================================

def vp_correlation(close, volume, lookback):
    """量价相关性: 正=量价配合, 负=量价背离"""
    if len(close) < lookback + 2:
        return None
    price_chg = close.pct_change().dropna().iloc[-lookback:]
    vol = volume.pct_change().dropna()
    common_idx = price_chg.index.intersection(vol.index)
    if len(common_idx) < lookback // 2:
        return None
    return float(price_chg.loc[common_idx].corr(vol.loc[common_idx]))


def vp_price_impact(close, volume, lookback):
    """价格冲击: 单位成交量引起的价格变动"""
    if len(close) < lookback + 2:
        return None
    abs_ret = close.pct_change().dropna().abs().iloc[-lookback:]
    vol_ratio = volume.iloc[-lookback:] / volume.iloc[-lookback:].mean()
    if vol_ratio.std() == 0:
        return None
    # Amihud方向分化版: 区分上涨和下跌的冲击
    ret_signed = close.pct_change().dropna().iloc[-lookback:]
    up_impact = abs_ret[ret_signed > 0].mean() if (ret_signed > 0).any() else 0
    down_impact = abs_ret[ret_signed < 0].mean() if (ret_signed < 0).any() else 0
    if up_impact + down_impact == 0:
        return 0.0
    # 正值=上涨冲击大(乐观), 负值=下跌冲击大(恐慌)
    return float((up_impact - down_impact) / (up_impact + down_impact))


def vp_vwap_deviation(high, low, close, volume):
    """VWAP偏离: 收盘价相对成交均价的位置"""
    if len(close) < 5:
        return None
    typical = (high + low + close) / 3
    vwap = (typical * volume).sum() / volume.sum()
    if vwap == 0:
        return 0.0
    return float((close.iloc[-1] - vwap) / vwap)


def vp_volume_concentration(close, volume, lookback):
    """量集中度: 大成交量日的价格贡献"""
    if len(close) < lookback + 2:
        return None
    vol = volume.iloc[-lookback:]
    rets = close.pct_change().dropna().iloc[-lookback:]
    common = min(len(vol), len(rets))
    vol = vol.iloc[-common:]
    rets = rets.iloc[-common:]
    # Top 20%成交量日的收益贡献
    threshold = vol.quantile(0.8)
    high_vol_mask = vol >= threshold
    if high_vol_mask.sum() == 0 or high_vol_mask.sum() == len(rets):
        return 0.0
    high_vol_ret = rets[high_vol_mask].mean()
    low_vol_ret = rets[~high_vol_mask].mean()
    return float(high_vol_ret - low_vol_ret)


# ================================================================
#  扩展动量因子 (Extended Momentum)
# ================================================================

def momentum_vol_scaled(close, lookback):
    """波动率缩放动量: 单位风险的收益"""
    if len(close) < lookback + 2:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    if rets.std() == 0:
        return 0.0
    ann_ret = (close.iloc[-1] / close.iloc[-lookback] - 1)
    ann_vol = rets.std() * np.sqrt(252)
    return float(ann_ret / ann_vol)


def momentum_12m1m(close):
    """12月-1月动量: 剔除最近1月以排除短期反转效应"""
    if len(close) < 252 + 22:
        return None
    ret_12m = close.iloc[-1] / close.iloc[-252] - 1
    ret_1m = close.iloc[-1] / close.iloc[-22] - 1
    return float(ret_12m - ret_1m)


def momentum_jump_filtered(close, lookback, jump_threshold=0.05):
    """剔除跳空后的动量: 过滤异常波动日"""
    if len(close) < lookback + 2:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    # 剔除超过阈值的天
    filtered = rets[rets.abs() <= jump_threshold]
    if len(filtered) < 5:
        return None
    cum_ret = (1 + filtered).prod() - 1
    return float(cum_ret)


def momentum_residual(close, market_close, lookback):
    """残差动量: 剔除市场beta后的独立动量"""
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
    residual_rets = etf - beta * mkt
    cum_residual = (1 + residual_rets).prod() - 1
    return float(cum_residual)


# ================================================================
#  扩展波动率因子 (Extended Volatility)
# ================================================================

def volatility_yang_zhang(open_price, high, low, close, lookback):
    """Yang-Zhang波动率估计量: 结合隔夜和日内波动"""
    if len(close) < lookback + 2:
        return None
    open_ = open_price.iloc[-lookback:]
    high_ = high.iloc[-lookback:]
    low_ = low.iloc[-lookback:]
    close_ = close.iloc[-lookback:]
    close_prev = close.shift(1).iloc[-lookback:]

    # Overnight return
    oc = np.log(open_ / close_prev)
    # Open-to-close return
    cc = np.log(close_ / open_)
    # Rogers-Satchell component
    rs = np.log(high_ / close_) * np.log(high_ / open_) + np.log(low_ / close_) * np.log(low_ / open_)
    # Yang-Zhang
    k = 0.34 / (1.34 + (lookback + 1) / (lookback - 1))
    sigma_o = oc.std() ** 2
    sigma_c = cc.std() ** 2
    sigma_rs = rs.mean()

    vyz = np.sqrt(sigma_o + k * sigma_c + (1 - k) * sigma_rs) * np.sqrt(252)
    return float(vyz)


def volatility_garman_klass(open_price, high, low, close, lookback):
    """Garman-Klass波动率: 利用OHLC信息"""
    if len(close) < lookback + 2:
        return None
    open_ = open_price.iloc[-lookback:]
    high_ = high.iloc[-lookback:]
    low_ = low.iloc[-lookback:]
    close_ = close.iloc[-lookback:]

    term1 = 0.5 * np.log(high_ / low_) ** 2
    term2 = (2 * np.log(2) - 1) * np.log(close_ / open_) ** 2
    gk = term1 - term2
    sigma = np.sqrt(gk.mean()) * np.sqrt(252)
    return float(sigma)


def volatility_rogers_satchell(open_price, high, low, close, lookback):
    """Rogers-Satchell波动率: 允许漂移的OHLC估计量"""
    if len(close) < lookback + 2:
        return None
    open_ = open_price.iloc[-lookback:]
    high_ = high.iloc[-lookback:]
    low_ = low.iloc[-lookback:]
    close_ = close.iloc[-lookback:]

    rs = (np.log(high_ / close_) * np.log(high_ / open_) +
          np.log(low_ / close_) * np.log(low_ / open_))
    sigma = np.sqrt(rs.mean()) * np.sqrt(252)
    return float(sigma)


def volatility_upside_downside_ratio(close, lookback):
    """上行/下行波动比率: 值>1=偏多, <1=偏空"""
    if len(close) < lookback + 2:
        return None
    rets = close.pct_change().dropna().iloc[-lookback:]
    upside = rets[rets > 0].std() * np.sqrt(252)
    downside = rets[rets < 0].std() * np.sqrt(252)
    if downside == 0:
        return 2.0 if upside > 0 else 1.0
    return float(upside / downside)


def volatility_intraday_proxy(high, low, close, lookback):
    """日内波动代理: 日内振幅与收益的比较"""
    if len(close) < lookback + 1:
        return None
    hi_range = (high.iloc[-lookback:] / low.iloc[-lookback:] - 1)
    abs_ret = close.pct_change().dropna().iloc[-(lookback-1):].abs()
    common = min(len(hi_range), len(abs_ret))
    if common < 5:
        return None
    ratio = hi_range.iloc[-common:].mean() / abs_ret.iloc[-common:].mean() if abs_ret.mean() > 0 else 1.0
    return float(ratio)


# ================================================================
#  扩展趋势因子 (Extended Trend)
# ================================================================

def trend_macd_signal(close, fast=12, slow=26, signal=9):
    """MACD信号线: 正值=多头信号"""
    if len(close) < slow + signal + 1:
        return None
    ema_fast = close.ewm(span=fast).mean()
    ema_slow = close.ewm(span=slow).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal).mean()
    return float(macd.iloc[-1] - signal_line.iloc[-1])


def trend_donchian(close, high, low, lookback):
    """Donchian通道位置: 0=低位, 1=高位"""
    if len(close) < lookback:
        return None
    hh = high.iloc[-lookback:].max()
    ll = low.iloc[-lookback:].min()
    if hh == ll:
        return 0.5
    return float((close.iloc[-1] - ll) / (hh - ll))


def trend_parabolic_sar_proxy(high, low, close):
    """Parabolic SAR代理: 趋势方向信号"""
    if len(close) < 20:
        return None
    # 简化版: 基于极值点的趋势方向
    high_ = high.iloc[-20:]
    low_ = low.iloc[-20:]
    close_ = close.iloc[-20:]
    hh = high_.max()
    ll = low_.min()
    # SAR方向: 价格在50%以上看多
    range_val = hh - ll
    if range_val == 0:
        return 0.0
    return float((close_.iloc[-1] - ll) / range_val - 0.5) * 2  # 映射到[-1, 1]


def trend_efficiency_ratio(close, lookback):
    """Kaufman效率比率: 趋势方向性强度, 1=纯趋势, 0=纯噪音"""
    if len(close) < lookback + 1:
        return None
    direction = abs(close.iloc[-1] - close.iloc[-lookback])
    noise = close.diff().abs().iloc[-lookback:].sum()
    if noise == 0:
        return 0.0
    return float(direction / noise)


def trend_ma_envelope(close, ma_period, envelope_pct=0.05):
    """均线包络位置: 价格在MA包络带中的相对位置"""
    if len(close) < ma_period:
        return None
    ma = close.iloc[-ma_period:].mean()
    if ma == 0:
        return 0.0
    upper = ma * (1 + envelope_pct)
    lower = ma * (1 - envelope_pct)
    price = close.iloc[-1]
    if upper == lower:
        return 0.0
    # 0=下轨, 0.5=均线, 1=上轨
    position = (price - lower) / (upper - lower)
    return float(np.clip(position, -0.2, 1.2))


def trend_aroon(high, low, lookback):
    """Aroon指标: 正值=上升趋势强, 负值=下降趋势强"""
    if len(high) < lookback:
        return None
    hh_idx = high.iloc[-lookback:].argmax()
    ll_idx = low.iloc[-lookback:].argmin()
    aroon_up = (lookback - hh_idx) / lookback * 100
    aroon_down = (lookback - ll_idx) / lookback * 100
    return float((aroon_up - aroon_down) / 100)  # 映射到[-1, 1]


# ================================================================
#  FactorLibrary — 因子计算与IC检验
# ================================================================

class FactorLibrary:
    """量价因子库: 计算全部因子, IC检验, 因子筛选"""

    def __init__(self):
        # 注册所有因子 (name -> (function, default_params))
        self.factors = self._register_factors()

    def _register_factors(self):
        """注册全部 ~120个因子变体"""
        factors = {}

        # === 动量因子 (15) ===
        for lb in [5, 10, 20, 60]:
            factors[f"momentum_roc_{lb}d"] = (
                lambda c, lb=lb: momentum_roc(c, lb),
                f"ROC动量 {lb}日"
            )
        for span in [5, 10, 20, 60]:
            factors[f"momentum_ewma_{span}d"] = (
                lambda c, span=span: momentum_ewma(c, span),
                f"EWMA动量 {span}日"
            )
        for lb in [10, 20, 60]:
            factors[f"momentum_sharpe_{lb}d"] = (
                lambda c, lb=lb: momentum_sharpe(c, lb),
                f"动量夏普 {lb}日"
            )
        for lb in [20, 60]:
            factors[f"momentum_risk_adj_{lb}d"] = (
                lambda c, lb=lb: momentum_risk_adjusted(c, lb),
                f"风险调整动量 {lb}日"
            )
        factors["momentum_alpha_20d"] = (
            lambda c, bm=None: momentum_alpha(c, bm, 20) if bm is not None else None,
            "相对基准超额动量 20日"
        )
        factors["momentum_alpha_60d"] = (
            lambda c, bm=None: momentum_alpha(c, bm, 60) if bm is not None else None,
            "相对基准超额动量 60日"
        )

        # === 反转因子 (12) ===
        for lb in [1, 3, 5, 10, 20]:
            factors[f"reversal_{lb}d"] = (
                lambda c, lb=lb: reversal_short_term(c, lb),
                f"短期反转 {lb}日"
            )
        factors["reversal_gap"] = (
            lambda o, c: reversal_gap(o, c),
            "缺口反转"
        )
        factors["reversal_intraday"] = (
            lambda o, h, l, c: reversal_intraday(o, h, l, c),
            "日内反转"
        )
        for lb in [10, 20]:
            factors[f"reversal_rsi_div_{lb}d"] = (
                lambda c, lb=lb: reversal_rsi_divergence(c, lb),
                f"RSI背离 {lb}日"
            )
        for lb in [10, 20, 60]:
            factors[f"reversal_dd_recovery_{lb}d"] = (
                lambda c, lb=lb: reversal_max_drawdown_recovery(c, lb),
                f"回撤恢复 {lb}日"
            )

        # === 流动性因子 (16) ===
        for s, l in [(5, 20), (5, 60), (10, 20), (10, 60)]:
            factors[f"liquidity_vol_ratio_{s}_{l}"] = (
                lambda v, s=s, l=l: liquidity_volume_ratio(v, s, l),
                f"量比 {s}/{l}日"
            )
        for lb in [10, 20, 60]:
            factors[f"liquidity_turnover_accel_{lb}d"] = (
                lambda t, lb=lb: liquidity_turnover_accel(t, lb),
                f"换手率加速度 {lb}日"
            )
        for lb in [10, 20]:
            factors[f"liquidity_amihud_{lb}d"] = (
                lambda c, a, lb=lb: liquidity_amihud(c, a, lb),
                f"Amihud非流动性 {lb}日"
            )
        for lb in [20, 60]:
            factors[f"liquidity_dollar_pct_{lb}d"] = (
                lambda c, v, lb=lb: liquidity_dollar_volume_percentile(c, v, lb),
                f"成交额分位数 {lb}日"
            )
        for lb in [20, 60]:
            factors[f"liquidity_turnover_breakout_{lb}d"] = (
                lambda t, lb=lb: liquidity_turnover_breakout(t, lb),
                f"换手率突破 {lb}日"
            )
        for lb in [20, 60]:
            factors[f"liquidity_stability_{lb}d"] = (
                lambda v, lb=lb: liquidity_volume_stability(v, lb),
                f"成交量稳定性 {lb}日"
            )

        # === 波动率因子 (20) ===
        for lb in [5, 10, 20, 60]:
            factors[f"vol_realized_{lb}d"] = (
                lambda c, lb=lb: volatility_realized(c, lb),
                f"已实现波动率 {lb}日"
            )
        for lb in [10, 20]:
            factors[f"vol_parkinson_{lb}d"] = (
                lambda h, l, lb=lb: volatility_parkinson(h, l, lb),
                f"Parkinson波动率 {lb}日"
            )
        for s, l in [(5, 20), (10, 60)]:
            factors[f"vol_of_vol_{s}_{l}"] = (
                lambda c, s=s, l=l: volatility_of_volatility(c, s, l),
                f"波动率的波动率 {s}/{l}日"
            )
        for lb in [10, 20]:
            factors[f"vol_hl_range_{lb}d"] = (
                lambda h, l, c, lb=lb: volatility_high_low_range(h, l, c, lb),
                f"高低价振幅 {lb}日"
            )
        for lb in [20, 60]:
            factors[f"vol_beta_{lb}d"] = (
                lambda c, bm, lb=lb: volatility_beta(c, bm, lb),
                f"Beta {lb}日"
            )
        for lb in [10, 20, 60]:
            factors[f"vol_downside_{lb}d"] = (
                lambda c, lb=lb: volatility_downside_ratio(c, lb),
                f"下行波动占比 {lb}日"
            )
        for lb in [20, 60]:
            factors[f"vol_tail_{lb}d"] = (
                lambda c, lb=lb: volatility_tail_risk(c, lb),
                f"尾部风险 {lb}日"
            )
        factors["vol_garch_20d"] = (
            lambda c: volatility_garch_proxy(c, 20),
            "GARCH代理 20日"
        )

        # === 趋势因子 (17) ===
        for ma in [5, 10, 20, 60]:
            factors[f"trend_ma_dist_{ma}d"] = (
                lambda c, ma=ma: trend_ma_distance(c, ma),
                f"MA偏离 {ma}日"
            )
        for f, s in [(5, 20), (10, 40), (10, 60), (20, 60)]:
            factors[f"trend_ma_cross_{f}_{s}"] = (
                lambda c, f=f, s=s: trend_ma_crossover(c, f, s),
                f"MA交叉 {f}/{s}日"
            )
        factors["trend_adx_14d"] = (
            lambda h, l, c: trend_adx(h, l, c, 14),
            "ADX趋势强度 14日"
        )
        for lb in [20, 60]:
            factors[f"trend_linear_slope_{lb}d"] = (
                lambda c, lb=lb: trend_linear_slope(c, lb),
                f"线性斜率 {lb}日"
            )
        for lb in [60, 120]:
            factors[f"trend_hurst_{lb}d"] = (
                lambda c, lb=lb: trend_hurst(c, lb),
                f"Hurst指数 {lb}日"
            )
        for ma in [10, 20]:
            factors[f"trend_ma_slope_{ma}d"] = (
                lambda c, ma=ma: trend_ma_slope(c, ma),
                f"MA斜率 {ma}日"
            )
        factors["trend_ichimoku"] = (
            lambda c, h, l: trend_ichimoku(c, h, l),
            "一目均衡简化"
        )

        # === 高阶矩因子 (8) ===
        for lb in [20, 60]:
            factors[f"dist_skew_{lb}d"] = (
                lambda c, lb=lb: distribution_skewness(c, lb),
                f"收益偏度 {lb}日"
            )
        for lb in [20, 60]:
            factors[f"dist_kurt_{lb}d"] = (
                lambda c, lb=lb: distribution_kurtosis(c, lb),
                f"收益峰度 {lb}日"
            )
        factors["dist_tail_index_60d"] = (
            lambda c: distribution_tail_index(c, 60),
            "尾部指数 60日"
        )
        for lb in [20, 60]:
            factors[f"dist_var_cvar_{lb}d"] = (
                lambda c, lb=lb: distribution_var_cvar_ratio(c, lb),
                f"VaR/CVaR比率 {lb}日"
            )
        # autocorr variants (short/long lag)
        for lag in [1, 5, 10]:
            factors[f"corr_autocorr_lag{lag}_60d"] = (
                lambda c, lag=lag: correlation_autocorr(c, lag, 60),
                f"收益自相关 lag={lag}"
            )

        # === 相关性因子 (6) ===
        for lb in [20, 60]:
            factors[f"corr_market_beta_{lb}d"] = (
                lambda c, bm, lb=lb: correlation_market_beta(c, bm, lb),
                f"市场相关性 {lb}日"
            )
        for lb in [20, 60]:
            factors[f"corr_r_squared_{lb}d"] = (
                lambda c, bm, lb=lb: correlation_r_squared(c, bm, lb),
                f"市场R² {lb}日"
            )

        # === 量价互动因子 (7) ===
        for lb in [20, 60]:
            factors[f"vp_corr_{lb}d"] = (
                lambda c, v, lb=lb: vp_correlation(c, v, lb),
                f"量价相关性 {lb}日"
            )
        for lb in [20, 60]:
            factors[f"vp_impact_{lb}d"] = (
                lambda c, v, lb=lb: vp_price_impact(c, v, lb),
                f"价格冲击方向 {lb}日"
            )
        factors["vp_vwap_dev"] = (
            lambda h, l, c, v: vp_vwap_deviation(h, l, c, v),
            "VWAP偏离"
        )
        for lb in [20, 60]:
            factors[f"vp_vol_conc_{lb}d"] = (
                lambda c, v, lb=lb: vp_volume_concentration(c, v, lb),
                f"量集中度 {lb}日"
            )

        # === 扩展动量因子 (8) ===
        for lb in [20, 60]:
            factors[f"momentum_vol_scaled_{lb}d"] = (
                lambda c, lb=lb: momentum_vol_scaled(c, lb),
                f"波动率缩放动量 {lb}日"
            )
        factors["momentum_12m1m"] = (
            lambda c: momentum_12m1m(c),
            "12月-1月动量 (无回看偏差)"
        )
        for lb in [20, 60]:
            factors[f"momentum_jump_filt_{lb}d"] = (
                lambda c, lb=lb: momentum_jump_filtered(c, lb),
                f"剔除跳空动量 {lb}日"
            )
        for lb in [20, 60]:
            factors[f"momentum_residual_{lb}d"] = (
                lambda c, bm, lb=lb: momentum_residual(c, bm, lb),
                f"残差动量 {lb}日"
            )

        # === 扩展波动率因子 (8) ===
        factors["vol_yang_zhang_20d"] = (
            lambda o, h, l, c: volatility_yang_zhang(o, h, l, c, 20),
            "Yang-Zhang波动率 20日"
        )
        factors["vol_garman_klass_20d"] = (
            lambda o, h, l, c: volatility_garman_klass(o, h, l, c, 20),
            "Garman-Klass波动率 20日"
        )
        factors["vol_rogers_satchell_20d"] = (
            lambda o, h, l, c: volatility_rogers_satchell(o, h, l, c, 20),
            "Rogers-Satchell波动率 20日"
        )
        for lb in [20, 60]:
            factors[f"vol_up_down_ratio_{lb}d"] = (
                lambda c, lb=lb: volatility_upside_downside_ratio(c, lb),
                f"上行/下行波动比 {lb}日"
            )
        factors["vol_intraday_proxy_20d"] = (
            lambda h, l, c: volatility_intraday_proxy(h, l, c, 20),
            "日内波动代理 20日"
        )
        factors["vol_intraday_proxy_60d"] = (
            lambda h, l, c: volatility_intraday_proxy(h, l, c, 60),
            "日内波动代理 60日"
        )

        # === 扩展趋势因子 (10) ===
        factors["trend_macd_signal"] = (
            lambda c: trend_macd_signal(c),
            "MACD信号线"
        )
        for lb in [20, 60]:
            factors[f"trend_donchian_{lb}d"] = (
                lambda h, l, c, lb=lb: trend_donchian(c, h, l, lb),
                f"Donchian通道 {lb}日"
            )
        factors["trend_parabolic_sar"] = (
            lambda h, l, c: trend_parabolic_sar_proxy(h, l, c),
            "Parabolic SAR代理"
        )
        for lb in [20, 60]:
            factors[f"trend_eff_ratio_{lb}d"] = (
                lambda c, lb=lb: trend_efficiency_ratio(c, lb),
                f"Kaufman效率比率 {lb}日"
            )
        for ma in [20, 60]:
            factors[f"trend_ma_envelope_{ma}d"] = (
                lambda c, ma=ma: trend_ma_envelope(c, ma),
                f"MA包络位置 {ma}日"
            )
        factors["trend_aroon_20d"] = (
            lambda h, l: trend_aroon(h, l, 20),
            "Aroon趋势 20日"
        )
        factors["trend_aroon_60d"] = (
            lambda h, l: trend_aroon(h, l, 60),
            "Aroon趋势 60日"
        )

        return factors

    def get_factor_names(self):
        return list(self.factors.keys())

    def get_factor_count(self):
        return len(self.factors)

    def compute_factor(self, name, df, benchmark_df=None):
        """计算单个因子值"""
        if name not in self.factors:
            return None

        func, desc = self.factors[name]
        try:
            close = df["close"] if "close" in df.columns else None
            if close is None:
                return None

            # 根据因子类型传递不同的参数
            fn = name.lower()

            # OHLCV full (Yang-Zhang, Garman-Klass, Rogers-Satchell)
            if any(x in fn for x in ("yang_zhang", "garman_klass", "rogers_satchell")):
                if all(c in df.columns for c in ("open", "high", "low")):
                    return func(df["open"], df["high"], df["low"], df["close"])
                return None

            # VWAP deviation: high, low, close, volume
            elif "vwap" in fn:
                if all(c in df.columns for c in ("high", "low", "volume")):
                    return func(df["high"], df["low"], df["close"], df["volume"])
                return None

            # Donchian / Parabolic SAR / Aroon: high, low, close
            elif any(x in fn for x in ("donchian", "parabolic_sar", "aroon")):
                if all(c in df.columns for c in ("high", "low")):
                    return func(df["high"], df["low"], df["close"])
                return None

            # Intraday proxy: high, low, close
            elif "vol_intraday" in fn:
                if all(c in df.columns for c in ("high", "low")):
                    return func(df["high"], df["low"], df["close"])
                return None

            # Gap reversal
            elif "gap" in fn and "open" in df.columns:
                return func(df["open"], df["close"])
            elif "intraday" in fn:
                return func(df["open"], df["high"], df["low"], df["close"])

            # ADX / Ichimoku
            elif "adx" in fn or "ichimoku" in fn:
                return func(df["high"], df["low"], df["close"])

            # Parkinson / high-low range
            elif "parkinson" in fn or "hl_range" in fn:
                return func(df["high"], df["low"], df["close"])

            # Beta / Alpha / Residual / Market beta / R-squared — need benchmark
            elif any(x in fn for x in ("beta", "alpha", "residual", "corr_market", "r_squared")):
                if benchmark_df is not None:
                    return func(df["close"], benchmark_df["close"])
                return None

            # Amihud
            elif "amihud" in fn and "amount" in df.columns:
                return func(df["close"], df["amount"])

            # Dollar percentile
            elif "dollar_pct" in fn:
                return func(df["close"], df["volume"])

            # Turnover-based (if turnover column present)
            elif "turnover" in fn and "turnover" in df.columns:
                return func(df["turnover"])

            # Volume ratio / stability
            elif "vol_ratio" in fn or "stability" in fn:
                return func(df["volume"])

            # Volume-price interaction (corr, impact, concentration)
            elif any(x in fn for x in ("vp_corr", "vp_impact", "vp_vol_conc")):
                if "volume" in df.columns:
                    return func(df["close"], df["volume"])
                return None

            else:
                # 默认: 只传close
                return func(df["close"])
        except Exception:
            return None

    def compute_all(self, price_data, current_date, benchmark_code=None):
        """计算所有因子在所有ETF上的值
        Returns: dict[code] -> dict[factor_name -> float]
        """
        result = {}
        for code, df in price_data.items():
            if df is None or len(df) == 0:
                continue

            # 截取到current_date
            mask = df.index <= current_date
            df_cut = df.loc[mask]

            if len(df_cut) < 60:  # 数据太少跳过
                continue

            # 基准DF (用于beta/alpha因子)
            bm_df = None
            if benchmark_code and benchmark_code in price_data:
                bm_full = price_data[benchmark_code]
                bm_mask = bm_full.index <= current_date
                bm_df = bm_full.loc[bm_mask]

            factors = {}
            for name in self.factors:
                val = self.compute_factor(name, df_cut, bm_df)
                if val is not None and not np.isnan(val) and np.isfinite(val):
                    factors[name] = float(val)

            if factors:
                result[code] = factors

        return result

    def ic_test(self, factor_name, factor_values, forward_returns, method="rank"):
        """计算单个因子的IC值
        Args:
            factor_values: dict[code -> float]
            forward_returns: dict[code -> float] (未来N日收益率)
            method: "rank" (rank IC) or "pearson" (Pearson IC)
        Returns: (ic_value: float, t_stat: float)
        """
        codes = set(factor_values.keys()) & set(forward_returns.keys())
        if len(codes) < 10:
            return None, None

        fv = [factor_values[c] for c in codes]
        fr = [forward_returns[c] for c in codes]

        if method == "rank":
            fv_rank = stats.rankdata(fv)
            fr_rank = stats.rankdata(fr)
            ic, _ = stats.spearmanr(fv_rank, fr_rank)
        else:
            ic, _ = stats.pearsonr(fv, fr)

        return float(ic), None

    def filter_by_ic(self, price_data, dates, forward_days=5, min_ic=0.03, min_abs_ic=True):
        """批量IC检验，筛选有效因子
        Returns: list of (factor_name, mean_ic, ic_std)
        """
        results = []
        for name in self.factors:
            ic_values = []

            for i, date in enumerate(dates[:-forward_days]):
                # 计算当期因子值
                factor_vals = {}
                for code, df in price_data.items():
                    mask = df.index <= date
                    if mask.sum() < 60:
                        continue
                    val = self.compute_factor(name, df.loc[mask])
                    if val is not None and np.isfinite(val):
                        factor_vals[code] = val

                # 计算forward returns
                forward_ret = {}
                future_date = dates[i + forward_days]
                for code, df in price_data.items():
                    mask_now = df.index <= date
                    mask_future = df.index <= future_date
                    if mask_now.sum() < 60 or mask_future.sum() < 60:
                        continue
                    price_now = df.loc[mask_now, "close"].iloc[-1]
                    price_future = df.loc[mask_future, "close"].iloc[-1]
                    forward_ret[code] = (price_future - price_now) / price_now

                ic, _ = self.ic_test(name, factor_vals, forward_ret)
                if ic is not None:
                    ic_values.append(ic)

            if len(ic_values) < 5:
                continue

            mean_ic = np.mean(ic_values)
            ic_std = np.std(ic_values)
            ic_ir = mean_ic / ic_std if ic_std > 0 else 0  # Information Ratio

            if (min_abs_ic and abs(mean_ic) >= min_ic) or (not min_abs_ic and mean_ic >= min_ic):
                results.append((name, mean_ic, ic_std, ic_ir, self.factors[name][1]))

        # 按|IC|排序
        results.sort(key=lambda x: abs(x[1]), reverse=True)
        return results
