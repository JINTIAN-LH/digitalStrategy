"""
A-Share Wealth Quantitative Trading System - Configuration
板块ETF量化交易系统 - 配置文件
"""

# ============================================================
# ETF标的池 (Sector ETF Universe) — 对标幻方: 纯行业/主题ETF
# 筛选标准: 上市≥24月, 近60日日均成交额≥5000万
# ============================================================
ETF_UNIVERSE = [
    # === 科技 / 半导体 / AI (16只) ===
    {"code": "159995", "name": "芯片ETF华夏", "sector": "半导体", "listed_date": "20200120", "category": "technology"},
    {"code": "516640", "name": "芯片ETF富国", "sector": "半导体", "listed_date": "20210819", "category": "technology"},
    {"code": "159813", "name": "半导体ETF鹏华", "sector": "半导体", "listed_date": "20200521", "category": "technology"},
    {"code": "159558", "name": "半导体设备ETF", "sector": "半导体设备", "listed_date": "20230615", "category": "technology"},
    {"code": "588170", "name": "科创半导体ETF", "sector": "半导体", "listed_date": "20231201", "category": "technology"},
    {"code": "515260", "name": "电子ETF华宝", "sector": "电子", "listed_date": "20200723", "category": "technology"},
    {"code": "515880", "name": "通信ETF国泰", "sector": "通信", "listed_date": "20190816", "category": "technology"},
    {"code": "516630", "name": "云计算ETF华夏", "sector": "云计算", "listed_date": "20210818", "category": "technology"},
    {"code": "516700", "name": "大数据ETF华宝", "sector": "大数据", "listed_date": "20210818", "category": "technology"},
    {"code": "562500", "name": "机器人ETF华夏", "sector": "机器人", "listed_date": "20211217", "category": "technology"},
    {"code": "159819", "name": "人工智能ETF易方达", "sector": "人工智能", "listed_date": "20200723", "category": "technology"},
    {"code": "159381", "name": "创业板AI ETF", "sector": "人工智能", "listed_date": "20231108", "category": "technology"},
    {"code": "159141", "name": "科创创业AI ETF", "sector": "人工智能", "listed_date": "20231211", "category": "technology"},
    {"code": "588760", "name": "科创AI ETF广发", "sector": "人工智能", "listed_date": "20240105", "category": "technology"},
    {"code": "159107", "name": "创业板软件ETF", "sector": "软件", "listed_date": "20231102", "category": "technology"},
    {"code": "159887", "name": "银行ETF富国", "sector": "金融", "listed_date": "20210512", "category": "financial"},

    # === 新能源 / 电池 / 制造 (5只) ===
    {"code": "159796", "name": "电池ETF汇添富", "sector": "新能源", "listed_date": "20220318", "category": "new_energy"},
    {"code": "159566", "name": "储能电池ETF", "sector": "储能", "listed_date": "20240103", "category": "new_energy"},
    {"code": "159667", "name": "工业母机ETF", "sector": "高端制造", "listed_date": "20221012", "category": "manufacturing"},
    {"code": "560710", "name": "船舶ETF富国", "sector": "船舶", "listed_date": "20240618", "category": "manufacturing"},
    {"code": "159326", "name": "电网设备ETF", "sector": "电力设备", "listed_date": "20231127", "category": "infrastructure"},

    # === 周期 / 资源 (1只) ===
    {"code": "159876", "name": "有色ETF华宝", "sector": "有色金属", "listed_date": "20210310", "category": "resources"},

    # === 金融 / 传媒 (1只) ===
    {"code": "512980", "name": "传媒ETF广发", "sector": "传媒", "listed_date": "20171123", "category": "media"},

    # === 国防军工 (2只) ===
    {"code": "512670", "name": "国防ETF鹏华", "sector": "国防军工", "listed_date": "20190801", "category": "defense"},
    {"code": "512660", "name": "军工ETF国泰", "sector": "国防军工", "listed_date": "20160728", "category": "defense"},

    # === 医药医疗 (3只) ===
    {"code": "512170", "name": "医疗ETF华宝", "sector": "医药医疗", "listed_date": "20190517", "category": "healthcare"},
    {"code": "159828", "name": "医疗ETF国泰", "sector": "医药医疗", "listed_date": "20201218", "category": "healthcare"},
    {"code": "512010", "name": "医药ETF华夏", "sector": "医药医疗", "listed_date": "20130906", "category": "healthcare"},

    # === 消费 (2只) ===
    {"code": "159928", "name": "消费ETF汇添富", "sector": "消费", "listed_date": "20130827", "category": "consumer"},
    {"code": "510630", "name": "消费ETF华夏", "sector": "消费", "listed_date": "20130328", "category": "consumer"},

    # === 新能源车 / 光伏 (3只) ===
    {"code": "515030", "name": "新能源车ETF华夏", "sector": "新能源车", "listed_date": "20200220", "category": "new_energy"},
    {"code": "159857", "name": "光伏ETF天弘", "sector": "光伏", "listed_date": "20210204", "category": "new_energy"},
    {"code": "515790", "name": "光伏ETF华泰", "sector": "光伏", "listed_date": "20201218", "category": "new_energy"},

    # === 基建 / 游戏 / 农业 (4只) ===
    {"code": "516970", "name": "基建ETF国泰", "sector": "基建", "listed_date": "20211022", "category": "infrastructure"},
    {"code": "159869", "name": "游戏ETF华夏", "sector": "游戏", "listed_date": "20210226", "category": "media"},
    {"code": "159825", "name": "农业ETF富国", "sector": "农业", "listed_date": "20201210", "category": "agriculture"},
    {"code": "159865", "name": "养殖ETF国泰", "sector": "养殖", "listed_date": "20210305", "category": "agriculture"},
]
# 总计: 35只纯行业ETF (对标幻方35只标的池)
# ============================================================
# ETF筛选器配置
# ============================================================
ETF_FILTERS = {
    "min_listed_months": 12,              # 最少上市月数 (放宽至12月以包含2022-2023上市ETF)
    "min_daily_turnover_cny": 30000000,   # 日均成交额最低3000万 (放宽以包含中小规模ETF)
    "turnover_lookback_days": 60,         # 成交额回看天数
}

# ============================================================
# 策略参数 (Strategy Parameters)
# ============================================================
STRATEGY = {
    "lookback_days": 10,        # 动量回看天数 (网格搜索最优: 10日短动量)
    "top_k": 5,                 # 持有板块数量 (网格搜索最优)
    "rebalance_days": 10,       # 调仓周期 ~双周频 (网格搜索最优)
    "min_momentum": -0.08,      # 最低动量阈值 (网格搜索最优: 更宽松)
}

# ============================================================
# 策略增强 (Strategy Enhancements)
# ============================================================
STRATEGY_ENHANCE = {
    # --- 成交量加权 ---
    "use_volume_weight": True,        # 是否启用成交量加权
    "volume_short_days": 5,           # 短期成交量计算天数
    "volume_long_days": 20,           # 长期成交量计算天数
    "volume_weight_factor": 0.3,      # 成交量因子权重 (0=关闭, 1=完全按量)

    # --- 均线过滤 ---
    "use_ma_filter": False,            # 是否启用均线过滤
    "ma_period": 50,                  # 均线周期
    "ma_filter_mode": "hard",         # "hard"=排除线下标的, "soft"=降低评分
    "ma_penalty": 0.5,                # soft模式下的惩罚系数

    # --- 双动量确认 ---
    "use_dual_momentum": True,        # 是否启用双动量确认
    "mom_short_days": 20,             # 短期动量天数
    "mom_long_days": 60,              # 长期动量天数
    "dual_momentum_mode": "confirm",  # "confirm"=短期排名+长期过滤, "both"=加权平均
    "mom_short_weight": 0.7,          # 短期动量权重
    "mom_long_weight": 0.3,           # 长期动量权重
}

# ============================================================
# 多策略配置 (Multi-Strategy Configs)
# ============================================================

# 策略1: 动量轮动 (已有 STRATEGY + STRATEGY_ENHANCE)

# 策略2: 均值回归 (Mean Reversion) — 网格搜索最优
MEAN_REVERSION = {
    "rsi_period": 14,             # RSI 计算周期
    "oversold_threshold": 25,     # 超卖阈值 (RSI < 此值触发买入)
    "exit_threshold": 50,         # 退出阈值 (RSI > 此值卖出)
    "top_k": 3,                   # 持有数量
    "rebalance_days": 20,         # 调仓周期 ~月频
    "max_hold_days": 10,          # 最长持有天数
}

# 策略3: 趋势跟踪 (Trend Following) — 网格搜索最优
TREND_FOLLOWING = {
    "ma_fast": 10,                # 快线周期
    "ma_slow": 40,                # 慢线周期
    "min_trend_strength": 0.02,   # 最小趋势强度 (MA差距至少2%)
    "top_k": 5,                   # 持有数量
    "rebalance_days": 5,          # 调仓周期
}

# 策略4: 行业轮动 + 资金流向 (Sector Rotation) — 网格搜索最优
SECTOR_ROTATION = {
    "rs_lookback": 30,            # 相对强度回看天数
    "mf_lookback": 15,            # 资金流向回看天数
    "rs_weight": 0.5,             # 相对强度权重
    "mf_weight": 0.5,             # 资金流向权重 (1-rs_weight)
    "top_k": 2,                   # 持有数量
    "rebalance_days": 20,         # 调仓周期 ~月频
}

# 策略5: 基本面景气轮动 (Fundamental Rotation) — 幻方Strategy A
FUNDAMENTAL_ROTATION = {
    "momentum_weight": 0.40,      # 动量因子权重
    "fundamental_weight": 0.30,    # 基本面代理因子权重
    "valuation_weight": 0.30,     # 估值代理因子权重
    "mom_short_days": 20,         # 短期动量天数
    "mom_long_days": 60,          # 长期动量天数
    "top_k": 4,                   # 持有4只ETF
    "rebalance_days": 20,         # 月度调仓
    "min_acceptance_excess_return": 0.12,  # 最低年化超额
    "min_acceptance_win_rate": 0.57,       # 最低胜率
}

# ============================================================
# 策略6: 市场自适应 (Market Adaptive) — P1
# 牛市用动量轮动 / 熊市用均值回归
# ============================================================
MARKET_ADAPTIVE = {
    # --- Regime Detection ---
    "regime_lookback": 60,              # 60-day window for regime detection
    "bull_return_threshold": 0.05,      # 60d index return > 5% = bull signal (higher bar)
    "bear_return_threshold": -0.05,     # 60d index return < -5% = bear signal
    "bull_breadth_threshold": 0.60,     # breadth > 60% = bull signal (higher bar)
    "bear_breadth_threshold": 0.40,     # breadth < 40% = bear signal
    "return_weight": 0.5,               # weight of index return in regime score
    "breadth_weight": 0.5,              # weight of market breadth in regime score
    "regime_sticky_threshold": 1.0,     # score >= 1.0 to switch regime (hysteresis)

    # --- Bull: MomentumRotation params (grid-search optimized) ---
    "momentum_params": {
        "lookback_days": 10,       # grid search best: short momentum
        "top_k": 5,                # max diversification
        "rebalance_days": 10,      # bi-weekly
        "min_momentum": -0.08,     # permissive filter
    },

    # --- Bear: MeanReversion params ---
    "mean_reversion_params": {
        "rsi_period": 14,
        "oversold_threshold": 25,
        "exit_threshold": 50,
        "top_k": 3,
        "rebalance_days": 20,
        "max_hold_days": 10,
    },

    "fast_mode": True,                  # skip expensive correlation calc
}

# ============================================================
# 策略7: 多因子打分 (Multi-Factor Scoring) — P2
# 18个精选因子 + 横截面Z-score归一化 + 加权综合打分
# ============================================================
MULTI_FACTOR = {
    "factors": [
        # Momentum (4)
        "momentum_roc_60d", "momentum_sharpe_60d",
        "momentum_risk_adj_60d", "momentum_vol_scaled_60d",
        # Reversal (3)
        "reversal_5d", "reversal_20d", "reversal_dd_recovery_20d",
        # Liquidity (3)
        "liquidity_vol_ratio_5_60", "liquidity_amihud_20d",
        "liquidity_dollar_pct_60d",
        # Volatility (2, negative direction)
        "vol_realized_60d", "vol_downside_60d",
        # Trend (4) — aroon/donchian/adx替代beta/aroon/market_beta
        "trend_ma_cross_10_60", "trend_eff_ratio_60d",
        "trend_donchian_20d", "trend_adx_14d",
        # Higher moments (1)
        "dist_skew_60d",
        # Autocorrelation (1) — replaces corr_market_beta
        "corr_autocorr_lag1_60d",
    ],

    # Factor direction: True = higher is better, False = lower is better
    "factor_direction": {
        "vol_realized_60d": False,
        "vol_downside_60d": False,
    },

    # --- Weighting ---
    "static_weights": None,             # None = equal weight; or dict of factor_name: weight
    "use_dynamic_weights": False,       # If True, use rolling IC to set factor weights
    "ic_update_frequency": 20,          # Update IC weights every N trading days

    # --- Portfolio Construction ---
    "top_k": 5,                         # Hold top N ETFs
    "rebalance_days": 10,               # Rebalance every N trading days
    "min_score_threshold": 0.0,         # Only hold ETFs with composite score > 0

    # --- Missing Data ---
    "max_missing_factor_pct": 0.5,      # Exclude ETF if missing > 50% of factors
    "zscore_clip": 3.0,                 # Clip Z-scores to [-3, 3]
}

# ============================================================
# 策略8: 多空轮动 (Long-Short Sector Rotation) — P3
# 做多强势行业 + 做空弱势行业 = 市场中性绝对收益
# ============================================================
LONG_SHORT = {
    "lookback_days": 20,           # ranking lookback period
    "top_k": 3,                    # long 3, short 3
    "rebalance_days": 10,          # bi-weekly rebalance
    "method": "momentum",          # "momentum" | "relative_strength"
    "min_score_spread": 0.02,      # minimum long-short score spread
    "use_vol_scale": True,         # inverse-vol position sizing
    "target_gross_exposure": 1.0,  # 1.0 = 100% long + 100% short (dollar-neutral)
    "max_single_position": 0.20,   # max 20% per single position
}

BACKTEST = {
    "start_date": "20230101",
    "end_date": "20260605",
    "initial_capital": 20000,    # 初始资金 2万元
    "commission_rate": 0.0005,   # 佣金费率 0.05%
    "slippage_rate": 0.001,     # 滑点 0.1%
    "min_lot_size": 100,        # 最小交易单位
    "risk_free_rate": 0.025,    # 无风险利率 2.5%
}

# ============================================================
# 风控参数 (Risk Parameters) — CVaR框架，对标幻方第三层风控
# ============================================================
RISK = {
    # --- 全市场波动率分位动态仓位管控 ---
    "volatility_lookback": 30,             # 市场波动率计算周期
    "vol_percentile_window": 252,           # 波动率分位计算窗口 (~1年)
    "vol_90th_pct_max_position": 0.20,     # 极端 >90%分位 → 总仓位≤20%
    "vol_50_90_pct_max_position": 0.55,    # 震荡 50~90%分位 → 总仓位≤55%
    "vol_below_50_pct_max_position": 0.75, # 温和 <50%分位 → 总仓位≤75%

    # --- 单标的仓位红线 ---
    "max_single_etf_pct": 0.18,            # 单只ETF最高仓位18%（曾40%）
    "max_etfs_held": 5,                    # 同时持仓上限5只

    # --- 波动率自适应止损（幻方同款）---
    "stop_loss_low_vol": 0.07,             # 年化波动率<25% → 固定止损7%
    "stop_loss_high_vol": 0.09,            # 年化波动率>35% → 止损上调至9%
    "vol_low_threshold": 0.25,             # 低波动率阈值（年化）
    "vol_high_threshold": 0.35,            # 高波动率阈值（年化）
    "stop_loss_lookback": 20,              # 计算单ETF波动率的回看天数

    # --- 账户熔断规则 ---
    "daily_loss_circuit_breaker": 0.05,    # 单日总账户回撤≥5% → 当日停止开仓 (上调: 板块ETF波动大)
    "circuit_breaker_reduce_to": 0.30,     # 熔断触发后总仓位降至30%以内
    "cumulative_loss_3day": 0.10,          # 连续3日累计回撤≥10% (上调: 避免频繁触发)
    "observation_reduce_to": 0.20,         # 全仓降至20%现金，进入风控观察期 (上调: 保留部分仓位)
    "observation_days": 3,                 # 观察期天数 (缩减: 3天足够恢复)

    # --- 保留原有 ---
    "max_drawdown_pct": 0.15,              # 最大回撤15%触发清仓 (上调: 板块ETF容忍更大回撤)
    "min_cash_pct": 0.05,                  # 最低现金比例5%
}

# ============================================================
# NLP舆情配置 (NLP Sentiment Configuration)
# ============================================================
NLP_CONFIG = {
    # --- 引擎选择 ---
    "engine": "deepseek",            # "keyword" | "deepseek" | "openai"
    "deepseek_model": "deepseek-v4-flash",
    "openai_model": "gpt-4o",
    "use_llm_fallback": True,        # LLM失败时自动回退关键词引擎

    # --- 请求控制 ---
    "max_news_per_request": 50,      # 单次最多分析新闻数
    "request_timeout": 30,           # API超时秒数
    "retry_times": 2,                # 重试次数
    "retry_delay": 1,                # 重试间隔秒

    # --- API密钥 (优先读环境变量, 这里可设默认值) ---
    # DEEPSEEK_API_KEY 从环境变量读取: os.environ["DEEPSEEK_API_KEY"]
    # OPENAI_API_KEY   从环境变量读取: os.environ["OPENAI_API_KEY"]
}

# ============================================================
# 数据配置 (Data Configuration)
# ============================================================
DATA = {
    "cache_dir": "data/cache",
    "retry_times": 3,
    "retry_delay": 1,           # 重试间隔秒
}

# ============================================================
# 券商配置 (Broker Configuration) — 实盘交易接口
# ============================================================
BROKER_CONFIG = {
    # --- 券商选择 ---
    "broker": "paper",               # "paper" | "huatai" | "eastmoney"

    # --- 通用设置 ---
    "initial_capital": 20000,        # 初始资金
    "commission_rate": 0.0005,       # 佣金费率
    "slippage_rate": 0.001,          # 滑点
    "min_lot_size": 100,             # 最小交易单位
    "save_path": "output/paper_trading/",

    # --- 华泰PB (broker="huatai" 时填入) ---
    # "account_id": "你的资金账号",
    # "api_key": "your-api-key",
    # "api_secret": "your-api-secret",
    # "base_url": "https://api.pb.htsc.com.cn",

    # --- 东方财富 (broker="eastmoney" 时填入) ---
    # "user": "你的资金账号",
    # "password": "交易密码",
    # "broker": "东方财富",  # easytrader券商名
}
