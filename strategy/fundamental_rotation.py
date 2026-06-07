"""
基本面景气轮动策略 (Strategy A) — 对标幻方第二层: 中长线景气轮动
- 多因子加权打分: 动量40% + 基本面代理30% + 估值代理30%
- 月度调仓 (20个交易日)
- 买入全市场得分TOP4 ETF, 等权重
- 验收标准: 历史多空分组年化超额>12%, 胜率>57%
"""
import numpy as np
import pandas as pd
from config import ETF_UNIVERSE
from factors.price_volume import FactorLibrary
from factors.fundamental import FundamentalFactorLibrary


class FundamentalRotation:
    """中长线景气轮动策略 — 幻方Strategy A"""

    def __init__(self, params=None):
        default = {
            "momentum_weight": 0.40,
            "fundamental_weight": 0.30,
            "valuation_weight": 0.30,
            "mom_short_days": 20,
            "mom_long_days": 60,
            "top_k": 4,
            "rebalance_days": 20,  # 月度调仓
            "min_acceptance_excess_return": 0.12,
            "min_acceptance_win_rate": 0.57,
        }
        if params:
            default.update(params)
        self.params = default

        # 因子库
        self.pv_lib = FactorLibrary()
        self.fund_lib = FundamentalFactorLibrary()

        self.lookback = 65  # 需要足够数据计算3月动量等
        self.rebalance_days = self.params["rebalance_days"]

    # ================================================================
    #  多因子综合打分
    # ================================================================

    def _compute_etf_score(self, df, date, benchmark_df=None):
        """计算单只ETF的综合得分: 动量40% + 基本面30% + 估值30%"""
        mask = df.index <= date
        df_cut = df.loc[mask]
        if len(df_cut) < 65:
            return None

        close = df_cut["close"]

        # --- 动量因子 (40%) ---
        mom_20 = self._momentum(close, 20) or 0
        mom_60 = self._momentum(close, 60) or 0
        momentum_score = mom_20 * 0.6 + mom_60 * 0.4

        # --- 基本面代理因子 (30%) ---
        fund_score = 0
        fund_count = 0

        # 规模增速
        if "volume" in df_cut.columns:
            aum_g = self._aum_growth(df_cut)
            if aum_g is not None:
                fund_score += aum_g
                fund_count += 1

        # 资金流向
        mf = self._money_flow(df_cut)
        if mf is not None:
            fund_score += mf
            fund_count += 1

        # 相对强度 (需要benchmark)
        if benchmark_df is not None:
            bm_mask = benchmark_df.index <= date
            bm_cut = benchmark_df.loc[bm_mask]
            rs = self._relative_strength(close, bm_cut["close"], 60)
            if rs is not None:
                fund_score += rs
                fund_count += 1

        if fund_count > 0:
            fund_score /= fund_count
        else:
            fund_score = 0

        # --- 估值代理因子 (30%) ---
        val_score = 0
        val_count = 0

        # MA偏离度 (低估=正值)
        ma_dev = self._ma_deviation(close, 120)
        if ma_dev is not None:
            val_score += ma_dev
            val_count += 1

        # 当前回撤深度 (大回撤=买入信号)
        dd = self._current_drawdown(close, 60)
        if dd is not None:
            val_score += dd
            val_count += 1

        if val_count > 0:
            val_score /= val_count
        else:
            val_score = 0

        # --- 加权综合 ---
        composite = (
            momentum_score * self.params["momentum_weight"]
            + fund_score * self.params["fundamental_weight"]
            + val_score * self.params["valuation_weight"]
        )

        return {
            "composite": composite,
            "momentum": momentum_score,
            "fundamental": fund_score,
            "valuation": val_score,
        }

    # ================================================================
    #  子因子计算
    # ================================================================

    def _momentum(self, close, lookback):
        if len(close) < lookback + 1:
            return None
        return float(close.iloc[-1] / close.iloc[-lookback-1] - 1)

    def _aum_growth(self, df):
        """ETF规模增速代理: 近20日均额 / 前20-60日均额 - 1"""
        dollar_vol = (df["close"] * df["volume"]).dropna()
        if len(dollar_vol) < 60:
            return None
        recent = dollar_vol.iloc[-20:].mean()
        earlier = dollar_vol.iloc[-60:-20].mean()
        if earlier == 0:
            return None
        return float(recent / earlier - 1)

    def _money_flow(self, df):
        """资金流向: 上涨日成交额 / 总成交额 - 0.5"""
        if len(df) < 21:
            return None
        recent = df.iloc[-20:]
        close_rets = recent["close"].pct_change().dropna()
        dollar_vol = (recent["close"] * recent["volume"]).iloc[1:]
        up_amount = dollar_vol[close_rets > 0].sum()
        total = dollar_vol.sum()
        if total == 0:
            return None
        return float((up_amount / total - 0.5) * 2)

    def _relative_strength(self, close, bm_close, lookback):
        """相对强度: ETF收益 - 基准收益"""
        if len(close) < lookback + 1 or len(bm_close) < lookback + 1:
            return None
        etf_ret = close.iloc[-1] / close.iloc[-lookback-1] - 1
        bm_ret = bm_close.iloc[-1] / bm_close.iloc[-lookback-1] - 1
        return float(etf_ret - bm_ret)

    def _ma_deviation(self, close, period):
        """估值代理: 价格相对MA的负偏离"""
        if len(close) < period:
            return None
        ma = close.iloc[-period:].mean()
        if ma == 0:
            return None
        return float(-(close.iloc[-1] - ma) / ma)

    def _current_drawdown(self, close, lookback):
        """当前回撤 (取负: 大回撤=负值=买入信号)"""
        if len(close) < lookback:
            return None
        window = close.iloc[-lookback:]
        peak = window.max()
        if peak == 0:
            return None
        return float(-(peak - window.iloc[-1]) / peak)

    # ================================================================
    #  排名与信号
    # ================================================================

    def rank_etfs(self, price_data, current_date):
        """多因子综合排名"""
        # 构建等权基准
        benchmark_df = self._build_benchmark(price_data, current_date)

        results = []
        for code, df in price_data.items():
            scores = self._compute_etf_score(df, current_date, benchmark_df)
            if scores is None or np.isnan(scores["composite"]):
                continue
            detail = {
                "code": code,
                "momentum": scores["momentum"],
                "fundamental": scores["fundamental"],
                "valuation": scores["valuation"],
            }
            results.append((code, scores["composite"], detail))

        ranked = sorted(results, key=lambda x: x[1], reverse=True)
        return ranked

    def _build_benchmark(self, price_data, current_date):
        """构建等权基准ETF"""
        normed = []
        for code, df in price_data.items():
            mask = df.index <= current_date
            close = df.loc[mask, "close"]
            if len(close) < 65:
                continue
            normed.append(close / close.iloc[0])

        if not normed:
            return None

        # 对齐索引
        min_len = min(len(s) for s in normed)
        aligned = [s.iloc[-min_len:] for s in normed]
        bm = pd.DataFrame({"close": sum(aligned) / len(aligned)})
        return bm

    def generate_signals(self, price_data, current_date, holdings=None):
        """生成月频调仓信号: TOP4, 等权"""
        ranked = self.rank_etfs(price_data, current_date)
        if not ranked:
            return {}

        top_k = self.params["top_k"]
        selected = ranked[:top_k]
        weight = 1.0 / len(selected)
        return {code: weight for code, _, _ in selected}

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
            row = {
                "排名": i + 1,
                "代码": code,
                "名称": name_map.get(code, "未知"),
                "综合得分": f"{score:.4f}",
                "动量(40%)": f"{detail['momentum']:.4f}",
                "基本面(30%)": f"{detail['fundamental']:.4f}",
                "估值(30%)": f"{detail['valuation']:.4f}",
            }
            report.append(row)

        return pd.DataFrame(report)
