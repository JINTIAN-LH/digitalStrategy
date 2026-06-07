"""
多空轮动策略 — 做多强势行业 + 做空弱势行业 (市场中性)
对标幻方: 行业间相对价差绝对收益

Methodology:
    1. Rank all ETFs by composite score (可配置: 动量/因子/RS)
    2. Go long top-K (equal weight)
    3. Go short bottom-K (equal weight)
    4. Dollar-neutral: long exposure = short exposure
    5. Return = long_return - short_return (market beta neutralized)

Backtest Engine requirements:
    - Supports negative weights (short positions)
    - Tracks short P&L separately
    - Margin reserve for short positions
"""
import numpy as np
import pandas as pd
from config import ETF_UNIVERSE


class LongShort:
    """多空轮动策略 — 做多强势/做空弱势

    Config params:
        lookback_days: momentum/ranking lookback period
        top_k: number of long positions (and short positions)
        rebalance_days: rebalance frequency
        method: "momentum" | "relative_strength" | "multi_factor"
    """

    def __init__(self, params=None):
        defaults = {
            "lookback_days": 20,       # ranking lookback
            "top_k": 3,                # long 3, short 3
            "rebalance_days": 10,      # bi-weekly
            "method": "momentum",      # scoring method
            "min_score_spread": 0.02,  # minimum long-short score spread
            "use_vol_scale": True,     # scale positions by inverse volatility
        }
        if params:
            defaults.update(params)
        self.params = defaults

        self.lookback = max(self.params["lookback_days"], 60)
        self.rebalance_days = self.params["rebalance_days"]
        self.top_k = self.params["top_k"]

    # ================================================================
    #  Scoring
    # ================================================================

    def _score_momentum(self, close_series):
        """Simple ROC momentum score"""
        lb = self.params["lookback_days"]
        if len(close_series) < lb + 1:
            return np.nan
        return float(close_series.iloc[-1] / close_series.iloc[-lb-1] - 1)

    def _score_relative_strength(self, etf_close, benchmark_close):
        """ETF return minus equal-weight benchmark return"""
        lb = self.params["lookback_days"]
        if len(etf_close) < lb + 1 or len(benchmark_close) < lb + 1:
            return np.nan
        etf_ret = etf_close.iloc[-1] / etf_close.iloc[-lb-1] - 1
        bm_ret = benchmark_close.iloc[-1] / benchmark_close.iloc[-lb-1] - 1
        return float(etf_ret - bm_ret)

    def _build_benchmark(self, price_data, current_date):
        """Equal-weighted benchmark from all ETFs"""
        normed = []
        for df in price_data.values():
            mask = df.index <= current_date
            close = df.loc[mask, "close"]
            if len(close) < self.params["lookback_days"] + 1:
                continue
            normed.append(close / close.iloc[0])
        if not normed:
            return None
        min_len = min(len(s) for s in normed)
        aligned = [s.iloc[-min_len:] for s in normed]
        return sum(aligned) / len(aligned)

    # ================================================================
    #  Ranking
    # ================================================================

    def rank_etfs(self, price_data, current_date):
        """Score all ETFs, return sorted list with long/short labels"""
        benchmark = self._build_benchmark(price_data, current_date)
        results = []

        for code, df in price_data.items():
            mask = df.index <= current_date
            close = df.loc[mask, "close"]

            method = self.params["method"]
            if method == "relative_strength" and benchmark is not None:
                score = self._score_relative_strength(close, benchmark)
            else:
                score = self._score_momentum(close)

            if np.isnan(score):
                continue

            detail = {"code": code, "score": score}
            results.append((code, score, detail))

        results.sort(key=lambda x: x[1], reverse=True)
        return results

    # ================================================================
    #  Signal Generation
    # ================================================================

    def generate_signals(self, price_data, current_date, holdings=None):
        """Generate long and short signals.
        Returns: {code: weight} with positive=long, negative=short
        """
        ranked = self.rank_etfs(price_data, current_date)
        if not ranked:
            return {}

        # Separate into valid candidates (exclude near-zero scores)
        valid = [(c, s, d) for c, s, d in ranked if abs(s) > 0.001]

        if len(valid) < self.top_k * 2:
            return {}

        # Long: top K
        longs = valid[:self.top_k]
        # Short: bottom K
        shorts = valid[-self.top_k:]

        # Check minimum spread between long and short average scores
        long_avg = np.mean([s for _, s, _ in longs])
        short_avg = np.mean([s for _, s, _ in shorts])
        if long_avg - short_avg < self.params["min_score_spread"]:
            return {}  # not enough dispersion to justify positions

        # Position sizing: scaled by target gross exposure
        gross_exposure = self.params.get("target_gross_exposure", 1.0)
        max_single = self.params.get("max_single_position", 0.20)

        n_long = len(longs)
        n_short = len(shorts)

        # Base weight: equal split of HALF the gross exposure per side
        # gross_exposure=1.0 means 50% long + 50% short
        side_exposure = gross_exposure / 2.0
        base_weight = min(side_exposure / n_long, max_single)

        signals = {}
        # Longs: positive weights
        for code, score, _ in longs:
            vol_scale = self._vol_scale(code, price_data, current_date) if self.params["use_vol_scale"] else 1.0
            signals[code] = vol_scale * base_weight

        # Shorts: negative weights
        for code, score, _ in shorts:
            vol_scale = self._vol_scale(code, price_data, current_date) if self.params["use_vol_scale"] else 1.0
            signals[code] = -vol_scale * base_weight

        return signals

    def _vol_scale(self, code, price_data, current_date):
        """Inverse volatility scaling: lower vol = larger position"""
        df = price_data.get(code)
        if df is None:
            return 1.0
        mask = df.index <= current_date
        close = df.loc[mask, "close"]
        if len(close) < 21:
            return 1.0
        returns = close.pct_change().dropna().iloc[-20:]
        vol = returns.std() * np.sqrt(252)
        if vol <= 0:
            return 1.0
        # Scale inversely: target 25% annual vol
        return float(np.clip(0.25 / vol, 0.5, 2.0))

    def should_rebalance(self, trading_day_index):
        return trading_day_index % self.rebalance_days == 0

    def get_ranking_report(self, price_data, current_date, top_n=10):
        """Show long and short candidates"""
        ranked = self.rank_etfs(price_data, current_date)
        name_map = {etf["code"]: etf["name"] for etf in ETF_UNIVERSE}

        n = len(ranked)
        report = []
        for i, (code, score, detail) in enumerate(ranked[:top_n]):
            if i < self.top_k:
                signal = "做多"
            elif i >= n - self.top_k:
                signal = "做空"
            else:
                signal = "观望"

            report.append({
                "排名": i + 1,
                "代码": code,
                "名称": name_map.get(code, "未知"),
                "得分": f"{score:.4f}",
                "信号": signal,
            })

        return pd.DataFrame(report)
