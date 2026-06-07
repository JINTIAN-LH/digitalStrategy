"""
市场自适应策略 v2 (P1升级) — 波动率引领的体制检测
对标幻方: 领先指标(波动率)替代滞后指标(60日收益)

Regime Detection v2 (volatility-based, LEADING indicators):
    - 20-day market volatility vs 252-day percentile
      High vol (>75th pct) → panic/fear → mean reversion
      Low vol (<25th pct) → calm/trending → momentum
    - Market breadth (ETFs above 20d MA) as confirming signal
    - Hysteresis prevents whipsaw

Delegation:
    - Low vol + good breadth → MomentumRotation (trends persist)
    - High vol or poor breadth → MeanReversion (oversold bounces)
"""
import numpy as np
import pandas as pd
from collections import deque
from config import MARKET_ADAPTIVE, STRATEGY_ENHANCE, ETF_UNIVERSE
from strategy.momentum_rotation import MomentumRotation
from strategy.mean_reversion import MeanReversion


class MarketAdaptive:
    """市场自适应组合策略 v2 — 波动率引领体制检测"""

    def __init__(self, params=None):
        cfg = MARKET_ADAPTIVE.copy()
        if params:
            cfg.update(params)
        self.params = cfg

        # Instantiate both delegates
        self.momentum = MomentumRotation(
            params=cfg["momentum_params"],
            enhance_params=STRATEGY_ENHANCE,
            fast_mode=cfg.get("fast_mode", False),
        )
        self.mean_reversion = MeanReversion(cfg["mean_reversion_params"])

        # Volatility history for percentile calculation
        self._vol_history = deque(maxlen=252)  # ~1 year of daily vol estimates

        # Regime state — default to bear (mean reversion = only profitable strategy)
        self._current_regime = "bear"
        self._regime_history = []

        # Lookback
        self.lookback = max(
            self.momentum.lookback,
            self.mean_reversion.lookback,
            cfg["regime_lookback"],
        )
        self.rebalance_days = cfg["momentum_params"]["rebalance_days"]

    # ================================================================
    #  Regime Detection v2 — Volatility-based (LEADING)
    # ================================================================

    def _compute_market_volatility(self, price_data, current_date):
        """20-day equal-weight average annualized volatility"""
        volatilities = []
        for code, df in price_data.items():
            mask = df.index <= current_date
            close = df.loc[mask, "close"]
            if len(close) < 21:
                continue
            returns = close.pct_change().dropna().iloc[-20:]
            if len(returns) < 10:
                continue
            vol = returns.std() * np.sqrt(252)
            if np.isfinite(vol) and vol > 0:
                volatilities.append(vol)

        if not volatilities:
            return None
        return float(np.mean(volatilities))

    def _compute_volatility_percentile(self, current_vol):
        """Compute where current vol sits in historical distribution"""
        if len(self._vol_history) < 20 or current_vol is None:
            return None
        vols = np.array(list(self._vol_history))
        percentile = float((vols < current_vol).mean())
        return percentile

    def _compute_market_breadth(self, price_data, current_date):
        """Fraction of ETFs with price above 20-day MA"""
        above_count = 0
        total_count = 0
        for code, df in price_data.items():
            mask = df.index <= current_date
            close = df.loc[mask, "close"]
            if len(close) < 20:
                continue
            ma20 = close.iloc[-20:].mean()
            total_count += 1
            if close.iloc[-1] >= ma20:
                above_count += 1

        if total_count == 0:
            return None
        return float(above_count / total_count)

    def _detect_regime(self, price_data, current_date):
        """Volatility-based regime detection (LEADING indicator).

        Low vol (<25th pct) + good breadth → bull → momentum (trends persist)
        High vol (>75th pct) OR poor breadth → bear → mean reversion (oversold)
        Mid vol → stay in current regime (hysteresis)

        Returns: "bull" or "bear"
        """
        # Compute current market volatility
        current_vol = self._compute_market_volatility(price_data, current_date)
        if current_vol is not None:
            self._vol_history.append(current_vol)

        vol_pct = self._compute_volatility_percentile(current_vol)
        breadth = self._compute_market_breadth(price_data, current_date)

        bull_score = 0.0
        bear_score = 0.0

        # Volatility signal (primary, LEADING)
        if vol_pct is not None:
            if vol_pct < 0.25:
                # Low vol = calm market, trends persist → momentum works
                bull_score += 0.6
            elif vol_pct > 0.75:
                # High vol = panic/fear → mean reversion opportunities
                bear_score += 0.6
            # else mid vol: no signal from vol (hysteresis takes over)

        # Breadth signal (confirming)
        if breadth is not None:
            if breadth >= 0.60:
                bull_score += 0.4
            elif breadth <= 0.40:
                bear_score += 0.4

        # Decision with hysteresis
        threshold = self.params["regime_sticky_threshold"]

        if bull_score >= threshold:
            new_regime = "bull"
        elif bear_score >= threshold:
            new_regime = "bear"
        else:
            new_regime = self._current_regime  # stay

        self._regime_history.append({
            "date": current_date,
            "regime": new_regime,
            "vol_pct": vol_pct,
            "breadth": breadth,
            "bull_score": bull_score,
            "bear_score": bear_score,
        })

        self._current_regime = new_regime
        return new_regime

    def get_regime_history(self):
        """Return regime history as DataFrame"""
        if not self._regime_history:
            return pd.DataFrame()
        return pd.DataFrame(self._regime_history)

    # ================================================================
    #  Strategy Interface
    # ================================================================

    def generate_signals(self, price_data, current_date, holdings=None):
        regime = self._detect_regime(price_data, current_date)

        if regime == "bull":
            return self.momentum.generate_signals(price_data, current_date, holdings)
        else:
            return self.mean_reversion.generate_signals(price_data, current_date, holdings)

    def should_rebalance(self, trading_day_index):
        # Only check the rebalance schedule of the currently active sub-strategy
        if self._current_regime == "bull":
            return self.momentum.should_rebalance(trading_day_index)
        else:
            return self.mean_reversion.should_rebalance(trading_day_index)

    def rank_etfs(self, price_data, current_date):
        if self._current_regime == "bull":
            return self.momentum.rank_etfs(price_data, current_date)
        else:
            return self.mean_reversion.rank_etfs(price_data, current_date)

    def get_ranking_report(self, price_data, current_date, top_n=10):
        # Use current regime without mutating state (read-only for reports)
        regime = self._current_regime
        if regime == "bull":
            report = self.momentum.get_ranking_report(price_data, current_date, top_n)
        else:
            report = self.mean_reversion.get_ranking_report(price_data, current_date, top_n)

        if self._regime_history:
            last = self._regime_history[-1]
            vol_str = f"波动率分位={last.get('vol_pct', 0):.0%}" if last.get('vol_pct') is not None else ""
            br_str = f"市场宽度={last.get('breadth', 0):.0%}" if last.get('breadth') is not None else ""
            print(f"\n[体制: {regime.upper()}] {vol_str} {br_str}")

        return report
