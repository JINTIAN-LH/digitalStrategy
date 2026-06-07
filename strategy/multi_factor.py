"""
多因子综合打分策略 (P2) — 18个精选因子 + 横截面Z-score归一化
对标幻方: 因子库驱动的多因子Alpha模型

Selection: 18 curated factors from the 218-factor library
    Momentum (4): roc_60d, sharpe_60d, risk_adj_60d, vol_scaled_60d
    Reversal (3): reversal_5d, reversal_20d, dd_recovery_20d
    Liquidity (3): vol_ratio_5_60, amihud_20d, dollar_pct_60d
    Volatility (3, negative): realized_60d, downside_60d, beta_60d
    Trend (3): ma_cross_10_60, eff_ratio_60d, aroon_60d
    Higher moments (1): skew_60d
    Correlation (1, negative): market_beta_60d

Normalization: Cross-sectional Z-score → clip [-3,3] → direction sign → weighted sum
Missing data: Fill with cross-sectional median; exclude ETF if >50% factors missing
"""
import numpy as np
import pandas as pd
from config import MULTI_FACTOR, ETF_UNIVERSE
from factors.price_volume import FactorLibrary


class MultiFactor:
    """多因子综合打分策略 — 18因子横截面Alpha模型"""

    def __init__(self, params=None):
        cfg = MULTI_FACTOR.copy()
        if params:
            cfg.update(params)
        self.params = cfg

        # Factor library
        self.factor_lib = FactorLibrary()
        self.active_factors = list(cfg["factors"])
        self.factor_direction = dict(cfg["factor_direction"])

        # Weights: equal weight by default
        if cfg["static_weights"]:
            self.weights = dict(cfg["static_weights"])
        else:
            n = len(self.active_factors)
            self.weights = {f: 1.0 / n for f in self.active_factors}

        # IC tracking for optional dynamic weights
        self._factor_values_history = []
        self._forward_returns_history = []

        # Easy properties
        self.lookback = 120  # sufficient for 60d factors + margin
        self.rebalance_days = cfg["rebalance_days"]
        self.top_k = cfg["top_k"]

    # ================================================================
    #  Factor Computation
    # ================================================================

    def _compute_all_factors(self, price_data, current_date):
        """Compute selected factors using FactorLibrary.
        Returns: {code: {factor_name: float}}
        """
        all_factors = self.factor_lib.compute_all(price_data, current_date)

        result = {}
        for code, factors in all_factors.items():
            filtered = {}
            for fname in self.active_factors:
                if fname in factors and factors[fname] is not None:
                    filtered[fname] = factors[fname]
            if filtered:
                result[code] = filtered
        return result

    def _handle_missing(self, factor_values):
        """Fill missing factor values with cross-sectional median.
        Exclude ETFs with too many missing factors.
        Returns: cleaned {code: {factor_name: float}}
        """
        codes = list(factor_values.keys())
        if not codes:
            return {}

        # Per-factor cross-sectional median
        factor_medians = {}
        for fname in self.active_factors:
            vals = []
            for c in codes:
                if fname in factor_values.get(c, {}):
                    v = factor_values[c][fname]
                    if v is not None and np.isfinite(v):
                        vals.append(v)
            if vals:
                factor_medians[fname] = float(np.median(vals))

        # Fill missing per ETF
        max_missing = int(len(self.active_factors) * self.params["max_missing_factor_pct"])
        result = {}
        for code in codes:
            filled = {}
            missing_count = 0
            fvals = factor_values.get(code, {})

            for fname in self.active_factors:
                if fname in fvals and fvals[fname] is not None and np.isfinite(fvals[fname]):
                    filled[fname] = float(fvals[fname])
                elif fname in factor_medians:
                    filled[fname] = factor_medians[fname]
                    missing_count += 1

            if missing_count <= max_missing:
                result[code] = filled

        return result

    # ================================================================
    #  Normalization & Scoring
    # ================================================================

    def _normalize_factors(self, factor_values):
        """Cross-sectional Z-score normalization with clipping.
        Returns: {code: {factor_name: zscore}}
        """
        codes = list(factor_values.keys())
        if not codes:
            return {}

        clip_val = self.params["zscore_clip"]
        zscores = {code: {} for code in codes}

        for fname in self.active_factors:
            vals = []
            for c in codes:
                if fname in factor_values[c]:
                    vals.append(factor_values[c][fname])

            if len(vals) < 3:
                continue

            mu = np.mean(vals)
            sigma = np.std(vals)
            if sigma < 1e-10:
                continue

            for code in codes:
                if fname in factor_values[code]:
                    z = (factor_values[code][fname] - mu) / sigma
                    zscores[code][fname] = float(np.clip(z, -clip_val, clip_val))

        return zscores

    def _compute_composite_scores(self, zscores):
        """Weighted sum of Z-scores with direction sign.
        Returns: {code: composite_score}
        """
        scores = {}
        for code, z_dict in zscores.items():
            total = 0.0
            for fname, z in z_dict.items():
                direction = 1 if self.factor_direction.get(fname, True) else -1
                weight = self.weights.get(fname, 0)
                total += direction * z * weight
            scores[code] = total
        return scores

    # ================================================================
    #  Strategy Interface
    # ================================================================

    def rank_etfs(self, price_data, current_date):
        """Compute factors → normalize → score → rank.
        Returns: [(code, composite_score, detail_dict), ...]
        """
        # Step 1: Compute factors
        raw_factors = self._compute_all_factors(price_data, current_date)
        if not raw_factors:
            return []

        # Step 2: Handle missing values
        cleaned = self._handle_missing(raw_factors)
        if not cleaned:
            return []

        # Step 3: Z-score normalize
        zscores = self._normalize_factors(cleaned)
        if not zscores:
            return []

        # Step 4: Composite score
        scores = self._compute_composite_scores(zscores)

        # Build ranked results
        results = []
        name_map = {etf["code"]: etf["name"] for etf in ETF_UNIVERSE}
        for code, score in scores.items():
            detail = {
                "code": code,
                "name": name_map.get(code, ""),
                "composite_score": score,
                "n_factors": len(zscores.get(code, {})),
                "top_contributors": self._get_top_contributors(code, zscores, 3),
            }
            results.append((code, score, detail))

        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def _get_top_contributors(self, code, zscores, n=3):
        """Get top contributing factors for an ETF"""
        if code not in zscores:
            return []
        z_dict = zscores[code]
        direction = {f: (1 if self.factor_direction.get(f, True) else -1)
                     for f in z_dict}
        contributions = {f: z * direction.get(f, 1) * self.weights.get(f, 0)
                         for f, z in z_dict.items()}
        sorted_contrib = sorted(contributions.items(), key=lambda x: x[1], reverse=True)
        return [(f, round(c, 4)) for f, c in sorted_contrib[:n]]

    def generate_signals(self, price_data, current_date, holdings=None):
        """Top-k ETFs by composite score, equal weight."""
        ranked = self.rank_etfs(price_data, current_date)
        if not ranked:
            return {}

        # Filter by positive score
        threshold = self.params["min_score_threshold"]
        candidates = [(c, s, d) for c, s, d in ranked if s > threshold]

        if not candidates:
            return {}

        selected = candidates[:self.top_k]
        weight = 1.0 / len(selected)
        return {code: weight for code, _, _ in selected}

    def should_rebalance(self, trading_day_index):
        return trading_day_index % self.rebalance_days == 0

    def get_ranking_report(self, price_data, current_date, top_n=10):
        """Detailed report showing factor contributions per ETF."""
        ranked = self.rank_etfs(price_data, current_date)
        name_map = {etf["code"]: etf["name"] for etf in ETF_UNIVERSE}

        report = []
        for i, (code, score, detail) in enumerate(ranked[:top_n]):
            row = {
                "排名": i + 1,
                "代码": code,
                "名称": name_map.get(code, "未知"),
                "综合得分": f"{score:.4f}",
                "因子数": detail["n_factors"],
                "信号": "买入" if i < self.top_k and score > 0 else "关注" if score > 0 else "观望",
            }
            # Add top 3 factor contributions
            for j, (fname, contrib) in enumerate(detail.get("top_contributors", [])):
                short_name = fname.replace("momentum_", "M:").replace("reversal_", "R:").replace(
                    "liquidity_", "L:").replace("vol_", "V:").replace("trend_", "T:").replace(
                    "dist_", "D:").replace("corr_", "C:")[:12]
                row[f"因子{j+1}"] = f"{short_name}={contrib:+.3f}"

            report.append(row)

        return pd.DataFrame(report)
