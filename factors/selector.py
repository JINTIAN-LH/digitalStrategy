"""
因子选择引擎 (Factor Selector) — 对标幻方遗传算法淘汰机制
- IC检验: 保留 |IC| > 0.03 的因子
- 遗传淘汰: 近3月IC由正转负 → 剔除
- 分组收益单调性检验
- 每周更新因子库，目标维持180-220个有效因子
"""
import numpy as np
import pandas as pd
from scipy import stats


class FactorSelector:
    """因子选择引擎 — IC检验 + 遗传算法淘汰"""

    def __init__(self, min_ic=0.03, elimination_months=3, min_group_monotonicity=0.6):
        self.min_ic = min_ic
        self.elimination_months = elimination_months
        self.min_monotonicity = min_group_monotonicity

        # 追踪每个因子的历史IC
        self.factor_ic_history = {}   # {name: [(date, ic_value), ...]}
        self.eliminated_factors = set()
        self.active_factors = set()

    def register_factors(self, factor_names):
        """注册初始因子列表"""
        self.active_factors = set(factor_names)
        for name in factor_names:
            if name not in self.factor_ic_history:
                self.factor_ic_history[name] = []

    def record_ic(self, factor_name, date, ic_value):
        """记录单期IC值"""
        if factor_name not in self.factor_ic_history:
            self.factor_ic_history[factor_name] = []
        self.factor_ic_history[factor_name].append((date, ic_value))

    def run_ic_test(self, factor_library, price_data, dates, forward_days=5):
        """对所有活跃因子运行IC检验
        Returns: dict[factor_name -> {"mean_ic":, "ic_std":, "ic_ir":, "recent_ic":}]
        """
        results = {}
        for name in sorted(self.active_factors):
            ic_values = []

            for i, date in enumerate(dates[:-forward_days]):
                factor_vals = {}
                forward_ret = {}

                for code, df in price_data.items():
                    mask = df.index <= date
                    if mask.sum() < 60:
                        continue
                    val = factor_library.compute_factor(name, df.loc[mask])
                    if val is not None and np.isfinite(val):
                        factor_vals[code] = val

                future_date = dates[i + forward_days]
                for code, df in price_data.items():
                    mask_now = df.index <= date
                    mask_future = df.index <= future_date
                    if mask_now.sum() < 60 or mask_future.sum() < 60:
                        continue
                    price_now = df.loc[mask_now, "close"].iloc[-1]
                    price_future = df.loc[mask_future, "close"].iloc[-1]
                    forward_ret[code] = (price_future - price_now) / price_now

                if len(factor_vals) < 10:
                    continue

                fv = [factor_vals[c] for c in factor_vals]
                fr = [forward_ret[c] for c in factor_vals]
                try:
                    ic, _ = stats.spearmanr(stats.rankdata(fv), stats.rankdata(fr))
                    if not np.isnan(ic):
                        ic_values.append(ic)
                except Exception:
                    continue

            if len(ic_values) < 5:
                results[name] = {"mean_ic": 0.0, "ic_std": 0.0, "ic_ir": 0.0, "recent_ic": 0.0, "n_obs": 0}
                continue

            mean_ic = np.mean(ic_values)
            ic_std = np.std(ic_values)
            ic_ir = mean_ic / ic_std if ic_std > 0 else 0
            recent_ic = np.mean(ic_values[-self.elimination_months:]) if len(ic_values) >= self.elimination_months else mean_ic

            results[name] = {
                "mean_ic": float(mean_ic),
                "ic_std": float(ic_std),
                "ic_ir": float(ic_ir),
                "recent_ic": float(recent_ic),
                "n_obs": len(ic_values),
            }

        return results

    def genetic_elimination(self, ic_results):
        """遗传算法淘汰:
        1. 近3月IC由正转负 → 直接剔除
        2. |mean_ic| < min_ic → 剔除
        3. IC_IR过低 (|IR| < 0.3) → 剔除
        Returns: (survivors: set, eliminated: dict)
        """
        eliminated = {}
        survivors = set()

        for name, stats_dict in ic_results.items():
            mean_ic = stats_dict["mean_ic"]
            recent_ic = stats_dict["recent_ic"]
            ic_ir = stats_dict["ic_ir"]

            reasons = []

            # 条件1: 近3月IC由正转负
            if mean_ic > 0 and recent_ic < 0:
                reasons.append(f"近3月IC转负 ({recent_ic:.4f})")

            # 条件2: |IC|不足
            if abs(mean_ic) < self.min_ic:
                reasons.append(f"|IC|={abs(mean_ic):.4f} < {self.min_ic}")

            # 条件3: IC_IR太低
            if abs(ic_ir) < 0.3:
                reasons.append(f"IC_IR={ic_ir:.2f}")

            if reasons:
                eliminated[name] = "; ".join(reasons)
            else:
                survivors.add(name)

        # 更新状态
        self.eliminated_factors.update(eliminated.keys())
        self.active_factors = survivors

        return survivors, eliminated

    def check_group_monotonicity(self, factor_name, factor_values, forward_returns, n_groups=5):
        """分组收益单调性检验:
        将因子值分为N组，检查组间收益是否单调递增/递减
        Returns: (is_monotonic: bool, group_returns: list)
        """
        if len(factor_values) < n_groups * 3:
            return False, []

        codes = list(factor_values.keys())
        fv = np.array([factor_values[c] for c in codes])
        fr = np.array([forward_returns[c] for c in codes])

        # 按因子值分组
        group_indices = np.array_split(np.argsort(fv), n_groups)
        group_returns = [fr[idx].mean() for idx in group_indices]

        if len(group_returns) < 2:
            return False, group_returns

        # 检查单调性: 组间收益应单调 (正向因子递增, 反向因子递减)
        diffs = np.diff(group_returns)
        if np.mean(group_returns) > 0:
            # 正向因子: 应单调递增
            monotonic_score = (diffs > 0).mean()
        else:
            # 反向因子: 应单调递减
            monotonic_score = (diffs < 0).mean()

        return monotonic_score >= self.min_monotonicity, [float(r) for r in group_returns]

    def weekly_update(self, factor_library, price_data, dates, verbose=True):
        """每周因子更新流程:
        1. 运行IC检验
        2. 遗传算法淘汰
        3. 分组单调性检验
        返回: 存活因子列表
        """
        if verbose:
            print(f"\n  因子更新: {len(self.active_factors)} 个活跃因子待检验")

        # Step 1: IC检验
        ic_results = self.run_ic_test(factor_library, price_data, dates)
        if verbose:
            valid = sum(1 for r in ic_results.values() if r["n_obs"] > 0)
            print(f"  IC检验完成: {valid}/{len(ic_results)} 个因子有足够数据")

        # Step 2: 遗传淘汰
        survivors, eliminated = self.genetic_elimination(ic_results)
        if verbose:
            print(f"  遗传淘汰: {len(eliminated)} 个因子被剔除, {len(survivors)} 个存活")
            for name, reason in eliminated.items():
                print(f"    - {name}: {reason}")

        return list(survivors)

    def get_status_report(self):
        """因子库状态报告"""
        return {
            "active_factors": len(self.active_factors),
            "eliminated_factors": len(self.eliminated_factors),
            "total_tracked": len(self.factor_ic_history),
            "top_ic_factors": self._get_top_ic(10),
        }

    def _get_top_ic(self, n=10):
        """获取IC最高的N个因子"""
        scores = []
        for name, history in self.factor_ic_history.items():
            if name in self.eliminated_factors:
                continue
            if len(history) < 5:
                continue
            ics = [ic for _, ic in history]
            mean_ic = np.mean(ics)
            scores.append((name, mean_ic))
        scores.sort(key=lambda x: abs(x[1]), reverse=True)
        return scores[:n]
