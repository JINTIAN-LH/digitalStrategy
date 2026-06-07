"""
Gym Environment — 回测引擎RL包装器 (v2: 带缓存加速)
对标幻方: PPO根据市场波动率/成交量环境自动切换策略参数
"""
import hashlib
import json
import warnings
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import BACKTEST, STRATEGY, STRATEGY_ENHANCE
from strategy.momentum_rotation import MomentumRotation
from backtest.engine import BacktestEngine
from utils.metrics import calculate_metrics


class BacktestEnv(gym.Env):
    """回测环境 — 用于PPO训练策略参数 (v2: 缓存加速)

    状态空间 (7维):
        0: 市场波动率分位 [0, 1]
        1: 趋势强度 (ADX代理) [-1, 1]
        2: 当前持仓收益率 [-1, 1]
        3: 当前回撤 [0, 1]
        4: 因子IC均值 [-1, 1]
        5: 市场宽度 (上涨ETF占比) [0, 1]
        6: 调仓天数比例 [0, 1]

    动作空间 (4维, 连续):
        0: lookback_days [5, 60]  → 映射为 [-1, 1]
        1: top_k [2, 5]            → 映射为 [-1, 1]
        2: rebalance_days [5, 20]  → 映射为 [-1, 1]
        3: min_momentum [-0.1, 0.05] → 映射为 [-1, 1]

    奖励: 总收益率 + 0.5*Sharpe (鼓励正收益)
    """

    def __init__(self, price_data, initial_params=None, max_steps=50, use_cache=True, fast_mode=True):
        super().__init__()

        self.price_data = price_data
        self.initial_params = initial_params or STRATEGY.copy()
        self.max_steps = max_steps
        self.use_cache = use_cache
        self.fast_mode = fast_mode  # 快速模式跳过相关性筛选
        self._cache = {}  # param_hash → (sharpe, max_dd, total_return, values, trades)

        # 状态空间: 7维连续
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(7,), dtype=np.float32
        )

        # 动作空间: 4维连续 [-1, 1]
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )

        # 全局最佳追踪
        self.best_sharpe = -999
        self.best_params = self.initial_params.copy()
        self.best_return = -999

        # 指标特征缩放 (用于标准化奖励)
        self._return_scale = None
        self._sharpe_scale = None

        self.reset()

    def _action_to_params(self, action):
        """将[-1,1]动作映射到实际参数范围"""
        lookback = int(5 + (action[0] + 1) / 2 * 55)
        top_k = int(2 + (action[1] + 1) / 2 * 3)
        top_k = max(2, min(5, top_k))
        rebalance = int(5 + (action[2] + 1) / 2 * 15)
        min_mom = -0.1 + (action[3] + 1) / 2 * 0.15

        return {
            "lookback_days": lookback,
            "top_k": top_k,
            "rebalance_days": rebalance,
            "min_momentum": min_mom,
        }

    def _params_hash(self, params):
        """参数哈希用于缓存"""
        key = f"{params['lookback_days']}_{params['top_k']}_{params['rebalance_days']}_{params['min_momentum']:.3f}"
        return key

    def _run_backtest(self, params):
        """运行回测并缓存结果"""
        cache_key = self._params_hash(params)
        if self.use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                strategy = MomentumRotation(params, STRATEGY_ENHANCE, fast_mode=self.fast_mode)
                engine = BacktestEngine(strategy, BACKTEST)
                results = engine.run(self.price_data, verbose=False)
        except Exception:
            return None

        if results is None:
            return None

        # 计算指标
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            metrics = calculate_metrics(
                results["portfolio_values"], results["trades"], BACKTEST
            )

        try:
            sharpe = float(str(metrics.get("夏普比率", "-999")))
            max_dd_str = str(metrics.get("最大回撤", "100%"))
            max_dd = float(max_dd_str.replace("%", "")) / 100
            total_return = (results["portfolio_values"].iloc[-1] / results["portfolio_values"].iloc[0] - 1)
        except (ValueError, AttributeError, IndexError):
            sharpe = -999
            max_dd = 1.0
            total_return = -1.0

        result = (sharpe, max_dd, total_return, results["portfolio_values"], results.get("trades", []))

        if self.use_cache:
            self._cache[cache_key] = result

        return result

    def _compute_state(self, results, params):
        """从回测结果提取状态向量"""
        if results is None or len(results["portfolio_values"]) < 20:
            return np.zeros(7, dtype=np.float32)

        values = results["portfolio_values"]
        returns = values.pct_change().dropna()

        if len(returns) < 10:
            return np.zeros(7, dtype=np.float32)

        # 0: 市场波动率分位
        vol = returns.std() * np.sqrt(252)
        vol_pct = np.clip(vol / 0.50, 0, 1)

        # 1: 趋势强度
        recent_signs = np.sign(returns.iloc[-10:])
        trend_strength = float(recent_signs.mean())

        # 2: 当前持仓收益率
        if len(values) > 20:
            position_return = (values.iloc[-1] / values.iloc[-20] - 1)
        else:
            position_return = (values.iloc[-1] / values.iloc[0] - 1)
        position_return = np.clip(position_return, -1, 1)

        # 3: 当前回撤
        cummax = values.cummax()
        dd = (cummax.iloc[-1] - values.iloc[-1]) / cummax.iloc[-1] if cummax.iloc[-1] > 0 else 0
        dd = np.clip(dd, 0, 1)

        # 4: 因子IC均值
        if len(returns) > 20:
            try:
                ic_proxy = returns.iloc[-10:].corr(returns.shift(1).iloc[-10:])
                ic_proxy = np.clip(ic_proxy, -1, 1) if not np.isnan(ic_proxy) else 0
            except Exception:
                ic_proxy = 0
        else:
            ic_proxy = 0

        # 5: 市场宽度
        up_count = 0
        total = 0
        for code, df in self.price_data.items():
            if len(df) > 5:
                close = df["close"]
                if close.iloc[-1] > close.iloc[-5]:
                    up_count += 1
                total += 1
        breadth = up_count / total if total > 0 else 0.5

        # 6: 调仓天数比例
        rebalance_ratio = params.get("rebalance_days", 20) / 20.0

        state = np.array([
            vol_pct, trend_strength, position_return, dd,
            ic_proxy, breadth, rebalance_ratio
        ], dtype=np.float32)

        return np.clip(state, -1, 1)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0

        result = self._run_backtest(self.initial_params)
        if result is not None:
            sharpe, max_dd, total_return, values, trades = result
            fake_results = {"portfolio_values": values, "trades": trades}
            self.current_results = fake_results
            state = self._compute_state(fake_results, self.initial_params)
        else:
            state = np.zeros(7, dtype=np.float32)

        return state, {}

    def step(self, action):
        self.step_count += 1

        params = self._action_to_params(action)
        result = self._run_backtest(params)

        if result is None:
            return np.zeros(7, dtype=np.float32), -1.0, True, False, {}

        sharpe, max_dd, total_return, values, trades = result
        fake_results = {"portfolio_values": values, "trades": trades}
        self.current_results = fake_results

        # 奖励 = 总收益率 + 0.5*Sharpe (主要奖励正收益)
        # 总收益率在[-1, +inf), Sharpe在[-3, 3]范围
        reward = total_return + 0.3 * max(-3, min(3, sharpe))

        # 跟踪全局最佳
        if total_return > self.best_return:
            self.best_return = total_return
            self.best_sharpe = sharpe
            self.best_params = params.copy()

        terminated = self.step_count >= self.max_steps
        state = self._compute_state(fake_results, params)

        info = {
            "sharpe": sharpe,
            "max_dd": max_dd,
            "total_return": total_return,
            "params": params,
            "best_return": self.best_return,
            "best_params": self.best_params,
        }

        return state, reward, terminated, False, info

    @property
    def cache_size(self):
        return len(self._cache)

    def render(self):
        pass

    def close(self):
        pass
