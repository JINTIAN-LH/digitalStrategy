"""
PPO强化学习训练脚本 v2 — 对标幻方策略参数自适应
改进: 缓存加速 + 网格搜索备选
用法:
    python rl/train.py                          # PPO训练 (5000步, ~5分钟)
    python rl/train.py --timesteps 10000        # 自定义步数
    python rl/train.py --grid                   # 网格搜索 (更快更可靠)
    python rl/train.py --eval                   # 仅评估已有模型
"""
import sys
import json
import itertools
import warnings
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

from config import BACKTEST, STRATEGY, STRATEGY_ENHANCE
from data.fetcher import ETFFetcher
from rl.env import BacktestEnv


def evaluate_model(model, price_data, n_episodes=20):
    """评估训练好的模型，找到最佳参数组合"""
    print(f"\n[评估] 运行 {n_episodes} 次回测找最佳参数...")

    env = BacktestEnv(price_data, STRATEGY.copy(), max_steps=1)

    all_params = []
    all_rewards = []

    for i in range(n_episodes):
        obs, _ = env.reset()
        # 前70%探索, 后30%利用
        deterministic = i >= n_episodes * 0.7
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, _, _, info = env.step(action)

        all_params.append(info.get("params", {}))
        all_rewards.append(reward)

        if (i + 1) % 10 == 0:
            best_idx = np.argmax(all_rewards)
            print(f"  [{i+1}/{n_episodes}] best_reward={all_rewards[best_idx]:.4f} "
                  f"(return={info.get('total_return', 0):.2%})  cache_size={env.cache_size}")

    best_idx = np.argmax(all_rewards)
    best_params = all_params[best_idx]
    best_reward = all_rewards[best_idx]

    print(f"\n  最佳奖励: {best_reward:.4f}")
    print(f"  最佳参数: {best_params}")
    print(f"  缓存命中: {env.cache_size}")

    return best_params


def grid_search(price_data):
    """网格搜索 — 对4个参数的系统化搜索 (比PPO更快更可靠)"""
    print(f"\n{'='*60}")
    print(f"  网格搜索 — 策略参数优化")
    print(f"{'='*60}")

    # 定义搜索空间 (聚焦高概率区域)
    lookback_values = [10, 15, 20, 30, 40]       # 短动量周期
    top_k_values = [3, 4, 5]                      # 持有数量
    rebalance_values = [5, 10, 20]                # 调仓周期
    min_mom_values = [-0.08, -0.05, -0.02, 0.00]  # 最低动量阈值

    total = len(lookback_values) * len(top_k_values) * len(rebalance_values) * len(min_mom_values)
    print(f"  搜索空间: {len(lookback_values)}×{len(top_k_values)}×{len(rebalance_values)}×{len(min_mom_values)} = {total} 组合")
    print(f"  预计时间: ~{total * 1.5:.0f}秒")

    env = BacktestEnv(price_data, STRATEGY.copy(), max_steps=1)

    results = []
    count = 0
    for lookback in lookback_values:
        for top_k in top_k_values:
            for rebalance in rebalance_values:
                for min_mom in min_mom_values:
                    count += 1
                    params = {
                        "lookback_days": lookback,
                        "top_k": top_k,
                        "rebalance_days": rebalance,
                        "min_momentum": min_mom,
                    }
                    result = env._run_backtest(params)
                    if result is not None:
                        sharpe, max_dd, total_return, values, trades = result
                        results.append({
                            **params,
                            "sharpe": sharpe,
                            "max_dd": max_dd,
                            "total_return": total_return,
                        })

                    if count % 50 == 0:
                        print(f"  [{count}/{total}] cache={env.cache_size}  best_return={max(r['total_return'] for r in results):.2%}" if results else f"  [{count}/{total}]")

    if not results:
        print("[ERROR] 无有效结果")
        return None

    # 排序: 总收益率
    results.sort(key=lambda r: r["total_return"], reverse=True)
    best = results[0]

    print(f"\n  Top 10 结果:")
    print(f"  {'排名':4s} {'lookback':>8s} {'top_k':>5s} {'rebal':>5s} {'min_mom':>8s} {'收益':>8s} {'回撤':>8s} {'Sharpe':>7s}")
    print(f"  {'-'*55}")
    for i, r in enumerate(results[:10]):
        print(f"  {i+1:4d} {r['lookback_days']:8d} {r['top_k']:5d} {r['rebalance_days']:5d} {r['min_momentum']:8.3f} {r['total_return']:8.2%} {r['max_dd']:8.2%} {r['sharpe']:7.2f}")

    return results


def train_ppo(price_data, total_timesteps=5000, learning_rate=3e-4,
              n_steps=64, batch_size=32, n_epochs=10, gamma=0.99, save_path=None):
    """训练PPO模型 (带缓存加速)"""
    print(f"\n{'='*60}")
    print(f"  PPO训练 — 策略参数自适应优化 v2")
    print(f"{'='*60}")
    print(f"  总步数: {total_timesteps}")
    print(f"  学习率: {learning_rate}")
    print(f"  n_steps: {n_steps}")
    print(f"  ETF数量: {len(price_data)}")

    # 创建环境
    def make_env():
        env = BacktestEnv(price_data, STRATEGY.copy(), max_steps=50)
        env = Monitor(env)
        return env

    env = DummyVecEnv([make_env])

    # 创建PPO模型
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        verbose=1,
    )

    # 训练
    print("\n[训练中...]")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.learn(total_timesteps=total_timesteps)

    # 保存模型
    if save_path is None:
        save_path = Path("rl") / "models" / f"ppo_momentum_{datetime.now().strftime('%Y%m%d_%H%M')}"
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(save_path))
    print(f"\n模型已保存: {save_path}")

    # 提取最佳参数
    best_params = evaluate_model(model, price_data, n_episodes=30)

    return model, best_params


def compare_params(price_data, original_params, optimized_params):
    """对比原始参数和优化参数的策略表现"""
    from strategy.momentum_rotation import MomentumRotation
    from backtest.engine import BacktestEngine
    from utils.metrics import calculate_metrics

    print(f"\n{'='*60}")
    print(f"  参数对比: 原始 vs 优化")
    print(f"{'='*60}")

    results_dict = {}
    for label, params in [("原始参数", original_params), ("优化参数", optimized_params)]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            strategy = MomentumRotation(params, STRATEGY_ENHANCE)
            engine = BacktestEngine(strategy, BACKTEST)
            result = engine.run(price_data, verbose=False)
        if result:
            metrics = calculate_metrics(result["portfolio_values"], result["trades"], BACKTEST)
            results_dict[label] = metrics

    if len(results_dict) == 2:
        print(f"\n  {'指标':14s}  {'原始':>16s}  {'优化':>16s}")
        print(f"  {'-'*48}")
        for key in ["总收益率", "年化收益率", "最大回撤", "夏普比率", "交易次数"]:
            orig = results_dict["原始参数"].get(key, "-")
            opt = results_dict["优化参数"].get(key, "-")
            print(f"  {key:12s}  {str(orig):>16s}  {str(opt):>16s}")

    return results_dict


def main():
    import argparse
    parser = argparse.ArgumentParser(description="PPO策略参数优化 v2")
    parser.add_argument("--timesteps", type=int, default=5000, help="PPO训练步数")
    parser.add_argument("--lr", type=float, default=3e-4, help="学习率")
    parser.add_argument("--eval", action="store_true", help="仅评估已保存模型")
    parser.add_argument("--model", type=str, default=None, help="加载已有模型路径")
    parser.add_argument("--grid", action="store_true", help="使用网格搜索 (推荐: 更快更可靠)")
    args = parser.parse_args()

    # 获取数据
    print("[1/3] 获取数据...")
    fetcher = ETFFetcher()
    price_data = fetcher.get_all_etf_history(
        BACKTEST["start_date"], BACKTEST["end_date"],
        use_cache=True, apply_filters=True
    )
    if not price_data:
        print("[ERROR] 无数据")
        return
    print(f"  {len(price_data)} ETFs")

    if args.grid:
        # 网格搜索
        print("\n[2/3] 网格搜索...")
        results = grid_search(price_data)
        if results:
            best = results[0]
            best_params = {
                "lookback_days": best["lookback_days"],
                "top_k": best["top_k"],
                "rebalance_days": best["rebalance_days"],
                "min_momentum": best["min_momentum"],
            }
            print(f"\n[3/3] 参数对比...")
            compare_params(price_data, STRATEGY, best_params)

            # 保存结果
            params_file = Path("rl") / "best_params.json"
            params_file.parent.mkdir(parents=True, exist_ok=True)
            with open(params_file, "w") as f:
                json.dump({
                    "method": "grid_search",
                    "original": STRATEGY,
                    "optimized": best_params,
                    "all_results": results[:20],
                    "timestamp": datetime.now().isoformat(),
                }, f, indent=2, ensure_ascii=False, default=str)
            print(f"\n最佳参数已保存: {params_file}")
    elif args.eval and args.model:
        # 仅评估
        print("\n[2/3] 加载模型...")
        model = PPO.load(args.model)
        best_params = evaluate_model(model, price_data, n_episodes=50)
        compare_params(price_data, STRATEGY, best_params)
    else:
        # PPO训练
        print("\n[2/3] PPO训练...")
        model, best_params = train_ppo(
            price_data,
            total_timesteps=args.timesteps,
            learning_rate=args.lr,
        )

        # 对比
        print("\n[3/3] 参数对比...")
        compare_params(price_data, STRATEGY, best_params)

        # 保存
        params_file = Path("rl") / "best_params.json"
        params_file.parent.mkdir(parents=True, exist_ok=True)
        with open(params_file, "w") as f:
            json.dump({
                "method": "ppo",
                "original": STRATEGY,
                "optimized": best_params,
                "timestamp": datetime.now().isoformat(),
            }, f, indent=2, ensure_ascii=False)
        print(f"\n最佳参数已保存: {params_file}")

    print("\nDone.")


if __name__ == "__main__":
    main()
