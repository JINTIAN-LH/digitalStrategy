"""
Grid Search Parameter Optimizer
Usage:
    python optimizer.py                          # optimize all strategies
    python optimizer.py --strategy momentum      # momentum rotation only
    python optimizer.py --strategy mean_rev      # mean reversion only
    python optimizer.py --metric calmar          # rank by Calmar ratio
    python optimizer.py --top 20                 # show top 20 results
"""
import sys
import itertools
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    BACKTEST, STRATEGY_ENHANCE,
    MEAN_REVERSION, TREND_FOLLOWING, SECTOR_ROTATION, FUNDAMENTAL_ROTATION,
)
from data.fetcher import ETFFetcher
from strategy.momentum_rotation import MomentumRotation
from strategy.mean_reversion import MeanReversion
from strategy.trend_following import TrendFollowing
from strategy.sector_rotation import SectorRotation
from strategy.fundamental_rotation import FundamentalRotation
from backtest.engine import BacktestEngine
from utils.metrics import calculate_metrics

# ================================================================
#  Parameter Grids
# ================================================================

MOMENTUM_GRID = {
    "lookback_days": [10, 15, 20, 30, 40, 60],
    "top_k": [2, 3, 4, 5],
    "rebalance_days": [5, 10, 20],
    "min_momentum": [-0.05, 0.0, 0.02],
}
# total: 6 * 4 * 3 * 3 = 216 combos

MEAN_REV_GRID = {
    "rsi_period": [7, 14, 21],
    "oversold_threshold": [25, 30, 35],
    "exit_threshold": [50, 55, 60],
    "top_k": [2, 3, 4, 5],
    "max_hold_days": [10, 20, 30],
    "rebalance_days": [5, 10, 20],
}
# total: 3 * 3 * 3 * 4 * 3 * 3 = 972 combos

TREND_GRID = {
    "ma_fast": [10, 20, 30],
    "ma_slow": [40, 50, 60, 80],
    "min_trend_strength": [0.01, 0.02, 0.03],
    "top_k": [2, 3, 4, 5],
    "rebalance_days": [5, 10, 20],
}
# total: 3 * 4 * 3 * 4 * 3 = 432 combos

SECTOR_GRID = {
    "rs_lookback": [10, 20, 30],
    "mf_lookback": [5, 10, 15],
    "rs_weight": [0.5, 0.6, 0.7],
    "top_k": [2, 3, 4, 5],
    "rebalance_days": [5, 10, 20],
}
# total: 3 * 3 * 3 * 4 * 3 = 324 combos

FUNDAMENTAL_GRID = {
    "momentum_weight": [0.30, 0.40, 0.50],
    "fundamental_weight": [0.20, 0.30, 0.40],
    "valuation_weight": [0.20, 0.30, 0.40],
    "top_k": [3, 4, 5],
    "rebalance_days": [10, 20],
}
# total: 3 * 3 * 3 * 3 * 2 = 162 combos

STRATEGY_REGISTRY = {
    "momentum": (MomentumRotation, MOMENTUM_GRID, True),
    "mean_rev": (MeanReversion, MEAN_REV_GRID, False),
    "trend": (TrendFollowing, TREND_GRID, False),
    "sector": (SectorRotation, SECTOR_GRID, False),
    "fundamental": (FundamentalRotation, FUNDAMENTAL_GRID, False),
}

# ================================================================
#  Core
# ================================================================

def build_param_combos(grid):
    """Generate all parameter combinations from a grid dict."""
    keys = list(grid.keys())
    for combo in itertools.product(*grid.values()):
        yield dict(zip(keys, combo))


def filter_invalid_combos(strategy_name, params):
    """Skip combinations that don't make logical sense."""
    if strategy_name == "trend":
        if params["ma_fast"] >= params["ma_slow"]:
            return True
    if strategy_name == "mean_rev":
        if params["oversold_threshold"] >= params["exit_threshold"]:
            return True
    if strategy_name == "momentum":
        if params["rebalance_days"] > params["lookback_days"] * 3:
            return True
    return False


def parse_metric(metrics_dict, metric_key):
    """Extract numeric value from a metrics dict entry."""
    val = metrics_dict.get(metric_key, "0")
    try:
        return float(str(val).replace(",", "").replace("%", ""))
    except (ValueError, AttributeError):
        return float("-inf")


def evaluate_params(strategy_class, params, enhance_params, price_data, backtest_params):
    """Run a single backtest with given params and return metrics + equity curve."""
    try:
        if enhance_params is not None:
            strategy = strategy_class(params, enhance_params)
        else:
            strategy = strategy_class(params)
    except Exception:
        return None

    engine = BacktestEngine(strategy, backtest_params)
    results = engine.run(price_data, verbose=False)

    if not results:
        return None

    metrics = calculate_metrics(results["portfolio_values"], results["trades"], backtest_params)
    return {
        "metrics": metrics,
        "values": results["portfolio_values"],
    }


def optimize(strategy_name, strategy_class, grid, enhance_params,
             price_data, backtest_params, metric="sharpe", top_n=20, strategy_label=None):
    """Grid search for a single strategy. Returns (DataFrame, best_params_dict)."""
    label = strategy_label or strategy_name
    print(f"\n{'='*60}")
    print(f"  Optimizing: {label}")
    print(f"  Target: {metric}")
    print(f"{'='*60}")

    combos = list(build_param_combos(grid))
    valid_combos = [c for c in combos if not filter_invalid_combos(strategy_name, c)]
    total = len(valid_combos)
    skipped = len(combos) - total
    if skipped:
        print(f"  {total} valid combos ({skipped} filtered out)")
    else:
        print(f"  {total} combos to evaluate")

    results = []
    best_score = float("-inf")
    best_result = None
    metric_key_map = {
        "sharpe": "夏普比率",
        "total_return": "总收益率",
        "calmar": "卡尔玛比率",
        "sortino": "索提诺比率",
    }
    metric_key = metric_key_map.get(metric, metric)

    for i, params in enumerate(valid_combos):
        result = evaluate_params(strategy_class, params, enhance_params, price_data, backtest_params)
        if result is None:
            continue

        score = parse_metric(result["metrics"], metric_key)
        entry = {**params, "score": score, "metrics": result["metrics"]}
        results.append(entry)

        if score > best_score:
            best_score = score
            best_result = entry

        # Progress
        if (i + 1) % 20 == 0 or i == total - 1:
            pct = (i + 1) / total * 100
            print(f"  [{i+1}/{total}] {pct:.0f}%  best {metric}={best_score:.4f}")

    if not results:
        print("  [ERROR] All combos failed")
        return None, None

    # Sort and get top
    results.sort(key=lambda x: x["score"], reverse=True)
    top_results = results[:top_n]

    # Build table
    rows = []
    param_keys = list(grid.keys())
    for rank, entry in enumerate(top_results):
        row = {"rank": rank + 1, "score": f"{entry['score']:.4f}"}
        for k in param_keys:
            row[k] = entry["params"].get(k, "-") if "params" in entry else entry.get(k, "-")
        m = entry["metrics"]
        row["return"] = m.get("总收益率", "-")
        row["drawdown"] = m.get("最大回撤", "-")
        row["volatility"] = m.get("夏普比率", "-")  # actually sharpe
        row["trades"] = m.get("交易次数", "-")
        rows.append(row)

    df = pd.DataFrame(rows)

    # Print table
    print(f"\n  Top {min(top_n, len(top_results))} Results for {label}:")
    print("  " + "-" * 80)
    col_order = ["rank", "score"] + param_keys + ["return", "drawdown"]
    header = "  "
    for col in col_order:
        header += f"{col:>12s}"
    print(header)
    print("  " + "-" * 80)
    for _, row in df.iterrows():
        line = "  "
        for col in col_order:
            val = row.get(col, "-")
            line += f"{str(val):>12s}"
        print(line)
    print("  " + "-" * 80)

    # Show best params
    best_entry = top_results[0]
    print(f"\n  >>> Best Params: ", end="")
    print(", ".join(f"{k}={best_entry.get(k, '-')}" for k in param_keys))
    print(f"  >>> Best Score ({metric}): {best_entry['score']}")
    m = best_entry["metrics"]
    print(f"  >>> Return: {m.get('总收益率', '-')}  Drawdown: {m.get('最大回撤', '-')}  Trades: {m.get('交易次数', '-')}")

    # Save
    save_df = pd.DataFrame([
        {**{k: e.get(k, e.get("params", {}).get(k, "-")) for k in param_keys},
         "score": e["score"],
         "总收益率": e["metrics"].get("总收益率", "-"),
         "年化收益率": e["metrics"].get("年化收益率", "-"),
         "最大回撤": e["metrics"].get("最大回撤", "-"),
         "夏普比率": e["metrics"].get("夏普比率", "-"),
         "交易次数": e["metrics"].get("交易次数", "-"),
         "总手续费": e["metrics"].get("总手续费", "-"),
         "月胜率": e["metrics"].get("月胜率", "-"),
         }
        for e in results
    ])
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    safe_name = label.replace(" ", "_").replace("+", "")
    save_path = output_dir / f"optimization_{safe_name}.csv"
    save_df.to_csv(save_path, index=False, encoding="utf-8-sig")
    print(f"  Full results saved to: {save_path}")

    return df, {k: best_entry.get(k) for k in param_keys}


# ================================================================
#  Main
# ================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Grid Search Parameter Optimizer")
    parser.add_argument("--strategy", type=str, default="all",
                        choices=["all", "momentum", "mean_rev", "trend", "sector"],
                        help="Which strategy to optimize (default: all)")
    parser.add_argument("--metric", type=str, default="sharpe",
                        choices=["sharpe", "total_return", "calmar", "sortino"],
                        help="Metric to optimize (default: sharpe)")
    parser.add_argument("--top", type=int, default=20,
                        help="Number of top results to display (default: 20)")
    args = parser.parse_args()

    print("=" * 60)
    print("  A股板块ETF量化交易系统 — 参数优化器")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)

    # Fetch data once
    print("\n[1/2] Fetching data...")
    fetcher = ETFFetcher()
    price_data = fetcher.get_all_etf_history(
        BACKTEST["start_date"], BACKTEST["end_date"]
    )
    if not price_data:
        print("[ERROR] No data fetched")
        return
    print(f"  {len(price_data)} ETFs loaded\n")

    # Determine which strategies to run
    if args.strategy == "all":
        to_run = list(STRATEGY_REGISTRY.items())
    else:
        to_run = [(args.strategy, STRATEGY_REGISTRY[args.strategy])]

    print("[2/2] Running grid search...")
    all_best = {}

    for name, (cls, grid, has_enhance) in to_run:
        enhance = STRATEGY_ENHANCE if has_enhance else None
        label_map = {
            "momentum": "动量轮动",
            "mean_rev": "均值回归",
            "trend": "趋势跟踪",
            "sector": "行业轮动+资金流",
            "fundamental": "景气轮动",
        }
        df, best = optimize(
            name, cls, grid, enhance,
            price_data, BACKTEST,
            metric=args.metric,
            top_n=args.top,
            strategy_label=label_map.get(name, name),
        )
        if best:
            all_best[label_map.get(name, name)] = best

    # Summary
    if len(all_best) > 1:
        print(f"\n\n{'='*60}")
        print("  Overall Best Parameters")
        print(f"{'='*60}")
        for name, best in all_best.items():
            print(f"\n  [{name}]")
            for k, v in best.items():
                print(f"    {k} = {v}")

    print(f"\nDone. Results saved to output/optimization_*.csv")


if __name__ == "__main__":
    main()
