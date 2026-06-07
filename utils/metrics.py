"""
绩效计算模块
"""
import pandas as pd
import numpy as np
from config import BACKTEST


def calculate_metrics(portfolio_values, trades=None, params=None):
    """计算完整的绩效指标"""
    params = params or BACKTEST
    initial = params["initial_capital"]
    rf_daily = params["risk_free_rate"] / 252

    values = portfolio_values
    daily_returns = values.pct_change().dropna()

    # 基础指标
    total_return = (values.iloc[-1] - initial) / initial
    trading_days = len(values)
    years = trading_days / 252
    annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0

    # 回撤
    cummax = values.cummax()
    drawdown = (cummax - values) / cummax
    max_drawdown = drawdown.max()

    # 风险指标
    volatility = daily_returns.std() * np.sqrt(252)
    downside_returns = daily_returns[daily_returns < 0]
    downside_vol = (
        downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0
    )

    # 风险调整收益
    excess_returns = daily_returns - rf_daily
    sharpe = (
        (excess_returns.mean() / daily_returns.std()) * np.sqrt(252)
        if daily_returns.std() > 0
        else 0
    )
    calmar = annual_return / max_drawdown if max_drawdown > 0 else 0
    # Sortino: proper semi-deviation (set positive excess returns to 0)
    downside_excess = np.minimum(excess_returns, 0)
    downside_deviation = float(np.sqrt(np.mean(downside_excess**2)) * np.sqrt(252))
    sortino = (
        (annual_return - params["risk_free_rate"]) / downside_deviation
        if downside_deviation > 0
        else 0
    )

    # 交易统计
    trade_count = len(trades) if trades else 0
    total_commission = sum(t.commission for t in trades) if trades else 0

    # 盈亏比 (Profit/Loss Ratio) — includes both sell and buy_to_cover
    profit_loss_ratio = 0.0
    win_rate_trade = 0.0
    if trades:
        closing_trades = [t for t in trades if t.direction in ("sell", "buy_to_cover")]
        if closing_trades:
            winning = [t for t in closing_trades if getattr(t, "pnl", 0) > 0]
            losing = [t for t in closing_trades if getattr(t, "pnl", 0) < 0]
            total_profit = sum(t.pnl for t in winning) if winning else 0
            total_loss = abs(sum(t.pnl for t in losing)) if losing else 0
            profit_loss_ratio = total_profit / total_loss if total_loss > 0 else (999.0 if total_profit > 0 else 0.0)
            win_rate_trade = len(winning) / len(closing_trades) if closing_trades else 0

    # 月度收益
    monthly = daily_returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    win_months = (monthly > 0).sum()
    total_months = len(monthly)
    month_win_rate = win_months / total_months if total_months > 0 else 0

    return {
        "总收益率": f"{total_return:.2%}",
        "年化收益率": f"{annual_return:.2%}",
        "最大回撤": f"{max_drawdown:.2%}",
        "夏普比率": f"{sharpe:.2f}",
        "索提诺比率": f"{sortino:.2f}",
        "卡尔玛比率": f"{calmar:.2f}",
        "年化波动率": f"{volatility:.2%}",
        "下行波动率": f"{downside_vol:.2%}",
        "月胜率": f"{month_win_rate:.2%}",
        "交易次数": trade_count,
        "总手续费": f"{total_commission:,.2f}",
        "盈亏比": f"{profit_loss_ratio:.2f}",
        "交易胜率": f"{win_rate_trade:.2%}",
        "回测天数": trading_days,
        "初始资金": f"{initial:,.0f}",
        "最终资金": f"{values.iloc[-1]:,.0f}",
    }


def plot_equity_curve(portfolio_values, benchmark=None, save_path=None):
    """绘制资金曲线"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[3, 1])

    # 资金曲线
    ax1 = axes[0]
    ax1.plot(
        portfolio_values.index,
        portfolio_values.values,
        label="Portfolio",
        linewidth=1.5,
        color="#2196F3",
    )
    if benchmark is not None:
        bm_normalized = benchmark / benchmark.iloc[0] * portfolio_values.iloc[0]
        ax1.plot(
            bm_normalized.index,
            bm_normalized.values,
            label="Benchmark",
            linewidth=1,
            color="#999",
            linestyle="--",
        )
    ax1.set_title("A股板块ETF量化策略 - 资金曲线", fontsize=14)
    ax1.set_ylabel("Portfolio Value")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 回撤
    ax2 = axes[1]
    cummax = portfolio_values.cummax()
    dd = (cummax - portfolio_values) / cummax * 100
    ax2.fill_between(dd.index, dd.values, 0, color="#F44336", alpha=0.4)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"图表已保存: {save_path}")
    plt.close()
    return fig


def plot_comparison(strategy_results, save_path=None):
    """绘制多策略资金曲线对比图

    Args:
        strategy_results: dict of {strategy_name: portfolio_values_series}
        save_path: 保存路径
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    colors = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4"]
    fig, axes = plt.subplots(2, 1, figsize=(16, 9), height_ratios=[3, 1])

    ax1 = axes[0]

    for i, (name, values) in enumerate(strategy_results.items()):
        color = colors[i % len(colors)]
        normalized = values / values.iloc[0] * 10000
        ax1.plot(
            normalized.index,
            normalized.values,
            label=name,
            linewidth=1.5,
            color=color,
        )

    ax1.axhline(y=10000, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    ax1.set_title("Multi-Strategy Comparison — Equity Curves (base=10,000)", fontsize=14)
    ax1.set_ylabel("Portfolio Value")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    # 回撤对比
    ax2 = axes[1]
    for i, (name, values) in enumerate(strategy_results.items()):
        color = colors[i % len(colors)]
        cummax = values.cummax()
        dd = (cummax - values) / cummax * 100
        ax2.fill_between(
            dd.index, dd.values, 0, color=color, alpha=0.15, label=name
        )
        ax2.plot(dd.index, dd.values, color=color, linewidth=0.8, alpha=0.7)

    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.legend(loc="lower left")
    ax2.grid(True, alpha=0.3)
    ax2.invert_yaxis()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"对比图已保存: {save_path}")
    plt.close()
    return fig


def plot_monthly_returns(portfolio_values, save_path=None):
    """绘制月度收益热力图"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    daily_returns = portfolio_values.pct_change().dropna()
    monthly = daily_returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)

    monthly_df = pd.DataFrame(
        {
            "year": monthly.index.year,
            "month": monthly.index.month,
            "return": monthly.values,
        }
    )
    pivot = monthly_df.pivot(index="year", columns="month", values="return")
    pivot.columns = [f"{m}月" for m in pivot.columns]

    fig, ax = plt.subplots(figsize=(12, 4))
    colors = pivot.values.copy()
    vmax = max(
        abs(colors[~np.isnan(colors)].max()),
        abs(colors[~np.isnan(colors)].min()),
        0.05,
    )
    im = ax.imshow(colors, cmap="RdYlGn", aspect="auto", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.1%}", ha="center", va="center", fontsize=9)

    plt.colorbar(im, label="Monthly Return")
    ax.set_title("月度收益热力图", fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"图表已保存: {save_path}")
    plt.close()
    return fig


# ================================================================
#  样本外验证 (Out-of-Sample Validation)
# ================================================================

def split_out_of_sample(portfolio_values, split_date):
    """将资金曲线切分为样本内和样本外
    Returns: (in_sample: pd.Series, out_of_sample: pd.Series)
    """
    split_ts = pd.Timestamp(split_date)
    in_sample = portfolio_values[portfolio_values.index < split_ts]
    out_of_sample = portfolio_values[portfolio_values.index >= split_ts]
    return in_sample, out_of_sample


def validate_strategy(in_sample_metrics, out_sample_metrics):
    """行业ETF轮动务实验收标准检查
    5项标准（基于学术文献和实战经验）：
        年化≥8% | 夏普≥0.3 | 回撤≤20% | 月胜率≥55% | 样本外≥样本内50%
    Returns: (passed: bool, results: dict)
    """
    def _parse_pct(val):
        try:
            return float(str(val).replace(",", "").replace("%", "")) / 100
        except (ValueError, AttributeError):
            return 0.0

    def _parse_float(val):
        try:
            return float(str(val).replace(",", ""))
        except (ValueError, AttributeError):
            return 0.0

    criteria = {
        "年化≥8%": {
            "in_sample": _parse_pct(in_sample_metrics.get("年化收益率", "0%")),
            "out_sample": _parse_pct(out_sample_metrics.get("年化收益率", "0%")),
            "target": 0.08, "compare": "gte",
        },
        "夏普≥0.3": {
            "in_sample": _parse_float(in_sample_metrics.get("夏普比率", "0")),
            "out_sample": _parse_float(out_sample_metrics.get("夏普比率", "0")),
            "target": 0.3, "compare": "gte",
        },
        "最大回撤≤20%": {
            "in_sample": _parse_pct(in_sample_metrics.get("最大回撤", "100%")),
            "out_sample": _parse_pct(out_sample_metrics.get("最大回撤", "100%")),
            "target": 0.20, "compare": "lte",
        },
        "月胜率≥55%": {
            "in_sample": _parse_pct(in_sample_metrics.get("月胜率", "0%")),
            "out_sample": _parse_pct(out_sample_metrics.get("月胜率", "0%")),
            "target": 0.55, "compare": "gte",
        },
        "样本外≥样本内50%": {
            "in_sample": _parse_pct(in_sample_metrics.get("年化收益率", "0%")),
            "out_sample": _parse_pct(out_sample_metrics.get("年化收益率", "0%")),
            "target": 0.50, "compare": "oos_ratio",
        },
    }

    results = {}
    all_passed = True
    for name, c in criteria.items():
        in_val = c["in_sample"]
        out_val = c["out_sample"]
        target = c["target"]
        compare = c["compare"]

        if compare == "gte":
            in_pass = in_val >= target
            out_pass = out_val >= target
        elif compare == "lte":
            in_pass = in_val <= target
            out_pass = out_val <= target
        elif compare == "oos_ratio":
            ratio = out_val / in_val if in_val != 0 else -999
            in_pass = ratio >= target
            out_pass = ratio >= target
            in_val = ratio
            out_val = ratio
        else:
            in_pass = False
            out_pass = False

        passed = in_pass and out_pass
        if not passed:
            all_passed = False

        results[name] = {
            "in_sample_value": in_val,
            "out_sample_value": out_val,
            "target": target,
            "in_pass": in_pass,
            "out_pass": out_pass,
            "passed": passed,
        }

    return all_passed, results


def print_validation_report(strategy_name, all_passed, results):
    """打印验收报告"""
    print(f"\n{'='*60}")
    print(f"  [{strategy_name}] ETF轮动5项验收标准")
    print(f"{'='*60}")
    for name, r in results.items():
        status = "PASS" if r["passed"] else "FAIL"
        marker = "  [OK]" if r["passed"] else "  [X]"

        # 根据指标类型选择显示格式
        if "夏普" in name:
            fmt = ".2f"
            target_fmt = ".2f"
        elif "月胜率" in name:
            fmt = ".1%"
            target_fmt = ".0%"
        elif "样本外" in name:
            fmt = ".0%"
            target_fmt = ".0%"
        else:
            fmt = ".1%"
            target_fmt = ".1%"

        is_str = f"{r['in_sample_value']:{fmt}}"
        oos_str = f"{r['out_sample_value']:{fmt}}"
        target_str = f"{r['target']:{target_fmt}}"
        print(f"{marker} {name}: IS={is_str}/{oos_str} "
              f"(target={target_str}) -> {status}")
    overall = "<< ALL PASSED >>" if all_passed else "<< NOT PASSED >>"
    print(f"\n  >>> 验收结果: {overall}")
    return all_passed
