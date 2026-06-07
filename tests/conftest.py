"""
Pytest 共享 fixtures — 为所有测试提供可复用的测试数据
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

# 确保项目根目录在 sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))


# ================================================================
#  价格数据 fixtures
# ================================================================

@pytest.fixture
def sample_close_prices():
    """100天的模拟收盘价 (上涨趋势 + 波动)"""
    np.random.seed(42)
    n = 100
    trend = np.linspace(1.0, 1.5, n)
    noise = np.random.normal(0, 0.02, n).cumsum() * 0.1
    prices = trend + noise
    prices = np.maximum(prices, 0.01)
    return pd.Series(prices, index=pd.date_range("2024-01-01", periods=n, freq="B"))


@pytest.fixture
def sample_ohlcv_data():
    """100天的OHLCV数据"""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    close = np.linspace(1.0, 1.5, n) + np.random.normal(0, 0.02, n).cumsum() * 0.1
    close = np.maximum(close, 0.01)

    high = close * (1 + np.abs(np.random.normal(0, 0.01, n)))
    low = close * (1 - np.abs(np.random.normal(0, 0.01, n)))
    open_price = close * (1 + np.random.normal(0, 0.005, n))
    volume = np.random.randint(1000000, 10000000, n)

    return pd.DataFrame({
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    }, index=dates)


@pytest.fixture
def multi_etf_data():
    """多ETF价格数据字典 {code: DataFrame}"""
    np.random.seed(42)
    n = 200
    dates = pd.date_range("2024-01-01", periods=n, freq="B")

    etfs = {}
    for i, (code, trend_strength) in enumerate([
        ("510001", 0.15), ("510002", 0.05), ("510003", -0.05),
        ("510004", 0.20), ("510005", 0.10), ("510006", 0.0),
    ]):
        trend = np.linspace(1.0, 1.0 + trend_strength, n)
        noise = np.random.normal(0, 0.02, n).cumsum() * 0.1
        close = trend + noise + i * 0.1
        close = np.maximum(close, 0.01)
        df = pd.DataFrame({
            "open": close * 0.99,
            "high": close * 1.02,
            "low": close * 0.98,
            "close": close,
            "volume": np.random.randint(500000, 5000000, n),
        }, index=dates)
        etfs[code] = df
    return etfs


@pytest.fixture
def sample_portfolio_values():
    """模拟投资组合净值序列"""
    np.random.seed(42)
    n = 252
    returns = np.random.normal(0.0005, 0.01, n)
    values = 20000 * (1 + returns).cumprod()
    return pd.Series(values, index=pd.date_range("2024-01-01", periods=n, freq="B"))


@pytest.fixture
def sample_trades():
    """生成模拟交易记录 (按 Trade dataclass 字段顺序)"""
    from backtest.engine import Trade
    trades = [
        Trade(date="2024-03-15", etf_code="510001", etf_name="ETF1", direction="buy", shares=5000, price=1.0, amount=5000, commission=5.0, pnl=0),
        Trade(date="2024-04-15", etf_code="510001", etf_name="ETF1", direction="sell", shares=5000, price=1.2, amount=6000, commission=5.0, pnl=1000.0),
        Trade(date="2024-05-01", etf_code="510002", etf_name="ETF2", direction="buy", shares=3000, price=2.0, amount=6000, commission=5.0, pnl=0),
        Trade(date="2024-06-01", etf_code="510002", etf_name="ETF2", direction="sell", shares=3000, price=1.8, amount=5400, commission=5.0, pnl=-600.0),
        Trade(date="2024-07-01", etf_code="510003", etf_name="ETF3", direction="buy", shares=4000, price=1.5, amount=6000, commission=5.0, pnl=0),
        Trade(date="2024-08-01", etf_code="510003", etf_name="ETF3", direction="sell", shares=4000, price=1.8, amount=7200, commission=5.0, pnl=1200.0),
    ]
    return trades
