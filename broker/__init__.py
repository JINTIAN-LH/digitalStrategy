"""
Broker Package — 券商接口层
===========================
提供统一的券商接口抽象，支持:
- PaperBroker: 模拟交易 (立即可用)
- HuataiPBBroker: 华泰证券PB (需账户)
- EastMoneyBroker: 东方财富 (需账户 + easytrader)

使用:
    from broker import create_broker
    broker = create_broker("paper", config_dict)
"""
from broker.base import (
    AbstractBroker, Order, OrderType, OrderSide, OrderStatus,
    Position, AccountInfo, BrokerError, AuthError, OrderError,
)
from broker.paper import PaperBroker
from broker.huatai import HuataiPBBroker
from broker.eastmoney import EastMoneyBroker


BROKER_REGISTRY = {
    "paper": PaperBroker,
    "huatai": HuataiPBBroker,
    "eastmoney": EastMoneyBroker,
}


def create_broker(broker_type: str, config: dict = None, data_fetcher=None) -> AbstractBroker:
    """工厂函数: 根据名称创建券商实例

    Args:
        broker_type: "paper" | "huatai" | "eastmoney"
        config: 券商配置字典 (从 config.py BROKER_CONFIG 读取)
        data_fetcher: ETFFetcher实例 (PaperBroker需要)

    Returns:
        AbstractBroker 实例

    Example:
        from broker import create_broker
        from config import BROKER_CONFIG
        from data.fetcher import ETFFetcher

        fetcher = ETFFetcher()
        broker = create_broker("paper", BROKER_CONFIG, data_fetcher=fetcher)
        broker.connect()
    """
    broker_class = BROKER_REGISTRY.get(broker_type.lower())
    if broker_class is None:
        raise ValueError(
            f"未知券商类型: {broker_type}\n"
            f"可用: {', '.join(BROKER_REGISTRY.keys())}"
        )

    config = config or {}
    return broker_class(config, data_fetcher=data_fetcher)
