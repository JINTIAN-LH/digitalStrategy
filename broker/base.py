"""
Broker Abstract Base Class — 券商接口抽象层
对标幻方: 策略信号 → 风控 → 券商API → 订单执行

所有券商实现必须继承此基类，保证系统其余部分与券商无关。
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class OrderType(Enum):
    """订单类型"""
    MARKET = "market"        # 市价单
    LIMIT = "limit"          # 限价单
    STOP = "stop"            # 止损单


class OrderSide(Enum):
    """买卖方向"""
    BUY = "buy"                   # 买入开多/加多
    SELL = "sell"                 # 卖出平多/减多
    SELL_SHORT = "sell_short"     # 卖出开空/加空 (融券卖出)
    BUY_TO_COVER = "buy_to_cover" # 买入平空/减空 (买券还券)


class OrderStatus(Enum):
    """订单状态"""
    PENDING = "pending"        # 等待提交
    SUBMITTED = "submitted"    # 已提交到券商
    PARTIAL = "partial"        # 部分成交
    FILLED = "filled"          # 全部成交
    CANCELLED = "cancelled"    # 已撤销
    REJECTED = "rejected"      # 被拒绝
    EXPIRED = "expired"        # 过期


@dataclass
class Order:
    """订单数据"""
    order_id: str
    code: str                   # ETF代码
    name: str                   # ETF名称
    side: OrderSide
    order_type: OrderType
    quantity: int               # 股数
    price: Optional[float] = None       # 限价单价格 (市价单=None)
    filled_quantity: int = 0            # 已成交股数
    filled_avg_price: float = 0.0       # 成交均价
    status: OrderStatus = OrderStatus.PENDING
    commission: float = 0.0             # 佣金
    submit_time: Optional[str] = None   # ISO格式
    update_time: Optional[str] = None
    strategy_name: str = ""             # 来源策略
    notes: str = ""                     # 备注


@dataclass
class Position:
    """持仓信息
    quantity > 0: 多头持仓
    quantity < 0: 空头持仓 (融券卖出)
    """
    code: str
    name: str
    quantity: int               # 持仓股数 (+多/-空)
    avg_cost: float             # 开仓均价 (多头=买入均价, 空头=卖出均价)
    current_price: float        # 当前市价
    market_value: float         # 市值 (空头为负值=负债)
    unrealized_pnl: float       # 浮动盈亏 (多头=现价-成本, 空头=开仓价-现价)
    unrealized_pnl_pct: float   # 浮动盈亏%
    sector: str = ""            # 所属板块
    short_entry_price: float = 0.0   # 空头开仓价 (仅空头有意义)
    short_margin: float = 0.0        # 空头保证金占用 (仅空头有意义)


@dataclass
class AccountInfo:
    """账户信息"""
    total_assets: float         # 总资产
    available_cash: float       # 可用资金
    frozen_cash: float          # 冻结资金
    total_market_value: float   # 持仓总市值
    total_pnl: float            # 累计盈亏
    total_pnl_pct: float        # 累计盈亏%
    today_pnl: float            # 当日盈亏
    today_pnl_pct: float        # 当日盈亏%
    positions: list = field(default_factory=list)  # list[Position]


class BrokerError(Exception):
    """券商交互异常"""
    pass


class AuthError(BrokerError):
    """认证失败"""
    pass


class OrderError(BrokerError):
    """下单失败"""
    pass


# ================================================================
#  Abstract Broker Interface
# ================================================================

class AbstractBroker(ABC):
    """券商抽象基类 — 所有券商实现必须继承

    生命周期: connect() → 操作 → disconnect()
    """

    def __init__(self, name: str, config: dict):
        self.name = name
        self.config = config
        self._connected = False
        self._orders: dict[str, Order] = {}   # order_id → Order

    # --- 连接管理 ---

    @abstractmethod
    def connect(self) -> bool:
        """连接券商服务器，完成认证
        Returns: True if connected
        Raises: AuthError on authentication failure
        """
        ...

    @abstractmethod
    def disconnect(self) -> bool:
        """断开连接，清理资源"""
        ...

    @property
    def connected(self) -> bool:
        return self._connected

    # --- 账户查询 ---

    @abstractmethod
    def get_account_info(self) -> AccountInfo:
        """获取账户信息 (总资产、可用资金、持仓等)"""
        ...

    @abstractmethod
    def get_positions(self) -> list[Position]:
        """获取当前持仓列表"""
        ...

    # --- 订单操作 ---

    @abstractmethod
    def submit_order(
        self,
        code: str,
        name: str,
        side: OrderSide,
        order_type: OrderType,
        quantity: int,
        price: Optional[float] = None,
        strategy_name: str = "",
    ) -> Order:
        """提交订单到券商
        Args:
            code: ETF代码
            name: ETF名称
            side: 买/卖
            order_type: 市价/限价/止损
            quantity: 股数
            price: 限价单价格 (市价单=None)
            strategy_name: 来源策略名
        Returns: Order对象 (含订单ID和状态)
        Raises: OrderError on failure
        """
        ...

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """撤销订单"""
        ...

    @abstractmethod
    def query_order(self, order_id: str) -> Order:
        """查询订单状态"""
        ...

    @abstractmethod
    def query_orders(self, status: Optional[OrderStatus] = None) -> list[Order]:
        """查询订单列表 (可按状态过滤)"""
        ...

    # --- 市场数据 ---

    @abstractmethod
    def get_realtime_quote(self, code: str) -> dict:
        """获取实时行情
        Returns: {"price": float, "bid": float, "ask": float, "volume": int, "time": str}
        """
        ...

    # --- 工具方法 ---

    def _generate_order_id(self) -> str:
        """生成唯一订单ID"""
        ts = datetime.now().strftime("%Y%m%d%H%M%S%f")
        return f"{self.name}_{ts}"

    def _record_order(self, order: Order):
        self._orders[order.order_id] = order

    def _update_order(self, order_id: str, **kwargs):
        if order_id in self._orders:
            for k, v in kwargs.items():
                setattr(self._orders[order_id], k, v)
            self._orders[order_id].update_time = datetime.now().isoformat()
