"""
东方财富 券商接口
==================
东方财富证券量化交易 — 适合个人量化投资者

前置条件:
    1. 东方财富证券账户 (开户即可, 无最低资产要求)
    2. 申请API权限: 东方财富APP → 交易 → 量化交易 → 申请开通
    3. 获取: account, password (或token)
    4. pip install easytrader  (开源社区库)

协议:
    - 基于 easytrader 开源库 (https://github.com/shidenggui/easytrader)
    - 模拟浏览器登录, 无需官方API
    - 支持: 登录/查询/申购/认购/撤单

注意:
    - easytrader 是社区维护的开源库, 非官方API
    - 东方财富可能更新登录逻辑导致easytrader失效
    - 建议先用 PaperBroker 验证策略, 实盘从小资金开始
"""
import json
import time
from pathlib import Path
from typing import Optional

from broker.base import (
    AbstractBroker, Order, OrderType, OrderSide, OrderStatus,
    Position, AccountInfo, AuthError, OrderError, BrokerError,
)


class EastMoneyBroker(AbstractBroker):
    """东方财富 证券量化交易接口 (基于 easytrader)

    使用方法:
        broker = EastMoneyBroker({
            "user": "你的资金账号",
            "password": "交易密码",
            "broker": "东方财富",  # 或 "华泰" / "银河" 等
        })
        broker.connect()
        print(broker.get_account_info())

    依赖:
        pip install easytrader
    """

    def __init__(self, config: dict, data_fetcher=None):
        super().__init__("eastmoney", config)
        self.data_fetcher = data_fetcher

        self.user = config.get("user", "")
        self.password = config.get("password", "")
        self.broker_name = config.get("broker", "东方财富")
        self._trader = None  # easytrader实例

    def connect(self) -> bool:
        """登录东方财富"""
        if not self.user or not self.password:
            raise AuthError(
                "东方财富券商配置不完整。请设置:\n"
                "  1. config['user'] = 资金账号\n"
                "  2. config['password'] = 交易密码\n"
                "  3. config['broker'] = 券商名称 (如 '东方财富')\n\n"
                "没有东方财富账户? 使用 PaperBroker 进行模拟交易。"
            )

        try:
            import easytrader
            self._trader = easytrader.use(self.broker_name)
            self._trader.prepare(user=self.user, password=self.password)
            self._connected = True
            print(f"[EastMoney] 连接成功 | 券商: {self.broker_name} | 账户: {self.user}")
            return True
        except ImportError:
            raise BrokerError(
                "需要安装 easytrader: pip install easytrader\n"
                "easytrader 是开源社区库, 支持东方财富/华泰/银河等多家券商。"
            )
        except Exception as e:
            raise AuthError(f"东方财富登录失败: {e}")

    def disconnect(self) -> bool:
        self._trader = None
        self._connected = False
        return True

    def get_account_info(self) -> AccountInfo:
        if not self._trader:
            raise BrokerError("未连接")
        try:
            balance = self._trader.balance
            position_data = self._trader.position

            total_mv = 0
            positions = []
            for item in position_data:
                code = item.get("证券代码", "")
                name = item.get("证券名称", "")
                qty = int(item.get("股票余额", 0))
                cost = float(item.get("成本价", 0))
                price = float(item.get("现价", 0))
                mv = qty * price
                total_mv += mv
                positions.append(Position(
                    code=code, name=name, quantity=qty,
                    avg_cost=cost, current_price=price,
                    market_value=mv,
                    unrealized_pnl=mv - qty * cost,
                    unrealized_pnl_pct=(price / cost - 1) * 100 if cost > 0 else 0,
                ))

            total_assets = float(balance.get("总资产", 0))
            available = float(balance.get("可用资金", 0))
            frozen = float(balance.get("冻结资金", 0))

            return AccountInfo(
                total_assets=total_assets,
                available_cash=available,
                frozen_cash=frozen,
                total_market_value=total_mv,
                total_pnl=total_assets - self.config.get("initial_capital", total_assets),
                total_pnl_pct=0,
                today_pnl=0,
                today_pnl_pct=0,
                positions=positions,
            )
        except Exception as e:
            raise BrokerError(f"查询账户失败: {e}")

    def get_positions(self) -> list[Position]:
        return self.get_account_info().positions

    def submit_order(
        self, code: str, name: str = "", side: OrderSide = OrderSide.BUY,
        order_type: OrderType = OrderType.MARKET, quantity: int = 0,
        price: Optional[float] = None, strategy_name: str = "",
    ) -> Order:
        if not self._trader:
            raise BrokerError("未连接")

        try:
            if side == OrderSide.BUY:
                if order_type == OrderType.MARKET or price is None:
                    result = self._trader.buy(code, amount=quantity)
                else:
                    result = self._trader.buy(code, price=price, amount=quantity)
            else:
                if order_type == OrderType.MARKET or price is None:
                    result = self._trader.sell(code, amount=quantity)
                else:
                    result = self._trader.sell(code, price=price, amount=quantity)

            # easytrader返回格式: {"entrust_no": "xxx"}
            order_id = str(result.get("entrust_no", "")) if result else ""
            if not order_id:
                raise OrderError(f"下单失败, 无委托编号返回: {result}")

            order = Order(
                order_id=order_id,
                code=code, name=name, side=side, order_type=order_type,
                quantity=quantity, price=price,
                filled_quantity=0,
                status=OrderStatus.SUBMITTED,
                submit_time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                strategy_name=strategy_name,
            )
            self._orders[order_id] = order
            return order
        except Exception as e:
            raise OrderError(f"下单失败: {e}")

    def cancel_order(self, order_id: str) -> bool:
        if not self._trader:
            raise BrokerError("未连接")
        try:
            result = self._trader.cancel_entrust(order_id)
            return bool(result)
        except Exception:
            return False

    def query_order(self, order_id: str) -> Order:
        if not self._trader:
            raise BrokerError("未连接")
        try:
            orders = self._trader.today_entrusts
            for item in orders:
                if str(item.get("委托编号", "")) == order_id:
                    return self._parse_entrust(item)
            raise BrokerError(f"订单不存在: {order_id}")
        except Exception as e:
            raise BrokerError(f"查询订单失败: {e}")

    def query_orders(self, status: Optional[OrderStatus] = None) -> list[Order]:
        if not self._trader:
            raise BrokerError("未连接")
        try:
            orders = self._trader.today_entrusts
            result = [self._parse_entrust(item) for item in orders]
            if status:
                result = [o for o in result if o.status == status]
            return result
        except Exception:
            return []

    def _parse_entrust(self, item: dict) -> Order:
        code = str(item.get("证券代码", ""))
        side_str = str(item.get("买卖方向", "")).lower()
        side = OrderSide.BUY if "买" in side_str else OrderSide.SELL

        status_map = {
            "已报": OrderStatus.SUBMITTED,
            "部成": OrderStatus.PARTIAL,
            "已成": OrderStatus.FILLED,
            "已撤": OrderStatus.CANCELLED,
            "废单": OrderStatus.REJECTED,
        }
        status_str = str(item.get("状态", "")).strip()
        status = status_map.get(status_str, OrderStatus.SUBMITTED)

        return Order(
            order_id=str(item.get("委托编号", "")),
            code=code,
            name=str(item.get("证券名称", "")),
            side=side,
            order_type=OrderType.LIMIT if float(item.get("委托价格", 0)) > 0 else OrderType.MARKET,
            quantity=int(item.get("委托数量", 0)),
            price=float(item.get("委托价格", 0)) if item.get("委托价格") else None,
            filled_quantity=int(item.get("成交数量", 0)),
            filled_avg_price=float(item.get("成交均价", 0)) if item.get("成交均价") else 0,
            status=status,
            submit_time=str(item.get("委托时间", "")),
        )

    def get_realtime_quote(self, code: str) -> dict:
        if not self._trader:
            raise BrokerError("未连接")
        try:
            quote = self._trader.stock_info(code)
            if quote:
                return {
                    "price": float(quote.get("现价", 0)),
                    "bid": float(quote.get("买一价", 0)),
                    "ask": float(quote.get("卖一价", 0)),
                    "volume": int(quote.get("成交量", 0)),
                    "time": str(quote.get("时间", "")),
                }
        except Exception:
            pass
        return {"price": 0, "bid": 0, "ask": 0, "volume": 0, "time": ""}
