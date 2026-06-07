"""
华泰证券 PB (Prime Brokerage) 接口
==================================
华泰PB量化交易API — 适合机构/高净值个人量化交易

前置条件:
    1. 华泰证券账户 (资产≥50万可申请PB权限)
    2. 申请量化交易API权限 (联系营业部)
    3. 获取: account_id, api_key, api_secret
    4. 安装SDK: 联系华泰技术支持获取Python SDK包

协议:
    - REST API over HTTPS
    - WebSocket 实时行情推送
    - 签名认证 (HMAC-SHA256)

文档:
    - 华泰量化交易平台: https://pb.htsc.com.cn/
    - 技术支持: 联系营业部

注意:
    此文件为骨架实现, 需要真实账户凭证才能运行。
    建议先用 PaperBroker 验证策略, 确认无误后再切换至此。
"""
import json
import time
import hashlib
import hmac
import urllib.request
from typing import Optional

from broker.base import (
    AbstractBroker, Order, OrderType, OrderSide, OrderStatus,
    Position, AccountInfo, AuthError, OrderError, BrokerError,
)


class HuataiPBBroker(AbstractBroker):
    """华泰证券 PB 量化交易接口

    使用方法:
        broker = HuataiPBBroker({
            "account_id": "你的资金账号",
            "api_key": "your-api-key",
            "api_secret": "your-api-secret",
            "base_url": "https://api.pb.htsc.com.cn",  # 实际地址咨询营业部
        })
        broker.connect()
        account = broker.get_account_info()
        order = broker.submit_order("510300", "沪深300ETF", OrderSide.BUY, OrderType.MARKET, 1000)
    """

    def __init__(self, config: dict, data_fetcher=None):
        super().__init__("huatai_pb", config)
        self.data_fetcher = data_fetcher

        # 认证信息
        self.account_id = config.get("account_id", "")
        self.api_key = config.get("api_key", "")
        self.api_secret = config.get("api_secret", "")
        self.base_url = config.get("base_url", "https://api.pb.htsc.com.cn")

        # 会话
        self._token = None
        self._token_expiry = 0

    # --- 认证 ---

    def _sign(self, method: str, path: str, body: str = "", timestamp: str = "") -> str:
        """HMAC-SHA256 签名"""
        message = f"{method}\n{path}\n{body}\n{timestamp}"
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            message.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return signature

    def _request(self, method: str, path: str, body: dict = None) -> dict:
        """发送签名请求到华泰API"""
        if not self.api_key:
            raise AuthError("未配置 api_key, 请设置环境变量或config参数")

        body_str = json.dumps(body) if body else ""
        timestamp = str(int(time.time() * 1000))
        signature = self._sign(method, path, body_str, timestamp)

        headers = {
            "Authorization": f"Bearer {self._token}" if self._token else f"HMAC {self.api_key}:{signature}",
            "Content-Type": "application/json",
            "X-Timestamp": timestamp,
            "X-Account-Id": self.account_id,
        }

        url = f"{self.base_url}{path}"
        req = urllib.request.Request(
            url,
            data=body_str.encode("utf-8") if body_str else None,
            headers=headers,
            method=method,
        )

        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8") if e.fp else ""
            if e.code == 401:
                raise AuthError(f"华泰PB认证失败: {error_body}")
            raise BrokerError(f"华泰PB API错误 [{e.code}]: {error_body}")

    def _auth(self) -> bool:
        """获取访问令牌"""
        body = {
            "account_id": self.account_id,
            "api_key": self.api_key,
            "timestamp": str(int(time.time() * 1000)),
        }
        result = self._request("POST", "/v1/auth/token", body)
        if result.get("code") == 0:
            self._token = result["data"]["token"]
            self._token_expiry = result["data"].get("expires_at", 0)
            return True
        raise AuthError(f"华泰PB认证失败: {result.get('message', '未知错误')}")

    # --- 连接 ---

    def connect(self) -> bool:
        if not self.account_id or not self.api_key:
            raise AuthError(
                "华泰PB配置不完整。请设置:\n"
                "  1. config['account_id'] = 资金账号\n"
                "  2. config['api_key'] = API密钥\n"
                "  3. config['api_secret'] = API密钥secret\n\n"
                "没有华泰PB账户? 使用 PaperBroker 进行模拟交易。"
            )
        try:
            self._auth()
            self._connected = True
            print(f"[HuataiPB] 连接成功 | 账户: {self.account_id}")
            return True
        except Exception as e:
            raise AuthError(f"华泰PB连接失败: {e}")

    def disconnect(self) -> bool:
        self._token = None
        self._connected = False
        return True

    # --- 账户 ---

    def get_account_info(self) -> AccountInfo:
        result = self._request("GET", "/v1/account/info")
        if result.get("code") != 0:
            raise BrokerError(f"查询账户失败: {result.get('message')}")
        data = result["data"]
        return AccountInfo(
            total_assets=data.get("total_assets", 0),
            available_cash=data.get("available_cash", 0),
            frozen_cash=data.get("frozen_cash", 0),
            total_market_value=data.get("market_value", 0),
            total_pnl=data.get("total_pnl", 0),
            total_pnl_pct=data.get("total_pnl_pct", 0),
            today_pnl=data.get("today_pnl", 0),
            today_pnl_pct=data.get("today_pnl_pct", 0),
        )

    def get_positions(self) -> list[Position]:
        result = self._request("GET", "/v1/account/positions")
        if result.get("code") != 0:
            raise BrokerError(f"查询持仓失败: {result.get('message')}")
        positions = []
        for item in result.get("data", []):
            positions.append(Position(
                code=item.get("code", ""),
                name=item.get("name", ""),
                quantity=item.get("quantity", 0),
                avg_cost=item.get("avg_cost", 0),
                current_price=item.get("current_price", 0),
                market_value=item.get("market_value", 0),
                unrealized_pnl=item.get("unrealized_pnl", 0),
                unrealized_pnl_pct=item.get("unrealized_pnl_pct", 0),
            ))
        return positions

    # --- 订单 ---

    def submit_order(
        self, code: str, name: str = "", side: OrderSide = OrderSide.BUY,
        order_type: OrderType = OrderType.MARKET, quantity: int = 0,
        price: Optional[float] = None, strategy_name: str = "",
    ) -> Order:
        body = {
            "code": code,
            "name": name,
            "side": side.value,
            "order_type": order_type.value,
            "quantity": quantity,
            "price": price,
            "strategy_name": strategy_name,
        }
        result = self._request("POST", "/v1/order/submit", body)
        if result.get("code") != 0:
            raise OrderError(f"下单失败: {result.get('message')}")
        data = result["data"]
        order = Order(
            order_id=data.get("order_id", ""),
            code=code, name=name, side=side, order_type=order_type,
            quantity=quantity, price=price,
            filled_quantity=0,
            status=OrderStatus.SUBMITTED,
            submit_time=data.get("submit_time"),
            strategy_name=strategy_name,
        )
        self._orders[order.order_id] = order
        return order

    def cancel_order(self, order_id: str) -> bool:
        result = self._request("POST", "/v1/order/cancel", {"order_id": order_id})
        return result.get("code") == 0

    def query_order(self, order_id: str) -> Order:
        result = self._request("GET", f"/v1/order/{order_id}")
        if result.get("code") != 0:
            raise BrokerError(f"查询订单失败: {result.get('message')}")
        return self._parse_order(result["data"])

    def query_orders(self, status: Optional[OrderStatus] = None) -> list[Order]:
        path = "/v1/orders"
        if status:
            path += f"?status={status.value}"
        result = self._request("GET", path)
        if result.get("code") != 0:
            raise BrokerError(f"查询订单列表失败: {result.get('message')}")
        return [self._parse_order(item) for item in result.get("data", [])]

    def _parse_order(self, data: dict) -> Order:
        return Order(
            order_id=data.get("order_id", ""),
            code=data.get("code", ""),
            name=data.get("name", ""),
            side=OrderSide(data.get("side", "buy")),
            order_type=OrderType(data.get("order_type", "market")),
            quantity=data.get("quantity", 0),
            price=data.get("price"),
            filled_quantity=data.get("filled_quantity", 0),
            filled_avg_price=data.get("filled_avg_price", 0),
            status=OrderStatus(data.get("status", "submitted")),
            commission=data.get("commission", 0),
            submit_time=data.get("submit_time"),
            strategy_name=data.get("strategy_name", ""),
        )

    # --- 行情 ---

    def get_realtime_quote(self, code: str) -> dict:
        result = self._request("GET", f"/v1/market/quote/{code}")
        if result.get("code") != 0:
            raise BrokerError(f"查询行情失败: {result.get('message')}")
        data = result["data"]
        return {
            "price": data.get("last_price", 0),
            "bid": data.get("bid_price", 0),
            "ask": data.get("ask_price", 0),
            "volume": data.get("volume", 0),
            "time": data.get("update_time", ""),
        }
