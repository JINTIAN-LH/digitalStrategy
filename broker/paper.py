"""
PaperBroker — 模拟券商 (纸交易)
无需实盘账户，立即可用。模拟真实交易环境: 滑点、佣金、订单状态。
用于策略验证、参数调试、教学演示。

对标幻方: 实盘前的最后一道检验 — 纸交易表现与回测一致方可上线。
"""
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Optional
from dataclasses import asdict

from broker.base import (
    AbstractBroker, Order, OrderType, OrderSide, OrderStatus,
    Position, AccountInfo, BrokerError, OrderError,
)


class PaperBroker(AbstractBroker):
    """模拟券商 — 100% 本地模拟真实交易环境

    功能:
    - 账户管理: 初始资金设置, 盈亏追踪
    - 订单模拟: 市价单/限价单, 滑点模拟
    - 持仓管理: 实时更新, 浮动盈亏
    - 交易记录: 完整订单历史, 可导出
    - 风控集成: 与 RiskManager 对接验证
    """

    def __init__(self, config: dict, data_fetcher=None):
        """
        Args:
            config: {
                "initial_capital": 20000,
                "commission_rate": 0.0005,
                "slippage_rate": 0.001,
                "min_lot_size": 100,
                "save_path": "output/paper_trading/",
            }
            data_fetcher: ETFFetcher实例 (用于获取最新价格)
        """
        super().__init__("paper", config)
        self.data_fetcher = data_fetcher

        # 账户
        self.initial_capital = config.get("initial_capital", 20000)
        self.available_cash = self.initial_capital
        self.frozen_cash = 0.0

        # 持仓 {code: Position}
        self._positions: dict[str, Position] = {}

        # 订单历史
        self._orders: dict[str, Order] = {}
        self._order_counter = 0

        # 做空追踪
        self.short_margin_reserve = 0.0          # 总做空保证金占用
        self._short_margin_per_code = {}          # {code: margin_amount}
        self._short_entry_prices = {}             # {code: weighted_avg_entry_price}

        # 费用
        self.commission_rate = config.get("commission_rate", 0.0005)
        self.slippage_rate = config.get("slippage_rate", 0.001)
        self.min_lot_size = config.get("min_lot_size", 100)

        # 策略名称 (用于独立账户追踪)
        self.strategy_name = config.get("strategy_name", "")

        # 持久化
        self.save_path = Path(config.get("save_path", "output/paper_trading/"))
        self.save_path.mkdir(parents=True, exist_ok=True)

        # 累计统计
        self.total_commission = 0.0
        self.total_trades = 0
        self.total_pnl_realized = 0.0             # 累计已实现盈亏

        # ETF名称映射
        self._etf_names: dict[str, str] = {}
        self._load_etf_names()

        self._save_state()

    def _load_etf_names(self):
        """从config加载ETF名称映射"""
        try:
            from config import ETF_UNIVERSE
            for etf in ETF_UNIVERSE:
                self._etf_names[etf["code"]] = etf["name"]
        except ImportError:
            pass

    def _get_etf_name(self, code: str) -> str:
        return self._etf_names.get(code, code)

    def _get_current_price(self, code: str) -> Optional[float]:
        """获取ETF最新价格"""
        if self.data_fetcher is None:
            return None
        try:
            from datetime import timedelta
            end_date = datetime.now().strftime("%Y%m%d")
            start_date = (datetime.now() - timedelta(days=30)).strftime("%Y%m%d")
            data = self.data_fetcher.get_etf_history(code, start_date, end_date)
            if data is not None and len(data) > 0:
                return float(data["close"].iloc[-1])
        except Exception:
            pass
        return None

    def _apply_slippage(self, price: float, side: OrderSide) -> float:
        """模拟滑点: 买入价上浮, 卖出价下浮"""
        slip = price * self.slippage_rate
        if side == OrderSide.BUY:
            return price + slip   # 买入略贵
        else:
            return price - slip   # 卖出略贱

    def _calc_commission(self, amount: float) -> float:
        """计算佣金 (最低5元)"""
        fee = amount * self.commission_rate
        return max(5.0, fee)

    def _round_lot(self, quantity: int) -> int:
        """取整到最小交易单位"""
        return (quantity // self.min_lot_size) * self.min_lot_size

    # ================================================================
    #  连接管理 (模拟)
    # ================================================================

    def connect(self) -> bool:
        self._connected = True
        self._load_state()
        print(f"[PaperBroker] 连接成功 | 初始资金: {self.initial_capital:,.0f} CNY | "
              f"可用: {self.available_cash:,.0f} CNY | 持仓: {len(self._positions)} 只")
        return True

    def disconnect(self) -> bool:
        self._save_state()
        self._connected = False
        print(f"[PaperBroker] 已断开 | 累计交易: {self.total_trades} 笔 | "
              f"累计佣金: {self.total_commission:,.2f} CNY")
        return True

    # ================================================================
    #  账户查询
    # ================================================================

    def get_account_info(self) -> AccountInfo:
        positions_list = list(self._positions.values())

        # 更新持仓市价
        for code in list(self._positions.keys()):
            price = self._get_current_price(code)
            if price is not None:
                pos = self._positions[code]
                pos.current_price = price
                if pos.quantity > 0:
                    # 多头: 市值为正
                    pos.market_value = pos.quantity * price
                    pos.unrealized_pnl = pos.market_value - (pos.quantity * pos.avg_cost)
                elif pos.quantity < 0:
                    # 空头: 市值为负 (负债)
                    pos.market_value = pos.quantity * price
                    entry_price = self._short_entry_prices.get(code, pos.avg_cost)
                    pos.short_entry_price = entry_price
                    pos.short_margin = self._short_margin_per_code.get(code, 0.0)
                    # 空头浮盈 = (开仓价 - 现价) × |股数|
                    pos.unrealized_pnl = (entry_price - price) * abs(pos.quantity)
                else:
                    pos.market_value = 0
                    pos.unrealized_pnl = 0

                pos.unrealized_pnl_pct = (
                    pos.unrealized_pnl / (abs(pos.quantity) * pos.avg_cost) * 100
                    if pos.quantity != 0 and pos.avg_cost > 0 else 0
                )

        total_mv = sum(p.market_value for p in positions_list)  # short MV is negative
        total_pnl = sum(p.unrealized_pnl for p in positions_list)
        total_assets = self.available_cash + self.frozen_cash + total_mv  # realized PnL already in cash

        return AccountInfo(
            total_assets=total_assets,  # include unrealized P&L
            available_cash=self.available_cash,
            frozen_cash=self.frozen_cash + self.short_margin_reserve,
            total_market_value=total_mv,
            total_pnl=total_assets - self.initial_capital,
            total_pnl_pct=((total_assets - self.initial_capital) / self.initial_capital * 100)
                          if self.initial_capital > 0 else 0,
            today_pnl=total_pnl,
            today_pnl_pct=0.0,
            positions=positions_list,
        )

    def get_positions(self) -> list[Position]:
        # 先更新价格
        self.get_account_info()
        return list(self._positions.values())

    # ================================================================
    #  订单操作
    # ================================================================

    def submit_order(
        self,
        code: str,
        name: str = "",
        side: OrderSide = OrderSide.BUY,
        order_type: OrderType = OrderType.MARKET,
        quantity: int = 0,
        price: Optional[float] = None,
        strategy_name: str = "",
    ) -> Order:
        if not self._connected:
            raise BrokerError("未连接到券商")

        if name:
            name = name
        else:
            name = self._get_etf_name(code)

        # 取整
        quantity = self._round_lot(quantity)
        if quantity <= 0:
            raise OrderError(f"无效数量: {quantity}")

        # 获取市价
        current_price = price if price else self._get_current_price(code)
        if current_price is None or current_price <= 0:
            raise OrderError(f"无法获取 {code} 最新价格")

        # 模拟滑点: 买入(含回补)价上浮, 卖出(含做空)价下浮
        if side in (OrderSide.BUY, OrderSide.BUY_TO_COVER):
            exec_price = current_price + current_price * self.slippage_rate
        else:
            exec_price = current_price - current_price * self.slippage_rate

        # 计算金额
        amount = exec_price * quantity
        commission = self._calc_commission(amount)

        # ================================================================
        #  资金 / 持仓检查
        # ================================================================
        if side == OrderSide.BUY:
            # 买入开多: 需要现金
            total_cost = amount + commission
            available = self.available_cash - self.short_margin_reserve
            if total_cost > available:
                max_qty = self._round_lot(int(available * 0.99 / (exec_price * (1 + self.commission_rate))))
                if max_qty <= 0:
                    raise OrderError(f"可用资金不足: 需要 {total_cost:,.0f}, 可用 {available:,.0f} (已预留做空保证金 {self.short_margin_reserve:,.0f})")
                quantity = max_qty
                amount = exec_price * quantity
                commission = self._calc_commission(amount)

        elif side == OrderSide.SELL:
            # 卖出平多: 需要持有多头
            if code not in self._positions:
                raise OrderError(f"没有 {code} 持仓")
            pos = self._positions[code]
            if pos.quantity <= 0:
                raise OrderError(f"{code} 是空头仓位，请用 BUY_TO_COVER 平仓")
            if quantity > pos.quantity:
                quantity = pos.quantity

        elif side == OrderSide.SELL_SHORT:
            # 卖出开空: 不需要持仓，但需要预留保证金
            margin_required = amount * 0.50
            # 可用现金必须覆盖保证金
            if margin_required > self.available_cash * 0.5:
                max_qty = self._round_lot(int(self.available_cash * 0.5 * 0.99 / (exec_price * 0.5)))
                if max_qty <= 0:
                    raise OrderError(f"保证金不足: 需要 {margin_required:,.0f}, 可用 {self.available_cash * 0.5:,.0f}")
                quantity = max_qty
                amount = exec_price * quantity
                commission = self._calc_commission(amount)
                margin_required = amount * 0.50

        elif side == OrderSide.BUY_TO_COVER:
            # 买入平空: 需要持有空头
            if code not in self._positions:
                raise OrderError(f"没有 {code} 空头持仓")
            pos = self._positions[code]
            if pos.quantity >= 0:
                raise OrderError(f"{code} 是多头仓位，请用 SELL 平仓")
            short_qty = abs(pos.quantity)
            if quantity > short_qty:
                quantity = short_qty
            # 资金检查: 需要现金买回
            total_cost = amount + commission
            if total_cost > self.available_cash:
                max_qty = self._round_lot(int(self.available_cash * 0.95 / (exec_price * (1 + self.commission_rate))))
                if max_qty <= 0:
                    raise OrderError(f"资金不足以回补: 需要 {total_cost:,.0f}, 可用 {self.available_cash:,.0f}")
                quantity = min(max_qty, short_qty)
                amount = exec_price * quantity
                commission = self._calc_commission(amount)

        # ================================================================
        #  执行交易
        # ================================================================
        self._order_counter += 1
        order_id = f"PAPER_{self._order_counter:06d}"
        now = datetime.now().isoformat()

        side_labels = {
            OrderSide.BUY: "买入开多",
            OrderSide.SELL: "卖出平多",
            OrderSide.SELL_SHORT: "卖出开空",
            OrderSide.BUY_TO_COVER: "买入平空",
        }

        order = Order(
            order_id=order_id,
            code=code,
            name=name,
            side=side,
            order_type=order_type,
            quantity=quantity,
            price=price,
            filled_quantity=quantity,
            filled_avg_price=exec_price,
            status=OrderStatus.FILLED,
            commission=commission,
            submit_time=now,
            update_time=now,
            strategy_name=strategy_name,
            notes=f"模拟成交 [{side_labels.get(side, side.value)}] | 原价: {current_price:.4f} | 滑点: {exec_price:.4f}",
        )

        self._orders[order_id] = order
        self.total_commission += commission
        self.total_trades += 1

        # ================================================================
        #  更新账户 & 持仓
        # ================================================================
        if side == OrderSide.BUY:
            # --- 买入开多 ---
            self.available_cash -= (amount + commission)
            if code in self._positions:
                old_pos = self._positions[code]
                if old_pos.quantity < 0:
                    # 先平空再开多 (简化: 视为两个操作)
                    # 实际上这里应该先回补空头, 但简化处理
                    pass
                total_qty = old_pos.quantity + quantity
                total_cost_basis = max(0, old_pos.quantity) * old_pos.avg_cost + amount
                new_avg_cost = total_cost_basis / total_qty if total_qty > 0 else 0
                self._positions[code] = Position(
                    code=code, name=name, quantity=total_qty,
                    avg_cost=new_avg_cost, current_price=exec_price,
                    market_value=total_qty * exec_price,
                    unrealized_pnl=0, unrealized_pnl_pct=0, sector="",
                )
            else:
                self._positions[code] = Position(
                    code=code, name=name, quantity=quantity,
                    avg_cost=exec_price, current_price=exec_price,
                    market_value=amount, unrealized_pnl=0,
                    unrealized_pnl_pct=0, sector="",
                )

        elif side == OrderSide.SELL:
            # --- 卖出平多 ---
            realized_pnl = 0.0
            if code in self._positions:
                old_pos = self._positions[code]
                realized_pnl = (exec_price - old_pos.avg_cost) * quantity - commission
                self.total_pnl_realized += realized_pnl
                self.available_cash += (amount - commission)
                remaining = old_pos.quantity - quantity
                if remaining <= 0:
                    del self._positions[code]
                else:
                    self._positions[code] = Position(
                        code=code, name=name, quantity=remaining,
                        avg_cost=old_pos.avg_cost, current_price=exec_price,
                        market_value=remaining * exec_price,
                        unrealized_pnl=0, unrealized_pnl_pct=0, sector="",
                    )

        elif side == OrderSide.SELL_SHORT:
            # --- 卖出开空 ---
            self.available_cash += (amount - commission)  # 收到现金
            # 预留50%保证金
            margin = amount * 0.50
            self.short_margin_reserve += margin
            self._short_margin_per_code[code] = self._short_margin_per_code.get(code, 0.0) + margin

            existing_qty = self._positions[code].quantity if code in self._positions else 0
            new_qty = existing_qty - quantity  # e.g. 0 - 500 = -500

            # 更新加权平均开空价
            if code in self._short_entry_prices:
                old_entry = self._short_entry_prices[code]
                old_qty_abs = abs(existing_qty)
                new_total_abs = old_qty_abs + quantity
                self._short_entry_prices[code] = (old_entry * old_qty_abs + exec_price * quantity) / new_total_abs
            else:
                self._short_entry_prices[code] = exec_price

            self._positions[code] = Position(
                code=code, name=name, quantity=new_qty,
                avg_cost=self._short_entry_prices[code],
                current_price=exec_price, market_value=new_qty * exec_price,
                unrealized_pnl=0, unrealized_pnl_pct=0, sector="",
                short_entry_price=self._short_entry_prices[code],
                short_margin=self._short_margin_per_code.get(code, 0.0),
            )

        elif side == OrderSide.BUY_TO_COVER:
            # --- 买入平空 ---
            if code in self._positions and self._positions[code].quantity < 0:
                old_pos = self._positions[code]
                entry_price = self._short_entry_prices.get(code, old_pos.avg_cost)
                # 空头盈亏 = (开空价 - 回补价) * 股数
                realized_pnl = (entry_price - exec_price) * quantity - commission
                self.total_pnl_realized += realized_pnl

                # 释放保证金
                if code in self._short_margin_per_code:
                    covered_fraction = min(1.0, quantity / abs(old_pos.quantity))
                    margin_released = self._short_margin_per_code[code] * covered_fraction
                    self.short_margin_reserve = max(0, self.short_margin_reserve - margin_released)
                    self._short_margin_per_code[code] -= margin_released
                    if self._short_margin_per_code[code] <= 0:
                        self._short_margin_per_code.pop(code, None)

                total_cost = amount + commission
                self.available_cash -= total_cost

                remaining = old_pos.quantity + quantity  # e.g. -500 + 500 = 0
                if remaining >= 0:
                    # 空头已完全回补
                    del self._positions[code]
                    self._short_entry_prices.pop(code, None)
                    self._short_margin_per_code.pop(code, None)
                else:
                    self._positions[code] = Position(
                        code=code, name=name, quantity=remaining,
                        avg_cost=self._short_entry_prices.get(code, exec_price),
                        current_price=exec_price, market_value=remaining * exec_price,
                        unrealized_pnl=0, unrealized_pnl_pct=0, sector="",
                        short_entry_price=self._short_entry_prices.get(code, 0.0),
                        short_margin=self._short_margin_per_code.get(code, 0.0),
                    )

        side_label = side_labels.get(side, side.value)
        print(f"[PaperBroker{':' + self.strategy_name if self.strategy_name else ''}] {side_label} {name}({code}) "
              f"x{quantity} @ {exec_price:.4f} | 佣金: {commission:.2f}")

        self._save_state()
        return order

    def cancel_order(self, order_id: str) -> bool:
        if order_id in self._orders:
            order = self._orders[order_id]
            if order.status in (OrderStatus.PENDING, OrderStatus.SUBMITTED):
                order.status = OrderStatus.CANCELLED
                order.update_time = datetime.now().isoformat()
                # 解冻资金
                if order.side == OrderSide.BUY and order.price:
                    self.frozen_cash -= order.quantity * order.price
                    self.available_cash += order.quantity * order.price
                return True
        return False

    def query_order(self, order_id: str) -> Order:
        if order_id not in self._orders:
            raise BrokerError(f"订单不存在: {order_id}")
        return self._orders[order_id]

    def query_orders(self, status: Optional[OrderStatus] = None) -> list[Order]:
        orders = list(self._orders.values())
        if status:
            orders = [o for o in orders if o.status == status]
        return sorted(orders, key=lambda o: o.submit_time or "", reverse=True)

    # ================================================================
    #  实时行情 (简化: 使用缓存或akshare)
    # ================================================================

    def get_realtime_quote(self, code: str) -> dict:
        price = self._get_current_price(code)
        if price is None:
            return {"price": 0, "bid": 0, "ask": 0, "volume": 0, "time": ""}
        return {
            "price": price,
            "bid": price * 0.999,
            "ask": price * 1.001,
            "volume": 0,
            "time": datetime.now().isoformat(),
        }

    # ================================================================
    #  持久化
    # ================================================================

    def _state_file(self) -> Path:
        return self.save_path / "paper_state.json"

    def _save_state(self):
        """保存状态到文件"""
        state = {
            "available_cash": self.available_cash,
            "frozen_cash": self.frozen_cash,
            "initial_capital": self.initial_capital,
            "total_commission": self.total_commission,
            "total_trades": self.total_trades,
            "total_pnl_realized": self.total_pnl_realized,
            "short_margin_reserve": self.short_margin_reserve,
            "_short_margin_per_code": dict(self._short_margin_per_code),
            "_short_entry_prices": dict(self._short_entry_prices),
            "strategy_name": self.strategy_name,
            "positions": {
                code: {
                    "code": p.code,
                    "name": p.name,
                    "quantity": p.quantity,
                    "avg_cost": p.avg_cost,
                    "current_price": p.current_price,
                    "sector": p.sector,
                    "short_entry_price": p.short_entry_price,
                    "short_margin": p.short_margin,
                }
                for code, p in self._positions.items()
            },
            "orders": {
                oid: {
                    "order_id": o.order_id,
                    "code": o.code,
                    "name": o.name,
                    "side": o.side.value,
                    "order_type": o.order_type.value,
                    "quantity": o.quantity,
                    "price": o.price,
                    "filled_quantity": o.filled_quantity,
                    "filled_avg_price": o.filled_avg_price,
                    "status": o.status.value,
                    "commission": o.commission,
                    "submit_time": o.submit_time,
                    "strategy_name": o.strategy_name,
                    "notes": o.notes,
                }
                for oid, o in self._orders.items()
            },
            "saved_at": datetime.now().isoformat(),
        }
        with open(self._state_file(), "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)

    def _load_state(self):
        """从文件恢复状态"""
        sf = self._state_file()
        if not sf.exists():
            return
        try:
            with open(sf, "r", encoding="utf-8") as f:
                state = json.load(f)

            self.available_cash = state.get("available_cash", self.initial_capital)
            self.frozen_cash = state.get("frozen_cash", 0)
            self.total_commission = state.get("total_commission", 0)
            self.total_trades = state.get("total_trades", 0)
            self.total_pnl_realized = state.get("total_pnl_realized", 0)
            self.short_margin_reserve = state.get("short_margin_reserve", 0.0)
            self._short_margin_per_code = state.get("_short_margin_per_code", {})
            self._short_entry_prices = state.get("_short_entry_prices", {})
            self.strategy_name = state.get("strategy_name", "")

            for code, pdata in state.get("positions", {}).items():
                self._positions[code] = Position(
                    code=code,
                    name=pdata.get("name", ""),
                    quantity=pdata["quantity"],
                    avg_cost=pdata["avg_cost"],
                    current_price=pdata.get("current_price", 0),
                    market_value=pdata["quantity"] * pdata.get("current_price", 0),
                    unrealized_pnl=0,
                    unrealized_pnl_pct=0,
                    sector=pdata.get("sector", ""),
                    short_entry_price=pdata.get("short_entry_price", 0.0),
                    short_margin=pdata.get("short_margin", 0.0),
                )

            for oid, odata in state.get("orders", {}).items():
                self._orders[oid] = Order(
                    order_id=odata["order_id"],
                    code=odata["code"],
                    name=odata.get("name", ""),
                    side=OrderSide(odata["side"]),
                    order_type=OrderType(odata["order_type"]),
                    quantity=odata["quantity"],
                    price=odata.get("price"),
                    filled_quantity=odata.get("filled_quantity", 0),
                    filled_avg_price=odata.get("filled_avg_price", 0),
                    status=OrderStatus(odata["status"]),
                    commission=odata.get("commission", 0),
                    submit_time=odata.get("submit_time"),
                    strategy_name=odata.get("strategy_name", ""),
                    notes=odata.get("notes", ""),
                )

            if state.get("saved_at"):
                print(f"[PaperBroker] 恢复上次状态: {state['saved_at']}")
        except Exception as e:
            print(f"[PaperBroker] 状态恢复失败: {e}, 使用初始资金")

    # ================================================================
    #  报表
    # ================================================================

    def print_summary(self):
        """打印账户摘要"""
        info = self.get_account_info()
        label = f"  PaperBroker{f' [{self.strategy_name}]' if self.strategy_name else ''} 账户摘要"
        print(f"\n{'='*60}")
        print(label)
        print(f"{'='*60}")
        print(f"  初始资金:    {self.initial_capital:>12,.2f} CNY")
        print(f"  总资产:      {info.total_assets:>12,.2f} CNY")
        print(f"  可用资金:    {self.available_cash:>12,.2f} CNY")
        print(f"  做空保证金:  {self.short_margin_reserve:>12,.2f} CNY")
        print(f"  持仓市值:    {info.total_market_value:>12,.2f} CNY")
        print(f"  累计盈亏:    {info.total_pnl:>12,.2f} CNY ({info.total_pnl_pct:+.2f}%)")
        print(f"  已实现盈亏:  {self.total_pnl_realized:>12,.2f} CNY")
        print(f"  累计佣金:    {self.total_commission:>12,.2f} CNY")
        print(f"  交易笔数:    {self.total_trades:>12}")
        print(f"  持仓数量:    {len(self._positions):>12}")
        print(f"{'='*60}")
        if self._positions:
            longs = {c: p for c, p in self._positions.items() if p.quantity > 0}
            shorts = {c: p for c, p in self._positions.items() if p.quantity < 0}
            if longs:
                print(f"\n  多头持仓:")
                for code, pos in longs.items():
                    pnl_str = f"{pos.unrealized_pnl:+,.2f}" if pos.unrealized_pnl else "0.00"
                    print(f"    {code} {pos.name}: {pos.quantity}股 "
                          f"@ {pos.avg_cost:.4f} | 市值: {pos.market_value:,.0f} | 浮盈: {pnl_str}")
            if shorts:
                print(f"\n  空头持仓:")
                for code, pos in shorts.items():
                    pnl_str = f"{pos.unrealized_pnl:+,.2f}" if pos.unrealized_pnl else "0.00"
                    print(f"    {code} {pos.name}: {pos.quantity}股 "
                          f"@ {pos.short_entry_price:.4f} | 负债: {pos.market_value:,.0f} | 浮盈: {pnl_str}")

    def export_orders_csv(self, filepath: str = None):
        """导出订单记录为CSV"""
        import csv
        if filepath is None:
            filepath = str(self.save_path / f"orders_{datetime.now().strftime('%Y%m%d_%H%M')}.csv")
        orders = self.query_orders()
        if not orders:
            print("[PaperBroker] 无订单记录")
            return
        with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["订单ID", "时间", "代码", "名称", "方向", "数量", "价格", "成交均价",
                             "佣金", "状态", "策略", "备注"])
            for o in orders:
                writer.writerow([
                    o.order_id, o.submit_time, o.code, o.name, o.side.value,
                    o.quantity, o.price or 0, o.filled_avg_price,
                    o.commission, o.status.value, o.strategy_name, o.notes,
                ])
        print(f"[PaperBroker] 订单已导出: {filepath}")
