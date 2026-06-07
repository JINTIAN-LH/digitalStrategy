"""
test_broker.py — Broker层单元测试
覆盖: PaperBroker 订单执行、账户管理、持久化、工厂函数
"""
import json
import tempfile
from pathlib import Path
import pytest
from broker import (
    create_broker, PaperBroker, HuataiPBBroker, EastMoneyBroker,
    OrderSide, OrderType, OrderStatus,
    Order, Position, AccountInfo,
    BrokerError, AuthError, OrderError,
    BROKER_REGISTRY,
)
from broker.base import AbstractBroker


class TestDataClasses:

    def test_order_creation(self):
        o = Order(
            order_id="T001", code="510001", name="ETF1",
            side=OrderSide.BUY, order_type=OrderType.MARKET,
            quantity=1000, price=1.5, filled_quantity=0,
        )
        assert o.order_id == "T001"
        assert o.side == OrderSide.BUY
        assert o.status == OrderStatus.PENDING

    def test_position_creation(self):
        p = Position(
            code="510001", name="ETF1", quantity=1000,
            avg_cost=1.5, current_price=1.8,
            market_value=1800, unrealized_pnl=300,
            unrealized_pnl_pct=20.0, sector="tech",
        )
        assert p.market_value == 1800
        assert p.unrealized_pnl == 300

    def test_account_info_creation(self):
        acc = AccountInfo(
            total_assets=20000, available_cash=15000,
            frozen_cash=0, total_market_value=5000,
            total_pnl=1000, total_pnl_pct=5.0,
            today_pnl=100, today_pnl_pct=0.5,
        )
        assert acc.total_assets == 20000
        assert acc.total_pnl == 1000


class TestBrokerRegistry:

    def test_paper_broker_in_registry(self):
        assert "paper" in BROKER_REGISTRY
        assert BROKER_REGISTRY["paper"] == PaperBroker

    def test_huatai_in_registry(self):
        assert "huatai" in BROKER_REGISTRY

    def test_eastmoney_in_registry(self):
        assert "eastmoney" in BROKER_REGISTRY

    def test_unknown_broker_raises(self):
        with pytest.raises(ValueError):
            create_broker("unknown_broker", {})


class TestPaperBroker:
    """PaperBroker 模拟交易完整测试"""

    @pytest.fixture
    def broker(self, tmp_path):
        """创建临时目录的PaperBroker"""
        config = {
            "initial_capital": 50000,
            "commission_rate": 0.0005,
            "slippage_rate": 0.001,
            "min_lot_size": 100,
            "save_path": str(tmp_path / "paper_test"),
        }
        b = PaperBroker(config)  # 不传 data_fetcher
        b.connect()
        yield b
        b.disconnect()

    def test_connect_disconnect(self, broker):
        assert broker.connected is True
        broker.disconnect()
        assert broker.connected is False

    def test_initial_account_state(self, broker):
        info = broker.get_account_info()
        assert info.total_assets == 50000
        assert info.available_cash == 50000
        assert info.total_market_value == 0

    def test_buy_order_updates_account(self, broker):
        # 手动设置价格数据 (不需要真实data_fetcher)
        broker._positions["510001"] = Position(
            code="510001", name="ETF1", quantity=0,
            avg_cost=0, current_price=0, market_value=0,
            unrealized_pnl=0, unrealized_pnl_pct=0,
        )
        # 直接注入价格
        original_get_price = broker._get_current_price

        def mock_price(code):
            return 1.50
        broker._get_current_price = mock_price

        try:
            order = broker.submit_order(
                "510001", "ETF1", OrderSide.BUY, OrderType.MARKET, 1000,
                strategy_name="test",
            )
            assert order.status == OrderStatus.FILLED
            assert order.filled_quantity == 1000
            # 买入价: 1.50 + 0.1%滑点 = 1.5015
            assert order.filled_avg_price == pytest.approx(1.5015, abs=0.01)
            # 佣金: max(1000*1.5015*0.0005, 5) ≈ 5
            assert order.commission >= 5.0

            # 账户更新
            info = broker.get_account_info()
            assert info.available_cash < 50000
            assert info.total_market_value > 0
        finally:
            broker._get_current_price = original_get_price

    def test_sell_order_reduces_position(self, broker):
        # 先手动建仓
        broker._positions["510001"] = Position(
            code="510001", name="ETF1", quantity=1000,
            avg_cost=1.50, current_price=1.50,
            market_value=1500, unrealized_pnl=0, unrealized_pnl_pct=0,
        )

        original_get_price = broker._get_current_price
        def mock_price(code):
            return 1.50
        broker._get_current_price = mock_price

        try:
            order = broker.submit_order(
                "510001", "ETF1", OrderSide.SELL, OrderType.MARKET, 500,
            )
            assert order.status == OrderStatus.FILLED
            assert order.filled_quantity == 500
            # 卖出价: 1.50 - 0.1%滑点 = 1.4985
            assert order.filled_avg_price == pytest.approx(1.4985, abs=0.01)

            pos = broker.get_positions()
            assert len(pos) == 1
            assert pos[0].quantity == 500  # 还剩500
        finally:
            broker._get_current_price = original_get_price

    def test_sell_all_removes_position(self, broker):
        broker._positions["510001"] = Position(
            code="510001", name="ETF1", quantity=1000,
            avg_cost=1.50, current_price=1.50,
            market_value=1500, unrealized_pnl=0, unrealized_pnl_pct=0,
        )

        original_get_price = broker._get_current_price
        def mock_price(code):
            return 1.50
        broker._get_current_price = mock_price

        try:
            broker.submit_order("510001", "ETF1", OrderSide.SELL, OrderType.MARKET, 1000)
            pos = broker.get_positions()
            assert len(pos) == 0
        finally:
            broker._get_current_price = original_get_price

    def test_insufficient_cash_prevented(self, broker):
        broker.available_cash = 100  # 只有100元

        original_get_price = broker._get_current_price
        def mock_price(code):
            return 1.50
        broker._get_current_price = mock_price

        try:
            with pytest.raises(OrderError, match="资金不足"):
                broker.submit_order("510001", "ETF1", OrderSide.BUY, OrderType.MARKET, 10000)
        finally:
            broker._get_current_price = original_get_price

    def test_sell_without_position_raises(self, broker):
        original_get_price = broker._get_current_price
        def mock_price(code):
            return 1.50
        broker._get_current_price = mock_price

        try:
            with pytest.raises(OrderError, match="没有"):
                broker.submit_order("510001", "ETF1", OrderSide.SELL, OrderType.MARKET, 100)
        finally:
            broker._get_current_price = original_get_price

    def test_order_history(self, broker):
        original_get_price = broker._get_current_price
        def mock_price(code):
            return 2.0
        broker._get_current_price = mock_price
        broker._positions["510001"] = Position(
            code="510001", name="ETF1", quantity=0,
            avg_cost=0, current_price=0, market_value=0,
            unrealized_pnl=0, unrealized_pnl_pct=0,
        )
        try:
            broker.submit_order("510001", "ETF1", OrderSide.BUY, OrderType.MARKET, 500)
            broker.submit_order("510001", "ETF1", OrderSide.BUY, OrderType.MARKET, 300)
        finally:
            broker._get_current_price = original_get_price
        orders = broker.query_orders()
        assert len(orders) == 2
        assert all(o.status == OrderStatus.FILLED for o in orders)

    def test_realtime_quote(self, broker):
        # 无data_fetcher时应返回空
        quote = broker.get_realtime_quote("510001")
        assert "price" in quote
        assert "bid" in quote
        assert "ask" in quote

    def test_round_lot(self, broker):
        assert broker._round_lot(150) == 100
        assert broker._round_lot(199) == 100
        assert broker._round_lot(200) == 200

    def test_slippage_direction(self, broker):
        """买入滑点为正(价格更高), 卖出滑点为负(价格更低)"""
        buy_price = broker._apply_slippage(1.50, OrderSide.BUY)
        sell_price = broker._apply_slippage(1.50, OrderSide.SELL)
        assert buy_price > 1.50
        assert sell_price < 1.50

    def test_persist_and_restore(self, broker):
        """状态持久化和恢复"""
        original_get_price = broker._get_current_price
        def mock_price(code):
            return 2.0
        broker._get_current_price = mock_price
        broker._positions["510001"] = Position(
            code="510001", name="ETF1", quantity=0,
            avg_cost=0, current_price=0, market_value=0,
            unrealized_pnl=0, unrealized_pnl_pct=0,
        )
        try:
            broker.submit_order("510001", "ETF1", OrderSide.BUY, OrderType.MARKET, 500)
        finally:
            broker._get_current_price = original_get_price

        cash_before = broker.available_cash
        # Restore from saved state
        broker._load_state()
        assert broker.available_cash == cash_before
        assert len(broker._positions) == 1


    def test_account_assets_do_not_double_count_realized_pnl(self, broker):
        original_get_price = broker._get_current_price

        def mock_price(code):
            return 1.00

        broker._get_current_price = mock_price
        try:
            broker.submit_order("510001", "ETF1", OrderSide.BUY, OrderType.MARKET, 1000)
            broker.submit_order("510001", "ETF1", OrderSide.SELL, OrderType.MARKET, 1000)
            info = broker.get_account_info()
        finally:
            broker._get_current_price = original_get_price

        assert not broker.get_positions()
        assert info.total_assets == pytest.approx(broker.available_cash)
        assert info.total_pnl == pytest.approx(info.total_assets - broker.initial_capital)


class TestFactoryFunction:

    def test_create_paper_broker(self, tmp_path):
        config = {
            "initial_capital": 30000,
            "save_path": str(tmp_path / "factory_test"),
        }
        broker = create_broker("paper", config)
        assert isinstance(broker, PaperBroker)
        assert broker.initial_capital == 30000

    def test_create_broker_invalid_type(self):
        with pytest.raises(ValueError, match="未知券商"):
            create_broker("invalid_type", {})


class TestAuthErrors:

    def test_huatai_no_credentials_raises(self):
        broker = HuataiPBBroker({})
        with pytest.raises(AuthError):
            broker.connect()

    def test_eastmoney_no_credentials_raises(self):
        broker = EastMoneyBroker({})
        with pytest.raises(AuthError):
            broker.connect()
