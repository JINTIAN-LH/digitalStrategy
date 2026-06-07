"""
日历效应因子库 (Calendar Effect Factor Pool)
~8个因子: 星期效应/月份效应/季末效应/假期效应
"""
import numpy as np
import pandas as pd


def _get_date_features(date):
    """提取日期的多维度特征"""
    if isinstance(date, str):
        date = pd.Timestamp(date)
    return {
        "day_of_week": date.dayofweek,       # 0=Mon, 6=Sun
        "day_of_month": date.day,
        "month": date.month,
        "quarter": date.quarter,
        "is_month_end": date.is_month_end,
        "is_month_start": date.is_month_start,
        "is_quarter_end": date.is_quarter_end,
        "is_quarter_start": date.is_quarter_start,
        "is_year_end": date.month == 12 and date.day >= 20,
        "is_year_start": date.month == 1 and date.day <= 10,
    }


# ================================================================
#  日历因子函数
# ================================================================

def cal_day_of_week(date):
    """星期几信号: 周一有正预期效应, 周五有避险效应"""
    feats = _get_date_features(date)
    dow = feats["day_of_week"]
    # 编码为 [-0.5, 0.5] 范围
    mapping = {0: 0.15, 1: 0.05, 2: 0.0, 3: -0.05, 4: -0.15, 5: -0.3, 6: -0.25}
    return float(mapping.get(dow, 0.0))


def cal_month_effect(date):
    """月份效应: 1月效应(正), 5月卖出(负), 9月效应(负)"""
    feats = _get_date_features(date)
    month = feats["month"]
    mapping = {
        1: 0.20, 2: 0.10, 3: 0.05, 4: 0.10,
        5: -0.15, 6: -0.10, 7: 0.05, 8: -0.05,
        9: -0.15, 10: 0.05, 11: 0.10, 12: 0.15,
    }
    return float(mapping.get(month, 0.0))


def cal_turn_of_month(date):
    """月历转折: 月末+月初附近=偏正"""
    feats = _get_date_features(date)
    dom = feats["day_of_month"]
    if dom <= 3 or dom >= 28:
        return 0.25  # 月末月初
    elif 4 <= dom <= 7:
        return 0.10
    else:
        return -0.05


def cal_quarter_end(date):
    """季末效应: 机构调仓压力"""
    feats = _get_date_features(date)
    if feats["is_quarter_end"]:
        return 0.15
    if feats["is_quarter_start"]:
        return 0.10
    return 0.0


def cal_pre_holiday(date, holiday_dates=None):
    """节前效应: 长假前避险情绪
    holiday_dates: list of (start_date, end_date, name) tuples
    """
    if holiday_dates is None:
        return 0.0
    date = pd.Timestamp(date) if isinstance(date, str) else date
    for start, end, name in holiday_dates:
        start = pd.Timestamp(start) if isinstance(start, str) else start
        days_before = (start - date).days
        if 1 <= days_before <= 3:
            return -0.15 if days_before == 1 else -0.08
        # 长假后首日
        end = pd.Timestamp(end) if isinstance(end, str) else end
        if date == end + pd.Timedelta(days=1):
            return 0.12
    return 0.0


def cal_expiration_week(date):
    """期权/期货到期周效应"""
    # A股股指期货第三个周五到期
    feats = _get_date_features(date)
    dom = feats["day_of_month"]
    dow = feats["day_of_week"]
    # 第三个周五附近
    if 15 <= dom <= 21 and dow == 4:
        return -0.10
    if 14 <= dom <= 20 and dow == 3:
        return -0.05
    return 0.0


def cal_january_barometer(date, ytd_return=None):
    """1月晴雨表: 1月表现预示全年"""
    feats = _get_date_features(date)
    if feats["month"] == 1 and feats["day_of_month"] >= 25:
        return 0.15 if (ytd_return and ytd_return > 0) else -0.10
    return 0.0


def cal_sell_in_may(date):
    """Sell in May效应: 5-10月季节性偏弱"""
    feats = _get_date_features(date)
    month = feats["month"]
    if 5 <= month <= 10:
        return -0.10
    return 0.10


# ================================================================
#  CalendarFactorLibrary
# ================================================================

class CalendarFactorLibrary:
    """日历效应因子库"""

    def __init__(self, holiday_dates=None):
        self.holiday_dates = holiday_dates or []
        self.factors = self._register_factors()

    def _register_factors(self):
        factors = {}

        factors["cal_day_of_week"] = (
            lambda date: cal_day_of_week(date),
            "星期几效应",
        )
        factors["cal_month_effect"] = (
            lambda date: cal_month_effect(date),
            "月份效应",
        )
        factors["cal_turn_of_month"] = (
            lambda date: cal_turn_of_month(date),
            "月历转折效应",
        )
        factors["cal_quarter_end"] = (
            lambda date: cal_quarter_end(date),
            "季末效应",
        )
        factors["cal_pre_holiday"] = (
            lambda date: cal_pre_holiday(date, self.holiday_dates),
            "节前效应",
        )
        factors["cal_expiration_week"] = (
            lambda date: cal_expiration_week(date),
            "到期周效应",
        )
        factors["cal_january_barometer"] = (
            lambda date, ytd=None: cal_january_barometer(date, ytd),
            "1月晴雨表",
        )
        factors["cal_sell_in_may"] = (
            lambda date: cal_sell_in_may(date),
            "Sell in May效应",
        )

        return factors

    def get_factor_names(self):
        return list(self.factors.keys())

    def get_factor_count(self):
        return len(self.factors)

    def compute_factor(self, name, date):
        """计算单个日历因子"""
        if name not in self.factors:
            return None
        func, desc = self.factors[name]
        try:
            return func(date)
        except Exception:
            return None

    def compute_all(self, price_data, current_date):
        """计算所有日历因子 (对所有ETF相同)"""
        result = {}
        date = pd.Timestamp(current_date) if isinstance(current_date, str) else current_date

        factors = {}
        for name in self.factors:
            if name == "cal_january_barometer":
                # 需要YTD收益率, 暂用None
                val = self.compute_factor(name, date)
            else:
                val = self.compute_factor(name, date)
            if val is not None:
                factors[name] = float(val)

        if not factors:
            return result

        for code in price_data:
            result[code] = dict(factors)

        return result
