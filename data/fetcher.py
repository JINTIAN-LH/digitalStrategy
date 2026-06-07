"""
数据获取模块 - 使用akshare获取A股板块ETF数据 (含流动性筛选)
"""
import time
import numpy as np
import pandas as pd
import akshare as ak
from pathlib import Path
from datetime import datetime, timedelta
from config import ETF_UNIVERSE, DATA, ETF_FILTERS


class ETFFetcher:
    """ETF数据获取器，支持本地缓存和流动性筛选"""

    COLUMN_MAP = {
        "日期": "date",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume",
        "成交额": "amount",
        "振幅": "amplitude",
        "涨跌幅": "pct_change",
        "涨跌额": "change",
        "换手率": "turnover",
    }

    def __init__(self, cache_dir=None):
        self.cache_dir = Path(cache_dir or DATA["cache_dir"])
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, code, start, end):
        return self.cache_dir / f"{code}_{start}_{end}.csv"

    def _to_sina_symbol(self, code):
        """转换ETF代码为新浪格式 (sh/sz前缀)"""
        if code.startswith(("15", "16")):
            return f"sz{code}"
        else:
            return f"sh{code}"

    def _fetch_from_sina(self, code, start_date, end_date):
        """从新浪源获取ETF数据"""
        symbol = self._to_sina_symbol(code)
        df = ak.fund_etf_hist_sina(symbol=symbol)

        if df is None or len(df) == 0:
            return None

        df = df.rename(columns={
            "date": "date",
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "volume": "volume",
            "amount": "amount",
        })

        for col in self.COLUMN_MAP.values():
            if col not in df.columns:
                df[col] = float("nan")

        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()

        if start_date:
            df = df[df.index >= pd.Timestamp(start_date)]
        if end_date:
            df = df[df.index <= pd.Timestamp(end_date)]

        return df

    def _fetch_from_eastmoney(self, code, start_date, end_date):
        """从东方财富源获取ETF数据"""
        df = ak.fund_etf_hist_em(
            symbol=code,
            period="daily",
            start_date=start_date,
            end_date=end_date,
            adjust="qfq",
        )
        df = df.rename(columns=self.COLUMN_MAP)
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
        return df

    def get_etf_history(self, code, start_date, end_date, use_cache=True):
        """获取单个ETF的历史数据（新浪优先，东方财富备用）"""
        cache_file = self._cache_path(code, start_date, end_date)

        if use_cache and cache_file.exists():
            df = pd.read_csv(cache_file, parse_dates=["date"], index_col="date")
            return df

        df = None

        for attempt in range(DATA["retry_times"]):
            try:
                df = self._fetch_from_sina(code, start_date, end_date)
                if df is not None and len(df) > 0:
                    break
            except Exception as e:
                if attempt < DATA["retry_times"] - 1:
                    time.sleep(DATA["retry_delay"])
                else:
                    print(f"[INFO] 新浪源 {code} 失败: {e}，尝试东方财富...")
                    break

        if df is None or len(df) == 0:
            for attempt in range(DATA["retry_times"]):
                try:
                    df = self._fetch_from_eastmoney(code, start_date, end_date)
                    break
                except Exception as e:
                    if attempt < DATA["retry_times"] - 1:
                        time.sleep(DATA["retry_delay"])
                    else:
                        print(f"[WARN] 获取 {code} 数据失败: {e}")
                        return None

        if use_cache and df is not None and len(df) > 0:
            df.to_csv(cache_file)

        return df

    # ================================================================
    #  ETF筛选管线 (对标幻方标的池准入标准)
    # ================================================================

    def filter_etf_universe(self, start_date, end_date, verbose=True):
        """筛选ETF标的池:
        1. 检查上市时间 ≥ 24个月 (通过数据覆盖长度代理)
        2. 检查近60日日均成交额 ≥ 5000万
        返回: (filtered_etfs: list, exclusions: dict)
        """
        filters = ETF_FILTERS
        filtered = []
        exclusions = {}

        for etf in ETF_UNIVERSE:
            code = etf["code"]
            name = etf["name"]
            reasons = []

            # 获取数据用于检查
            df = self.get_etf_history(code, start_date, end_date, use_cache=True)
            if df is None or len(df) == 0:
                reasons.append("无数据")
                exclusions[code] = f"{name}: 无数据"
                if verbose:
                    print(f"  [排除] {name}({code}) — 无数据")
                continue

            # 检查1: 上市时间 (数据覆盖天数 ≥ 24个月 * 21交易日 ≈ 504天)
            min_days = filters["min_listed_months"] * 21
            if len(df) < min_days:
                reasons.append(f"数据仅{len(df)}天 (需≥{min_days}天)")
                exclusions[code] = f"{name}: {'; '.join(reasons)}"
                if verbose:
                    print(f"  [排除] {name}({code}) — 上市不足{filters['min_listed_months']}月 (数据{len(df)}天)")
                continue

            # 检查2: 近60日日均成交额 ≥ 5000万
            recent_df = df.tail(filters["turnover_lookback_days"])
            if "amount" in recent_df.columns and len(recent_df) > 0:
                avg_turnover = recent_df["amount"].mean()
                if avg_turnover < filters["min_daily_turnover_cny"]:
                    reasons.append(f"日均成交额{avg_turnover/1e4:.0f}万 (需≥{filters['min_daily_turnover_cny']/1e4:.0f}万)")
                    exclusions[code] = f"{name}: {'; '.join(reasons)}"
                    if verbose:
                        print(f"  [排除] {name}({code}) — 日均成交额{avg_turnover/1e4:.0f}万 < 5000万")
                    continue
            elif "volume" in recent_df.columns and "close" in recent_df.columns:
                # 用 volume * close 估算成交额
                estimated_turnover = (recent_df["volume"] * recent_df["close"]).mean()
                if estimated_turnover < filters["min_daily_turnover_cny"]:
                    reasons.append(f"估算日均成交额{estimated_turnover/1e4:.0f}万")
                    exclusions[code] = f"{name}: {'; '.join(reasons)}"
                    if verbose:
                        print(f"  [排除] {name}({code}) — 估算日均成交额{estimated_turnover/1e4:.0f}万 < 5000万")
                    continue

            filtered.append(etf)
            if verbose:
                print(f"  [通过] {name}({code}) — 数据{len(df)}天")

        if verbose:
            print(f"\n  筛选结果: {len(filtered)}/{len(ETF_UNIVERSE)} 只ETF通过")
            if exclusions:
                print(f"  排除: {len(exclusions)} 只")

        return filtered, exclusions

    def get_all_etf_history(self, start_date, end_date, use_cache=True, apply_filters=True):
        """获取所有ETF的历史数据，可选应用流动性筛选"""
        # 先筛选
        if apply_filters:
            etf_list, exclusions = self.filter_etf_universe(start_date, end_date, verbose=True)
        else:
            etf_list = ETF_UNIVERSE
            exclusions = {}

        all_data = {}
        for etf in etf_list:
            code = etf["code"]
            name = etf["name"]
            print(f"  获取 {name}({code}) ...", end=" ")
            df = self.get_etf_history(code, start_date, end_date, use_cache)
            if df is not None and len(df) > 0:
                all_data[code] = df
                print(f"{len(df)} 条记录")
            else:
                print("无数据")
            time.sleep(0.3)

        return all_data

