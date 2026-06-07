"""
NLP舆情因子池 — 对标幻方另类数据 20%权重
- 财经新闻情感打分
- 板块舆情热度
- 北向资金/板块资金净流入情绪
- 券商研报关键词信号

数据源: akshare新闻接口 + LLM API (DeepSeek/GPT-4o) 或本地关键词引擎
"""
import os
import re
import json
import time
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from collections import Counter


def _load_dotenv(env_path=None):
    """加载 .env 文件到 os.environ (无需 python-dotenv 依赖)
    支持格式: KEY=value, KEY="value", KEY='value', # 注释
    """
    if env_path is None:
        env_path = Path(__file__).parent.parent / ".env"
    else:
        env_path = Path(env_path)

    if not env_path.exists():
        return 0

    count = 0
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] in ('"', "'") and value[0] == value[-1]:
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value
                count += 1
    return count


def _get_api_key(engine):
    """从环境变量获取API密钥"""
    if engine == "deepseek":
        return os.environ.get("DEEPSEEK_API_KEY", "")
    elif engine == "openai":
        return os.environ.get("OPENAI_API_KEY", "")
    return ""


def _get_llm_config():
    """从config读取LLM配置 (避免循环导入)"""
    try:
        from config import NLP_CONFIG
        return NLP_CONFIG
    except ImportError:
        return {
            "engine": "keyword",
            "deepseek_model": "deepseek-chat",
            "openai_model": "gpt-4o",
            "use_llm_fallback": True,
            "max_news_per_request": 50,
            "request_timeout": 30,
            "retry_times": 2,
            "retry_delay": 1,
        }


# 自动加载 .env 文件 (如果存在)
_load_dotenv()

# ================================================================
#  本地关键词情感引擎 (无需API的fallback)
# ================================================================

# 行业关键词映射 (用于匹配新闻到ETF板块)
SECTOR_KEYWORDS = {
    "半导体": ["芯片", "半导体", "集成电路", "光刻", "晶圆", "封装", "台积电", "中芯", "海思", "英伟达", "GPU", "CPU", "AI芯片"],
    "人工智能": ["人工智能", "AI", "大模型", "ChatGPT", "GPT", "深度学习", "机器学习", "智能体", "AIGC", "LLM"],
    "新能源": ["新能源", "光伏", "风电", "储能", "电池", "锂电", "固态电池", "钠电池", "钙钛矿", "宁德时代", "比亚迪"],
    "新能源汽车": ["新能源车", "电动车", "智能驾驶", "自动驾驶", "激光雷达", "一体化压铸", "小米汽车", "华为汽车"],
    "机器人": ["机器人", "人形机器人", "具身智能", "自动化", "伺服", "减速器"],
    "军工": ["军工", "国防", "军事", "导弹", "战机", "航母", "卫星", "航天", "大飞机"],
    "医药医疗": ["医药", "医疗", "创新药", "CXO", "生物药", "基因", "疫苗", "医械", "中药", "药明", "恒瑞"],
    "消费": ["消费", "白酒", "食品", "饮料", "家电", "零售", "免税", "预制菜", "茅台", "五粮液"],
    "金融银行": ["银行", "金融", "券商", "保险", "降息", "降准", "LPR", "社融", "信贷"],
    "传媒游戏": ["传媒", "游戏", "影视", "短剧", "元宇宙", "VR", "AR", "版号", "抖音", "快手"],
    "有色资源": ["有色", "铜", "铝", "黄金", "稀土", "锂矿", "煤炭", "钢铁", "资源"],
    "基建电力": ["基建", "电网", "特高压", "电力", "充电桩", "储能", "铁路", "水利"],
    "云计算大数据": ["云计算", "大数据", "算力", "数据中心", "服务器", "光模块", "CPO"],
    "通信": ["通信", "5G", "6G", "卫星通信", "光纤", "华为通信", "中兴"],
}

# 情感词典 (正面/负面关键词)
POSITIVE_WORDS = [
    "大涨", "暴涨", "涨停", "突破", "新高", "利好", "超预期", "增长", "放量",
    "加速", "扩张", "订单", "中标", "补贴", "扶持", "创新", "首发", "领先",
    "突破", "国产替代", "自主可控", "技术突破", "政策利好", "业绩大增",
    "盈利", "回购", "增持", "分红", "景气", "复苏", "反转", "上行", "牛市",
]

NEGATIVE_WORDS = [
    "大跌", "暴跌", "跌停", "新低", "利空", "不及预期", "下滑", "萎缩", "缩量",
    "减速", "收缩", "亏损", "处罚", "调查", "制裁", "限制", "禁令", "退市",
    "暴雷", "违约", "减持", "套现", "割韭菜", "踩踏", "恐慌", "危机",
    "下行", "熊市", "衰退", "通缩", "去杠杆", "爆仓", "清盘",
]

# 强度修饰词
INTENSIFIERS = {
    "大幅": 1.5, "剧烈": 1.5, "疯狂": 1.5, "历史性": 1.8,
    "持续": 1.3, "连续": 1.2, "多日": 1.2, "全面": 1.4,
    "显著": 1.2, "明显": 1.1, "略微": 0.7, "小幅": 0.7,
}


def analyze_sentiment_keyword(text):
    """基于关键词的情感分析
    Returns: (sentiment_score: float, confidence: float, matched_sectors: list)
        sentiment_score: [-1, 1], 正=利好, 负=利空
    """
    if not text or len(text) < 10:
        return 0.0, 0.0, []

    # 匹配行业
    matched_sectors = []
    for sector, keywords in SECTOR_KEYWORDS.items():
        for kw in keywords:
            if kw in text:
                matched_sectors.append(sector)
                break

    # 情感打分
    pos_count = 0
    neg_count = 0
    intensity_mult = 1.0

    for word in POSITIVE_WORDS:
        if word in text:
            pos_count += 1

    for word in NEGATIVE_WORDS:
        if word in text:
            neg_count += 1

    for word, mult in INTENSIFIERS.items():
        if word in text:
            intensity_mult = max(intensity_mult, mult)

    total = pos_count + neg_count
    if total == 0:
        return 0.0, 0.0, matched_sectors

    raw_score = (pos_count - neg_count) / (pos_count + neg_count)
    score = raw_score * intensity_mult
    score = max(-1.0, min(1.0, score))

    # 置信度: 匹配词越多置信度越高
    confidence = min(1.0, total / 5.0)

    return score, confidence, matched_sectors


def analyze_sentiment_batch(texts):
    """批量情感分析
    Returns: DataFrame with columns: text, score, confidence, sectors
    """
    results = []
    for text in texts:
        score, conf, sectors = analyze_sentiment_keyword(text)
        results.append({
            "text": text[:200],  # 截断
            "sentiment_score": score,
            "confidence": conf,
            "sectors": ",".join(set(sectors)) if sectors else "",
        })
    return pd.DataFrame(results)


# ================================================================
#  新闻数据获取 (akshare)
# ================================================================

def fetch_financial_news_akshare(date_str=None):
    """通过akshare获取财经新闻
    Args:
        date_str: 'YYYY-MM-DD' 或 None (当日)
    Returns: list of dicts with title, content, time
    """
    try:
        import akshare as ak
        if date_str is None:
            date_str = datetime.now().strftime("%Y-%m-%d")

        # 财联社电报 (即时快讯)
        try:
            df = ak.stock_info_global_cls()
            if df is not None and len(df) > 0:
                news_list = []
                for _, row in df.head(100).iterrows():
                    title = str(row.get("title", ""))
                    content = str(row.get("content", ""))
                    ctime = str(row.get("ctime", ""))
                    if title and len(title) > 5:
                        news_list.append({
                            "title": title,
                            "content": content if content != "nan" else title,
                            "time": ctime,
                            "source": "财联社",
                        })
                if news_list:
                    return news_list
        except Exception:
            pass

        # fallback: 新浪财经新闻
        try:
            df = ak.stock_info_global_futu()
            if df is not None and len(df) > 0:
                news_list = []
                for _, row in df.head(100).iterrows():
                    title = str(row.get("title", ""))
                    if title and len(title) > 5:
                        news_list.append({
                            "title": title,
                            "content": title,
                            "time": str(row.get("time", datetime.now().strftime("%H:%M"))),
                            "source": "富途",
                        })
                if news_list:
                    return news_list
        except Exception:
            pass

        return []
    except ImportError:
        return []


# ================================================================
#  NLP舆情因子计算
# ================================================================

def compute_sector_sentiment(news_list, window_days=3):
    """计算各板块的综合舆情因子
    Args:
        news_list: fetch_financial_news_akshare结果
        window_days: 时间窗口(天)
    Returns: dict[sector_name -> sentiment_factor]
        sentiment_factor: [-1, 1], >0=偏利好, <0=偏利空
    """
    if not news_list:
        return {}

    sector_scores = {}
    sector_counts = {}
    sector_confidences = {}

    for news in news_list:
        text = news.get("title", "") + " " + news.get("content", "")
        score, conf, sectors = analyze_sentiment_keyword(text)

        if conf < 0.2:  # 置信度过低跳过
            continue

        for sector in set(sectors):
            if sector not in sector_scores:
                sector_scores[sector] = []
                sector_confidences[sector] = []

            sector_scores[sector].append(score)
            sector_confidences[sector].append(conf)
            sector_counts[sector] = sector_counts.get(sector, 0) + 1

    # 加权平均
    sentiment_factors = {}
    for sector in sector_scores:
        scores = sector_scores[sector]
        confs = sector_confidences[sector]
        if scores:
            weighted = sum(s * c for s, c in zip(scores, confs))
            total_conf = sum(confs)
            avg_sentiment = weighted / total_conf if total_conf > 0 else 0
            # 叠加新闻数量热度
            heat = min(1.0, sector_counts[sector] / 10.0)
            sentiment_factors[sector] = float(avg_sentiment * (0.7 + 0.3 * heat))

    return sentiment_factors


def compute_etf_sentiment_factors(price_data, current_date, sector_sentiments,
                                    historical_sentiments=None):
    """将板块舆情映射到具体ETF
    Args:
        price_data: {code: DataFrame}
        current_date: 当前日期
        sector_sentiments: {sector_name: sentiment_score}
        historical_sentiments: list of {sector_name: sentiment_score} for
                                momentum/change computation
    Returns: dict[code -> dict[factor_name -> float]]
    """
    from config import ETF_UNIVERSE
    etf_sector_map = {}
    for etf in ETF_UNIVERSE:
        etf_sector_map[etf["code"]] = etf.get("sector", "")

    result = {}
    for code in price_data:
        sector = etf_sector_map.get(code, "")
        if not sector:
            continue

        factors = {}

        # 直接匹配
        if sector in sector_sentiments:
            factors["nlp_sentiment_direct"] = float(sector_sentiments[sector])

        # 模糊匹配 (板块名包含关系)
        best_match = 0.0
        match_count = 0
        for s_name, s_val in sector_sentiments.items():
            # 检查关键词重叠
            if sector in s_name or s_name in sector:
                best_match += s_val
                match_count += 1
        if match_count > 0:
            factors["nlp_sentiment_sector"] = float(best_match / match_count)

        # 整体市场情绪
        all_scores = list(sector_sentiments.values())
        if all_scores:
            factors["nlp_sentiment_market"] = float(np.mean(all_scores))
            factors["nlp_sentiment_dispersion"] = float(np.std(all_scores))  # 分歧度

            # 新闻强度: 板块关注度加权平均的绝对值
            n_sectors = len(all_scores)
            factors["nlp_news_intensity"] = float(np.mean(np.abs(all_scores)) * min(n_sectors / 10, 1.0))

            # 板块集中度: 情感值的Herfindahl指数
            abs_scores = [abs(s) for s in all_scores]
            sum_abs = sum(abs_scores)
            if sum_abs > 0:
                weights = [a / sum_abs for a in abs_scores]
                herfindahl = float(np.sum([w ** 2 for w in weights]))
                factors["nlp_sector_concentration"] = herfindahl
            else:
                factors["nlp_sector_concentration"] = 0.0

        # 多空比: 正面板块数/总板块数
        if all_scores:
            bullish = sum(1 for s in all_scores if s > 0.05)
            bearish = sum(1 for s in all_scores if s < -0.05)
            total = bullish + bearish
            if total > 0:
                factors["nlp_bull_bear_ratio"] = float((bullish - bearish) / total)
            else:
                factors["nlp_bull_bear_ratio"] = 0.0

        # 情感动量: 对比历史数据
        if historical_sentiments and len(historical_sentiments) >= 1:
            prev = historical_sentiments[-1]
            if sector in sector_sentiments and sector in prev:
                factors["nlp_sentiment_momentum"] = float(
                    sector_sentiments[sector] - prev[sector]
                )
            # 情感变化方向: 市场均值变化
            prev_market = np.mean(list(prev.values())) if prev else 0
            factors["nlp_sentiment_change"] = float(
                np.mean(all_scores) - prev_market
            )

        if factors:
            result[code] = factors

    return result


# ================================================================
#  NLPFactorLibrary — 集成到因子系统
# ================================================================

class NLPFactorLibrary:
    """NLP舆情因子库 — 对标幻方另类数据20%
    支持三种引擎: keyword(本地), deepseek(DeepSeek API), openai(GPT-4o)
    """

    def __init__(self, use_llm=None, llm_api_key=None, llm_model=None, config=None):
        """
        Args:
            use_llm: True/False 覆盖配置 (None=使用config中的设置)
            llm_api_key: 手动传入API key (None=从环境变量读取)
            llm_model: 手动指定模型 (None=使用config默认值)
            config: NLP_CONFIG 字典 (None=从config.py读取)
        """
        # 加载配置
        if config is None:
            config = _get_llm_config()
        self.config = config

        # 确定引擎模式
        if use_llm is not None:
            self.use_llm = use_llm
        else:
            self.use_llm = config.get("engine", "keyword") != "keyword"

        self.llm_api_key = llm_api_key or _get_api_key(config.get("engine", "deepseek"))
        self.llm_model = llm_model or config.get("deepseek_model", "deepseek-chat")

        # 缓存
        self._news_cache = {}  # {date_str: news_list}
        self._sentiment_cache = {}  # {date_str: sector_sentiments}
        self._sentiment_history = []  # 历史情感数据 (按时间排序)
        self._llm_analyses = []  # 记录LLM分析结果用于debug

        if self.use_llm and not self.llm_api_key:
            print("[NLP] 警告: LLM模式已启用但未设置API密钥, 将使用关键词引擎")
            self.use_llm = False

        engine_label = f"LLM({self.llm_model})" if self.use_llm else "关键词引擎"
        print(f"[NLP] 初始化完成, 引擎: {engine_label}")

    def get_factor_names(self):
        return [
            "nlp_sentiment_direct",
            "nlp_sentiment_sector",
            "nlp_sentiment_market",
            "nlp_sentiment_dispersion",
            "nlp_news_intensity",
            "nlp_sentiment_momentum",
            "nlp_sentiment_change",
            "nlp_sector_concentration",
            "nlp_bull_bear_ratio",
        ]

    def get_factor_count(self):
        return len(self.get_factor_names())

    @property
    def engine_mode(self):
        """返回当前引擎模式"""
        return "llm" if self.use_llm else "keyword"

    def update_news(self, date_str=None):
        """获取最新新闻并计算舆情 (根据配置选择LLM或关键词引擎)"""
        if date_str is None:
            date_str = datetime.now().strftime("%Y-%m-%d")

        if date_str in self._sentiment_cache:
            return self._sentiment_cache[date_str]

        news_list = fetch_financial_news_akshare(date_str)
        if not news_list:
            return {}

        self._news_cache[date_str] = news_list

        if self.use_llm and self.llm_api_key:
            # LLM模式: 逐条分析, 聚合板块得分
            sentiments = self._compute_sentiment_via_llm(news_list)
        else:
            # 关键词模式
            sentiments = compute_sector_sentiment(news_list)

        self._sentiment_cache[date_str] = sentiments
        return sentiments

    def _compute_sentiment_via_llm(self, news_list):
        """使用LLM逐条分析新闻, 汇总为板块情感得分"""
        max_news = self.config.get("max_news_per_request", 50)
        news_to_analyze = news_list[:max_news]

        print(f"  [NLP·LLM] 正在分析 {len(news_to_analyze)} 条新闻...")
        sector_scores = {}
        sector_counts = {}
        self._llm_analyses = []

        for i, news in enumerate(news_to_analyze):
            text = news.get("title", "") + " " + news.get("content", "")
            if len(text) < 10:
                continue

            try:
                llm_score, sectors, summary, conf = analyze_sentiment_llm(
                    text,
                    api_key=self.llm_api_key,
                    model=self.llm_model,
                    config=self.config,
                )

                if conf < 0.3:
                    continue  # 跳过低置信度

                self._llm_analyses.append({
                    "title": news.get("title", "")[:80],
                    "score": llm_score,
                    "confidence": conf,
                    "sectors": sectors,
                    "summary": summary,
                })

                for sector in set(sectors):
                    sector_scores[sector] = sector_scores.get(sector, 0.0) + llm_score * conf
                    sector_counts[sector] = sector_counts.get(sector, 0) + conf

                # 进度条
                if (i + 1) % 10 == 0:
                    print(f"    [{i+1}/{len(news_to_analyze)}] ...")

            except Exception:
                continue  # 单条失败不影响整体

        # 加权平均
        sentiments = {}
        for sector in sector_scores:
            total_weight = sector_counts.get(sector, 1.0)
            avg_score = sector_scores[sector] / total_weight if total_weight > 0 else 0
            heat = min(1.0, sector_counts.get(sector, 0) / 10.0)
            sentiments[sector] = float(np.clip(avg_score * (0.7 + 0.3 * heat), -1, 1))

        print(f"    LLM分析完成: {len(sentiments)} 个板块有信号, "
              f"共分析 {len(self._llm_analyses)} 条有效新闻")
        return sentiments

    def compute_all(self, price_data, current_date, benchmark_code=None):
        """计算所有ETF的NLP舆情因子"""
        date_str = str(current_date.date()) if hasattr(current_date, 'date') else str(current_date)
        sentiments = self.update_news(date_str)
        if not sentiments:
            return {}

        # 记录情感历史 (用于动量和变化因子)
        self._sentiment_history.append(dict(sentiments))
        if len(self._sentiment_history) > 10:
            self._sentiment_history = self._sentiment_history[-10:]

        hist = self._sentiment_history[:-1] if len(self._sentiment_history) > 1 else None

        return compute_etf_sentiment_factors(
            price_data, current_date, sentiments, hist
        )

    def get_sector_sentiment_report(self, date_str=None):
        """获取板块舆情报告"""
        sentiments = self.update_news(date_str)
        if not sentiments:
            return "无舆情数据"

        engine_label = f"LLM({self.llm_model})" if self.use_llm else "关键词引擎"
        sorted_sectors = sorted(sentiments.items(), key=lambda x: x[1], reverse=True)
        lines = [f"板块舆情报告 (引擎: {engine_label})"]
        lines.append("排名 (正=利好, 负=利空):")
        for sector, score in sorted_sectors:
            bar = "█" * int(abs(score) * 20)
            direction = "▲" if score > 0 else ("▼" if score < 0 else "─")
            lines.append(f"  {direction} {sector:12s}: {score:+.3f} {bar}")
        return "\n".join(lines)

    def get_llm_raw_analyses(self):
        """获取LLM原始分析记录 (用于debug)"""
        return self._llm_analyses


def analyze_sentiment_llm(text, api_key=None, model="deepseek-chat", config=None):
    """使用LLM进行情感分析 (更准确但需要API)
    Args:
        text: 新闻文本
        api_key: API密钥 (若不提供则从环境变量读取)
        model: deepseek-chat 或 gpt-4o
        config: NLP_CONFIG 字典 (可选)
    Returns: (sentiment_score, sectors, summary, confidence)
    """
    # 解析配置
    if config is None:
        config = _get_llm_config()

    if not api_key:
        engine = config.get("engine", "deepseek")
        api_key = _get_api_key(engine)

    if not api_key:
        # 无API key, 退回关键词引擎
        score, conf, sectors = analyze_sentiment_keyword(text)
        return score, sectors, f"[关键词fallback] score={score:.2f}", conf

    timeout = config.get("request_timeout", 30)
    retry_times = config.get("retry_times", 2)
    retry_delay = config.get("retry_delay", 1)

    # 判断使用哪个API
    if model == "deepseek-chat" or model.startswith("deepseek"):
        engine_type = "deepseek"
    else:
        engine_type = "openai"

    # 二次确保 : 若 model 没带引擎信息，看 config.engine
    if engine_type == "deepseek":
        url = "https://api.deepseek.com/v1/chat/completions"
        model_name = config.get("deepseek_model", "deepseek-chat")
    else:
        url = "https://api.openai.com/v1/chat/completions"
        model_name = config.get("openai_model", "gpt-4o")

    # 截断过长文本
    max_chars = 1200
    truncated = text[:max_chars]

    prompt = f"""你是一位专业的A股量化分析师。请分析以下财经新闻，判断其对A股市场的影响。

新闻内容:
\"\"\"
{truncated}
\"\"\"

请严格返回以下JSON格式(不要包含markdown代码块标记):
{{
    "sentiment_score": 0.8,
    "confidence": 0.9,
    "affected_sectors": ["半导体", "人工智能"],
    "bullish_factors": ["政策支持", "资金流入"],
    "bearish_factors": ["估值偏高"],
    "summary": "该新闻整体利好半导体和人工智能板块, 政策支持力度加大..."
}}

注意:
- sentiment_score: -1.0(极度利空)到+1.0(极度利好), 0表示中性
- confidence: 0.0到1.0, 表示判断的确定程度
- affected_sectors: 从以下板块中选择: 半导体,人工智能,新能源,新能源汽车,机器人,军工,医药医疗,消费,金融银行,传媒游戏,有色资源,基建电力,云计算大数据,通信
- summary: 一句话总结新闻的核心影响"""

    for attempt in range(retry_times + 1):
        try:
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            data = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 400,
            }

            req = urllib.request.Request(
                url,
                data=json.dumps(data).encode("utf-8"),
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                content = result["choices"][0]["message"]["content"]

            # 清理可能的markdown代码块标记
            content_clean = content.strip()
            if content_clean.startswith("```"):
                # 移除 ```json 和 ``` 包装
                lines = content_clean.split("\n")
                lines = [l for l in lines if not l.startswith("```")]
                content_clean = "\n".join(lines)

            parsed = json.loads(content_clean)
            return (
                float(parsed.get("sentiment_score", 0)),
                parsed.get("affected_sectors", []),
                parsed.get("summary", ""),
                float(parsed.get("confidence", 0.5)),
            )

        except (json.JSONDecodeError, KeyError) as e:
            # JSON解析失败, 尝试从文本中提取分数
            if attempt < retry_times:
                time.sleep(retry_delay)
                continue
            # 最后一次失败: 退回关键词引擎
            if config.get("use_llm_fallback", True):
                score, conf, sectors = analyze_sentiment_keyword(text)
                return score, sectors, f"[JSON解析失败,关键词fallback] score={score:.2f}", conf
            return 0.0, [], f"[解析失败] {str(e)[:50]}", 0.0

        except Exception as e:
            if attempt < retry_times:
                time.sleep(retry_delay)
                continue
            if config.get("use_llm_fallback", True):
                score, conf, sectors = analyze_sentiment_keyword(text)
                return score, sectors, f"[API失败,关键词fallback] score={score:.2f}", conf
            return 0.0, [], f"[API错误] {str(e)[:80]}", 0.0
