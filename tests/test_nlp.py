"""
test_nlp.py — NLP舆情因子单元测试
覆盖: 关键词情感分析、强度修饰词、板块匹配、LLM回退
"""
import pytest
from factors.nlp_sentiment import (
    analyze_sentiment_keyword,
    analyze_sentiment_batch,
    analyze_sentiment_llm,
    compute_sector_sentiment,
    compute_etf_sentiment_factors,
    NLPFactorLibrary,
)


class TestKeywordSentiment:

    def test_positive_sentiment(self):
        """正面新闻 -> 正分数"""
        score, conf, sectors = analyze_sentiment_keyword(
            "半导体行业迎来重大利好，芯片需求持续增长，政策扶持力度加大"
        )
        assert score > 0.5
        assert conf > 0
        assert "半导体" in sectors

    def test_negative_sentiment(self):
        """负面新闻 -> 负分数"""
        score, conf, sectors = analyze_sentiment_keyword(
            "新能源板块遭遇大幅回调，光伏企业亏损扩大，市场恐慌情绪蔓延"
        )
        assert score < -0.5
        assert conf > 0
        assert "新能源" in sectors or "新能源车" in sectors

    def test_neutral_sentiment(self):
        """无情感词 -> 零分 (注意: '萎缩' 在负面词表中, 所以可能非零)"""
        # 使用真正中性的文本
        score, conf, sectors = analyze_sentiment_keyword(
            "今日A股三大指数收盘报收"
        )
        assert conf == 0.0
        assert score == 0.0

    def test_empty_text(self):
        """空文本 -> 零分"""
        score, conf, sectors = analyze_sentiment_keyword("")
        assert score == 0.0
        assert conf == 0.0
        assert sectors == []

    def test_short_text(self):
        """短文本(<10字) -> 零分"""
        score, conf, sectors = analyze_sentiment_keyword("涨了")
        assert score == 0.0

    def test_intensifier_multiplies_sentiment(self):
        """强度修饰词放大情感"""
        # 无修饰词
        score1, _, _ = analyze_sentiment_keyword("芯片板块大涨")
        # 有修饰词
        score2, _, _ = analyze_sentiment_keyword("芯片板块大幅暴涨")
        # 大幅应放大情感
        assert abs(score2) >= abs(score1)

    def test_multiple_sectors_detected(self):
        """多板块新闻 -> 返回多个板块"""
        _, _, sectors = analyze_sentiment_keyword(
            "人工智能和半导体板块齐涨，新能源车也表现强势"
        )
        assert len(sectors) >= 2
        assert "人工智能" in sectors
        assert "半导体" in sectors


class TestBatchAnalysis:

    def test_batch_returns_dataframe(self):
        texts = [
            "半导体大涨突破新高",
            "新能源暴跌恐慌",
            "机器人产业化加速",
        ]
        df = analyze_sentiment_batch(texts)
        assert len(df) == 3
        assert "sentiment_score" in df.columns
        assert "confidence" in df.columns
        assert "sectors" in df.columns

    def test_batch_empty(self):
        df = analyze_sentiment_batch([])
        assert len(df) == 0


class TestSectorSentiment:

    def test_compute_sector_sentiment(self):
        news_list = [
            {"title": "半导体重大利好", "content": "芯片需求爆涨"},
            {"title": "新能源利空", "content": "光伏板块大跌"},
        ]
        sentiments = compute_sector_sentiment(news_list)
        assert isinstance(sentiments, dict)
        # 半导体应该偏向利好
        if "半导体" in sentiments:
            assert sentiments["半导体"] > 0

    def test_compute_sector_sentiment_empty(self):
        sentiments = compute_sector_sentiment([])
        assert sentiments == {}


class TestLLMFallback:

    def test_llm_falls_back_to_keyword_when_no_api_key(self):
        """无API key时LLM应回退到关键词引擎"""
        score, sectors, summary, conf = analyze_sentiment_llm(
            "半导体板块迎来重大利好突破",
            api_key="",  # 空key
            model="deepseek-chat",
        )
        assert score == 1.0  # 关键词引擎的结果
        assert "半导体" in sectors
        assert "关键词fallback" in summary

    def test_llm_fallback_preserves_confidence(self):
        """LLM fallback应保留置信度"""
        _, _, _, conf = analyze_sentiment_llm(
            "半导体重大利好突破",
            api_key="",
        )
        assert conf >= 0


class TestNLPFactorLibrary:

    def test_keyword_engine_initialization(self):
        lib = NLPFactorLibrary(use_llm=False)
        assert lib.engine_mode == "keyword"
        assert lib.use_llm is False

    def test_llm_engine_without_key_falls_back(self):
        lib = NLPFactorLibrary(use_llm=True, llm_api_key="")
        assert lib.engine_mode == "keyword"

    def test_get_factor_names(self):
        lib = NLPFactorLibrary()
        names = lib.get_factor_names()
        assert len(names) == 9  # 4 original + 5 new NLP factors
        assert "nlp_sentiment_direct" in names
        assert "nlp_sentiment_market" in names
        assert "nlp_news_intensity" in names
        assert "nlp_sentiment_momentum" in names

    def test_get_sector_sentiment_report_no_data(self, monkeypatch):
        """无新闻数据时返回提示信息 (mock网络调用)"""
        lib = NLPFactorLibrary(use_llm=False)
        # Mock fetch_financial_news_akshare 返回空列表
        monkeypatch.setattr(
            "factors.nlp_sentiment.fetch_financial_news_akshare",
            lambda date_str=None: []
        )
        report = lib.get_sector_sentiment_report(date_str="2099-01-01")
        assert report == "无舆情数据"


class TestETFMapping:

    def test_compute_etf_sentiment_factors(self):
        """测试板块舆情到ETF的映射"""
        price_data = {
            "159995": None,  # 芯片ETF -> 半导体
            "515030": None,  # 新能源车ETF -> 新能源车
        }
        sector_sentiments = {
            "半导体": 0.8,
            "新能源车": -0.5,
        }
        from datetime import datetime
        result = compute_etf_sentiment_factors(
            price_data, datetime.now(), sector_sentiments
        )
        assert len(result) > 0
        # 159995应获得0.8的直接匹配
        if "159995" in result:
            assert result["159995"].get("nlp_sentiment_direct") == 0.8
