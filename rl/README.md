# Phase 6: PPO强化学习 + NLP舆情因子

## 已实现

### NLP舆情因子 (`factors/nlp_sentiment.py`)
- 本地关键词情感引擎 (无需API, 即时可用)
- 行业板块关键词映射 (13个板块, 100+关键词)
- 财经新闻获取 (akshare财联社/富途)
- 板块→ETF舆情映射
- 情感强度修饰词识别
- LLM API支持 (DeepSeek/GPT-4o, 可选配置)
- `NLPFactorLibrary` 已集成到因子系统

### PPO强化学习 (`rl/`)
- `rl/env.py`: Gym环境, 包装BacktestEngine
  - 状态空间7维: 波动率分位, 趋势强度, 持仓收益, 回撤, IC代理, 市场宽度, 调仓比例
  - 动作空间4维: lookback_days, top_k, rebalance_days, min_momentum
  - 奖励函数: Sharpe - 0.5*MaxDD (鼓励高Sharpe低回撤)
- `rl/train.py`: PPO训练脚本
  - 自动保存最佳参数到 `rl/best_params.json`
  - 原始 vs 优化参数对比
  - 支持 `--eval` 模式加载已有模型评估

## 使用方法

### NLP舆情因子
```python
from factors.nlp_sentiment import NLPFactorLibrary

# 获取最新舆情
nlp = NLPFactorLibrary()
sentiments = nlp.update_news()
print(nlp.get_sector_sentiment_report())

# 计算ETF级因子
factors = nlp.compute_all(price_data, current_date)
```

### PPO训练
```bash
python rl/train.py                          # 训练20k步 (默认)
python rl/train.py --timesteps 50000        # 更多训练步数
python rl/train.py --eval --model rl/models/ppo_momentum_xxx  # 仅评估
```

## 依赖 (已安装)
- torch>=2.0
- stable-baselines3>=2.0
- gymnasium>=1.0

## 未来方向
- 多策略联合训练 (同时优化5个策略参数)
- 市场状态自动识别 + 策略自动切换
- 在线学习 (实盘增量更新参数)
- GPU加速训练 (推荐A100云租赁)
