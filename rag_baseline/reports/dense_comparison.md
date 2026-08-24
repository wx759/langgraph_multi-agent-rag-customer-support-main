# Dense Retrieval 三组基线对比

三套评测使用同一个 `synthetic_travel_policies_dense_v1` 索引（48 篇文档、58 个 chunk）和相同检索参数。

| Metric | Standard | Challenge | Retrieval Hard |
|---|---:|---:|---:|
| Examples | 180 | 60 | 60 |
| Answerable | 150 | 48 | 50 |
| Recall@1 | 0.8733 | 0.6667 | 0.6500 |
| Recall@2 | 0.9567 | 0.9583 | 0.8600 |
| Recall@3 | 0.9800 | 0.9688 | 0.8900 |
| Recall@5 | 0.9933 | 0.9896 | 0.9800 |
| Recall@10 | 1.0000 | 1.0000 | 0.9800 |
| MRR | 0.9374 | 0.8958 | 0.9007 |
| NDCG@10 | 0.9527 | 0.9188 | 0.8994 |
| Hit@1 | 0.8933 | 0.7917 | 0.8400 |
| Hit@2 | 0.9600 | 1.0000 | 0.9200 |
| Hit@5 | 0.9933 | 1.0000 | 1.0000 |

## 数据集定位

- Standard：常规事实查询、改写、多条件题和基础负样本。
- Challenge：相似政策、现行/归档版本以及适用范围冲突，重点测试第一名排序。
- Retrieval Hard：弱显式关键词、跨文档标签和更强干扰项，重点测试候选召回能力。

## 主要发现

- Retrieval Hard 的 Recall@2 降至 0.8600，说明它比 Challenge 更适合衡量召回优化，而不只是精排优化。
- Retrieval Hard 的 Hit@5 为 1.0000、Recall@5 为 0.9800：每道题至少命中一个相关文档，但部分跨文档问题没有召回全部证据。
- 典型漏召回包括“金卡 + 当日候补”中的会员政策，以及“天气预警 + 活动安全”中的安全政策。
- Retrieval Hard 中可回答问题与负样本 Top-1 均分分别为 0.6946 和 0.6401，分布更加接近，简单相似度阈值难以可靠拒答。

## 后续实验路线

1. `Dense Top-10 -> Reranker -> Top-2`：重点提升 Challenge Recall@1 和 NDCG。
2. Dense + BM25/Sparse + RRF：重点提升 Retrieval Hard Recall@2/5。
3. Query Expansion 或查询拆解：重点处理多条件、跨文档问题。
4. 单独划分拒答开发集，用 AUROC、AUPRC、FPR@95TPR 等指标评估 Hard Negative，而不是在测试集上直接选择阈值。
