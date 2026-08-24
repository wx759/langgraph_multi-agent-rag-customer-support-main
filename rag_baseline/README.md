# Dense Retrieval Baseline

该模块为合成旅行政策语料提供可复现的 Dense Retrieval 基线。

## 配置

- 集合：`synthetic_travel_policies_dense_v1`
- Embedding：由 `.env` 的 `EMBEDDING_MODEL` 配置
- Chunk：300 字符，20 字符重叠，并保留 Markdown 章节标题
- 初始召回：40 个 chunk
- 文档级去重：保留前 10 个不同 `document_id`
- 指标：Recall@1/2/3/5/10、Hit@K、MRR、NDCG@10、检索延迟

## 建立索引

只会重建上述独立集合，不会修改现有航班、酒店、租车及活动集合。

```bash
conda activate RagSystem
python -m rag_baseline.index_dense --recreate
```

## 运行评测

标准集：

```bash
python -m rag_baseline.evaluate_dense \
  --evaluation-file datasets/synthetic_travel/evaluation/retrieval_eval.jsonl \
  --report-name dense_standard
```

包含相似政策、版本冲突和 Hard Negative 的挑战集：

```bash
python -m rag_baseline.evaluate_dense \
  --evaluation-file datasets/synthetic_travel/evaluation/retrieval_challenge.jsonl \
  --report-name dense_challenge
```

弱显式关键词、跨文档和适用范围冲突的召回困难集：

```bash
python -m rag_baseline.evaluate_dense \
  --evaluation-file datasets/synthetic_travel/evaluation/retrieval_hard.jsonl \
  --report-name dense_retrieval_hard
```

结果写入 `rag_baseline/reports/`，文件名前缀由 `--report-name` 决定：

- `<report_name>.json`：结构化汇总指标。
- `<report_name>.md`：便于阅读的实验报告。
- `<report_name>_predictions.jsonl`：每道题的文档排名、分数和延迟。

负样本的 Top-1 分数目前只用于观察分布。正式的拒答阈值必须使用独立开发集校准，不能直接在完整评测集上选取。

## BM25 与 Hybrid Retrieval

BM25 与 Dense 共用 `chunk_documents()` 生成的同一批 chunk，不另行切分。中文检索使用 Jieba 搜索模式、字符二元组、数字/百分比和航班代码前缀 token。

```bash
python -m rag_baseline.evaluate_bm25 \
  --evaluation-file datasets/synthetic_travel/evaluation/retrieval_hard.jsonl \
  --report-name bm25_retrieval_hard
```

Hybrid 分别获取 Dense Top-40 chunk 和 BM25 Top-40 chunk，在 chunk 级使用 `k=60` 的 Weighted RRF 融合，默认 Dense 权重为 `0.7`、BM25 权重为 `0.3`，最后按 `document_id` 去重：

```bash
python -m rag_baseline.evaluate_hybrid \
  --evaluation-file datasets/synthetic_travel/evaluation/retrieval_hard.jsonl \
  --report-name weighted_hybrid_retrieval_hard \
  --dense-weight 0.7 \
  --bm25-weight 0.3
```

三种方法的原始分数不在同一个尺度上，不能直接比较 Dense cosine score、BM25 score 与 RRF score。方法对比应使用 Recall@K、MRR、NDCG 和延迟。

## Listwise Reranker

Reranker 读取已经保存的 Weighted Hybrid Top-10 预测，一次性让对话模型根据适用范围、版本、渠道和例外条件重排全部候选。结果按问题和候选列表缓存，重复运行不会再次调用模型：

```bash
python -m rag_baseline.evaluate_reranker \
  --input-predictions rag_baseline/reports/weighted_hybrid_challenge_predictions.jsonl \
  --report-name reranked_challenge \
  --reranker-model qwen3.8-max
```

Reranker 只改变候选顺序，无法找回 Top-10 之外的文档。因此需要同时观察候选 Recall@10 和重排后的 Recall@1、MRR、NDCG。

纯 Dense + Reranker 消融实验可直接读取 Dense 预测：

```bash
python -m rag_baseline.evaluate_reranker \
  --input-predictions rag_baseline/reports/dense_challenge_predictions.jsonl \
  --report-name dense_reranked_challenge
```

缓存采用模型、问题和候选列表共同生成的键。若调用因额度或网络中断，重新执行相同命令会复用已完成样本并从剩余样本继续。不要用候选集合不同的 Hybrid 排序结果代替 Dense 消融结果。

当前统一使用 `qwen3.8-max` 的消融结果表明，Dense+Reranker 在 Challenge 上优于 Hybrid+Reranker，在 Retrieval Hard 上二者持平，而 Hybrid 只在 Standard 上略高。因此默认推荐链路为：

```text
Dense Top-10 -> qwen3.8-max Listwise Reranker -> Top-2
```

BM25 和 Weighted RRF 保留用于离线消融，不接入默认在线链路。完整结果见 `reports/retrieval_methods_comparison.md`。
