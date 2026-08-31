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

在线链路通过 `RAG_DENSE_SCORE_THRESHOLD` 过滤低分候选，默认值为 `0.45`。阈值用于候选过滤，不能代替后续的条件级证据判断；生产阈值仍应使用独立开发集校准。

## Listwise Reranker

Reranker 读取已经保存的 Dense Top-10 预测，一次性让对话模型根据适用范围、版本、渠道和例外条件重排全部候选。结果按问题和候选列表缓存，重复运行不会再次调用模型：

```bash
python -m rag_baseline.evaluate_reranker \
  --input-predictions rag_baseline/reports/dense_challenge_predictions.jsonl \
  --report-name dense_reranked_challenge \
  --reranker-model qwen3.8-max
```

Reranker 只改变候选顺序，无法找回 Top-10 之外的文档。因此需要同时观察候选 Recall@10 和重排后的 Recall@1、MRR、NDCG。

缓存采用模型、问题和候选列表共同生成的键。若调用因额度或网络中断，重新执行相同命令会复用已完成样本并从剩余样本继续。

当前统一使用 `qwen3.8-max` 的消融结果表明，Dense+Reranker 在 Challenge 上优于 Hybrid+Reranker，在 Retrieval Hard 上二者持平，而 Hybrid 只在 Standard 上略高。因此默认推荐链路为：

```text
Dense Top-10 -> qwen3.8-max Listwise Reranker -> Top-2
```

历史检索实验报告保留在 `reports/` 中用于对照。在线 Adaptive RAG 对 simple Query 使用
Dense，对 complex Query 使用本地 BM25 与 Dense 的 Weighted RRF 融合，并在融合后执行 Rerank。
