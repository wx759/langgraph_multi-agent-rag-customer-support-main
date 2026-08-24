# Synthetic Travel Support Dataset

这是一套用于 RAG 开发与离线评测的合成旅行客服数据，不代表任何真实航空公司、酒店或租车公司的正式政策。

## 内容

- `documents/`：48 篇带稳定文档 ID 和版本信息的 Markdown 政策文档。
- `evaluation/retrieval_eval.jsonl`：180 条标准检索样本。
- `evaluation/retrieval_challenge.jsonl`：60 条近似政策、版本冲突与 Hard Negative 样本。
- `evaluation/retrieval_hard.jsonl`：60 条弱显式关键词、多条件、跨文档与强负样本，用于评估真实召回难度。
- `validate_dataset.py`：检查文档 ID、评测标签和样本分布。

## 评测样本字段

- `id`：稳定样本 ID。
- `question`：用户问题。
- `relevant_doc_ids`：检索时应命中的文档。
- `expected_facts`：回答至少应包含的事实。
- `category`：业务分类。
- `difficulty`：`exact`、`paraphrase`、`multi_constraint`、`negative`、`hard`、`retrieval_hard` 或 `hard_negative`。
- `should_abstain`：知识库无法回答时为 `true`。

## 使用原则

先使用当前 Dense Top-K 检索运行一次，保存 Recall@K、MRR 和延迟作为 baseline；之后再与 Hybrid Search、RRF、Reranker 等方案对比。不要把这套数据描述成真实生产数据。

基线索引与评测程序见项目根目录的 `rag_baseline/`。
