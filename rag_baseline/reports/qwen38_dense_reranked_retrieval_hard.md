# Qwen38 Dense Reranked Retrieval Hard

- Method: `Dense+ListwiseLLMReranker`
- Reranker Model: `qwen3.8-max`
- Candidate Documents: `10`
- Source Predictions: `rag_baseline/reports/dense_retrieval_hard_predictions.jsonl`
- Model Calls: `60`
- Cache Hits: `0`
- Latency Scope: `model_inference`
- Evaluation file: `rag_baseline/reports/dense_retrieval_hard_predictions.jsonl`
- Evaluation examples: 60
- Answerable: 50
- Abstention/negative: 10

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.8100 |
| Recall@2 | 0.9800 |
| Recall@3 | 0.9800 |
| Recall@5 | 0.9800 |
| Recall@10 | 0.9800 |
| MRR | 1.0000 |
| NDCG@10 | 0.9845 |
| Hit@1 | 1.0000 |
| Hit@2 | 1.0000 |
| Hit@5 | 1.0000 |

## Latency

- Mean: 1397.22 ms
- P50: 1200.99 ms
- P95: 2629.12 ms

## Top-1 score distribution

- Answerable mean: 0.6867
- Negative mean: 0.6386

> Scores from Dense, BM25 and RRF use different scales and must not be compared directly.
