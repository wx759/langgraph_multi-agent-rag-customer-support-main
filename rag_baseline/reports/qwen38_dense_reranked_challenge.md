# Qwen38 Dense Reranked Challenge

- Method: `Dense+ListwiseLLMReranker`
- Reranker Model: `qwen3.8-max`
- Candidate Documents: `10`
- Source Predictions: `rag_baseline/reports/dense_challenge_predictions.jsonl`
- Model Calls: `59`
- Cache Hits: `1`
- Latency Scope: `model_inference`
- Evaluation file: `rag_baseline/reports/dense_challenge_predictions.jsonl`
- Evaluation examples: 60
- Answerable: 48
- Abstention/negative: 12

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.8229 |
| Recall@2 | 0.9688 |
| Recall@3 | 0.9896 |
| Recall@5 | 1.0000 |
| Recall@10 | 1.0000 |
| MRR | 0.9792 |
| NDCG@10 | 0.9817 |
| Hit@1 | 0.9583 |
| Hit@2 | 1.0000 |
| Hit@5 | 1.0000 |

## Latency

- Mean: 1397.04 ms
- P50: 1271.16 ms
- P95: 2219.30 ms

## Top-1 score distribution

- Answerable mean: 0.7198
- Negative mean: 0.6126

> Scores from Dense, BM25 and RRF use different scales and must not be compared directly.
