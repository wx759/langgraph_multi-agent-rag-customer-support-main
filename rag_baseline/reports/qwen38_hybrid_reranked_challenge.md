# Qwen38 Hybrid Reranked Challenge

- Method: `WeightedHybrid+ListwiseLLMReranker`
- Reranker Model: `qwen3.8-max`
- Candidate Documents: `10`
- Source Predictions: `rag_baseline/reports/weighted_hybrid_challenge_predictions.jsonl`
- Model Calls: `60`
- Cache Hits: `0`
- Latency Scope: `model_inference`
- Evaluation file: `rag_baseline/reports/weighted_hybrid_challenge_predictions.jsonl`
- Evaluation examples: 60
- Answerable: 48
- Abstention/negative: 12

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.8021 |
| Recall@2 | 0.9583 |
| Recall@3 | 0.9688 |
| Recall@5 | 0.9792 |
| Recall@10 | 0.9792 |
| MRR | 0.9583 |
| NDCG@10 | 0.9625 |
| Hit@1 | 0.9375 |
| Hit@2 | 0.9792 |
| Hit@5 | 0.9792 |

## Latency

- Mean: 1437.73 ms
- P50: 1254.45 ms
- P95: 2607.20 ms

## Top-1 score distribution

- Answerable mean: 0.0163
- Negative mean: 0.0163

> Scores from Dense, BM25 and RRF use different scales and must not be compared directly.
