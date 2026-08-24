# Reranked Challenge

- Method: `WeightedHybrid+ListwiseLLMReranker`
- Reranker Model: `qwen3.7-plus`
- Candidate Documents: `10`
- Source Predictions: `rag_baseline/reports/weighted_hybrid_challenge_predictions.jsonl`
- Model Calls: `0`
- Cache Hits: `60`
- Latency Scope: `cache_lookup`
- Evaluation file: `rag_baseline/reports/weighted_hybrid_challenge_predictions.jsonl`
- Evaluation examples: 60
- Answerable: 48
- Abstention/negative: 12

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.8229 |
| Recall@2 | 0.9479 |
| Recall@3 | 0.9688 |
| Recall@5 | 0.9792 |
| Recall@10 | 0.9792 |
| MRR | 0.9688 |
| NDCG@10 | 0.9685 |
| Hit@1 | 0.9583 |
| Hit@2 | 0.9792 |
| Hit@5 | 0.9792 |

## Latency

- Mean: 0.01 ms
- P50: 0.01 ms
- P95: 0.02 ms

## Top-1 score distribution

- Answerable mean: 0.0163
- Negative mean: 0.0163

> Scores from Dense, BM25 and RRF use different scales and must not be compared directly.
