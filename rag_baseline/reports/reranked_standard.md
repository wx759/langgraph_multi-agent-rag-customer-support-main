# Reranked Standard

- Method: `WeightedHybrid+ListwiseLLMReranker`
- Reranker Model: `qwen3.7-plus`
- Candidate Documents: `10`
- Source Predictions: `rag_baseline/reports/weighted_hybrid_standard_predictions.jsonl`
- Model Calls: `0`
- Cache Hits: `180`
- Latency Scope: `cache_lookup`
- Evaluation file: `rag_baseline/reports/weighted_hybrid_standard_predictions.jsonl`
- Evaluation examples: 180
- Answerable: 150
- Abstention/negative: 30

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.9667 |
| Recall@2 | 0.9967 |
| Recall@3 | 1.0000 |
| Recall@5 | 1.0000 |
| Recall@10 | 1.0000 |
| MRR | 0.9933 |
| NDCG@10 | 0.9945 |
| Hit@1 | 0.9867 |
| Hit@2 | 1.0000 |
| Hit@5 | 1.0000 |

## Latency

- Mean: 0.01 ms
- P50: 0.01 ms
- P95: 0.01 ms

## Top-1 score distribution

- Answerable mean: 0.0163
- Negative mean: 0.0160

> Scores from Dense, BM25 and RRF use different scales and must not be compared directly.
