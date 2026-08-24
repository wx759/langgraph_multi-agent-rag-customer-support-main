# Qwen38 Hybrid Reranked Standard

- Method: `WeightedHybrid+ListwiseLLMReranker`
- Reranker Model: `qwen3.8-max`
- Candidate Documents: `10`
- Source Predictions: `rag_baseline/reports/weighted_hybrid_standard_predictions.jsonl`
- Model Calls: `180`
- Cache Hits: `0`
- Latency Scope: `model_inference`
- Evaluation file: `rag_baseline/reports/weighted_hybrid_standard_predictions.jsonl`
- Evaluation examples: 180
- Answerable: 150
- Abstention/negative: 30

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.9600 |
| Recall@2 | 0.9967 |
| Recall@3 | 1.0000 |
| Recall@5 | 1.0000 |
| Recall@10 | 1.0000 |
| MRR | 0.9900 |
| NDCG@10 | 0.9921 |
| Hit@1 | 0.9800 |
| Hit@2 | 1.0000 |
| Hit@5 | 1.0000 |

## Latency

- Mean: 1610.01 ms
- P50: 1274.86 ms
- P95: 2311.85 ms

## Top-1 score distribution

- Answerable mean: 0.0163
- Negative mean: 0.0158

> Scores from Dense, BM25 and RRF use different scales and must not be compared directly.
