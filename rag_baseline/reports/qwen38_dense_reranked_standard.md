# Qwen38 Dense Reranked Standard

- Method: `Dense+ListwiseLLMReranker`
- Reranker Model: `qwen3.8-max`
- Candidate Documents: `10`
- Source Predictions: `rag_baseline/reports/dense_standard_predictions.jsonl`
- Model Calls: `180`
- Cache Hits: `0`
- Latency Scope: `model_inference`
- Evaluation file: `rag_baseline/reports/dense_standard_predictions.jsonl`
- Evaluation examples: 180
- Answerable: 150
- Abstention/negative: 30

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.9533 |
| Recall@2 | 0.9933 |
| Recall@3 | 1.0000 |
| Recall@5 | 1.0000 |
| Recall@10 | 1.0000 |
| MRR | 0.9867 |
| NDCG@10 | 0.9891 |
| Hit@1 | 0.9733 |
| Hit@2 | 1.0000 |
| Hit@5 | 1.0000 |

## Latency

- Mean: 1414.37 ms
- P50: 1280.26 ms
- P95: 2283.07 ms

## Top-1 score distribution

- Answerable mean: 0.7052
- Negative mean: 0.4278

> Scores from Dense, BM25 and RRF use different scales and must not be compared directly.
