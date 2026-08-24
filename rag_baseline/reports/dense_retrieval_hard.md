# Dense Retrieval Hard

- Collection: `synthetic_travel_policies_dense_v1`
- Embedding model: `qwen3.7-text-embedding`
- Evaluation file: `datasets/synthetic_travel/evaluation/retrieval_hard.jsonl`
- Evaluation examples: 60
- Answerable: 50
- Abstention/negative: 10

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.6500 |
| Recall@2 | 0.8600 |
| Recall@3 | 0.8900 |
| Recall@5 | 0.9800 |
| Recall@10 | 0.9800 |
| MRR | 0.9007 |
| NDCG@10 | 0.8994 |
| Hit@1 | 0.8400 |
| Hit@2 | 0.9200 |
| Hit@5 | 1.0000 |

## Latency

- Mean: 416.08 ms
- P50: 383.98 ms
- P95: 502.89 ms

## Top-1 score distribution

- Answerable mean: 0.6946
- Negative mean: 0.6401

> Negative score distribution is descriptive only. A rejection threshold must be calibrated on a separate development split.
