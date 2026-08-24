# Dense Retrieval Baseline

- Collection: `synthetic_travel_policies_dense_v1`
- Embedding model: `qwen3.7-text-embedding`
- Evaluation examples: 180
- Answerable: 150
- Abstention/negative: 30

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.9067 |
| Recall@2 | 0.9833 |
| Recall@3 | 1.0000 |
| Recall@5 | 1.0000 |
| Recall@10 | 1.0000 |
| MRR | 0.9611 |
| NDCG@10 | 0.9707 |
| Hit@1 | 0.9267 |
| Hit@2 | 0.9867 |
| Hit@5 | 1.0000 |

## Latency

- Mean: 830.52 ms
- P50: 801.81 ms
- P95: 1541.90 ms

## Top-1 score distribution

- Answerable mean: 0.7062
- Negative mean: 0.4401

> Negative score distribution is descriptive only. A rejection threshold must be calibrated on a separate development split.
