# Dense Challenge

- Collection: `synthetic_travel_policies_dense_v1`
- Embedding model: `qwen3.7-text-embedding`
- Evaluation file: `datasets/synthetic_travel/evaluation/retrieval_challenge.jsonl`
- Evaluation examples: 60
- Answerable: 48
- Abstention/negative: 12

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.6667 |
| Recall@2 | 0.9583 |
| Recall@3 | 0.9688 |
| Recall@5 | 0.9896 |
| Recall@10 | 1.0000 |
| MRR | 0.8958 |
| NDCG@10 | 0.9188 |
| Hit@1 | 0.7917 |
| Hit@2 | 1.0000 |
| Hit@5 | 1.0000 |

## Latency

- Mean: 415.16 ms
- P50: 364.66 ms
- P95: 598.65 ms

## Top-1 score distribution

- Answerable mean: 0.7363
- Negative mean: 0.6184

> Negative score distribution is descriptive only. A rejection threshold must be calibrated on a separate development split.
