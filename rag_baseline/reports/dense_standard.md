# Dense Standard

- Collection: `synthetic_travel_policies_dense_v1`
- Embedding model: `qwen3.7-text-embedding`
- Evaluation file: `datasets/synthetic_travel/evaluation/retrieval_eval.jsonl`
- Evaluation examples: 180
- Answerable: 150
- Abstention/negative: 30

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.8733 |
| Recall@2 | 0.9567 |
| Recall@3 | 0.9800 |
| Recall@5 | 0.9933 |
| Recall@10 | 1.0000 |
| MRR | 0.9374 |
| NDCG@10 | 0.9527 |
| Hit@1 | 0.8933 |
| Hit@2 | 0.9600 |
| Hit@5 | 0.9933 |

## Latency

- Mean: 396.21 ms
- P50: 374.36 ms
- P95: 475.63 ms

## Top-1 score distribution

- Answerable mean: 0.7091
- Negative mean: 0.4479

> Negative score distribution is descriptive only. A rejection threshold must be calibrated on a separate development split.
