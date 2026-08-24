# Bm25 Retrieval Hard

- Method: `BM25Okapi`
- Tokenizer: `jieba_search+exact_tokens+character_bigrams`
- Chunks: `58`
- Candidate Chunks: `40`
- Max Documents: `10`
- Evaluation file: `datasets/synthetic_travel/evaluation/retrieval_hard.jsonl`
- Evaluation examples: 60
- Answerable: 50
- Abstention/negative: 10

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.6300 |
| Recall@2 | 0.8000 |
| Recall@3 | 0.8700 |
| Recall@5 | 0.9300 |
| Recall@10 | 0.9800 |
| MRR | 0.8835 |
| NDCG@10 | 0.8735 |
| Hit@1 | 0.8000 |
| Hit@2 | 0.9400 |
| Hit@5 | 0.9800 |

## Latency

- Mean: 0.30 ms
- P50: 0.29 ms
- P95: 0.40 ms

## Top-1 score distribution

- Answerable mean: 33.9369
- Negative mean: 43.8067

> Scores from Dense, BM25 and RRF use different scales and must not be compared directly.
