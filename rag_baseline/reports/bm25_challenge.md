# Bm25 Challenge

- Method: `BM25Okapi`
- Tokenizer: `jieba_search+exact_tokens+character_bigrams`
- Chunks: `58`
- Candidate Chunks: `40`
- Max Documents: `10`
- Evaluation file: `datasets/synthetic_travel/evaluation/retrieval_challenge.jsonl`
- Evaluation examples: 60
- Answerable: 48
- Abstention/negative: 12

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.6875 |
| Recall@2 | 0.8229 |
| Recall@3 | 0.8646 |
| Recall@5 | 0.8958 |
| Recall@10 | 0.9271 |
| MRR | 0.8653 |
| NDCG@10 | 0.8626 |
| Hit@1 | 0.8125 |
| Hit@2 | 0.8958 |
| Hit@5 | 0.9375 |

## Latency

- Mean: 0.24 ms
- P50: 0.24 ms
- P95: 0.34 ms

## Top-1 score distribution

- Answerable mean: 40.7494
- Negative mean: 32.2669

> Scores from Dense, BM25 and RRF use different scales and must not be compared directly.
