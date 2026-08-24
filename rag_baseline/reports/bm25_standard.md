# Bm25 Standard

- Method: `BM25Okapi`
- Tokenizer: `jieba_search+exact_tokens+character_bigrams`
- Chunks: `58`
- Candidate Chunks: `40`
- Max Documents: `10`
- Evaluation file: `datasets/synthetic_travel/evaluation/retrieval_eval.jsonl`
- Evaluation examples: 180
- Answerable: 150
- Abstention/negative: 30

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.8167 |
| Recall@2 | 0.8900 |
| Recall@3 | 0.9100 |
| Recall@5 | 0.9500 |
| Recall@10 | 0.9833 |
| MRR | 0.8871 |
| NDCG@10 | 0.9070 |
| Hit@1 | 0.8333 |
| Hit@2 | 0.9000 |
| Hit@5 | 0.9600 |

## Latency

- Mean: 0.20 ms
- P50: 0.20 ms
- P95: 0.28 ms

## Top-1 score distribution

- Answerable mean: 34.1047
- Negative mean: 17.3517

> Scores from Dense, BM25 and RRF use different scales and must not be compared directly.
