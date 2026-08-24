# Weighted Hybrid Challenge

- Method: `Dense+BM25+WeightedRRF`
- Collection: `synthetic_travel_policies_dense_v1`
- Embedding Model: `qwen3.7-text-embedding`
- Tokenizer: `jieba_search+exact_tokens+character_bigrams`
- Rrf K: `60`
- Dense Weight: `0.7`
- Bm25 Weight: `0.3`
- Candidate Chunks Per Channel: `40`
- Max Documents: `10`
- Evaluation file: `datasets/synthetic_travel/evaluation/retrieval_challenge.jsonl`
- Evaluation examples: 60
- Answerable: 48
- Abstention/negative: 12

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.6875 |
| Recall@2 | 0.8958 |
| Recall@3 | 0.9062 |
| Recall@5 | 0.9583 |
| Recall@10 | 0.9792 |
| MRR | 0.8854 |
| NDCG@10 | 0.9032 |
| Hit@1 | 0.8125 |
| Hit@2 | 0.9375 |
| Hit@5 | 0.9792 |

## Latency

- Mean: 400.92 ms
- P50: 367.05 ms
- P95: 470.45 ms

## Top-1 score distribution

- Answerable mean: 0.0164
- Negative mean: 0.0164

> Scores from Dense, BM25 and RRF use different scales and must not be compared directly.
