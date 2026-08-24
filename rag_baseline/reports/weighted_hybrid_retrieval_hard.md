# Weighted Hybrid Retrieval Hard

- Method: `Dense+BM25+WeightedRRF`
- Collection: `synthetic_travel_policies_dense_v1`
- Embedding Model: `qwen3.7-text-embedding`
- Tokenizer: `jieba_search+exact_tokens+character_bigrams`
- Rrf K: `60`
- Dense Weight: `0.7`
- Bm25 Weight: `0.3`
- Candidate Chunks Per Channel: `40`
- Max Documents: `10`
- Evaluation file: `datasets/synthetic_travel/evaluation/retrieval_hard.jsonl`
- Evaluation examples: 60
- Answerable: 50
- Abstention/negative: 10

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.7100 |
| Recall@2 | 0.9100 |
| Recall@3 | 0.9400 |
| Recall@5 | 0.9800 |
| Recall@10 | 0.9800 |
| MRR | 0.9450 |
| NDCG@10 | 0.9339 |
| Hit@1 | 0.9000 |
| Hit@2 | 0.9800 |
| Hit@5 | 1.0000 |

## Latency

- Mean: 413.04 ms
- P50: 373.43 ms
- P95: 456.66 ms

## Top-1 score distribution

- Answerable mean: 0.0163
- Negative mean: 0.0164

> Scores from Dense, BM25 and RRF use different scales and must not be compared directly.
