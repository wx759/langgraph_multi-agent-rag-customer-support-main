# Hybrid Retrieval Hard

- Method: `Dense+BM25+RRF`
- Collection: `synthetic_travel_policies_dense_v1`
- Embedding Model: `qwen3.7-text-embedding`
- Tokenizer: `jieba_search+exact_tokens+character_bigrams`
- Rrf K: `60`
- Candidate Chunks Per Channel: `40`
- Max Documents: `10`
- Evaluation file: `datasets/synthetic_travel/evaluation/retrieval_hard.jsonl`
- Evaluation examples: 60
- Answerable: 50
- Abstention/negative: 10

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.7300 |
| Recall@2 | 0.8900 |
| Recall@3 | 0.9400 |
| Recall@5 | 0.9700 |
| Recall@10 | 0.9900 |
| MRR | 0.9550 |
| NDCG@10 | 0.9404 |
| Hit@1 | 0.9200 |
| Hit@2 | 0.9800 |
| Hit@5 | 1.0000 |

## Latency

- Mean: 411.53 ms
- P50: 365.22 ms
- P95: 583.98 ms

## Top-1 score distribution

- Answerable mean: 0.0326
- Negative mean: 0.0327

> Scores from Dense, BM25 and RRF use different scales and must not be compared directly.
