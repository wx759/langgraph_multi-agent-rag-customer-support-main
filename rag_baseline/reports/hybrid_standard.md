# Hybrid Standard

- Method: `Dense+BM25+RRF`
- Collection: `synthetic_travel_policies_dense_v1`
- Embedding Model: `qwen3.7-text-embedding`
- Tokenizer: `jieba_search+exact_tokens+character_bigrams`
- Rrf K: `60`
- Candidate Chunks Per Channel: `40`
- Max Documents: `10`
- Evaluation file: `datasets/synthetic_travel/evaluation/retrieval_eval.jsonl`
- Evaluation examples: 180
- Answerable: 150
- Abstention/negative: 30

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.8667 |
| Recall@2 | 0.9533 |
| Recall@3 | 0.9700 |
| Recall@5 | 0.9833 |
| Recall@10 | 1.0000 |
| MRR | 0.9327 |
| NDCG@10 | 0.9479 |
| Hit@1 | 0.8867 |
| Hit@2 | 0.9600 |
| Hit@5 | 0.9867 |

## Latency

- Mean: 395.12 ms
- P50: 364.64 ms
- P95: 514.52 ms

## Top-1 score distribution

- Answerable mean: 0.0327
- Negative mean: 0.0320

> Scores from Dense, BM25 and RRF use different scales and must not be compared directly.
