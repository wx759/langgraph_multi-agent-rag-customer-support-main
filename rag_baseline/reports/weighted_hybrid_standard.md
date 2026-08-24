# Weighted Hybrid Standard

- Method: `Dense+BM25+WeightedRRF`
- Collection: `synthetic_travel_policies_dense_v1`
- Embedding Model: `qwen3.7-text-embedding`
- Tokenizer: `jieba_search+exact_tokens+character_bigrams`
- Rrf K: `60`
- Dense Weight: `0.7`
- Bm25 Weight: `0.3`
- Candidate Chunks Per Channel: `40`
- Max Documents: `10`
- Evaluation file: `datasets/synthetic_travel/evaluation/retrieval_eval.jsonl`
- Evaluation examples: 180
- Answerable: 150
- Abstention/negative: 30

## Retrieval metrics (answerable queries)

| Metric | Score |
|---|---:|
| Recall@1 | 0.8933 |
| Recall@2 | 0.9467 |
| Recall@3 | 0.9800 |
| Recall@5 | 1.0000 |
| Recall@10 | 1.0000 |
| MRR | 0.9472 |
| NDCG@10 | 0.9594 |
| Hit@1 | 0.9133 |
| Hit@2 | 0.9533 |
| Hit@5 | 1.0000 |

## Latency

- Mean: 398.21 ms
- P50: 377.63 ms
- P95: 473.73 ms

## Top-1 score distribution

- Answerable mean: 0.0163
- Negative mean: 0.0160

> Scores from Dense, BM25 and RRF use different scales and must not be compared directly.
