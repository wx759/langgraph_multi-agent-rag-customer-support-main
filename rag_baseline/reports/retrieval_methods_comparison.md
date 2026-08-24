# Dense、BM25 与 Hybrid RRF 对比

所有方法使用同一批 48 篇文档和 58 个 chunk。Hybrid 使用 Dense Top-40 与 BM25 Top-40，在 chunk 级通过 RRF (`k=60`) 融合；Weighted RRF 的 Dense/BM25 权重为 `0.7/0.3`。

## Standard

| Method | Recall@1 | Recall@2 | Recall@5 | MRR | NDCG@10 |
|---|---:|---:|---:|---:|---:|
| Dense | 0.8733 | 0.9567 | 0.9933 | 0.9374 | 0.9527 |
| BM25 | 0.8167 | 0.8900 | 0.9500 | 0.8871 | 0.9070 |
| Hybrid RRF | 0.8667 | 0.9533 | 0.9833 | 0.9327 | 0.9479 |
| Weighted RRF | **0.8933** | 0.9467 | **1.0000** | **0.9472** | **0.9594** |

## Challenge

| Method | Recall@1 | Recall@2 | Recall@5 | MRR | NDCG@10 |
|---|---:|---:|---:|---:|---:|
| Dense | 0.6667 | 0.9583 | 0.9896 | 0.8958 | 0.9188 |
| BM25 | 0.6875 | 0.8229 | 0.8958 | 0.8653 | 0.8626 |
| Hybrid RRF | 0.6875 | 0.8854 | 0.9271 | 0.8821 | 0.8979 |
| Weighted RRF | **0.6875** | 0.8958 | 0.9583 | 0.8854 | 0.9032 |

## Retrieval Hard

| Method | Recall@1 | Recall@2 | Recall@5 | MRR | NDCG@10 |
|---|---:|---:|---:|---:|---:|
| Dense | 0.6500 | 0.8600 | 0.9800 | 0.9007 | 0.8994 |
| BM25 | 0.6300 | 0.8000 | 0.9300 | 0.8835 | 0.8735 |
| Hybrid RRF | **0.7300** | **0.8900** | 0.9700 | **0.9550** | **0.9404** |
| Weighted RRF | 0.7100 | **0.9100** | **0.9800** | 0.9450 | 0.9339 |

## 结论

- BM25 单独使用整体弱于 Dense，但查询延迟约为 `0.2–0.3 ms`，且能提供词面精确匹配信号。
- Hybrid 在 Retrieval Hard 上将 Recall@1 从 0.6500 提升到 0.7300、Recall@2 从 0.8600 提升到 0.8900，说明词法信号可以补充弱显式关键词和多条件问题。
- Hybrid 的 Retrieval Hard Recall@5 从 0.9800 轻微降至 0.9700；在 Challenge 上 Recall@2 也低于 Dense。等权 RRF 会抬高词面相似但适用范围错误的政策，因此不是所有数据集都能获益。
- `0.7/0.3` Weighted RRF 在 Standard 上优于 Dense，并将 Retrieval Hard Recall@2 提升至 0.9100，同时恢复 Recall@5 到 0.9800；它比等权 RRF 更均衡。
- Challenge 上 Weighted RRF 的 Recall@1 略高于 Dense，但 Recall@2/5 仍低于 Dense，表明版本和适用范围冲突应交给 Reranker 处理。
- 当前权重是预设实验值，不应描述成“最优权重”。若要调参，必须另建 development split，最终测试集只报告一次。

## Listwise LLM Reranker

Reranker 使用 `qwen3.7-plus` 对 Weighted RRF 的 Top-10 候选进行一次 listwise 重排，不改变候选集合。

| Dataset | Weighted Recall@1 | Reranked Recall@1 | Weighted Recall@2 | Reranked Recall@2 | Reranked MRR |
|---|---:|---:|---:|---:|---:|
| Standard | 0.8933 | **0.9667** | 0.9467 | **0.9967** | 0.9933 |
| Challenge | 0.6875 | **0.8229** | 0.8958 | **0.9479** | 0.9688 |
| Retrieval Hard | 0.7100 | **0.8100** | 0.9100 | **0.9600** | 1.0000 |

首次无缓存评测的平均重排延迟约为：Standard `1862.56 ms`、Challenge `1889.77 ms`、Retrieval Hard `2215.24 ms`。命中本地缓存时约为 `0.01 ms`，二者不能混为模型推理延迟。

Reranker 显著改善了版本和适用范围冲突，但无法找回候选 Top-10 之外的证据。因此 Retrieval Hard 的 Recall@10 仍受候选召回上限 `0.9800` 限制。

## qwen3.8-max 最终消融

为避免模型差异，以下两条链路全部使用 `qwen3.8-max` 从头重排 Top-10：

| Dataset | Pipeline | Recall@1 | Recall@2 | Recall@5 | Recall@10 | MRR | Mean rerank latency |
|---|---|---:|---:|---:|---:|---:|---:|
| Standard | Dense + Reranker | 0.9533 | 0.9933 | 1.0000 | 1.0000 | 0.9867 | 1414.37 ms |
| Standard | Hybrid + Reranker | **0.9600** | **0.9967** | 1.0000 | 1.0000 | **0.9900** | 1610.01 ms |
| Challenge | Dense + Reranker | **0.8229** | **0.9688** | **1.0000** | **1.0000** | **0.9792** | 1397.04 ms |
| Challenge | Hybrid + Reranker | 0.8021 | 0.9583 | 0.9792 | 0.9792 | 0.9583 | 1437.73 ms |
| Retrieval Hard | Dense + Reranker | 0.8100 | 0.9800 | 0.9800 | 0.9800 | 1.0000 | 1397.22 ms |
| Retrieval Hard | Hybrid + Reranker | 0.8100 | 0.9800 | 0.9800 | 0.9800 | 1.0000 | 1383.90 ms |

Hybrid 只在较容易的 Standard 上获得轻微提升，在 Challenge 上因 BM25 挤掉候选而退化，在 Retrieval Hard 上与 Dense 完全相同。综合准确率、稳定性、延迟和维护成本，最终默认链路采用 `Dense Top-10 -> qwen3.8-max Listwise Reranker -> Top-2`；BM25/Weighted RRF 保留为消融实验，不进入默认链路。
