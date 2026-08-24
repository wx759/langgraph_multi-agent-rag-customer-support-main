# RAG 检索优化与评测实验报告

## 1. 文档目的

本文档记录本轮针对旅行客服项目中非结构化知识库所完成的数据建设、检索基线、混合检索、重排实验和最终技术决策。

本轮工作的核心目标不是单纯增加功能，而是建立一条可量化、可复现、可做消融实验的 RAG 优化链路：

```text
合成政策语料
    -> 统一切分与索引
    -> Standard / Challenge / Retrieval Hard 评测集
    -> Dense Baseline
    -> BM25 Baseline
    -> Weighted Hybrid RRF
    -> Listwise LLM Reranker
    -> 统一模型消融与最终架构选择
```

最终结论是：

```text
默认链路：Dense Top-10 -> qwen3.8-max Listwise Reranker -> Top-2
```

BM25 和 Weighted RRF 保留为离线消融实验，不进入默认在线链路。

---

## 2. 背景与问题

项目原本已经使用 Qdrant 和 Embedding 进行向量检索，但缺少以下能力：

1. 没有专门用于非结构化政策知识的可控数据集。
2. 没有稳定的文档 ID、标准答案标签和负样本。
3. 没有 Recall@K、MRR、NDCG、Hit@K 等离线检索指标。
4. 原始数据过少且主题边界明显，Dense Baseline 指标过高，无法有效区分优化方案。
5. 缺少 BM25、Hybrid Retrieval 和 Reranker 的完整消融实验。
6. 无法用数据回答“是否真的需要 BM25”以及“Reranker 是否有效”。

因此，本轮先建设数据和评测体系，再逐步增加检索方法，避免只凭主观感受判断 RAG 效果。

---

## 3. 数据集建设

### 3.1 数据定位

本轮新增的数据属于非结构化政策知识，与项目中航班、酒店、租车和活动等结构化业务集合分开。

- 结构化集合：用于查询具体航班、酒店、车辆和活动记录。
- 非结构化政策语料：用于回答退改、费用、资格、适用范围和例外条件等知识问题。

所有新增政策均为合成数据，不代表任何真实企业的正式政策。

### 3.2 当前规模

数据目录：

```text
datasets/synthetic_travel/
├── documents/
├── evaluation/
│   ├── retrieval_eval.jsonl
│   ├── retrieval_challenge.jsonl
│   └── retrieval_hard.jsonl
├── README.md
└── validate_dataset.py
```

最终规模：

| 内容 | 数量 |
|---|---:|
| 政策文档 | 48 |
| Standard 样本 | 180 |
| Challenge 样本 | 60 |
| Retrieval Hard 样本 | 60 |
| 评测样本总数 | 300 |
| 可回答样本 | 248 |
| 拒答/负样本 | 52 |

### 3.3 文档元数据

每篇 Markdown 文档使用 YAML Front Matter 保存稳定元数据：

```yaml
---
document_id: policy-car-young-driver-v1
title: 租车年轻驾驶人资格与费用
category: car_policy
version: "1.0"
effective_date: "2026-01-01"
synthetic: true
---
```

其中 `document_id` 是索引、预测和评测标签之间的稳定关联键，不能使用可能变化的文件名或标题代替。

### 3.4 新增的混淆主题

为了避免数据过于简单，本轮增加了大量语义接近但适用条件不同的政策，包括：

- 国内航班、国际航班、支线航班和代码共享航班。
- 现行改签政策与 2025 年归档政策。
- 现金票、里程兑换票和现金加积分产品。
- 普通改签与当日候补。
- 普通酒店订单、预付特价、长住订单和团体订单。
- 酒店第三方渠道、度假附加费和现场押金。
- 普通租车、企业租车、年轻驾驶人和附加驾驶人。
- 异地还车、跨境驾驶、燃油车和电动车归还。
- 普通活动取消、天气取消、安全政策和私人团规则。

这些文档刻意共享“改签、取消、退款、附加费”等高频词，用来测试检索系统能否识别版本、范围、渠道、地区、票种和例外条件。

---

## 4. 三套评测集的定位

### 4.1 Standard Set

文件：`datasets/synthetic_travel/evaluation/retrieval_eval.jsonl`

共 180 条，用于评估常规检索能力，覆盖：

- 精确事实查询。
- 同义改写。
- 多条件问题。
- 基础负样本和领域外问题。

Standard 的作用是跟踪系统是否出现明显回归，但由于查询和政策主题边界相对清晰，不适合单独用来证明高级检索方法的价值。

### 4.2 Challenge Set

文件：`datasets/synthetic_travel/evaluation/retrieval_challenge.jsonl`

共 60 条，其中 48 条可回答、12 条 Hard Negative，重点测试：

- 现行版与归档版冲突。
- 国内与国际政策冲突。
- 通用规则与代码共享、企业协议等例外规则冲突。
- 词面非常相似但适用范围不同的政策。

Challenge 主要用于评估 Top-1 排序质量，尤其适合验证 Reranker。

### 4.3 Retrieval Hard Set

文件：`datasets/synthetic_travel/evaluation/retrieval_hard.jsonl`

共 60 条，其中 50 条可回答、10 条 Hard Negative，并包含 19 条多文档问题，重点测试：

- 问题不直接出现文档标题关键词。
- 多条件和隐式产品识别。
- 一道题需要同时召回两份政策。
- 强相关但知识库没有明确答案的负样本。

例如“金卡会员当天想坐更早一班”同时需要候补政策和会员政策；“橙色天气预警导致活动取消”可能同时需要天气政策和安全政策。

Retrieval Hard 主要用于评估候选召回能力，以及系统能否找全跨文档证据。

### 4.4 评测样本格式

```json
{
  "id": "hard-recall-young-004",
  "question": "主驾驶30岁，新增的第二个人只有23岁，还要另外收年龄费吗？",
  "relevant_doc_ids": [
    "policy-car-young-driver-v1",
    "policy-car-additional-driver-v1"
  ],
  "expected_facts": ["需要", "附加驾驶人单独支付"],
  "category": "cross_document",
  "difficulty": "retrieval_hard",
  "should_abstain": false
}
```

当前检索评测使用 `relevant_doc_ids` 计算排名指标；`expected_facts` 为后续答案生成质量评测预留。

---

## 5. 数据校验

校验脚本：`datasets/synthetic_travel/validate_dataset.py`

脚本会检查：

1. 每篇文档是否具有 `document_id`。
2. 文档 ID 是否重复。
3. JSONL 是否可以正常解析。
4. 样本 ID 是否重复。
5. `relevant_doc_ids` 是否都能对应真实文档。
6. `should_abstain` 是否与空相关文档列表一致。
7. 类别和难度分布。

运行方式：

```bash
conda activate RagSystem
python datasets/synthetic_travel/validate_dataset.py
```

当前校验结果：

```text
documents=48
examples=300
answerable=248
abstain=52
dataset_valid=true
```

---

## 6. 文档切分策略

切分实现：`rag_baseline/corpus.py`

Dense 和 BM25 共用完全相同的 chunk，避免因为两套切分规则不同而影响消融实验公平性。

当前参数：

```python
CHUNK_SIZE = 300
CHUNK_OVERLAP = 20
```

切分分为两层：

1. 优先根据 Markdown 标题划分章节。
2. 章节超过 300 字符时，依次按段落、换行、句号、分号、逗号、空格和字符递归切分。

切分后结果：

| 项目 | 数量 |
|---|---:|
| 原始文档 | 48 |
| Chunk | 58 |

每个 chunk 保留：

- `document_id`
- `title`
- `category`
- `version`
- `source_path`
- `section_title`
- `chunk_index`
- `content`

Embedding 输入由文档标题、章节标题和正文组成：

```text
文档标题：...
章节标题：...

正文内容...
```

---

## 7. Dense Retrieval Baseline

实现目录：`rag_baseline/`

核心文件：

- `config.py`：索引和评测参数。
- `corpus.py`：文档解析与切分。
- `clients.py`：Embedding 与 Qdrant 客户端。
- `index_dense.py`：Dense 索引构建。
- `evaluate_dense.py`：Dense 评测。
- `metrics.py`：Recall、Hit、MRR、NDCG 和统计函数。

索引配置：

| 配置 | 值 |
|---|---|
| Qdrant collection | `synthetic_travel_policies_dense_v1` |
| Embedding model | `qwen3.7-text-embedding` |
| Dimensions | 1024 |
| Candidate chunks | 40 |
| 最终文档数 | 10 |
| Chunk size/overlap | 300/20 |

索引为独立集合，不会修改项目原有航班、酒店、租车和活动集合。

建立索引：

```bash
python -m rag_baseline.index_dense --recreate
```

评测时先查询 chunk，然后按 `document_id` 去重，最终计算文档级指标。

Dense 基线结果：

| Dataset | Recall@1 | Recall@2 | Recall@5 | Recall@10 | MRR | NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| Standard | 0.8733 | 0.9567 | 0.9933 | 1.0000 | 0.9374 | 0.9527 |
| Challenge | 0.6667 | 0.9583 | 0.9896 | 1.0000 | 0.8958 | 0.9188 |
| Retrieval Hard | 0.6500 | 0.8600 | 0.9800 | 0.9800 | 0.9007 | 0.8994 |

观察：

- Standard 较高，说明常规问题基本可以被 Dense 正确处理。
- Challenge Recall@1 明显下降，但 Recall@2 很高，说明正确政策通常已经进入候选，只是第一名容易被近似政策占据。
- Retrieval Hard Recall@2 降到 0.8600，开始体现真实的候选召回问题。

---

## 8. BM25 Baseline

实现文件：

- `rag_baseline/bm25.py`
- `rag_baseline/evaluate_bm25.py`

BM25 使用 `rank-bm25` 的 `BM25Okapi`，中文 token 由以下信号组合：

- Jieba 搜索模式分词。
- 中文字符二元组。
- 英文字母和数字。
- 百分比、金额相关数字。
- 航班代码前缀，例如 `YR8123` 会补充 `yr8`、`yr81` 等 token。

BM25 不需要单独切分文档，而是直接复用 Dense 的 58 个 chunk，在内存中建立索引。

BM25 结果：

| Dataset | Recall@1 | Recall@2 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|---:|
| Standard | 0.8167 | 0.8900 | 0.9500 | 0.9833 | 0.8871 |
| Challenge | 0.6875 | 0.8229 | 0.8958 | 0.9271 | 0.8653 |
| Retrieval Hard | 0.6300 | 0.8000 | 0.9300 | 0.9800 | 0.8835 |

BM25 单独使用整体弱于 Dense，但本地查询延迟约为 0.2–0.3 ms，并能够提供代码、数字和关键词精确匹配信号。

Hard Negative 上 BM25 Top-1 分数可能很高，因为 BM25 只判断词面匹配，并不理解“知识库是否真正回答了这个问题”。因此 BM25 原始分数不能直接用于拒答。

---

## 9. Hybrid Retrieval 与 Weighted RRF

实现文件：`rag_baseline/evaluate_hybrid.py`

融合流程：

```text
问题
  ├── Dense Top-40 chunks
  └── BM25 Top-40 chunks
              ↓
       chunk-level RRF
              ↓
      document_id 去重
              ↓
       Top-10 documents
```

普通 RRF：

```text
score(d) = Σ 1 / (k + rank(d))
```

本轮进一步实现 Weighted RRF：

```text
score(d) = 0.7 / (60 + dense_rank)
         + 0.3 / (60 + bm25_rank)
```

固定参数：

```text
Dense weight = 0.7
BM25 weight  = 0.3
RRF k        = 60
```

Weighted RRF 结果：

| Dataset | Recall@1 | Recall@2 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|---:|
| Standard | 0.8933 | 0.9467 | 1.0000 | 1.0000 | 0.9472 |
| Challenge | 0.6875 | 0.8958 | 0.9583 | 0.9792 | 0.8854 |
| Retrieval Hard | 0.7100 | 0.9100 | 0.9800 | 0.9800 | 0.9450 |

Weighted RRF 在 Retrieval Hard 上改善了 Top-1 和 Top-2，但在 Challenge 上降低了 Recall@10：

```text
Challenge Dense Recall@10   = 1.0000
Challenge Hybrid Recall@10  = 0.9792
```

这说明 BM25 会把词面相似但适用范围不正确的文档抬高，并可能把真正相关的政策挤出候选列表。

---

## 10. Listwise LLM Reranker

实现文件：

- `rag_baseline/reranker.py`
- `rag_baseline/evaluate_reranker.py`

Reranker 输入一个问题和 Top-10 候选文档，一次性输出完整候选排序。提示词要求模型重点判断：

- 政策适用范围。
- 生效时间和归档版本。
- 国内、国际、支线和代码共享等地区/航班范围。
- 现金票、奖励票、企业协议等产品类型。
- 第三方渠道和现场支付等渠道条件。
- 通用政策和例外政策之间的优先级。
- 多文档问题需要的全部证据。

结构化输出使用候选 ID 列表，并执行以下防御：

1. 忽略模型返回的未知 ID。
2. 去除重复 ID。
3. 自动补回模型遗漏的候选。
4. 保证最终排序中每个候选恰好出现一次。

### 10.1 缓存

缓存键由以下内容生成：

- Reranker 模型名。
- 用户问题。
- 候选文档 ID 和 chunk index。
- Prompt 版本。

因此：

- 同模型、同问题、同候选可直接复用。
- Dense 与 Hybrid 候选不同，不能错误复用。
- `qwen3.7-plus` 与 `qwen3.8-max` 不会共享缓存。
- 中途遇到网络或额度问题时，重新执行命令可以从剩余样本继续。

缓存文件：`rag_baseline/reports/rerank_cache.jsonl`

### 10.2 为什么最终统一改用 qwen3.8-max

早期实验使用过 `qwen3.7-plus`，但 Dense+Reranker 消融在中途遇到免费额度限制。为了避免用不同模型的结果做不公平比较，最终按照统一实验口径：

- Dense + Reranker 全部使用 `qwen3.8-max`。
- Weighted Hybrid + Reranker 全部使用 `qwen3.8-max`。
- 三套数据集全部重新运行。
- 报告名统一带 `qwen38`，不覆盖旧模型结果。

---

## 11. qwen3.8-max 最终统一消融结果

### 11.1 完整指标

| Dataset | Pipeline | Recall@1 | Recall@2 | Recall@5 | Recall@10 | MRR | NDCG@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| Standard | Dense + Reranker | 0.9533 | 0.9933 | 1.0000 | 1.0000 | 0.9867 | 0.9891 |
| Standard | Hybrid + Reranker | **0.9600** | **0.9967** | 1.0000 | 1.0000 | **0.9900** | **0.9921** |
| Challenge | Dense + Reranker | **0.8229** | **0.9688** | **1.0000** | **1.0000** | **0.9792** | **0.9817** |
| Challenge | Hybrid + Reranker | 0.8021 | 0.9583 | 0.9792 | 0.9792 | 0.9583 | 0.9625 |
| Retrieval Hard | Dense + Reranker | 0.8100 | 0.9800 | 0.9800 | 0.9800 | 1.0000 | 0.9845 |
| Retrieval Hard | Hybrid + Reranker | 0.8100 | 0.9800 | 0.9800 | 0.9800 | 1.0000 | 0.9845 |

### 11.2 首次无缓存 Reranker 延迟

| Dataset | Pipeline | Mean | P50 | P95 |
|---|---|---:|---:|---:|
| Standard | Dense + Reranker | 1414.37 ms | 1280.26 ms | 2283.07 ms |
| Standard | Hybrid + Reranker | 1610.01 ms | 1274.86 ms | 2311.85 ms |
| Challenge | Dense + Reranker | 1397.04 ms | 1271.16 ms | 2219.30 ms |
| Challenge | Hybrid + Reranker | 1437.73 ms | 1254.45 ms | 2607.20 ms |
| Retrieval Hard | Dense + Reranker | 1397.22 ms | 1200.99 ms | 2629.12 ms |
| Retrieval Hard | Hybrid + Reranker | 1383.90 ms | 1222.93 ms | 2464.15 ms |

以上延迟是首次无缓存的模型调用时间。缓存命中时约为 0.01 ms，只能解释为本地缓存查询耗时，不能描述成模型推理延迟。

### 11.3 结果解释

#### Standard

Hybrid+Reranker 略高于 Dense+Reranker：

```text
Recall@1: 0.9600 vs 0.9533
```

差距只有 0.0067，且 Standard 本身较简单，不足以证明需要在默认链路中增加 BM25。

#### Challenge

Dense+Reranker 全面优于 Hybrid+Reranker：

```text
Recall@1:  0.8229 vs 0.8021
Recall@2:  0.9688 vs 0.9583
Recall@10: 1.0000 vs 0.9792
MRR:       0.9792 vs 0.9583
```

这是本轮最关键的发现。Challenge 专门包含版本冲突和适用范围冲突，BM25 的词面匹配会引入错误候选，而 Reranker 无法找回已经被挤出 Top-10 的文档。

#### Retrieval Hard

两条链路最终结果完全一致：

```text
Recall@1:  0.8100
Recall@2:  0.9800
Recall@10: 0.9800
MRR:       1.0000
```

这说明 BM25 在 Reranker 之前改善的部分前排顺序，最终被 Reranker 的语义和规则判断能力覆盖，并没有形成额外的端到端收益。

---

## 12. 最终技术决策

默认链路采用：

```text
用户问题
    ↓
Dense Retrieval（Qdrant）
    ↓
文档级去重，保留 Top-10
    ↓
qwen3.8-max Listwise Reranker
    ↓
Top-2 证据文档
    ↓
答案生成
```

不在默认链路中使用 BM25，理由如下：

1. BM25 没有稳定提高 Top-10 候选召回上限。
2. Challenge 中 BM25 将相关文档挤出 Top-10，导致最终指标下降。
3. Retrieval Hard 中加入 Reranker 后，Dense 和 Hybrid 结果完全一致。
4. Standard 上 0.0067 的 Recall@1 提升不足以覆盖额外索引、分词、融合和维护成本。
5. Dense+Reranker 架构更简单，线上故障面更小。
6. BM25 的前排排序收益与 Reranker 能力高度重叠。

BM25、普通 RRF 和 Weighted RRF 不删除，继续保留用于：

- 离线消融实验。
- 后续语料扩大后的重新验证。
- 专有名词、产品编号和法规条款高度密集场景。
- 简历和项目报告中展示数据驱动的架构决策过程。

---

## 13. 评测指标解释

### Recall@K

前 K 个结果中召回的相关文档占全部相关文档的比例。多文档问题只命中一份证据时，Recall 可能小于 1。

### Hit@K

前 K 个结果中只要出现至少一份相关文档，就记为命中。因此多文档问题中 Hit@K 可能为 1，但 Recall@K 小于 1。

### MRR

只关心第一份相关文档出现的位置。第一名命中得 1，第二名首次命中得 0.5。

### NDCG@10

同时考虑多个相关文档以及它们在前 10 名中的位置，适合衡量多文档证据排序。

### Top-1 Score Distribution

- Dense、BM25 和 RRF 的原始分数尺度不同，不能直接横向比较。
- Reranker 排序后的原始候选分数仍来自前一阶段，只能作为描述信息。
- 负样本拒答不能直接在完整测试集上选择一个相似度阈值。

---

## 14. 复现命令

### 14.1 环境与校验

```bash
conda activate RagSystem
python datasets/synthetic_travel/validate_dataset.py
```

### 14.2 重建 Dense 索引

```bash
python -m rag_baseline.index_dense --recreate
```

### 14.3 Dense Baseline

```bash
python -m rag_baseline.evaluate_dense \
  --evaluation-file datasets/synthetic_travel/evaluation/retrieval_hard.jsonl \
  --report-name dense_retrieval_hard
```

### 14.4 BM25 Baseline

```bash
python -m rag_baseline.evaluate_bm25 \
  --evaluation-file datasets/synthetic_travel/evaluation/retrieval_hard.jsonl \
  --report-name bm25_retrieval_hard
```

### 14.5 Weighted Hybrid

```bash
python -m rag_baseline.evaluate_hybrid \
  --evaluation-file datasets/synthetic_travel/evaluation/retrieval_hard.jsonl \
  --report-name weighted_hybrid_retrieval_hard \
  --dense-weight 0.7 \
  --bm25-weight 0.3
```

### 14.6 Dense + qwen3.8-max Reranker

```bash
python -m rag_baseline.evaluate_reranker \
  --input-predictions rag_baseline/reports/dense_retrieval_hard_predictions.jsonl \
  --report-name qwen38_dense_reranked_retrieval_hard \
  --reranker-model qwen3.8-max
```

### 14.7 Hybrid + qwen3.8-max Reranker

```bash
python -m rag_baseline.evaluate_reranker \
  --input-predictions rag_baseline/reports/weighted_hybrid_retrieval_hard_predictions.jsonl \
  --report-name qwen38_hybrid_reranked_retrieval_hard \
  --reranker-model qwen3.8-max
```

---

## 15. 主要代码与报告

### 数据与校验

- `datasets/synthetic_travel/documents/`
- `datasets/synthetic_travel/evaluation/retrieval_eval.jsonl`
- `datasets/synthetic_travel/evaluation/retrieval_challenge.jsonl`
- `datasets/synthetic_travel/evaluation/retrieval_hard.jsonl`
- `datasets/synthetic_travel/validate_dataset.py`

### 检索实现

- `rag_baseline/corpus.py`
- `rag_baseline/index_dense.py`
- `rag_baseline/evaluate_dense.py`
- `rag_baseline/bm25.py`
- `rag_baseline/evaluate_bm25.py`
- `rag_baseline/evaluate_hybrid.py`
- `rag_baseline/reranker.py`
- `rag_baseline/evaluate_reranker.py`
- `rag_baseline/evaluation.py`
- `rag_baseline/metrics.py`

### 汇总报告

- `rag_baseline/reports/dense_comparison.md`
- `rag_baseline/reports/retrieval_methods_comparison.md`
- `rag_baseline/reports/qwen38_dense_reranked_standard.md`
- `rag_baseline/reports/qwen38_dense_reranked_challenge.md`
- `rag_baseline/reports/qwen38_dense_reranked_retrieval_hard.md`
- `rag_baseline/reports/qwen38_hybrid_reranked_standard.md`
- `rag_baseline/reports/qwen38_hybrid_reranked_challenge.md`
- `rag_baseline/reports/qwen38_hybrid_reranked_retrieval_hard.md`

---

## 16. 当前局限

1. 数据是合成政策，不代表真实生产分布。
2. 当前只有 48 篇文档和 58 个 chunk，规模仍然较小。
3. 评测查询由人工构造，与真实用户查询日志存在差异。
4. 当前主要评估检索排序，还没有完整评估最终生成答案中的事实正确率、引用完整率和幻觉率。
5. Reranker 使用通用大模型，延迟约 1.4 秒，成本高于本地 Cross-Encoder。
6. Hard Negative 目前只观察分数分布，还没有独立开发集用于拒答阈值校准。
7. 当前 `0.7/0.3` 是预设权重，不应描述为通过测试集选出的最优权重。
8. Reranker 只能重排已有候选，无法找回 Top-10 之外的证据。

---

## 17. 后续建议

### 优先级一：接入默认问答链路

将已经验证的 Dense Top-10 + Reranker 接入实际客服问答流程，并让最终回答携带文档标题、版本和章节引用。

### 优先级二：答案级评测

利用现有 `expected_facts` 增加：

- Fact Recall。
- 引用正确率。
- Faithfulness / Groundedness。
- 拒答准确率。
- 版本与适用范围遵循率。

### 优先级三：拒答评测

把负样本拆成 development/test 两部分，在 development 上选择阈值，在 test 上报告：

- AUROC。
- AUPRC。
- FPR@95TPR。
- Answerable / Abstain Accuracy。

### 优先级四：Reranker 成本优化

比较以下方案：

- Top-10 与 Top-5 listwise rerank。
- 更小的 Qwen 模型。
- 本地 Cross-Encoder。
- 先用规则处理版本与范围，再调用模型。
- 对规范化问题和候选集合做长期缓存。

### 优先级五：真实数据迭代

后续接入脱敏客服日志后，应重点补充：

- 拼写错误和口语化问题。
- 多轮上下文省略。
- 政策更新时间和版本迁移。
- 真正的无答案问题。
- 跨语言查询。

---

## 18. 可用于简历的项目表述

可根据实际篇幅压缩为：

> 构建旅行客服 RAG 离线评测体系，设计 48 篇合成政策语料与 300 条 Standard/Challenge/Hard 查询，覆盖版本冲突、适用范围、多文档召回和 Hard Negative；实现 Dense、BM25、Weighted RRF 与 Listwise LLM Reranker 消融。统一使用 qwen3.8-max 后，Dense+Reranker 在 Challenge 上将 Recall@1 从 0.6667 提升至 0.8229、MRR 从 0.8958 提升至 0.9792。实验发现 BM25 未稳定提升候选召回且在版本冲突场景引入词面误匹配，因此最终采用 Dense Top-10 + Reranker 的简化架构。

使用这段描述时，应明确数据为合成数据和离线实验结果，不应描述为真实生产流量或线上收益。

---

## 19. Adaptive RAG Router 在线链路改造

在离线检索实验完成后，本轮进一步把最终选定的 Dense+Reranker 接入正式客服图，并在现有多 Assistant 路由之前增加请求级自适应路由。

### 19.1 第一版路由范围

Router 将请求分成三类：

| Route | 含义 | 后续节点 |
|---|---|---|
| `policy` | 规则、费用、资格、限制和适用条件 | Policy RAG |
| `database` | 查询具体航班、酒店、租车或订单记录 | Primary/Specialist Assistant |
| `action` | 实际取消、改签、预订、退款或提交 | Specialist Assistant + HITL |

当前在线流程：

```text
START
  -> fetch_user_info
  -> guardrail_check
  -> request_router
       ├── policy   -> Dense Top-10 -> qwen3.8-max Reranker -> Top-2 -> Policy Answer
       ├── database -> Primary Assistant -> Structured Tools
       └── action   -> Primary Assistant -> Specialist Assistant -> HITL
```

### 19.2 Router 实现

实现文件：`customer_support_chat/app/services/routing/adaptive_router.py`

Router 使用两级判定：

1. 对明确的写操作、记录查询和常见政策问法使用确定性正则规则。
2. 只有规则无法判断的模糊请求才调用结构化 LLM Router。

这样可以降低路由成本，并保证模型服务暂时不可用时，三类高频请求仍能正确分流。典型区别：

```text
“改签规则是什么？” -> policy
“帮我把航班改到明天” -> action
```

结构化路由结果包含 `route`、`domain`、`confidence` 和 `reason`。

### 19.3 在线 Policy RAG

实现文件：`customer_support_chat/app/services/policy_rag.py`

正式政策查询已从旧的 `faq_collection Dense Top-2` 替换为：

```text
synthetic_travel_policies_dense_v1
  -> Dense chunk retrieval
  -> document_id 去重
  -> Top-10 documents
  -> qwen3.8-max Listwise Reranker
  -> Top-2 documents
```

最终回答要求列出实际使用的文档标题、版本和章节。原 `lookup_policy` 工具也已改为调用同一个 `PolicyRAGService`，保证主 Assistant 主动查询政策时使用相同链路。

### 19.4 Guardrail 路径修正

原图同时存在 `fetch_user_info -> guardrail_check` 和 `fetch_user_info -> primary_assistant`，Guardrail 可能成为旁路检查。本轮改为严格串行：

```text
fetch_user_info -> guardrail_check -> request_router
```

Guardrail 不通过时通过条件边直接结束，不再进入主 Assistant。拒绝消息也由 `AIMessage` 返回，而不是错误地伪装成新的用户消息。

### 19.5 状态和容错

State 新增：

- `guardrail_passed`
- `route_decision`
- `retrieved_documents`

同时补全 WooCommerce、Form 和 Blog 的 dialog state 类型。Router 模型失败时回退到 Primary Assistant；Policy RAG 服务不可用时返回明确的临时不可用消息，而不是让 Web 请求直接崩溃。

路由单元测试位于 `tests/test_adaptive_router.py`，覆盖 policy、database、action，以及“改签规则不应被误判成写操作”的边界场景。
