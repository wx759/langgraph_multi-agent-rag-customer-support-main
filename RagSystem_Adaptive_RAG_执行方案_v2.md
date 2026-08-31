# RagSystem Adaptive RAG 改造执行方案 v2

## 1. 改造目标

在现有旅行政策 RAG 系统基础上，引入更明确的 **Adaptive RAG** 能力，并简化复杂度判断逻辑。

核心改造：

1. 所有政策类 Query 先进行 Requirement Analysis。
2. 基于 Requirement 数量、Constraint 数量和少量 Query 特征进行复杂度打分。
3. 不再使用额外 LLM 兜底判断 simple / complex。
4. Simple Query 走 Dense Retrieval。
5. Complex Query 走 Hybrid Retrieval（Dense + BM25 + Weighted RRF）。
6. 所有政策问答统一执行 Requirement 级证据覆盖检查。
7. 若部分 Requirement 缺少证据，仅针对缺失项进行 Targeted Query Rewrite。
8. 二次检索后，根据证据状态执行完整回答、部分回答或拒答。

---

## 2. 最终流程

```text
User Query
    ↓
Request Router
    ├─ direct → 普通对话直接回答
    ├─ admin  → 进入现有 HITL 知识库治理流程
    └─ knowledge
         ↓
   Requirement Analysis
         ↓
   Complexity Scoring
      ├─ simple  → Dense Retrieval
      └─ complex → Dense + BM25 → Weighted RRF → Reranker
                         ↓
              Requirement Evidence Coverage
                         ↓
                 Evidence Sufficient?
                ├─ 全部充分 → 完整回答
                ├─ 部分不足 → Targeted Query Rewrite → 定向重检索
                └─ 完全不足 → 拒答
```

---

## 3. Request Router

继续保留现有三分类：

```python
route = Literal["direct", "knowledge", "admin"]
```

- `direct`：问候、一般对话、不支持的实时业务操作
- `knowledge`：旅行政策、规则、收费、资格、限制、适用条件
- `admin`：知识库发布、更新、归档、删除

只有 `knowledge` 进入 Adaptive RAG。

---

## 4. Requirement Analysis

所有政策问题都先拆成可独立验证的最小 Requirement。

### 简单问题

```text
国际航班改签手续费是多少？
```

拆成：

```json
[
  {
    "id": "r1",
    "question": "国际航班改签手续费是多少？",
    "required": true
  }
]
```

### 复杂问题

```text
国际航班经济舱提前 24 小时改签需要手续费吗，而且改签后还能不能退票？
```

拆成：

```json
[
  {
    "id": "r1",
    "question": "国际航班经济舱提前 24 小时改签是否收取手续费？",
    "required": true
  },
  {
    "id": "r2",
    "question": "改签完成后是否仍允许退票？",
    "required": true
  }
]
```

同时提取明确限制条件：

```json
{
  "fare_class": "economy",
  "time_constraint": "before_24h"
}
```

继续复用现有 `analyze_requirements()`。

---

## 5. Complexity Scoring

### 设计原则

不再设计：

```text
规则判断不了
→ 再调用 LLM 判断复杂度
```

因为 Requirement Analysis 已经完成了 Query 的语义理解。

新的职责划分：

```text
Requirement Analysis
→ 负责理解 Query

规则打分
→ 负责选择检索策略
```

### 推荐规则

```python
def rule_based_complexity(
    query: str,
    requirements: list[dict],
    constraints: dict,
) -> str:
    score = 0

    # 最强复杂信号：多个独立需求
    if len(requirements) > 1:
        score += 2

    # 多个显式限制条件
    if len(constraints) >= 2:
        score += 1

    # 条件 / 并列 / 转折关系
    connectors = [
        "如果", "同时", "并且",
        "而且", "以及", "但是", "另外"
    ]
    if any(word in query for word in connectors):
        score += 1

    # 长 Query 仅作为弱信号
    if len(query) >= 40:
        score += 1

    return "complex" if score >= 2 else "simple"
```

优先级：

```text
requirements 数量
    >
constraints 数量
    >
连接词 / Query 长度
```

其中 Query 长度只作为弱信号，不能单独代表复杂。

---

## 6. Adaptive Retrieval

### Simple Query

```text
Requirement Analysis
→ Complexity = simple
→ Dense Retrieval
→ Reranker（可选）
→ Evidence Coverage
```

对应：

```python
strategy = "dense"
```

适合：

- 单一政策问题
- 单一事实查询
- 少量限制条件
- Dense 一次召回通常可以覆盖的问题

### Complex Query

```text
Requirement Analysis
→ Complexity = complex
→ Dense + BM25
→ Weighted RRF
→ Reranker
→ Evidence Coverage
```

对应：

```python
strategy = "hybrid"
```

适合：

- 多 Requirement
- 多政策联合判断
- 多个业务动作
- 多个适用条件
- 可能依赖精确政策术语的问题

---

## 7. Hybrid Retrieval

Complex Query 使用：

```text
Dense
+
BM25
↓
Weighted RRF
↓
Reranker
```

Weighted RRF 初始可写为：

```python
score(d) =
    w_dense / (k + rank_dense)
    +
    w_bm25 / (k + rank_bm25)
```

初始参数：

```python
w_dense = 0.6
w_bm25 = 0.4
k = 60
```

后续通过评测集调参。

---

## 8. Requirement Evidence Coverage

无论 Simple 还是 Complex，所有政策问答都必须做证据覆盖检查。

核心判断不是：

```text
有没有搜到相关文档
```

而是：

```text
每一个 Requirement 是否都有直接证据支持
```

示例：

```json
[
  {
    "requirement_id": "r1",
    "status": "supported",
    "citation_ids": ["e1"],
    "explanation": "政策明确说明提前 24 小时改签免手续费"
  },
  {
    "requirement_id": "r2",
    "status": "unsupported",
    "citation_ids": [],
    "explanation": "当前证据未说明改签后是否仍可退票"
  }
]
```

状态继续使用：

```python
Literal[
    "supported",
    "partially_supported",
    "unsupported",
    "contradicted"
]
```

---

## 9. Evidence Coverage 检查内容

逐 Requirement 检查：

- 是否有直接证据支持
- 是否只是主题相关但缺乏明确结论
- `status` 是否为 active
- effective / expiry 是否有效
- 文档版本是否符合当前查询
- 多份有效证据之间是否存在冲突

原则：

```text
主题相关 != supported
```

只有证据可以直接推出结论时，才能标记为 `supported`。

---

## 10. Targeted Query Rewrite

如果：

```text
r1 → supported
r2 → unsupported
```

则不要重新检索完整原 Query，只针对 `r2` 生成新的检索 Query。

原问题：

```text
国际航班经济舱提前 24 小时改签需要手续费吗，而且改签后还能不能退票？
```

第一次结果：

```text
r1：supported
r2：unsupported
```

第二轮只检索：

```text
国际航班经济舱完成改签后是否仍允许退票
```

建议：

```python
MAX_REWRITE_COUNT = 1
```

最多重写一次。

---

## 11. Rewrite 后的检索策略

第一版直接沿用原 Query 的策略：

```text
原 Query = simple  → Rewrite 后继续 Dense
原 Query = complex → Rewrite 后继续 Hybrid
```

先不要为了 Rewrite 后的新 Query 再做一次复杂度判断，避免工作流过度复杂。

---

## 12. 最终回答策略

### 全部 Requirement Supported

```text
→ 完整回答
```

### 部分 Requirement Supported

```text
→ 只回答有证据支持的部分
→ 明确说明无法确认的内容
```

### 全部 Unsupported

```text
→ 拒绝给出政策结论
→ 提示知识库证据不足
```

### Contradicted

```text
→ 不自行选择某一个结论
→ 明确提示政策之间存在冲突
```

---

## 13. Answer Verification

保留现有回答生成后的事实核验：

```text
Evidence Coverage
→ Generate Answer
→ Answer Verification
→ grounded?
   ├─ yes → final
   └─ no  → revise once → verify again
```

两者职责不同：

```text
Requirement Coverage
→ 生成前判断“证据够不够”

Answer Verification
→ 生成后判断“回答有没有超出证据”
```

---

## 14. LangGraph State 建议

```python
query: str

route_decision: dict

requirements: list
query_constraints: dict

query_complexity: str
complexity_score: int

retrieval_strategy: str
retrieval_query: str
retrieved_documents: list

evidence_assessment: dict
supported_requirements: list
missing_requirements: list
evidence_sufficient: bool

rewrite_count: int

answer_draft: str
answer_verification: dict
generation_retry_count: int
```

---

## 15. Graph 修改方案

Knowledge 分支调整为：

```text
query_router
    ↓
analyze_requirements
    ↓
decide_retrieval_strategy
    ↓
knowledge_retrieve
    ↓
assess_evidence_coverage
    ↓
┌───────────────────────────────┐
│                               │
全部充分                    存在缺失
│                               │
knowledge_answer         targeted_rewrite
│                               │
verify_answer            knowledge_retrieve
│                               │
final                    reassess coverage
                                │
                     ┌──────────┴─────────┐
                     │                    │
                 有部分证据            无有效证据
                     │                    │
                partial_answer      insufficient_evidence
```

---

## 16. 新增 `decide_retrieval_strategy`

```python
def decide_retrieval_strategy(state: State) -> dict:
    complexity = rule_based_complexity(
        query=state["query"],
        requirements=state["requirements"],
        constraints=state["query_constraints"],
    )

    strategy = (
        "hybrid"
        if complexity == "complex"
        else "dense"
    )

    return {
        "query_complexity": complexity,
        "retrieval_strategy": strategy,
    }
```

---

## 17. 修改 `retrieve()`

将当前固定检索改为：

```python
def retrieve(
    self,
    query: str,
    domain: str,
    strategy: str,
):
    if strategy == "dense":
        candidates = self._dense(query, domain)

    elif strategy == "hybrid":
        dense_candidates = self._dense(query, domain)
        bm25_candidates = self._bm25(query, domain)

        candidates = weighted_rrf(
            dense_candidates,
            bm25_candidates,
        )

    candidates = self._latest_unique(
        candidates,
        limit=10,
    )

    if self.settings.RAG_RERANK_ENABLED:
        candidates = self.reranker.rerank(
            query,
            candidates,
        )

    return candidates[: self.settings.RAG_TOP_K]
```

---

## 18. BM25 的定位

BM25 不作为所有 Query 的默认检索器，只用于 Complex Query。

目的：

- 补充精确关键词
- 补充政策术语
- 补充 Dense 对规则词、弱关键词召回不足的问题

Adaptive 的核心不是：

```text
Hybrid 一定比 Dense 强
```

而是：

```text
简单问题使用更轻量的 Dense
复杂问题使用更强的 Hybrid
```

---

## 19. 实施顺序

### Phase 1：复杂度决策

实现：

```text
Requirement Analysis
→ Complexity Scoring
→ simple / complex
```

先不动检索器。

测试：

- 单一 Requirement → simple
- 多 Requirement → complex
- 多 Constraint → complex
- 简单单问句 → simple

### Phase 2：恢复 Hybrid Retrieval

加入：

```text
BM25
Weighted RRF
```

实现：

```text
simple → Dense
complex → Hybrid
```

### Phase 3：统一 Evidence Coverage

确认：

```text
所有 knowledge Query
```

无论 simple / complex，都执行：

```text
Requirement Analysis
+
Requirement Evidence Coverage
```

### Phase 4：Targeted Rewrite

证据不足时：

```text
只根据 missing_requirements
生成新的 retrieval query
```

最多一次。

### Phase 5：评测

对比：

```text
Fixed Dense
vs
Fixed Hybrid
vs
Adaptive Retrieval
```

建议指标：

- Recall@1
- Recall@5
- Recall@10
- MRR
- NDCG@10
- Requirement Coverage Rate
- Rewrite Rate
- Retrieval Latency

---

## 20. 评测目标

不要只证明：

```text
Hybrid > Dense
```

真正要验证的是：

> Adaptive Retrieval 能否让简单问题使用更轻量的 Dense，同时让复杂问题通过 Hybrid 提升召回和 Requirement Coverage，从而在效果与成本之间取得更合理的平衡。

---

## 21. 测试样例

### Case 1：Simple

```text
国际航班改签手续费是多少？
```

预期：

```text
knowledge
→ requirement = 1
→ simple
→ dense
→ evidence coverage
→ answer
```

### Case 2：Complex

```text
国际航班经济舱提前 24 小时改签需要手续费吗，而且改签后还能不能退票？
```

预期：

```text
knowledge
→ requirement = 2
→ complex
→ hybrid
→ evidence coverage
→ targeted rewrite（如有缺失）
→ answer / partial answer
```

### Case 3：单 Requirement + 多 Constraint

```text
国际航班经济舱在起飞前 24 小时内退票手续费是多少？
```

可能得到：

```text
requirements = 1
constraints >= 2
```

因此：

```text
complex
→ hybrid
```

这个样例可以用来检查当前复杂度规则是否过于激进。

---

## 22. 最终项目定位

改造完成后，可以将系统描述为：

> **基于 Query Complexity Routing 与 Requirement-level Evidence Feedback 的 Adaptive RAG 系统。**

Adaptive 能力体现在：

1. 非政策 Query 不进入检索。
2. 政策 Query 先进行 Requirement Analysis。
3. 根据 Requirement / Constraint 复杂度动态选择 Dense 或 Hybrid Retrieval。
4. 所有政策 Query 都执行 Requirement 级证据覆盖。
5. 根据缺失 Requirement 定向 Rewrite 和重检索。
6. 根据最终证据状态动态决定完整回答、部分回答或拒答。

最终逻辑：

```text
语义理解 → Requirement Analysis
检索决策 → Rule-based Complexity Scoring
动态检索 → Dense / Hybrid
反馈闭环 → Requirement Evidence Coverage + Targeted Rewrite
```
