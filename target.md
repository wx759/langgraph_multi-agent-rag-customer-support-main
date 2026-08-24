# Adaptive RAG 客服与知识库治理改造计划

## 1. 改造目标

将项目收敛为一个以 **Adaptive RAG** 为核心、带知识库治理能力的智能客服系统：

- 普通对话直接回答
- 政策问题自适应检索
- Dense + BM25 + Weighted RRF 混合召回
- Rerank、Evidence Grading 和一次 Query Rewrite
- 管理员发布、更新、下线或删除知识文档
- 所有远端 Qdrant 写操作必须经过 LangGraph HITL
- 无数据库审计和幂等执行

项目不再模拟订单、航班、酒店或租车数据库，也不提供个人订单查询和修改。

## 2. 目标架构

```text
用户请求
   └─ Query Router
       ├─ direct
       │   └─ 普通对话或不支持的实时业务请求
       ├─ knowledge
       │   └─ Adaptive RAG
       │       ├─ Dense Retrieval
       │       ├─ Hybrid Retrieval
       │       ├─ Weighted RRF + Rerank
       │       ├─ Evidence Grading
       │       └─ Query Rewrite（最多一次）
       └─ admin
           └─ Role Check
               ├─ customer → 拒绝写权限
               └─ admin
                   └─ Knowledge Change Plan
                       ├─ publish
                       ├─ archive
                       └─ delete
                           ↓
                       interrupt()
                       ├─ approve → 修改 Qdrant
                       ├─ reject → 不产生变更
                       └─ modify → 新计划并再次确认
```

## 3. 知识问答

Router 输出：

```python
route = Literal["direct", "knowledge", "admin"]
```

同时包含：

- `intent`
- `domain`
- `complexity`
- `confidence`
- `reason`

简单问题使用 Dense Retrieval；复杂问题使用 Dense + BM25 + Weighted RRF，并可配置 LLM Rerank。召回后执行 Evidence Grading，证据不足时改写查询并重试一次。二次证据仍不足时必须拒答。

知识 Metadata 统一为：

```text
document_id
domain
document_type
version
status
effective_date
expiry_date
source
source_path
```

默认只检索 `status=active` 的文档。

## 4. 知识库治理

管理员只允许执行三类操作：

- `publish`：从 `datasets/synthetic_travel/documents` 发布或更新 Markdown 文档
- `archive`：将指定文档或版本标记为 `archived`
- `delete`：永久删除指定文档或版本的 Qdrant Point

不允许模型生成任意 Qdrant 操作。源文件必须位于允许目录内，禁止路径穿越。

审批前必须展示：

- action
- document ID
- version
- source path
- Metadata 预览
- Chunk 数量
- Qdrant collection
- 影响说明
- `operation_id`

参数修改后重新计算预览与 `operation_id`，并再次调用 `interrupt()`。

## 5. 权限与审计

- 普通 `/chat` 固定使用 `role=customer`
- 管理员 `/admin/chat` 必须提供 `X-Admin-Token`
- Graph 内再次校验 `configurable.role == admin`
- 批准、拒绝、修改参数接口同样验证管理员 Token
- Token 不写入聊天记录或审计日志

执行完成后写入 JSONL 审计日志，不使用 SQLite：

```text
timestamp
operation_id
action
document_id
version
status
result
```

相同 `operation_id` 已完成时直接返回，禁止重复发布或删除。

## 6. 测试计划

### Router

- 问候 → direct
- 政策问题 → knowledge
- 订单查询/修改 → direct，并说明不支持实时业务
- 发布/下线/删除政策 → admin

### RAG

- Dense 与 Hybrid 策略
- Weighted RRF
- Metadata Filter
- Evidence Grading
- Query Rewrite 上限
- 无证据拒答

### Governance/HITL

- 普通用户无写权限
- 管理员请求生成预览
- 路径穿越被拒绝
- 批准后执行
- 拒绝不修改 Qdrant
- 修改参数后再次确认
- 重复恢复不重复执行
- 审计日志不含密钥

## 7. 验收标准

- 主图只有 direct、knowledge、admin 三类业务路径
- 项目不依赖 SQLite 业务数据
- 所有 Qdrant 写操作经过管理员鉴权和 HITL
- 确认参数与最终执行参数绑定
- 普通用户不能通过提示词绕过权限
- RAG 回答有证据和来源
- 证据不足时不会自行补全事实
- JSONL 审计和幂等机制可验证

最终项目定位：

> **Adaptive RAG + Hybrid Retrieval + Knowledge Governance + Human-in-the-loop**
