# Adaptive RAG 智能客服系统

本项目已从按 Flight、Hotel、Car、Excursion 划分的多 Agent handoff 示例，收敛为一条清晰的 LangGraph 主流程：

> Adaptive RAG + Hybrid Retrieval + Structured Database + Human-in-the-loop

知识问答使用远端 Qdrant 和阿里云百炼 Embedding；路由、回答、重排、证据评分及查询改写使用 DeepSeek；实时业务记录保留在 SQLite，并通过固定业务接口读写。

## 核心流程

```text
用户请求
  └─ Query Router
      ├─ direct      → DeepSeek 直接回答
      ├─ knowledge   → Dense 或 Hybrid Retrieval
      │                 ├─ Dense: Qdrant 语义召回
      │                 ├─ Hybrid: Dense + BM25 + Weighted RRF + Rerank
      │                 ├─ Evidence Grading
      │                 └─ 证据不足 → Query Rewrite → 最多重试一次
      └─ database    → 固定数据库业务接口
                        ├─ READ  → 参数化查询后直接返回
                        └─ WRITE → interrupt() → 用户确认/拒绝 → 执行/取消
```

Router 输出 `route`、`intent`、`domain`、`complexity`、`confidence` 和 `reason`。低置信度请求不会访问数据库，而是要求用户补充信息。

## 关键实现

- `customer_support_chat/app/graph.py`：统一 LangGraph 工作流及 HITL 中断。
- `customer_support_chat/app/services/routing/adaptive_router.py`：三路 Query Router。
- `customer_support_chat/app/services/adaptive_rag.py`：Dense/Hybrid、Weighted RRF、Rerank、证据评分和查询改写。
- `customer_support_chat/app/services/database_service.py`：数据库计划、固定 READ/WRITE 接口、参数校验与幂等审计。
- `rag_baseline/index_dense.py`：将文档和统一 Metadata 写入远端 Qdrant。
- `web_app/app/main.py`：Web 对话及批准/拒绝接口。

旧的领域 Agent、handoff、GoHumanLoop 适配器及重复向量化服务已经删除；`langgraph.json` 只加载新的统一图。

## 环境要求

- Python 3.12
- Poetry
- 远端 Qdrant
- 阿里云百炼 API Key（Embedding）
- DeepSeek API Key（问答与工作流模型）

## 配置 `.env`

仓库已新建 `.env`，密钥位置为空。填入以下四项：

```dotenv
OPENAI_API_KEY=你的_DeepSeek_API_Key
EMBEDDING_API_KEY=你的_阿里云百炼_API_Key
QDRANT_URL=https://你的-qdrant-地址:6333
QDRANT_KEY=你的_Qdrant_API_Key
```

默认配置为：

```dotenv
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_MODEL=deepseek-chat
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v4
EMBEDDING_DIMENSIONS=1024
QDRANT_COLLECTION=synthetic_travel_policies_dense_v1
```

如果远端集合使用了不同的 Embedding 模型或向量维度，必须同步修改 `EMBEDDING_MODEL`、`EMBEDDING_DIMENSIONS` 和 `QDRANT_COLLECTION`。查询向量与建库向量不一致时，检索不可用。

## 安装

```bash
poetry install
```

Windows PowerShell 可直接使用 `poetry`；`Makefile` 需要 Bash 环境。

## 首次建立远端 Qdrant 索引

填好 `.env` 后执行：

```bash
poetry run python -m rag_baseline.index_dense --recreate
```

该命令会重建 `QDRANT_COLLECTION`。如果远端集合已有需要保留的数据，请先换一个新集合名。

索引 Metadata 包括：

```text
domain, document_type, version, status,
effective_date, expiry_date, source
```

系统默认只召回 `status=active` 的文档，并按领域过滤、优先保留较新版本，同时在答案中保留来源。

## 启动

推荐开两个终端。

终端一：

```bash
poetry run langgraph dev --no-browser --no-reload --port 2024
```

终端二：

```bash
poetry run uvicorn web_app.app.main:app --reload --host 0.0.0.0 --port 8000
```

访问：

- Web：<http://127.0.0.1:8000>
- LangGraph API：<http://127.0.0.1:2024>
- Studio：<https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024>

Bash 环境也可执行 `make dev`。

## 请求示例

```text
你好，你能做什么？
→ direct

国际航班改签规则是什么？
→ knowledge / Dense Retrieval

国际航班改签时，儿童票、代码共享和起飞前 24 小时分别有什么限制？
→ knowledge / Hybrid Retrieval + Rerank

帮我查一下我的航班几点起飞。
→ database / READ

取消票号 1234567890。
→ database / WRITE / HITL
```

WRITE 请求先展示绑定后的 action 和参数。批准后才执行；拒绝不会修改数据。相同用户、action 和参数生成稳定 `operation_id`，重复恢复不会重复写入。确认期间若修改关键参数，图会生成新摘要和 `operation_id` 并再次确认。

Web 确认框支持“修改参数”；也可调用 `POST /modify-action`，请求体格式为 `{"parameters": {"new_flight_id": 42}}`。修改不会直接执行，系统会展示新的绑定摘要并要求再次确认。

## 测试

```bash
poetry run python -m unittest discover -s tests
poetry run python -m compileall customer_support_chat rag_baseline web_app
```

真实验证 Dense Retrieval 前，必须填好 `.env`，且远端集合应使用相同阿里云 Embedding 配置建立。

## 安全与可观测性

日志记录路由、检索策略、证据判断、查询改写、数据库操作类型、确认结果、执行状态和异常，不主动记录 API Key、密码、证件号码或支付信息。

数据库分支不接受模型生成的任意 SQL：模型只能生成结构化计划，实际执行由 allow-list 和参数化 SQL 完成。所有 WRITE 均通过 LangGraph `interrupt()` 暂停并由用户显式恢复。
