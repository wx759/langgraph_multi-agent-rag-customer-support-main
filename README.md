# Adaptive RAG 客服与知识库治理系统

本项目展示一条聚焦的 LangGraph 主线：

> Adaptive RAG + Hybrid Retrieval + Knowledge Governance + Human-in-the-loop

普通用户通过远端 Qdrant 查询旅行政策；管理员可以发布、更新、下线或删除知识文档，但所有远端写操作都必须经过身份校验和 LangGraph `interrupt()` 审批。

项目不再包含模拟订单、航班、酒店或租车数据库。

## 架构

```text
Query Router
├─ direct      普通对话，以及不支持的实时订单请求
├─ knowledge   Dense/Hybrid → Rerank → Evidence Grade → Rewrite
└─ admin       Role Check → Change Plan → interrupt() → Qdrant Mutation
```

关键代码：

- `customer_support_chat/app/graph.py`：统一工作流和 HITL
- `customer_support_chat/app/services/adaptive_rag.py`：Adaptive RAG
- `customer_support_chat/app/services/knowledge_admin.py`：知识库预览、发布、下线、删除、审计和幂等
- `customer_support_chat/app/services/routing/adaptive_router.py`：三路 Router
- `rag_baseline/index_dense.py`：首次完整建库
- `web_app/app/main.py`：用户聊天与管理员 API

## 环境配置

在 `.env` 中填写：

```dotenv
OPENAI_API_KEY=你的_DeepSeek_API_Key
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_MODEL=deepseek-chat

EMBEDDING_API_KEY=你的_阿里云百炼_API_Key
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v4
EMBEDDING_DIMENSIONS=1024

QDRANT_URL=https://你的-qdrant-地址:6333
QDRANT_KEY=你的_Qdrant_Key
QDRANT_COLLECTION=synthetic_travel_policies_dense_v1

KNOWLEDGE_ADMIN_TOKEN=设置一个强管理员令牌
KNOWLEDGE_AUDIT_PATH=./user_data/knowledge_operation_audit.jsonl
```

管理员令牌只用于 Web API 鉴权，不会写入 Graph State、聊天历史或审计日志。

## 安装

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e .
uv pip install --python .venv\Scripts\python.exe "langgraph-cli[inmem]==0.1.79"
```

## 首次建立远端索引

如果集合还不存在：

```powershell
.\.venv\Scripts\python.exe -m rag_baseline.index_dense --recreate
```

`--recreate` 会删除并重建 `QDRANT_COLLECTION`，已有数据需要保留时不要执行。

## 启动

终端一：

```powershell
.\.venv\Scripts\langgraph.exe dev --no-browser --no-reload --port 2024
```

终端二：

```powershell
.\.venv\Scripts\uvicorn.exe web_app.app.main:app --reload --host 0.0.0.0 --port 8000
```

如果 `8000` 已被其他项目占用，可改用空闲端口，例如 `--port 8765`，并访问
<http://127.0.0.1:8765>。端口不同不会影响 LangGraph API 的 `2024` 端口。

访问：

- Web：<http://127.0.0.1:8000>
- API 文档：<http://127.0.0.1:8000/docs>
- LangGraph API：<http://127.0.0.1:2024>
- Studio：<https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024>

## 登录与角色

打开 Web 后会先进入登录页：

- **普通用户**：填写显示名称即可进入，只能进行知识问答。
- **知识管理员**：填写显示名称和 `.env` 中的 `KNOWLEDGE_ADMIN_TOKEN`，可切换到知识治理模式。

管理员令牌只保存在当前浏览器标签页的 `sessionStorage` 中，用于为
`/admin/chat` 和审批接口设置 `X-Admin-Token`；服务端会同时校验当前会话的管理员角色。
退出登录后，浏览器中的令牌和服务端登录状态都会清除。

## 普通知识问答

在 Web 页面直接提问：

```text
国际航班改签规则是什么？
酒店取消政策有哪些限制？
```

系统不再查询或修改个人订单。此类请求会明确说明当前能力边界。

## 管理员知识库操作

### Web 页面

使用管理员身份登录，切换到“知识治理”模式后直接输入治理命令：

```text
/admin 发布知识库文档 flight_change_policy.md
/admin 下线知识库文档 policy-flight-change-v1 的 1.0 版本
/admin 删除知识库文档 policy-flight-change-v1 的 1.0 版本
```

系统生成预览后弹出确认框。批准才会修改远端 Qdrant；修改参数会产生新的 `operation_id` 并再次确认。

### PowerShell API 示例

```powershell
$headers = @{"X-Admin-Token"="你在.env中配置的令牌"}
$body = @{message="发布知识库文档 flight_change_policy.md"} | ConvertTo-Json

Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/admin/chat `
  -Method Post `
  -Headers $headers `
  -ContentType "application/json" `
  -Body $body `
  -SessionVariable adminSession

Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/approve-action `
  -Method Post `
  -Headers $headers `
  -WebSession $adminSession
```

拒绝使用 `/reject-action`。修改参数使用 `/modify-action`：

```json
{"parameters":{"version":"2.0"}}
```

## 知识文档格式

可发布文件必须位于 `datasets/synthetic_travel/documents/`，并包含 YAML Frontmatter：

```markdown
---
document_id: policy-flight-change-v2
title: 云旅航空机票改签政策
category: flight_policy
version: "2.0"
status: active
effective_date: "2026-09-01"
source: internal-policy-center
---

# 改签政策

政策正文……
```

## 测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m compileall customer_support_chat rag_baseline web_app tests
git diff --check
```

测试覆盖 Router、Weighted RRF、Metadata、路径隔离、无数据库审计、幂等、管理员权限、拒绝审批和修改参数后二次确认。
