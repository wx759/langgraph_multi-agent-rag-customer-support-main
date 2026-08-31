# Adaptive RAG 客服与知识库治理系统

本项目展示一条聚焦的 LangGraph 主线：

> Complexity Routing + Dense/Hybrid Retrieval + Requirement-level Evidence Feedback + Human-in-the-loop

普通用户通过远端 Qdrant 查询旅行政策；管理员可以发布、更新、下线或删除知识文档，但所有远端写操作都必须经过身份校验和 LangGraph `interrupt()` 审批。

项目不再包含模拟订单、航班、酒店或租车数据库。

## 架构

```text
Safety Guard
├─ 不安全或门控异常 → END
└─ 安全 → Query Router
          ├─ direct      普通对话，以及不支持的实时订单请求
          ├─ knowledge   Requirement Analysis → 规则复杂度评分
          │              ├─ simple  → Dense → 分数过滤 → Rerank
          │              └─ complex → Dense + BM25 → Weighted RRF → Rerank
          │                            ↓
          │                       Requirement 级证据覆盖评估
          │              ├─ 全部覆盖 → 生成回答 → 事实核验
          │              ├─ 部分覆盖 → 缺失 Requirement 定向改写 → 继承原策略补检索
          │              │              → 完整/部分回答 → 事实核验
          │              └─ 完全无证据 → 明确拒答
          └─ admin       Role Check → Change Plan → interrupt() → Qdrant Mutation
```

证据充足不再以“是否搜到文档”判断。系统先把问题拆成原子条件，再逐项检查证据能否
直接支持、元数据是否仍有效、不同证据是否冲突。只有所有必需条件都得到支持时才生成
完整回答；部分条件有证据时，仅将缺失条件交给 LLM 改写成自包含检索 Query，并沿用
原始 Query 的 Dense/Hybrid 策略补检索一次。仍有缺口时只回答已支持部分；完全无证据或
政策互相冲突时安全拒答。生成后的事实声明还会再做一次证据核验，未通过时重写或终止。

复杂度决策不额外调用 LLM。Requirement Analysis 完成语义理解后，系统按以下规则计分：

- 多个 Requirement：`+2`
- 至少两个显式 Constraint：`+1`
- 包含“如果、同时、并且、而且、以及、但是、另外”：`+1`
- Query 长度至少 40 个字符：`+1`

总分至少 2 为 `complex`，否则为 `simple`。Hybrid 使用 Dense 权重 `0.6`、BM25 权重
`0.4`、`k=60` 的 Weighted RRF；这些参数均可通过环境变量调整。

关键代码：

- `customer_support_chat/app/graph.py`：统一工作流和 HITL
- `customer_support_chat/app/services/adaptive_rag.py`：Adaptive RAG
- `customer_support_chat/app/services/safety_guard.py`：微调模型输入门控与失败关闭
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

# 阿里云百炼微调输入门控；Key/Base URL 默认复用 Embedding 配置
GUARD_MODEL=qwen3-8b-c63b20bff226

RAG_DENSE_SCORE_THRESHOLD=0.45
RAG_TOP_K=4
RAG_RERANK_ENABLED=true
RAG_RRF_DENSE_WEIGHT=0.6
RAG_RRF_BM25_WEIGHT=0.4
RAG_RRF_K=60
RAG_MAX_REWRITE_COUNT=1

QDRANT_URL=https://你的-qdrant-地址:6333
QDRANT_KEY=你的_Qdrant_Key
QDRANT_COLLECTION=synthetic_travel_policies_dense_v1

KNOWLEDGE_ADMIN_TOKEN=设置一个强管理员令牌
KNOWLEDGE_AUDIT_PATH=./user_data/knowledge_operation_audit.jsonl
```

所有聊天模型调用均关闭 Thinking 模式：DeepSeek 请求使用
`thinking.type=disabled`，阿里云百炼/Qwen 请求使用 `enable_thinking=false`。
Embedding 接口不涉及 Thinking 模式。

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

### macOS / Linux 一键启动（推荐）

```bash
./scripts/dev.sh
```

脚本会在首次运行时创建 `.venv`、安装依赖，同时启动 LangGraph 和 Web。
如果默认端口被其他程序占用，会自动选择相邻的可用端口，并确保 Web 使用正确的
LangGraph 地址。常用命令：

```bash
./scripts/dev.sh status   # 查看状态和实际端口
./scripts/dev.sh logs     # 持续查看两个服务的日志
./scripts/dev.sh restart  # 安全重启本项目进程
./scripts/dev.sh stop     # 停止本项目进程
```

进程信息和日志保存在 `.run/`；脚本只会停止由当前项目 `.venv` 启动并记录的进程，
不会终止占用默认端口的其他程序。

### 手动启动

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

- **普通用户**：无需用户名或密码，点击“直接进入知识问答”。
- **知识管理员**：只需输入 `.env` 中的 `KNOWLEDGE_ADMIN_TOKEN`，可切换到知识治理模式。

管理员密码只在登录时提交并校验，不写入聊天历史、Graph State 或浏览器存储。登录成功后
由 HttpOnly 会话 Cookie 维持管理员身份；退出登录后服务端登录状态和 Cookie 都会清除。

## 普通知识问答

在 Web 页面直接提问：

```text
国际航班改签规则是什么？
酒店取消政策有哪些限制？
```

系统不再查询或修改个人订单。此类请求会明确说明当前能力边界。

## 管理员知识库操作

### Web 页面

使用管理员身份登录并切换到“知识治理”模式。治理操作台与知识问答记录相互独立，
不会把发布、下线、审批结果显示成聊天消息。页面提供两个明确入口：

- **新建政策**：填写结构化信息和 Markdown 正文，生成发布预览。
- **管理已发布政策**：按 Qdrant Metadata 中的 `document_id` 和可选版本生成下线或永久删除预览。

发布流程如下：

1. 填写政策标题、唯一文档 ID、分类、版本和生效日期。
2. 在正文编辑器中使用 Markdown 编写政策。
3. 点击“生成发布预览”。系统会在 `datasets/synthetic_travel/documents/`
   生成规范的 Markdown 源文件，但此时不会修改远端知识库。
4. 在审批弹窗核对 Metadata、Chunk 数和影响范围。
5. 点击“确认执行”后才会写入远端 Qdrant；选择“暂不执行”不会修改远端数据。

相同文档 ID 与版本不会被静默覆盖。更新已有政策时应提高版本号，再提交审批。

下线/删除无需发送自然语言消息。在“管理已发布政策”中填写文档 ID 和版本，点击
“预览下线”或“预览永久删除”即可弹出确认框。下线只把匹配 Chunk 标记为
`archived` 并停止参与检索；永久删除才会移除匹配 Chunk。

后端仍兼容以下管理命令，便于 API 调试：

```text
/admin 发布知识库文档 flight_change_policy.md
/admin 下线知识库文档 policy-flight-change-v1 的 1.0 版本
/admin 删除知识库文档 policy-flight-change-v1 的 1.0 版本
```

系统生成预览后弹出确认框。批准才会修改远端 Qdrant；修改参数会产生新的 `operation_id` 并再次确认。

### PowerShell API 示例

```powershell
$login = @{role="admin"; admin_token="你在.env中配置的令牌"} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/auth/login -Method Post `
  -ContentType "application/json" -Body $login -SessionVariable adminSession

$body = @{message="发布知识库文档 flight_change_policy.md"} | ConvertTo-Json

Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/admin/chat `
  -Method Post `
  -ContentType "application/json" `
  -Body $body `
  -WebSession $adminSession

Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/approve-action `
  -Method Post `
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

测试覆盖 Router、规则复杂度评分、Dense/Hybrid 策略、Weighted RRF、Targeted Rewrite、
Requirement 覆盖与冲突分支、Rerank 候选处理、Metadata、路径隔离、审计、幂等和管理员审批。
