# Adaptive RAG 客服系统改造计划

## 1. 改造目标

将原有多 Agent 客服系统简化为以 **Adaptive RAG** 为核心的智能客服系统，重点突出以下能力：

- 普通问题直接回答
- 非结构化知识的自适应检索
- 结构化业务数据查询
- 数据库读写操作分离
- 高风险写操作的 Human-in-the-loop 确认
- 检索失败后的自动纠错与恢复

---

## 2. 目标架构

```text
用户请求
   │
   ▼
Query Router
   │
   ├── Direct
   │     └── LLM 直接回答
   │
   ├── Knowledge
   │     └── Adaptive RAG
   │           ├── Dense Retrieval
   │           ├── Hybrid Retrieval
   │           ├── Rerank
   │           ├── Evidence Grading
   │           └── Query Rewrite
   │
   └── Database
         └── DB Intent
               ├── READ
               │     └── 查询并返回结果
               │
               └── WRITE
                     └── 生成操作计划
                           └── interrupt()
                                 ├── 用户确认 → 执行
                                 └── 用户拒绝 → 取消
```

---

## 3. 核心改造内容

### 3.1 简化多 Agent 架构

移除 Flight、Hotel、Car、Excursion 等领域 Agent 之间的复杂 handoff。

统一使用 LangGraph 编排业务流程，通过 Router 将用户请求分为：

- `direct`：普通对话
- `knowledge`：知识库问答
- `database`：业务数据查询或修改

各业务领域的差异通过工具、数据库服务和 Metadata 过滤体现，不再为每个领域维护独立 Agent。

### 3.2 建设统一路由模块

实现 Query Router，输出结构化路由结果：

```python
route = Literal["direct", "knowledge", "database"]
```

Router 除路由类型外，还应返回：

- 用户意图
- 业务领域
- 路由置信度
- 判断原因

低置信度请求进入澄清流程，避免错误调用数据库或业务工具。

### 3.3 引入 Hybrid Retrieval

将现有 Dense Retrieval 改造为混合检索：

```text
Dense Retrieval
+
BM25
+
Weighted RRF
```

主要目标：

- Dense Retrieval 负责语义召回
- BM25 负责关键词、编号和专业术语匹配
- Weighted RRF 对两路结果进行融合
- Metadata Filter 排除过期或无关文档

### 3.4 实现 Adaptive RAG

根据问题复杂度动态选择检索链路：

```text
简单知识问题
→ Dense Retrieval
→ Generate

复杂知识问题
→ Hybrid Retrieval
→ Rerank
→ Generate
```

自适应策略可以综合以下信息：

- Query 长度
- 是否包含多个约束条件
- 是否包含专业术语、数字或政策编号
- 首次召回结果的相关性
- 路由模型给出的复杂度判断

### 3.5 增加证据评估与查询改写

检索完成后增加 Evidence Grading，判断召回内容是否足以回答问题。

```text
证据充分
→ 生成答案

证据不足
→ Query Rewrite
→ 重新检索
→ 再次评估
```

查询改写最多执行一次，防止工作流无限循环。

若二次检索后证据仍然不足，系统应明确说明无法从当前知识库获得可靠答案，不允许模型自行补全事实。

### 3.6 优化知识库 Metadata

为知识文档统一增加以下 Metadata：

```text
domain
document_type
version
status
effective_date
expiry_date
source
```

默认检索规则：

- 仅检索 `status = active` 的文档
- 优先选择最新版本
- 根据业务领域进行过滤
- 保留原始来源，支持答案引用

### 3.7 保留 Structured Database 分支

订单、航班、酒店预订和退款状态等实时数据继续通过结构化数据库查询，不进入 RAG。

示例：

```text
“国际航班改签规则是什么？”
→ Knowledge / Adaptive RAG

“我的航班几点起飞？”
→ Database / READ

“帮我把航班改到明天。”
→ Database / WRITE
```

数据库操作通过固定业务接口完成，不允许模型直接生成并执行任意 SQL。

### 3.8 分离数据库读写操作

Database 分支增加 DB Intent 识别：

```python
operation = Literal["read", "write"]
```

READ 操作包括：

- 查询订单
- 查询航班
- 查询预订信息
- 查询退款进度

WRITE 操作包括：

- 修改订单
- 修改预订信息
- 取消航班
- 发起退款

READ 操作可以直接执行；WRITE 操作必须进入确认流程。

### 3.9 引入 HITL 中断确认

对于数据库 WRITE 操作，通过 LangGraph Interrupt 暂停工作流。

中断前生成明确的操作摘要：

```text
待执行操作：修改航班日期
订单编号：MU1234
原日期：2026-08-25
新日期：2026-08-26
可能影响：需重新计算票价及改签费用
```

用户确认后恢复工作流并执行操作；用户拒绝则取消操作。

确认内容必须与最终执行参数绑定。如果用户在确认过程中修改了日期、订单或其他关键参数，应重新生成操作摘要并再次确认。

### 3.10 增加安全与可观测性

系统统一记录：

- 请求路由结果
- 检索策略
- 召回与重排结果
- Evidence Grading 结果
- Query Rewrite 内容
- 数据库操作类型
- HITL 确认结果
- 最终执行状态
- 错误与耗时信息

日志中不得保存密码、证件号码、支付信息等敏感数据。

---

## 4. 实施阶段

### 第一阶段：架构简化

- 梳理现有 Agent、Graph、Tool 和数据库模块
- 移除多 Agent handoff
- 建立统一 State
- 实现 Direct、Knowledge、Database 三路路由
- 保证现有基础问答能力可以正常运行

### 第二阶段：检索能力升级

- 接入 BM25
- 保留 Dense Retrieval
- 实现 Weighted RRF
- 增加 Metadata Filter
- 接入 Reranker
- 建立基础检索评测集

### 第三阶段：Adaptive RAG

- 实现问题复杂度判断
- 根据复杂度选择检索策略
- 增加 Evidence Grading
- 增加 Query Rewrite
- 限制重试次数
- 补充证据不足时的降级回答

### 第四阶段：Structured Database

- 定义数据库业务接口
- 实现 READ/WRITE 意图识别
- 将查询操作接入 READ 流程
- 将修改操作接入 WRITE 流程
- 增加权限、参数和数据范围校验

### 第五阶段：HITL 流程

- 为 WRITE 操作生成操作摘要
- 接入 LangGraph Interrupt
- 实现批准、拒绝和参数修改流程
- 增加幂等控制，避免重复提交
- 记录操作审计日志

### 第六阶段：评测与优化

- 建立 Router 评测集
- 建立 Retrieval 评测集
- 建立端到端问答评测集
- 测试数据库写操作安全性
- 优化准确率、延迟和调用成本
- 完善项目文档与演示案例

---

## 5. 测试计划

### 5.1 Router 测试

验证以下请求能否进入正确分支：

- 普通对话
- 政策知识问题
- 订单查询
- 订单修改
- 意图模糊或信息不足的问题

### 5.2 RAG 测试

重点评估：

- Recall@K
- MRR 或 NDCG
- Rerank 前后结果变化
- 答案忠实度
- 引用准确性
- 无答案问题的拒答能力

### 5.3 Database 测试

覆盖：

- READ 查询成功
- 查询结果为空
- 参数缺失
- 数据不存在
- 越权访问
- 数据库异常
- WRITE 操作执行失败

### 5.4 HITL 测试

覆盖：

- 用户确认
- 用户拒绝
- 用户修改关键参数
- 中断后恢复
- 重复确认
- 重复提交
- 会话过期
- 执行前数据状态发生变化

---

## 6. 验收标准

完成改造后，系统应满足：

- 三类请求能够稳定路由
- 知识问题能够根据复杂度选择检索策略
- Hybrid Retrieval 与 Rerank 可以独立配置
- 证据不足时能够自动改写并重新检索
- 最终答案基于检索证据生成并提供来源
- 结构化数据查询不经过 RAG
- 数据库 READ 操作可以直接执行
- 所有 WRITE 操作都必须经过用户确认
- 拒绝或未确认时不得修改数据
- 重复恢复工作流不会造成重复写入
- 关键节点具有日志、错误处理和审计记录

---

## 7. 预期改造成果

改造完成后，项目将从一个功能分散的多 Agent 客服示例，转变为一个主线清晰的智能客服系统：

> **Adaptive RAG + Hybrid Retrieval + Structured Database + Human-in-the-loop**

该项目能够集中展示：

- LangGraph 工作流设计
- Query Routing
- Hybrid Retrieval
- Reranking
- Evidence Grading
- Query Rewrite
- 结构化与非结构化数据协同
- 高风险操作安全控制
- RAG 评测与系统可观测性