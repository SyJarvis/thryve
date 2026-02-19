# 阶段 1.2 计划：LLM 多模型路由

## 1. 目标

在现有单模型调用链路上引入可配置路由器，实现：

- 关键词路由
- 复杂度路由
- 多模态优先路由（图像/视频请求优先 VLM）
- 默认回退与故障切换

## 2. 现状分析

### 当前目录结构

```
src/thryve/
├── config/
│   └── schema.py        # 已包含 RoutingConfig, RoutingRule
├── providers/           # LLM Provider
├── agent/               # Agent 实现
└── ...
```

### 已具备能力 (通过 1.1 配置系统)

- `RoutingConfig` 模型已定义在 `config/schema.py`
- `routing.auto`: 是否启用自动路由
- `routing.rules[]`: 关键词规则、媒体规则

### 缺失项

- 无 Router 核心实现
- 无复杂度评估器
- 无与 LLM 调用链路的集成

### 阶段依赖

- ✅ 依赖 1.1: 配置结构已包含 `models` 与 `routing` 字段
- ⏳ 依赖 1.3: 统一 Provider 接口（降低路由后调用差异）

## 3. 交付物

### 当前目录结构 (需要创建)

```
src/thryve/
├── routing/              # 新增路由模块
│   ├── __init__.py
│   ├── router.py        # ModelRouter 主逻辑
│   ├── scorer.py        # 关键词/复杂度评分器
│   └── models.py       # 路由相关模型 (如需要)
├── providers/           # 现有 provider
└── ...
```

### 待实现

- 新增：
  - `src/thryve/routing/router.py`（ModelRouter 主逻辑）
  - `src/thryve/routing/scorer.py`（关键词/复杂度评分器）
- 改造：
  - `src/thryve/llm.py`（接入路由器，支持自动选择）
  - `src/thryve/thryve.py`（构建消息时透传路由上下文）
- 测试：
  - `tests/routing/test_keyword_rules.py`
  - `tests/routing/test_complexity_rules.py`
  - `tests/routing/test_router_fallback.py`

## 4. 实施任务拆分

### T1. 路由配置建模 ✅ (已在 1.1 完成)

已在 `config/schema.py` 中定义：

- `models.chat[]`: 模型列表（id/provider/level/enabled/vision）
- `routing.auto`: 是否启用自动路由
- `routing.rules[]`: 关键词规则、媒体规则
- `routing.complexity.thresholds`: 复杂度阈值

### T2. ModelRouter 核心实现

接口建议：

- `select_model(messages, hint=None) -> ModelSelection`
- `select_for_text(text) -> model_id`

逻辑顺序建议：

1. 媒体规则（存在 image/video 时优先）
2. 关键词规则
3. 复杂度评估
4. 默认模型

### T3. 复杂度评估器

初版规则可解释优先：

- 文本长度（字符/token 估算）
- 代码块/列表/多约束关键词加权
- 输出复杂度等级：low/medium/high

### T4. 与 LLM 调用链路集成

- `create_llm()` 支持"路由模式"返回动态 provider。
- 保留"固定模型模式"用于兼容与 debug。
- 在日志中记录路由决策（规则命中、得分、最终模型）。

### T5. 容错与回退

- 首选模型失败时按同级或降级策略回退。
- 全失败时给出结构化异常，包含尝试过的模型列表。

## 5. 验收标准

- [ ] 路由规则可通过配置驱动，不改代码即可生效。
- [ ] 同一输入在相同配置下路由结果稳定可复现。
- [ ] 模型不可用时可自动回退，不中断主流程。
- [ ] 关键决策可观测（日志/trace）。

## 6. 测试清单

- [ ] 关键词命中优先级（首个命中/多规则冲突）。
- [ ] 复杂度阈值边界值测试。
- [ ] 媒体输入强制 VLM 选择测试。
- [ ] 路由关闭时与旧行为一致（单模型直连）。

## 7. 风险与应对

- 风险：规则过多导致不可解释。
  应对：规则链按优先级执行并记录命中原因。
- 风险：模型能力声明不准确（如 vision 标记错误）。
  应对：在 Provider 层加能力探测校验，并支持手工禁用模型。

## 8. 配置文件示例

```yaml
# routing 示例
routing:
  auto: true
  rules:
    - keywords: ["debug", "error", "fix"]
      level: "high"
      priority: 10
    - keywords: ["simple", "quick"]
      min_length: 0
      max_length: 100
      level: "low"
      priority: 5

providers:
  openai:
    models:
      - id: "gpt-4o"
        vision: true
        tool: true
        level: "high"
      - id: "gpt-4o-mini"
        tool: true
        level: "medium"
      - id: "gpt-4o-mini"
        level: "low"
```
