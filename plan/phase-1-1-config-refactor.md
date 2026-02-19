# 阶段 1.1 计划：配置系统重构（Dataclass -> Pydantic）

## 1. 目标

将当前 `thryve/config.py` 的 dataclass 配置体系升级为 Pydantic v2：

- 强类型校验与错误提示
- YAML/JSON 双格式
- 多级配置合并（系统/用户/项目/环境变量）
- 向后兼容已有 `ThryveConfig.from_env()` 与 `from_file()` 调用路径

## 2. 现状分析

### 原始实现（已废弃）

- `LLMConfig/EmbeddingConfig/MemoryConfig/AgentConfig/ContextConfig` 均为 dataclass。
- 仅支持 env + JSON 文件加载，不支持 YAML。
- `merge()` 是 dataclass 的"非默认值覆盖"，语义较脆弱，不支持来源优先级追踪。

### 当前目录结构

```
src/thryve/config/
├── __init__.py      # 导出所有配置类型和 load_config 函数
├── schema.py        # Pydantic 配置模型定义
└── loader.py        # 配置文件加载器
```

### 已实现内容

- ✅ Pydantic v2 配置模型 (AgentConfig, ProviderConfig, MemoryConfig, ContextConfig, RoutingConfig)
- ✅ YAML/JSON 文件加载支持
- ✅ 环境变量支持 (`THRYVE_` 前缀 + `__` 嵌套分隔符)
- ✅ 类型安全与字段校验

### 待完成内容

- [ ] 多级配置合并策略（系统/用户/项目/环境变量）
- [ ] 向后兼容层（保持旧 API 可用）
- [ ] 文档与迁移说明

## 3. 交付物

- 已完成：
  - `src/thryve/config/schema.py`（Pydantic 模型）
  - `src/thryve/config/loader.py`（文件加载器）
  - `src/thryve/config/__init__.py`（统一导出）
- 待完成：
  - 多级配置合并逻辑
  - 向后兼容适配层
  - 文档更新

## 4. 实施任务拆分

### T1. 定义 Pydantic 配置模型 ✅

- 将全部 dataclass 改为 `BaseModel`。
- 为关键字段添加约束：
  - `temperature` 范围（0-2）
  - 权重字段（0-1）
  - `compression_strategy` 枚举校验
- 所有 dict/list 默认值使用 `Field(default_factory=...)`。

### T2. 配置文件加载器 ✅

- 支持按扩展名读取：
  - `.yaml/.yml`
  - `.json`
- 输出统一 `Config` 实例。
- 提供结构化错误（路径、字段、原因）。

### T3. 多级合并策略

优先级（低 -> 高）：

1. 系统级（如 `/etc/thryve/config.yaml`）
2. 用户级（`~/.thryve/config.yaml`）
3. 项目级（`./thryve.yaml` 或 `./.thryve/config.yaml`）
4. 环境变量（`THRYVE_*`）
5. 运行时显式传参（构造函数参数）

要求：

- 明确深合并语义（对象递归合并，标量覆盖）。
- 保留来源追踪（用于 debug：字段来自哪个层级）。

### T4. 向后兼容层

- 保持 `ThryveConfig.from_env()`、`from_file()` 可用。
- 提供 `from_files([...])` 与 `load_default()` 新入口。
- 旧字段别名兼容（如可能出现的历史命名）。

### T5. 文档与迁移说明

- 更新 README 配置章节。
- 增加"从 dataclass 配置迁移到 pydantic"示例。

## 5. 验收标准

- [x] 可同时加载 YAML/JSON。
- [x] 缺失字段使用默认值；非法字段抛出可读错误。
- [ ] 多级配置合并结果可预测，且有单测覆盖。
- [x] `Thryve(config=...)`、`Thryve()` 初始化不回归。

## 6. 测试清单

- 单元测试：
  - [x] 模型默认值、约束校验
  - [ ] 多层级冲突覆盖
  - [x] 环境变量覆盖优先级
- 集成测试：
  - [x] `Thryve` 在 YAML 配置下正常初始化
  - [x] OpenAI/Ollama 基础路径不受影响

## 7. 风险与应对

- 风险：Pydantic 导入成本与启动耗时增加。
  应对：仅在配置加载阶段使用，运行态不重复构造。
- 风险：旧用户配置字段不兼容。
  应对：提供 alias + deprecation warning，至少保留一个小版本兼容窗口。

## 8. 配置文件示例

### YAML 格式 (config.yaml)

```yaml
agent:
  model: "ollama/qwen3"
  temperature: 0.7
  max_tokens: 8192
  max_tool_iterations: 20

providers:
  openai:
    base_url: "https://api.openai.com/v1"
    api_key: "${OPENAI_API_KEY}"
    models:
      - id: "gpt-4o"
        vision: true
        tool: true
        level: "high"
      - id: "gpt-4o-mini"
        tool: true
        level: "medium"

memory:
  storage_path: "~/.thryve/data/memory.db"
  short_term_retention_days: 7
  vector_weight: 0.7
  bm25_weight: 0.3

context:
  max_tokens: 8000
  compression: "truncate"

routing:
  auto: false
  rules:
    - keywords: ["code", "debug"]
      level: "high"
      priority: 10
```

### 环境变量

| 配置路径 | 环境变量 |
|---------|---------|
| `agent.model` | `THRYVE_AGENT__MODEL` |
| `agent.temperature` | `THRYVE_AGENT__TEMPERATURE` |
| `providers.openai.api_key` | `THRYVE_PROVIDERS__OPENAI__API_KEY` |
