# 配置系统重构实现文档

## 概述

配置系统是 Thryve 框架的核心基础设施，负责统一管理框架的所有配置项。本文档记录了配置系统的重构实现，采用 Pydantic + Pydantic Settings 方案，实现类型安全的配置管理。

### 设计目标

- **类型安全**: 使用 Pydantic 进行配置验证和类型检查
- **环境变量支持**: 支持通过环境变量覆盖配置项
- **多格式支持**: 支持 YAML 和 JSON 配置文件
- **清晰的结构**: 嵌套配置通过 Pydantic 模型组织

---

## 目录结构

```
src/thryve/config/
├── __init__.py      # 导出所有配置类型和加载函数
├── schema.py        # 配置数据模型定义
└── loader.py        # 配置加载器实现
```

---

## 核心组件

### 1. schema.py - 配置数据模型

#### 根配置: `Config`

```python
class Config(BaseSettings):
    """Root configuration for the Thryve framework."""
```

`Config` 继承自 `BaseSettings`，支持以下特性:
- 环境变量前缀: `THRYVE_`
- 嵌套分隔符: `__` (双下划线)
- 额外字段: 忽略

##### 环境变量映射示例

| 配置路径 | 环境变量 |
|---------|---------|
| `agent.model` | `THRYVE_AGENT__MODEL` |
| `agent.temperature` | `THRYVE_AGENT__TEMPERATURE` |
| `providers.openai.api_key` | `THRYVE_PROVIDERS__OPENAI__API_KEY` |

#### 子配置模型

| 模型 | 用途 |
|------|------|
| `AgentConfig` | Agent 行为设置 (模型选择、token 限制、温度等) |
| `ProviderConfig` | LLM Provider 配置 (base_url, api_key, models) |
| `ModelConfig` | 单个模型的能力声明 (vision, tool, level) |
| `MemoryConfig` | 记忆子系统设置 (存储路径、保留天数、权重) |
| `ContextConfig` | 上下文窗口管理 (最大 token 数、压缩方式) |
| `RoutingConfig` | 模型路由配置 (自动路由、规则列表) |
| `RoutingRule` | 单条路由规则 (关键词、长度限制、优先级) |

---

### 2. loader.py - 配置加载器

```python
def load_config(path: str | Path | None = None) -> Config:
    """Load Config from YAML/JSON file, or from env vars only."""
```

#### 使用方式

**方式一: 使用默认配置**

```python
from thryve.config import load_config

config = load_config()  # 返回默认配置 + 环境变量覆盖
```

**方式二: 从文件加载**

```python
# YAML 配置文件
config = load_config("config.yaml")

# JSON 配置文件
config = load_config("config.json")
```

**配置文件示例 (YAML)**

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
    - keywords: ["code", "debug", "implement"]
      level: "high"
      priority: 10
    - keywords: ["simple", "quick"]
      min_length: 0
      max_length: 100
      level: "low"
      priority: 5
```

---

## 使用示例

### 基本用法

```python
from thryve.config import load_config, Config

# 加载配置
config = load_config("config.yaml")

# 访问配置
print(config.agent.model)           # "ollama/qwen3"
print(config.providers["openai"])   # ProviderConfig
print(config.memory.storage_path)   # "~/.thryve/data/memory.db"
```

### 使用环境变量覆盖

```bash
# 通过环境变量覆盖配置
export THRYVE_AGENT__MODEL="ollama/llama3"
export THRYVE_AGENT__TEMPERATURE=0.5
export THRYVE_PROVIDERS__OLLAMA__BASE_URL="http://localhost:11434"
```

```python
config = load_config("config.yaml")
# agent.model 会被环境变量覆盖为 "ollama/llama3"
# agent.temperature 会被覆盖为 0.5
```

### 仅使用默认配置

```python
# 不加载任何文件，只使用代码中的默认值
config = load_config()
```

---

## 配置项详解

### AgentConfig

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `model` | `str` | `"ollama/qwen3"` | 使用的模型标识符 |
| `max_tokens` | `int` | `8192` | 最大生成 token 数 |
| `temperature` | `float` | `0.7` | 采样温度 (0.0-2.0) |
| `max_tool_iterations` | `int` | `20` | Agent 最大工具调用次数 |

### MemoryConfig

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `storage_path` | `str` | `"~/.thryve/data/memory.db"` | 数据库存储路径 |
| `short_term_retention_days` | `int` | `7` | 短期记忆保留天数 |
| `vector_weight` | `float` | `0.7` | 向量搜索权重 (0.0-1.0) |
| `bm25_weight` | `float` | `0.3` | BM25 搜索权重 (0.0-1.0) |

### ContextConfig

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `max_tokens` | `int` | `8000` | 上下文窗口最大 token 数 |
| `compression` | `str` | `"truncate"` | 压缩方式 (truncate/summarize) |

### RoutingConfig

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `auto` | `bool` | `false` | 是否启用自动路由 |
| `rules` | `list[RoutingRule]` | `[]` | 路由规则列表 |

### RoutingRule

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `keywords` | `list[str]` | `[]` | 匹配关键词 |
| `min_length` | `int \| None` | `None` | 最小输入长度 |
| `max_length` | `int \| None` | `None` | 最大输入长度 |
| `level` | `str` | `"medium"` | 目标模型级别 (low/medium/high) |
| `priority` | `int` | `0` | 规则优先级 (越高越优先) |

---

## 依赖项

```toml
pydantic>=2.0
pydantic-settings>=2.0
pyyaml>=6.0
```

---

## 迁移指南

### 从旧配置迁移

如果之前使用的是字典或其他格式的配置文件，需要:

1. 将配置转换为 YAML 或 JSON 格式
2. 使用 `load_config()` 函数加载
3. 环境变量现在使用 `THRYVE_` 前缀和 `__` 分隔符

### 验证配置

```python
from thryve.config import load_config

# 加载配置时会自动验证类型
config = load_config("config.yaml")

# 如果配置无效，会抛出 ValidationError
```
