# 阶段 1.3 计划：Provider 抽象统一

## 1. 目标

将当前 `BaseBackend + BackendAdapter` 形态，收敛到路线图中的统一 Provider 语义：

- `chat()`
- `chat_stream()`
- `embed()`
- `get_model_list()`（可选能力）
- `supports_vision(model)`（能力探测）

目标是"对上层稳定、对下层可扩展"。

## 2. 现状分析

### 当前目录结构

```
src/thryve/
├── config/              # 配置系统 (1.1 已完成)
├── providers/           # 现有 Provider 模块
│   ├── __init__.py
│   └── ...
├── agent/               # Agent 实现
├── context/             # 上下文管理
├── graph/               # 图执行器
├── memory/              # 记忆系统
└── tools/               # 工具系统
```

### 现状

- 当前 `providers/` 目录已存在
- 需要确认是否已有 Provider 抽象接口

### 原始旧架构（已废弃）

- 抽象层：`core/backends/base.py`（`generate/generate_async/generate_stream/embeddings`）
- 适配层：`core/backends/adapter.py`
- 实现层：OpenAI/Ollama/Transformers/LlamaCpp

### 当前问题

- 命名可能不统一（`generate` vs 路线图 `chat`）
- 同步/异步接口并存，调用方复杂度较高
- embedding 与 chat 逻辑耦合，但缺少统一能力声明与模型列表能力

## 3. 交付物

### 目标目录结构

```
src/thryve/providers/
├── __init__.py
├── base.py             # 统一 Provider 接口
├── registry.py         # Provider 注册表
├── models.py           # 响应/请求模型
├── openai/             # OpenAI Provider
├── ollama/             # Ollama Provider
└── ...
```

### 待实现

- 新增：
  - `src/thryve/providers/base.py` - 统一 Provider 接口
  - `src/thryve/providers/registry.py` - Provider 注册表
  - `src/thryve/providers/models.py` - 响应/请求模型
- 改造：
  - 现有 providers 实现迁移到新接口
  - `src/thryve/llm.py`、`src/thryve/embedding.py` 调用新接口
- 测试：
  - `tests/providers/test_provider_contract.py`
  - `tests/providers/test_openai_provider.py`
  - `tests/providers/test_ollama_provider.py`

## 4. 实施任务拆分

### T1. 定义统一协议

建议统一为 async-first：

- `async chat(...) -> LLMResponse`
- `async chat_stream(...) -> AsyncIterator[str]`
- `async embed(texts) -> list[list[float]]`

兼容策略：

- 提供同步包装器供现有调用链使用（`run_sync` 工具函数）。

### T2. 响应与消息模型对齐

统一 `LLMResponse`，明确：

- 文本内容
- tool_calls
- usage
- finish_reason
- provider/model 元数据

### T3. 迁移 OpenAI/Ollama 实现

- 提炼公共转换层（消息转换、工具 schema 转换）。
- `openai` 与 `ollama` 均实现统一 Provider 协议。
- 保留现有行为：工具调用、流式输出、embedding 能力。

### T4. 工厂与注册机制升级

- 从 `BackendFactory` 逐步迁移为 `ProviderRegistry`。
- 支持按 provider + model 组合创建实例。

### T5. 兼容层与弃用路径

- 旧 BackendAdapter 保留一段周期，内部转发到新 Provider。
- 标注弃用 warning，避免一次性 breaking change。

## 5. 验收标准

- [ ] `Thryve.chat/chat_async/chat_stream_async` 行为不回退。
- [ ] OpenAI/Ollama 回归通过（文本/流式/工具/embedding）。
- [ ] 新 Provider 可以最小成本接入（实现统一协议即可）。
- [ ] 旧接口仍可用并有明确迁移提示。

## 6. 测试清单

- [ ] 协议一致性测试（所有 provider 都满足 contract）。
- [ ] 流式输出结束条件和异常分支。
- [ ] 工具调用 round-trip（assistant tool_call -> tool message -> final answer）。
- [ ] 嵌入维度与空输入边界测试。

## 7. 风险与应对

- 风险：接口切换影响全链路。
  应对：采用"桥接 + 渐进迁移"，先兼容后替换。
- 风险：异步优先改造引入 event loop 问题。
  应对：集中封装 sync wrapper，避免业务层自行 `asyncio.run` 嵌套。

## 8. Provider 接口定义 (草案)

```python
class Provider(ABC):
    """统一 Provider 接口"""

    @abstractmethod
    async def chat(
        self,
        messages: list[Message],
        model: str | None = None,
        tools: list[Tool] | None = None,
        **kwargs
    ) -> LLMResponse:
        """同步聊天接口"""
        ...

    @abstractmethod
    async def chat_stream(
        self,
        messages: list[Message],
        model: str | None = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """流式聊天接口"""
        ...

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """嵌入接口"""
        ...

    def get_model_list(self) -> list[str]:
        """获取模型列表 (可选)"""
        ...

    def supports_vision(self, model: str) -> bool:
        """检测模型是否支持视觉 (可选)"""
        ...
```
