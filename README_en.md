# Thryve

[中文](README.md) | English

A modular Python framework for multi-LLM agents, tool calling, context management, and DAG workflows. Thryve unifies multiple backends (OpenAI, Ollama, etc.), tools, memory, and agents behind a single API.

## Features

- **Multi-backend LLM/VLM**: OpenAI (chat, vision, function calling, embeddings), Ollama; stubs for llama.cpp and Transformers
- **Unified messages**: Text + image (multimodal), tool calls and results
- **Tool system**: Define tools with `@tool` or `Tool`, register and execute; OpenAI/Anthropic format converters
- **Agent loop**: Reactive cycle (LLM → tool calls → observe → repeat) with doom-loop detection
- **Context management**: Message history, token budget, checkpoints, truncate/summarize compression
- **Memory**: Short-term + long-term storage (SQLite), hybrid search (keyword + optional vector)
- **DAG workflows**: Graph with topological sort, `LLMNode` / `AgentNode` / `ToolNode`, layer-parallel execution

## Installation

```bash
pip install thryve
```

Optional extras:

```bash
pip install thryve[dev]        # pytest, pytest-asyncio
pip install thryve[all]        # aiosqlite, tiktoken
pip install thryve[transformers]  # HuggingFace Transformers backend
pip install thryve[llama]       # llama-cpp-python backend
```

## Quick Start

### 1. Basic chat

Set your API key and use the default config:

```bash
export OPENAI_API_KEY=sk-...
```

```python
from thryve import Thryve, ThryveConfig

config = ThryveConfig.from_env()  # reads OPENAI_API_KEY, THRYVE_* vars
thryve = Thryve(config)
reply = thryve.chat("What is 2 + 2?")  # synchronous, returns str
print(reply)
```

### 2. Chat with explicit config

```python
from thryve import Thryve, ThryveConfig, LLMConfig

config = ThryveConfig(
    llm=LLMConfig(
        backend="openai",
        model="gpt-4o-mini",
        api_key="sk-...",
        temperature=0.7,
    )
)
thryve = Thryve(config)
reply = thryve.chat("Hello!")
```

### 3. Agent with tools

Register tools and run an agent that can call them:

```python
from thryve import Thryve, ThryveConfig, tool

@tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

thryve = Thryve(ThryveConfig.from_env())
thryve.register_tool(add)
result = thryve.chat_with_agent("What is 3 + 5?")
print(result.final_response)
print(result.stop_reason)  # e.g. COMPLETED
```

### 4. DAG workflow

Build a graph and run it:

```python
from thryve import Thryve, ThryveConfig, Graph, FunctionNode

async def step_a(inputs):
    return inputs.get("x", 0) + 1

async def step_b(inputs):
    return inputs.get("step_a", 0) * 2

thryve = Thryve(ThryveConfig.from_env())
g = Graph()
g.chain(
    FunctionNode("step_a", step_a),
    FunctionNode("step_b", step_b),
)
outputs = thryve.execute_graph(g, {"x": 10})
print(outputs["step_a"])  # 11
print(outputs["step_b"])  # 22
```

### 5. Memory and introspection

```python
thryve.add_to_memory("User prefers dark mode.", permanent=False)
chunks = thryve.search_memory("dark mode", top_k=5)
info = thryve.get_llm_info()  # provider, model, supports_vision, supports_tools
```

## Sync vs Async

All public methods are **synchronous by default** and can be used directly in the REPL or plain scripts. Async variants use the `_async` suffix.

| Sync (default) | Async | Description |
|---|---|---|
| `chat(message)` | `chat_async(message)` | Chat |
| `chat_stream(message, callback=...)` | `chat_stream_async(message)` | Streaming chat |
| `chat_with_agent(message)` | `chat_with_agent_async(message)` | Agent chat |
| `execute_graph(graph, inputs)` | `execute_graph_async(graph, inputs)` | DAG workflow |

```python
# Sync (default, direct call)
reply = thryve.chat("Hello")

# Async (inside async def)
reply = await thryve.chat_async("Hello")
```

## Streaming

`chat()` / `chat_async()` wait for the full reply before returning. For incremental output, use the streaming methods:

**Sync streaming** (default):

```python
reply = thryve.chat_stream(
    "What is an LLM?",
    callback=lambda c: print(c, end="", flush=True),
)
print()  # newline
# reply is still the full reply string
```

**Async streaming**:

```python
async for chunk in thryve.chat_stream_async("What is an LLM?"):
    print(chunk, end="", flush=True)
```

## Configuration

- **From env**: `ThryveConfig.from_env()` uses `OPENAI_API_KEY`, `THRYVE_LLM_MODEL`, `THRYVE_LLM_BACKEND`, `THRYVE_MEMORY_PATH`, etc.
- **From file**: `ThryveConfig.from_file("config.json")` for JSON config.
- **Merge**: `config.merge(other)` to override with another config.

### EmbeddingConfig (memory vector search)

Embedding is used for **memory** semantic search: vectors are generated when writing to memory, and search uses a hybrid of vector + keyword recall. If embedding is not configured or init fails, memory falls back to **keyword-only search** and still works.

**Pass via ThryveConfig:**

```python
from thryve import Thryve, ThryveConfig, LLMConfig, EmbeddingConfig

config = ThryveConfig(
    llm=LLMConfig(backend="openai", model="gpt-4o-mini", api_key="sk-..."),
    embedding=EmbeddingConfig(
        backend="openai",
        model="text-embedding-3-small",
        api_key="sk-...",           # can share with LLM
        base_url=None,              # optional, custom API URL
        dimensions=None,            # optional, vector dimensions
    ),
)
thryve = Thryve(config)
# search_memory() will use vector + keyword hybrid search
```

**Environment variables** (read by `ThryveConfig.from_env()`):

| Variable | Description | Default |
|------|------|------|
| `THRYVE_EMBEDDING_BACKEND` | Backend, e.g. `openai` | `openai` |
| `THRYVE_EMBEDDING_MODEL` | Model name | `text-embedding-3-small` |
| `THRYVE_EMBEDDING_API_KEY` | API Key, falls back to `OPENAI_API_KEY` | - |
| `THRYVE_EMBEDDING_BASE_URL` | Custom base URL | - |

**JSON config example** (`ThryveConfig.from_file("config.json")`):

```json
{
  "llm": { "backend": "openai", "model": "gpt-4o-mini" },
  "embedding": {
    "backend": "openai",
    "model": "text-embedding-3-small",
    "api_key": "sk-..."
  }
}
```

If `embedding` is not set or the backend is unavailable, Thryve logs a WARNING; memory still works with keyword-only search.

## Project structure

```
src/thryve/
  thryve.py       # Thryve main entry
  llm.py          # LLM facade
  config.py       # ThryveConfig, LLMConfig, EmbeddingConfig, MemoryConfig, AgentConfig
  core/
    backends/     # OpenAI, Ollama, llama_capp (stub), transformers (stub)
    tools/        # Tool, ToolRegistry, ToolExecutor, @tool
    agent/        # Agent, AgentLoop, MultiAgentOrchestrator
    context/      # ContextManager, checkpoints, compression
    memory/       # MemoryManager, SQLiteStorage, HybridSearcher
    graph/        # Graph, Node, GraphExecutor
```

## License

MIT License
