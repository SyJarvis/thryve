# 阶段 1.4 计划：多模态支持（VLM + OCR）

## 1. 目标

在当前"部分后端支持图片输入"的基础上，形成清晰的多模态架构：

- 统一内容块模型（文本/图片/视频）
- VLM 原生通路
- OCR 过渡通路（可选）
- 策略选择（`vlm` / `ocr` / `auto`）

## 2. 现状分析

### 当前目录结构

```
src/thryve/
├── config/              # 配置系统 (1.1 已完成)
├── providers/           # LLM Provider
├── context/             # 上下文管理 (已有 TextPart, ImagePart)
├── agent/               # Agent 实现
├── graph/               # 图执行器
├── memory/              # 记忆系统
└── tools/               # 工具系统
```

### 当前能力

- `context/` 已有 `TextPart`、`ImagePart` 模型
- Provider 可处理图像输入（格式各自转换）

### 缺失项

- 无视频内容块
- 无独立 `MultimodalStrategy` 抽象层
- 无 OCR pipeline 与策略切换
- 无"媒体输入 -> 视觉模型优先"的统一路由协同

### 阶段依赖

- ⏳ 依赖 1.2: 路由层联动（媒体输入优先 VLM）
- ⏳ 依赖 1.3: Provider 能力探测 (`supports_vision`)

## 3. 交付物

### 目标目录结构

```
src/thryve/
├── context/             # 现有上下文
│   └── models.py       # 已包含 TextPart, ImagePart
├── multimodal/          # 新增多模态模块
│   ├── __init__.py
│   ├── models.py       # ContentBlock 等
│   ├── strategy.py     # 策略抽象与实现
│   └── ocr.py         # OCR Pipeline
└── ...
```

### 待实现

- 新增：
  - `src/thryve/multimodal/models.py`（ContentBlock 等）
  - `src/thryve/multimodal/strategy.py`（抽象与策略实现）
  - `src/thryve/multimodal/ocr.py`（OCRPipeline）
- 改造：
  - `src/thryve/context/models.py`（兼容新模型或桥接）
  - `src/thryve/thryve.py`（在构建消息前执行多模态策略）
  - Provider 层增加视觉能力探测接口
- 测试：
  - `tests/multimodal/test_vlm_strategy.py`
  - `tests/multimodal/test_ocr_strategy.py`
  - `tests/multimodal/test_auto_strategy.py`

## 4. 实施任务拆分

### T1. 统一内容模型

定义内容块：

- `text`
- `image_url`
- `image_base64`
- `video`（先支持 URL 或文件路径）

兼容策略：

- 保留 `TextPart/ImagePart`，内部映射到新 ContentBlock，减少破坏性变更。

### T2. 多模态策略模式

实现：

- `VLMStrategy`：直接透传媒体块给支持视觉的 Provider。
- `OCRStrategy`：媒体先 OCR -> 拼接文本 -> 走文本模型。
- `AutoStrategy`：根据配置和模型能力自动选策略。

### T3. OCR 管线

第一版建议：

- 预留接口，默认实现可选 `pytesseract`（按可选依赖安装）。
- 图片 OCR 为必做，视频 OCR 可先做"抽帧 + OCR"占位。

### T4. 与路由层联动

- 当输入含媒体且 `strategy=auto` 时：
  - 优先选择 vision=true 模型；
  - 无视觉模型时自动退化到 OCR 路径。

### T5. 观测与限制

- 明确图片大小、格式、数量限制配置。
- 记录策略选择日志（vlm/ocr/auto 分支命中）。

## 5. 验收标准

- [ ] 文本请求行为与阶段前一致。
- [ ] 图片请求在 VLM 模式下可直接出结果。
- [ ] 禁用 VLM 或无视觉模型时，OCR 模式可用。
- [ ] 策略切换仅改配置即可生效。

## 6. 测试清单

- [ ] 纯文本消息回归测试。
- [ ] 图像 URL/base64 输入测试。
- [ ] `auto` 模式在"有视觉模型/无视觉模型"两条路径都通过。
- [ ] OCR 失败场景（依赖缺失、识别空结果）有可读错误与回退行为。

## 7. 风险与应对

- 风险：不同 provider 多模态格式差异大。
  应对：将格式转换收敛在 provider 内部，策略层只处理语义模型。
- 风险：OCR 依赖安装复杂。
  应对：设为可选依赖，默认不强依赖；缺失时提示安装方案。

## 8. 配置文件示例

```yaml
# 多模态配置示例
providers:
  openai:
    models:
      - id: "gpt-4o"
        vision: true

multimodal:
  strategy: "auto"  # vlm | ocr | auto
  ocr:
    enabled: true
    languages: ["eng", "chi_sim"]
    fallback_to_vlm: true
```

## 9. ContentBlock 模型 (草案)

```python
from enum import Enum
from pydantic import BaseModel

class ContentType(str, Enum):
    TEXT = "text"
    IMAGE_URL = "image_url"
    IMAGE_BASE64 = "image_base64"
    VIDEO = "video"

class ContentBlock(BaseModel):
    type: ContentType
    text: str | None = None
    url: str | None = None
    base64: str | None = None
    mime_type: str | None = None
```
