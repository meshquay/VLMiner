# MinerU API 变更记录

本文档记录 MinerU 各版本之间的 API 变化，用于指导升级和迁移。

---

## 📊 版本总览

| 版本 | 发布日期 | 包名 | 主要特性 |
|------|---------|------|----------|
| 2.0.6 | 2025-06 | `mineru20` | Pipeline backend, 基础 OCR/公式/表格 |
| 2.5.4 | 2025-09 | `mineru` | VLM backend, 端到端处理, SOTA 性能 |

---

## 🆕 v2.5.4 新增特性

### 1. VLM Backend 支持 🔥

#### 新增 Backend 选项
```python
# v2.0: 仅支持 pipeline
do_parse(backend='pipeline', ...)

# v2.5: 支持 4 种 backend
do_parse(backend='pipeline', ...)        # 兼容模式
do_parse(backend='vlm-vllm', ...)        # VLM + vLLM 加速
do_parse(backend='vlm-transformers', ...) # VLM + Transformers
do_parse(backend='vlm-client', ...)       # 远程服务器客户端
```

#### VLM 模式特点
- ✅ **端到端处理**: 一个模型完成所有任务（OCR/公式/表格/布局）
- ✅ **SOTA 性能**: 准确率超越 Gemini 2.5 Pro, GPT-4o
- ✅ **1.2B 参数**: 轻量级但高性能
- ✅ **免费**: 完全开源免费

### 2. 新增 API 参数

```python
# VLM backend 专用参数
do_parse(
    backend='vlm-vllm',
    server_url='http://localhost:30000',  # 🆕 远程服务器地址
    gpu_memory_utilization=0.6,           # 🆕 GPU 内存利用率 (0.4-0.9)
    # ... 其他参数
)
```

| 参数 | 类型 | 默认值 | 说明 | 适用 Backend |
|------|-----|--------|------|-------------|
| `server_url` | str | None | VLM 服务器地址 | vlm-client |
| `gpu_memory_utilization` | float | 0.5 | GPU 内存利用率 | vlm-vllm, vlm-async-engine |

### 3. 输出格式增强

#### `middle.json` 新增字段

```diff
{
  "pdf_info": [
    {
      "layout_dets": [
        {
          "bbox": [x0, y0, x1, y1],
          "category_id": 3,
-         # v2.0: 仅这些字段
+         "type": "image",              # 🆕 字符串类型名
+         "content": "...",              # 🆕 直接包含内容
+         "angle": 0,                    # 🆕 旋转角度
          "score": 0.95
        }
      ]
    }
  ]
}
```

#### `content_list.json` 新增字段

```diff
[
  {
    "type": "text",
    "text": "正文内容",
    "page_idx": 0,
+   "bbox": [0, 100, 500, 150]  # 🆕 归一化坐标 (0-1000)
  },
  {
    "type": "equation",
    "img_path": "images/eq_0.jpg",
-   "text": "$$...$$",            # v2.0: 可能为空
+   "latex_text": "$$...$$",    # 🆕 VLM 生成，更准确
+   "mathml_text": "<math>...</math>",  # 🆕 MathML 格式
    "page_idx": 0
  }
]
```

#### 布局类型扩展

| 类型数量 | v2.0 | v2.5 |
|---------|------|------|
| 基础类型 | 8 种 | 16 种 |
| 新增类型 | - | header, footer, page_number, aside_text, page_footnote, code, algorithm, phonetic |

### 4. 性能提升

| 指标 | v2.0 Pipeline | v2.5 Pipeline | v2.5 VLM | 提升幅度 |
|------|--------------|--------------|----------|---------|
| 公式准确率 | 基准 | +5% | **+50%** | 🔥 |
| 表格准确率 | 基准 | +10% | **+40%** | 🔥 |
| 复杂表格支持 | ❌ | ⚠️ 部分 | ✅ **完全** | 🔥 |
| 处理速度 | 基准 | 相当 | -20% | ⚠️ 质量换速度 |
| GPU 需求 | 6GB | 6GB | **8GB** | - |

---

## 🔄 API 变化对比

### 包名变化

```python
# v2.0
from mineru20.cli.common import do_parse
from mineru20.utils.enum_class import MakeMode

# v2.5
from mineru.cli.common import do_parse  # 包名改变
from mineru.utils.enum_class import MakeMode
```

### 参数适用性

| 参数 | v2.0 Pipeline | v2.5 Pipeline | v2.5 VLM |
|------|--------------|--------------|----------|
| `parse_method` | ✅ 必需 | ✅ 必需 | ❌ 不适用 |
| `p_formula_enable` | ✅ 可选 | ✅ 可选 | ❌ 不适用 |
| `p_table_enable` | ✅ 可选 | ✅ 可选 | ❌ 不适用 |
| `backend` | ❌ | ✅ | ✅ 必需 |
| `server_url` | ❌ | ❌ | ✅ 可选 |
| `gpu_memory_utilization` | ❌ | ❌ | ✅ 可选 |

**说明**:
- VLM backend 是**端到端**处理，不需要 `parse_method`, `formula_enable`, `table_enable`
- Pipeline backend 在 v2.5 中**完全兼容** v2.0

### 输出路径变化

```python
# v2.0 & v2.5 Pipeline
output_path = "{output_dir}/{pdf_name}/{parse_method}/"

# v2.5 VLM
output_path = "{output_dir}/{pdf_name}/vlm/"
```

---

## 🚀 迁移指南

### 从 v2.0 迁移到 v2.5 (Pipeline 模式)

#### 最小迁移（仅改包名）

```diff
- from mineru20.cli.common import do_parse
- from mineru20.utils.enum_class import MakeMode
+ from mineru.cli.common import do_parse
+ from mineru.utils.enum_class import MakeMode

# 其他代码不变，完全兼容
do_parse(
    backend='pipeline',  # v2.5 仍然支持
    parse_method='auto',
    p_formula_enable=True,
    p_table_enable=True,
    # ... 其他参数
)
```

**说明**: v2.5 的 Pipeline backend **100% 兼容** v2.0，只需更改导入路径。

### 从 v2.0 升级到 v2.5 VLM 模式

```python
# v2.0 代码
from mineru20.cli.common import do_parse

do_parse(
    backend='pipeline',
    parse_method='auto',
    p_formula_enable=True,
    p_table_enable=True,
    # ...
)

# v2.5 VLM 代码 (推荐)
from mineru.cli.common import do_parse

do_parse(
    backend='vlm-vllm',  # 🆕 使用 VLM
    # ❌ 移除: parse_method, p_formula_enable, p_table_enable
    # ✅ 新增: VLM 参数
    gpu_memory_utilization=0.6,
    # ...
)
```

**优势**:
- ✅ 公式准确率 +50%
- ✅ 表格准确率 +40%
- ✅ 支持复杂表格
- ❌ 需要 8GB+ GPU

### 使用 VLMiner 的抽象层（推荐）

```python
# 使用 VLMiner 的版本无关接口
from src.integrations.mineru_api import MinerUAPIDetector, MinerUConfig

# 自动检测可用版本（优先 v2.5）
api = MinerUAPIDetector.detect()

# 统一的配置接口
config = MinerUConfig(
    output_dir=Path("output"),
    pdf_bytes=pdf_data,
    pdf_name="example",
    backend='auto',  # 自动选择最佳 backend
    # 其他参数...
)

# 统一的处理接口
result = api.parse_pdf(config)

# 统一的输出格式
if result.success:
    print(f"使用版本: {result.version}")
    print(f"Backend: {result.backend}")
    print(f"输出: {result.output_dir}")
    # 访问解析后的数据
    middle_json = result.middle_json
    content_list = result.content_list
```

**优势**:
- ✅ 版本无关，自动适配
- ✅ 统一的接口和数据格式
- ✅ 自动处理格式差异
- ✅ 便于未来升级

---

## ⚠️ 兼容性注意事项

### 1. 输出格式差异

虽然 v2.5 新增了字段，但**向后兼容** v2.0 的字段：

```python
# v2.0 代码仍然能读取 v2.5 输出
middle_json = json.load(open("output/middle.json"))
layout_dets = middle_json["pdf_info"][0]["layout_dets"]

# v2.0 使用的字段在 v2.5 中仍然存在
bbox = layout_dets[0]["bbox"]        # ✅ 兼容
category_id = layout_dets[0]["category_id"]  # ✅ 兼容

# 新字段可选使用
if "type" in layout_dets[0]:  # v2.5 新增
    element_type = layout_dets[0]["type"]
```

### 2. Backend 选择建议

| 场景 | 推荐 Backend | 原因 |
|------|-------------|------|
| 最高准确率 | `vlm-vllm` | SOTA 性能，速度最快 |
| GPU 内存受限 | `vlm-transformers` | 更省内存 |
| 无 GPU / 测试 | `pipeline` | CPU 可运行 |
| 分布式部署 | `vlm-client` | 集中式推理服务器 |

### 3. 成本考虑

| Backend | GPU 需求 | 推理速度 | 准确率 | 成本 |
|---------|---------|---------|--------|------|
| pipeline | 6GB | 基准 | 基准 | 低 |
| vlm-vllm | 8GB+ | 快 | 最高 | 中 |
| vlm-transformers | 8GB+ | 较慢 | 最高 | 中 |
| vlm-client | 无 (服务器端) | 取决于网络 | 最高 | 低 (客户端) |

---

## 📚 相关文档

- [VLMiner 架构文档](../../../ARCHITECTURE.md)
- [MinerU 2.5 官方文档](https://opendatalab.github.io/MinerU/)
- [VLM 提供商指南](../../vlm/PROVIDERS_GUIDE.md) *(计划中)*

---

## 🔗 快速参考

### v2.0 → v2.5 速查表

```python
# 包名
mineru20.cli.common → mineru.cli.common

# Backend
'pipeline' (v2.0)  → 'pipeline' | 'vlm-vllm' | 'vlm-transformers' | 'vlm-client' (v2.5)

# VLM 模式特点
- 端到端处理
- 不需要 parse_method, formula_enable, table_enable
- 新增 server_url, gpu_memory_utilization 参数

# 输出路径
{output}/{name}/{parse_method}/  (v2.0 & v2.5 pipeline)
{output}/{name}/vlm/             (v2.5 VLM)

# 输出格式
middle.json: 新增 type, content, angle 字段
content_list.json: 新增 bbox, latex_text 字段
```

---

**文档维护**: 随着 MinerU 更新持续维护  
**最后更新**: 2025-10-23  
**适用版本**: VLMiner 1.0.0-beta

