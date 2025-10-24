# VLMiner 架构文档
**VLMiner** 是原项目 *Geminer* 的重大升级版本，引入了多 VLM 支持架构，允许用户在不同的 Vision Language Models (VLMs) 之间灵活切换，实现成本优化和性能平衡。

## 📋 目录

- [核心改进](#核心改进)
- [架构概览](#架构概览)
- [核心模块详解](#核心模块详解)
- [处理流程](#处理流程)
- [性能对比](#性能对比)
- [使用示例](#使用示例)
- [部署指南](#部署指南)
- [迁移指南](#迁移指南)
- [未来规划](#未来规划)

---

## 核心改进

| 改进点 | Geminer (v1.x) | VLMiner (v2.0) |
|--------|---------------|----------------|
| **MinerU 版本** | 2.0.6 (固定) | 自动检测 2.0 / 2.5 |
| **VLM 支持** | Gemini (单一) | MinerU VLM + Gemini + OpenAI (多选) |
| **成本** | 全程付费 API | 可免费 (MinerU VLM) |
| **API 抽象** | ❌ 无 | ✅ 统一接口层 |
| **模块化** | 部分 | ✅ 完全模块化 |
| **架构模式** | 单一管道 | 多 VLM 提供商 + 混合处理 |
| **本地部署** | ❌ 不支持 | ✅ 完全支持 |
| **并发控制** | 固定 | ✅ 动态调整 |

---

## 📐 架构概览

```
VLMiner v2.0 架构图
═════════════════════════════════════════════════════════════════

┌─────────────────────────────────────────────────────────────┐
│                       📄 PDF Input                           │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ↓
              ┌────────────────────────┐
              │   PDFProcessor         │  ← 主协调器
              │  (pdf_processor.py)    │
              └────────────┬───────────┘
                           │
          ┌────────────────┴────────────────┐
          │                                 │
          ↓                                 ↓
┌─────────────────────┐         ┌──────────────────────┐
│  MinerU API Layer   │         │    VLM Layer         │
│  (integrations/)    │         │    (vlm/)            │
└──────────┬──────────┘         └──────────┬───────────┘
           │                               │
    ┌──────┴──────┐              ┌─────────┴──────────────┐
    ↓             ↓              ↓         ↓              ↓
┌────────┐  ┌────────┐    ┌─────────┐ ┌────────┐ ┌──────────┐
│MinerU  │  │MinerU  │    │ MinerU  │ │Gemini  │ │ OpenAI   │
│ v2.0   │  │ v2.5   │    │  VLM    │ │  VLM   │ │   VLM    │
│Pipeline│  │Pipeline│    │Provider │ │Provider│ │ Provider │
└────────┘  └────────┘    └─────────┘ └────────┘ └──────────┘
    │           │              │           │           │
    └───────────┴──────────────┴───────────┴───────────┘
                           │
                           ↓
              ┌────────────────────────┐
              │   VLM Dispatcher       │ ← VLM 调度器
              │  (vlm_dispatcher.py)   │
              └────────────┬───────────┘
                           │
                           ↓
              ┌────────────────────────┐
              │   Spatial Mapper       │ ← 空间映射
              │  (spatial_mapper.py)   │
              └────────────┬───────────┘
                           │
                           ↓
              ┌────────────────────────┐
              │  Document Builder      │ ← 文档构建
              └────────────┬───────────┘
                           │
                           ↓
              ┌────────────────────────┐
              │   📄 Markdown Output   │
              └────────────────────────┘
```

---

## 🗂️ 核心模块详解

### Phase 1: MinerU API 接口层 ✅

**目录**: `src/integrations/mineru_api/`

| 文件 | 功能 | 行数 |
|------|------|------|
| `base.py` | 抽象基类和数据模型 | ~200 |
| `version_20.py` | MinerU 2.0.6 适配器 | ~250 |
| `version_25.py` | MinerU 2.5.4 适配器 | ~280 |
| `detector.py` | 自动版本检测 | ~150 |
| `CHANGELOG.md` | 版本对比文档 | - |
| `README.md` | 使用文档 | - |

**核心类**:
- `MinerUAPIBase`: 抽象基类，定义统一接口
- `MinerUConfig`: 配置数据类
- `MinerUOutput`: 输出数据类
- `MinerUAPI20`: v2.0 实现
- `MinerUAPI25`: v2.5 实现
- `MinerUAPIDetector`: 自动检测器

**关键特性**:
- ✅ 自动检测可用的 MinerU 版本
- ✅ 统一的 API 调用接口
- ✅ 向后兼容 v2.0
- ✅ 支持 v2.5 的新特性（VLM backend）

---

### Phase 2: VLM 抽象层 ✅

**目录**: `src/vlm/`

| 文件 | 功能 | 行数 |
|------|------|------|
| `base.py` | VLM 抽象基类 | ~150 |
| `registry.py` | 提供商注册表 | ~200 |
| `providers/mineru_vlm.py` | MinerU VLM 提供商 | ~380 |
| `providers/gemini_vlm.py` | Gemini VLM 提供商 | ~450 |

**核心类**:
- `VLMProvider`: VLM 提供商抽象基类
- `VLMRequest`: VLM 请求数据类
- `VLMResponse`: VLM 响应数据类
- `VLMRegistry`: 提供商注册和管理
- `MinerUVLMProvider`: MinerU VLM 实现
- `GeminiVLMProvider`: Gemini VLM 实现

**支持的任务类型**:
- ✅ `FORMULA`: 公式识别 (LaTeX)
- ✅ `TABLE`: 表格提取 (Markdown)
- ✅ `IMAGE_DESCRIPTION`: 图像描述
- ✅ `IMAGE_CLASSIFICATION`: 图像分类

**VLM 提供商对比**:

| 特性 | MinerU VLM | Gemini VLM | OpenAI VLM |
|------|-----------|-----------|-----------|
| **成本** | 🆓 免费 | 💰 付费 | 💰 付费 |
| **部署** | 本地 | 云端 | 云端/本地 |
| **速度** | ⚡⚡⚡ 快 (GPU) | ⚡ 中等 (API) | ⚡⚡ 较快 |
| **精度** | SOTA | 优秀 | 优秀 |
| **公式** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| **表格** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| **图像** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **上下文** | ❌ 无 | ✅ 强大 | ✅ 强大 |
| **本地模型** | ✅ | ❌ | ✅ (兼容 Ollama/vLLM) |

---

### Phase 3: 核心处理器更新 ✅

**更新的模块**:

| 模块 | 文件 | 更新内容 |
|------|------|---------|
| MinerU Handler | `mineru_handler_v2.py` | 使用新 API 接口层 |
| Spatial Mapper | `spatial_mapper.py` | 兼容 v2.5 新元素类型 |
| PDF Processor | `pdf_processor_v2.py` | 集成 VLM 抽象层 |

**新增元素类型** (v2.5):
- `HEADER`, `FOOTER`, `PAGE_NUMBER` - 页面元素
- `CODE`, `CODE_BODY`, `CODE_CAPTION` - 代码块
- `ALGORITHM` - 算法
- `PHONETIC` - 音标/读音
- `REF_TEXT` - 参考文献
- `ASIDE_TEXT` - 旁注文本
- `PAGE_FOOTNOTE` - 页面脚注

---

### Phase 4: Gradio WebUI v3 ✅

**文件**: `src/webui/gradio_ui_v3.py`

**新特性**:
- ✅ 多 VLM 引擎选择器 (MinerU / Gemini / OpenAI / None)
- ✅ 三种处理模式 (混合 / Pipeline Only / Pure VLM)
- ✅ Flash 风格进度条和实时日志
- ✅ 高级设置面板 (性能配置、模型参数、调试选项)
- ✅ 自动配置切换和参数验证
- ✅ 完整的下载功能 (Markdown / ZIP)

**界面布局**:

```
┌───────────────────────────────────────────────────────────┐
│            VLMiner - Vision Language Model Enhanced        │
│                  PDF Processing System                     │
├─────────────────────────┬─────────────────────────────────┤
│  📤 输入配置            │  📊 处理状态                     │
│  ├─ 文件/文件夹         │  ├─ Flash 进度条                 │
│  ├─ VLM 引擎选择        │  ├─ 当前任务                     │
│  │   • MinerU (本地)    │  ├─ 状态信息                     │
│  │   • Gemini (云端)    │  └─ 详细日志                     │
│  │   • OpenAI (兼容)    │                                  │
│  │   • 不使用           │  📥 输出文件                     │
│  ├─ 处理模式            │  ├─ Markdown 文件                │
│  │   • 混合模式 (推荐)  │  └─ ZIP 压缩包                   │
│  │   • Pipeline Only    │                                  │
│  │   • Pure VLM         │                                  │
│  ├─ 增强选项            │                                  │
│  │   • 公式识别         │                                  │
│  │   • 表格提取         │                                  │
│  │   • 图像描述         │                                  │
│  └─ 高级设置 (可折叠)  │                                  │
│      • 性能配置         │                                  │
│      • 模型参数         │                                  │
│      • 调试选项         │                                  │
│                         │                                  │
│  🚀 开始处理 | ⏸️ 取消  │                                  │
└─────────────────────────┴─────────────────────────────────┘
```

---

## 🔄 处理流程

### 1. 混合模式 (推荐) - Hybrid Processing

```
PDF Input
   ↓
MinerU Pipeline (快速布局检测)
   ├─ 文本提取
   ├─ 布局分析
   └─ 初步识别
   ↓
VLM Dispatcher (选择性增强)
   ├─ 公式 → VLM 识别 (LaTeX)
   ├─ 表格 → VLM 提取 (Markdown)
   └─ 图像 → VLM 描述
   ↓
Content Integration
   ↓
Markdown Output
```

**成本**: 🆓 免费 (MinerU VLM) / 💰 中等 (Gemini/OpenAI)  
**速度**: ⚡⚡ 快 (Pipeline) + ⚡ 中等 (VLM)  
**精度**: ⭐⭐⭐⭐⭐ (最佳平衡)  
**推荐场景**: 大多数文档，平衡速度和精度

### 2. Pipeline Only - 纯 OCR 模式

```
PDF Input
   ↓
MinerU Pipeline (完整处理)
   ├─ OCR 文本识别
   ├─ 布局检测
   ├─ 公式识别 (规则)
   └─ 表格识别 (规则)
   ↓
Markdown Output
```

**成本**: 🆓 完全免费  
**速度**: ⚡⚡⚡ 最快  
**精度**: ⭐⭐⭐ 基础  
**推荐场景**: 简单文档，追求速度

### 3. Pure VLM - 纯 VLM 模式

```
PDF Input
   ↓
MinerU VLM (整页推理)
   ├─ 全页布局分析
   ├─ 内容识别
   ├─ 公式/表格/图像处理
   └─ 结构化输出
   ↓
Markdown Output
```

**成本**: 🆓 免费 (MinerU VLM) / 💰💰 高 (Gemini/OpenAI)  
**速度**: 🐢 慢 (整页推理)  
**精度**: ⭐⭐⭐⭐⭐ 最高  
**推荐场景**: 复杂文档，追求精度

---

## 📊 性能对比

| 指标 | 混合模式 | Pipeline Only | Pure VLM |
|------|---------|--------------|---------|
| **公式识别** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **表格提取** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **图像描述** | ⭐⭐⭐⭐⭐ | ⭐ | ⭐⭐⭐⭐⭐ |
| **处理速度** | ⚡⚡ | ⚡⚡⚡ | ⚡ |
| **成本** | 🆓/💰 | 🆓 | 🆓/💰💰 |
| **离线支持** | ✅ (MinerU VLM) | ✅ | ✅ (MinerU VLM) |
| **推荐场景** | 通用文档 | 简单文档 | 复杂文档 |

### VLM 提供商性能对比

| 指标 | MinerU VLM | Gemini VLM | OpenAI VLM |
|------|-----------|-----------|-----------|
| **公式识别** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| **表格提取** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| **图像描述** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **处理速度** | ⚡⚡⚡ | ⚡ | ⚡⚡ |
| **成本** | 🆓 | 💰💰 | 💰 |
| **离线支持** | ✅ | ❌ | 部分 (本地模型) |
| **VRAM 需求** | 8GB+ | 无 | 无/8GB+ |

---

## 🛠️ 使用示例

### Python API

```python
from src.processors.pdf_processor_v2 import PDFProcessorV2, ProcessConfig

# 初始化处理器
processor = PDFProcessorV2()

# 使用 MinerU VLM (免费本地)
result = processor.process(ProcessConfig(
    pdf_path="document.pdf",
    output_dir="output",
    mineru_backend="vlm-vllm",
    vlm_provider="mineru"
))

# 使用 Gemini VLM (付费云端)
result = processor.process(ProcessConfig(
    pdf_path="document.pdf",
    output_dir="output",
    mineru_backend="pipeline",
    vlm_provider="gemini",
    gemini_api_key="your-api-key"
))
```

### WebUI

```bash
# 启动 WebUI
python src/webui/gradio_ui_v3.py
```




