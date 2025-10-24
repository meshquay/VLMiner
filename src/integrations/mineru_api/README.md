# MinerU API 接口层

版本无关的 MinerU API 抽象层，自动适配 MinerU 2.0 和 2.5。

---

## 🎯 设计目标

1. **版本无关**: 自动检测并适配不同版本的 MinerU
2. **统一接口**: 提供一致的 API，屏蔽版本差异
3. **易于维护**: MinerU 升级时最小化代码修改
4. **向后兼容**: 支持从 2.0 平滑迁移到 2.5

---

## 📦 模块结构

```
src/integrations/mineru_api/
├── __init__.py           # 导出接口
├── base.py               # 抽象基类
├── version_20.py         # MinerU 2.0.x 适配器
├── version_25.py         # MinerU 2.5.x 适配器
├── detector.py           # 自动版本检测
├── CHANGELOG.md          # API 变更记录
└── README.md             # 本文档
```

---

## 🚀 快速开始

### 基本使用

```python
from pathlib import Path
from src.integrations.mineru_api import MinerUAPIDetector, MinerUConfig

# 1. 自动检测可用版本（优先使用新版本）
api = MinerUAPIDetector.detect()

# 2. 读取 PDF
pdf_path = Path("example.pdf")
pdf_bytes = pdf_path.read_bytes()

# 3. 创建配置
config = MinerUConfig(
    output_dir=Path("output"),
    pdf_bytes=pdf_bytes,
    pdf_name=pdf_path.stem,
    lang='ch',
    backend='auto',  # 自动选择最佳 backend
)

# 4. 处理 PDF
result = api.parse_pdf(config)

# 5. 使用结果
if result.success:
    print(f"✅ 处理成功 (MinerU {result.version})")
    print(f"   Backend: {result.backend}")
    print(f"   输出: {result.output_dir}")
    print(f"   耗时: {result.processing_time:.2f}s")
    
    # 访问解析后的数据
    middle_json = result.middle_json
    content_list = result.content_list
    
    # 打印统计
    print(f"   页数: {len(middle_json['pdf_info'])}")
    print(f"   元素数: {len(content_list)}")
else:
    print(f"❌ 处理失败: {result.error_message}")
```

### 指定版本

```python
# 优先使用 2.5（如果不可用会自动降级）
api = MinerUAPIDetector.detect(prefer_version="2.5")

# 或优先使用 2.0
api = MinerUAPIDetector.detect(prefer_version="2.0")
```

### 检查可用版本

```python
# 获取所有可用版本
available = MinerUAPIDetector.get_all_available()
print(f"可用版本: {list(available.keys())}")

# 打印版本对比表格
MinerUAPIDetector.print_comparison()
```

---

## 📝 配置参数

### MinerUConfig 参数说明

```python
@dataclass
class MinerUConfig:
    # === 必需参数 ===
    output_dir: Path          # 输出目录
    pdf_bytes: bytes          # PDF 字节数据
    pdf_name: str             # PDF 文件名（不含扩展名）
    
    # === 通用参数 ===
    lang: str = 'ch'          # 语言: 'ch', 'en', 'auto'
    parse_method: str = 'auto' # 解析方法: 'auto', 'txt', 'ocr'
    formula_enable: bool = True  # 启用公式识别（仅 pipeline）
    table_enable: bool = True    # 启用表格识别（仅 pipeline）
    
    # === 输出控制 ===
    dump_md: bool = True           # 生成 Markdown
    dump_middle_json: bool = True  # 生成 middle.json
    dump_content_list: bool = True # 生成 content_list.json
    dump_layout_bbox: bool = False # 生成 layout.pdf（调试）
    dump_span_bbox: bool = False   # 生成 span.pdf（调试）
    
    # === v2.5 新增参数 ===
    backend: str = None       # 'pipeline' | 'vlm-vllm' | 'vlm-transformers' | 'vlm-client' | 'auto'
    server_url: str = None    # VLM 服务器地址（vlm-client 模式）
    gpu_memory_utilization: float = None  # GPU 内存利用率 (0.4-0.9)
    
    # === 扩展参数 ===
    extra_args: Dict = {}     # 其他参数
```

### Backend 选择指南

| Backend | 说明 | 适用场景 | GPU 需求 |
|---------|------|---------|---------|
| `'auto'` | 自动选择最佳 backend | 推荐 | 依情况 |
| `'pipeline'` | 传统 pipeline（兼容 v2.0） | 无 GPU / 测试 | 6GB（可选） |
| `'vlm-vllm'` | VLM + vLLM 加速 | 最高准确率 + 最快速度 | 8GB+ |
| `'vlm-transformers'` | VLM + HuggingFace | 兼容性好 | 8GB+ |
| `'vlm-client'` | 远程 VLM 服务器 | 分布式部署 | 无（客户端） |

---

## 📊 输出结果

### MinerUOutput 结构

```python
@dataclass
class MinerUOutput:
    # === 状态 ===
    success: bool             # 是否成功
    version: str              # MinerU 版本 ("2.0.6" or "2.5.4")
    backend: str              # 使用的 backend
    
    # === 输出路径 ===
    output_dir: Path          # 输出目录
    middle_json_path: Path    # middle.json 路径
    content_list_path: Path   # content_list.json 路径
    markdown_path: Path       # Markdown 输出路径
    images_dir: Path          # 图片目录
    
    # === 解析后的数据 ===
    middle_json: Dict         # 已解析的 middle.json
    content_list: List[Dict]  # 已解析的 content_list.json
    
    # === 性能指标 ===
    processing_time: float    # 处理时间（秒）
    
    # === 错误信息 ===
    error_message: str        # 错误信息（失败时）
    
    # === API 变化追踪（v2.5+） ===
    api_changes: Dict         # 使用的新特性
```

---

## 🔄 版本兼容性

### v2.0 → v2.5 迁移

```python
# === 旧代码（直接调用 mineru20） ===
from mineru20.cli.common import do_parse

do_parse(
    output_dir="output",
    pdf_file_names=["example"],
    pdf_bytes_list=[pdf_bytes],
    backend='pipeline',
    parse_method='auto',
    # ...
)

# === 新代码（使用接口层） ===
from src.integrations.mineru_api import MinerUAPIDetector, MinerUConfig

api = MinerUAPIDetector.detect()  # 自动适配版本

config = MinerUConfig(
    output_dir=Path("output"),
    pdf_bytes=pdf_bytes,
    pdf_name="example",
    backend='auto',  # 自动选择最佳 backend
)

result = api.parse_pdf(config)
```

**优势**:
- ✅ 自动适配 v2.0 和 v2.5
- ✅ 统一的输出格式
- ✅ 自动处理版本差异
- ✅ 便于未来升级

---

## 🧪 测试

运行接口层测试：

```bash
python tests/test_mineru_api_interface.py
```

测试内容：
1. ✅ 版本自动检测
2. ✅ 版本对比
3. ✅ API 信息获取
4. ✅ 配置创建和转换
5. ✅ 所有可用版本检测

---

## 📚 进阶用法

### 1. 获取 API 详细信息

```python
api = MinerUAPIDetector.detect()
info = api.get_api_info()

print(f"版本: {info['version']}")
print(f"包名: {info['package']}")
print(f"支持的 backends: {info['supported_backends']}")

if 'vlm_available' in info:
    if info['vlm_available']:
        print("✅ VLM 支持可用")
    else:
        print("❌ VLM 不可用，请安装: pip install mineru[vlm-vllm]")

# 查看特性支持
for feature, supported in info['features'].items():
    print(f"  {feature}: {'✅' if supported else '❌'}")
```

### 2. 使用 VLM backend

```python
config = MinerUConfig(
    output_dir=Path("output"),
    pdf_bytes=pdf_bytes,
    pdf_name="example",
    backend='vlm-vllm',  # 使用 VLM + vLLM
    gpu_memory_utilization=0.6,  # GPU 内存利用率
    # 注意：VLM 模式不需要 parse_method, formula_enable, table_enable
)

result = api.parse_pdf(config)

if result.api_changes:
    print(f"使用的新特性: {result.api_changes['new_features']}")
```

### 3. 远程服务器模式

```python
# 客户端配置
config = MinerUConfig(
    output_dir=Path("output"),
    pdf_bytes=pdf_bytes,
    pdf_name="example",
    backend='vlm-client',
    server_url='http://192.168.1.100:30000',  # VLM 服务器地址
)

result = api.parse_pdf(config)
```

### 4. 扩展参数

```python
config = MinerUConfig(
    output_dir=Path("output"),
    pdf_bytes=pdf_bytes,
    pdf_name="example",
    extra_args={
        'start_page_id': 0,      # 起始页
        'end_page_id': 10,       # 结束页
        # 其他 MinerU 支持的参数
    }
)
```

---

## ⚠️ 注意事项

### 1. Backend 选择

- `'auto'`: 自动选择（v2.5 优先 VLM，v2.0 使用 pipeline）
- 如果手动指定 backend，需确保该版本支持
- VLM backends 需要 8GB+ GPU

### 2. 参数适用性

| 参数 | pipeline | VLM |
|------|---------|-----|
| `parse_method` | ✅ 必需 | ❌ 不适用 |
| `formula_enable` | ✅ | ❌ |
| `table_enable` | ✅ | ❌ |
| `server_url` | ❌ | ✅ (vlm-client) |
| `gpu_memory_utilization` | ❌ | ✅ (vlm-vllm) |

### 3. 输出路径

- **Pipeline**: `{output_dir}/{pdf_name}/{parse_method}/`
- **VLM**: `{output_dir}/{pdf_name}/vlm/`

---

## 🔗 相关文档

- [变更日志](./CHANGELOG.md) - 详细的 API 变化记录
- [VLMiner 架构](../../../ARCHITECTURE.md) - 整体架构文档
- [MinerU 官方文档](https://opendatalab.github.io/MinerU/)

---

## 💡 最佳实践

1. **使用 `'auto'` backend**: 让系统自动选择最佳 backend
2. **检查 `result.success`**: 总是检查处理是否成功
3. **利用 `api_changes`**: 了解使用了哪些新特性
4. **版本检测**: 在应用启动时调用 `MinerUAPIDetector.print_comparison()` 显示可用版本

---

**维护**: VLMiner Team  
**最后更新**: 2025-10-23  
**版本**: 1.0.0

