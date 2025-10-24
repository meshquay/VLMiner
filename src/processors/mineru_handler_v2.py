"""
MinerU Handler Module v2

使用新的 MinerU API 接口层的重构版本，支持：
- 自动版本检测（2.0 / 2.5）
- 统一的API调用
- VLM backend 支持
- 完整的向后兼容性

Author: VLMiner Team
Version: 2.0.0
Date: 2025-10-23
"""

import time
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass
from loguru import logger

# 导入新的接口层
from src.integrations.mineru_api import (
    MinerUAPIDetector,
    MinerUConfig,
    MinerUOutput as APIOutput
)


@dataclass
class MinerUResult:
    """MinerU 处理结果
    
    保留此数据类以确保向后兼容
    """
    success: bool
    output_dir: Path
    middle_json_path: Optional[Path] = None
    content_list_path: Optional[Path] = None
    markdown_path: Optional[Path] = None
    images_dir: Optional[Path] = None
    error_message: Optional[str] = None
    processing_time: float = 0.0
    
    # v2 新增字段
    version: Optional[str] = None  # MinerU 版本
    backend: Optional[str] = None  # 使用的 backend
    api_changes: Optional[Dict] = None  # API 变化


class MinerUHandler:
    """MinerU 处理器 v2
    
    使用新的 API 接口层，自动适配 MinerU 2.0 和 2.5
    
    主要改进:
    - ✅ 自动版本检测
    - ✅ 统一的 API 调用
    - ✅ 支持 VLM backend (2.5)
    - ✅ 完整向后兼容
    
    使用示例:
        # 自动检测版本
        handler = MinerUHandler()
        
        # 或指定优先版本
        handler = MinerUHandler(prefer_version="2.5")
        
        # 处理 PDF
        result = handler.process_pdf(
            pdf_path="document.pdf",
            output_dir="output",
            backend="auto"  # auto / pipeline / vlm-vllm-engine / vlm-transformers
        )
    """
    
    def __init__(
        self,
        prefer_version: Optional[str] = None,  # "2.0" or "2.5"
        backend: str = "auto",  # auto / pipeline / vlm-vllm-engine / vlm-transformers
        **config
    ):
        """初始化 MinerU Handler
        
        Args:
            prefer_version: 优先使用的版本 (None=自动, "2.0", "2.5")
            backend: 默认 backend ("auto" / "pipeline" / "vlm-vllm-engine" / "vlm-transformers")
            **config: 额外配置参数
        """
        self.backend = backend
        # 设置默认 batch_size（Windows 兼容性）
        self.config = config
        if 'batch_size' not in self.config:
            self.config['batch_size'] = 5  # RTX 5080/4090 推荐值
        
        # 自动检测可用的 MinerU 版本
        logger.info("🔍 初始化 MinerU Handler v2...")
        self.api = MinerUAPIDetector.detect(prefer_version)
        
        # 获取版本信息
        info = self.api.get_api_info()
        self.version = info['version']
        self.package = info['package']
        self.available = info['available']
        
        if self.available:
            logger.success(
                f"✅ MinerU Handler 初始化成功\n"
                f"   版本: {self.version}\n"
                f"   包: {self.package}\n"
                f"   支持的 backends: {info['supported_backends']}"
            )
        else:
            logger.warning(
                f"⚠️  MinerU Handler 初始化失败\n"
                f"   错误: {info.get('error', '未知错误')}"
            )
    
    def process_pdf(
        self,
        pdf_path: Path,
        output_dir: Path,
        lang: str = 'ch',
        parse_method: str = 'auto',
        formula_enable: bool = True,
        table_enable: bool = True,
        backend: Optional[str] = None,
        **kwargs
    ) -> MinerUResult:
        """处理 PDF 文件
        
        Args:
            pdf_path: PDF 文件路径
            output_dir: 输出目录
            lang: 语言 ('ch', 'en', 'auto')
            parse_method: 解析方法 ('auto', 'txt', 'ocr')
            formula_enable: 启用公式识别
            table_enable: 启用表格识别
            backend: Backend 类型 (None=使用默认)
            **kwargs: 额外参数
            
        Returns:
            MinerUResult: 处理结果
        """
        if not self.available:
            return MinerUResult(
                success=False,
                output_dir=output_dir,
                error_message="MinerU 不可用，请安装 MinerU"
            )
        
        # 确定使用的 backend
        use_backend = backend or self.backend
        
        # 如果是 auto，智能选择
        if use_backend == "auto":
            use_backend = self._select_backend()
        
        # 读取 PDF
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            return MinerUResult(
                success=False,
                output_dir=output_dir,
                error_message=f"PDF 文件不存在: {pdf_path}"
            )
        
        pdf_bytes = pdf_path.read_bytes()
        
        # 合并配置参数
        merged_kwargs = {**self.config, **kwargs}
        
        # 过滤掉 v1 兼容参数（这些参数不属于 MinerUConfig）
        v1_compat_params = ['config_path', 'device_mode', 'debug']
        for param in v1_compat_params:
            merged_kwargs.pop(param, None)
        
        # 将 enable_debug 映射为 MinerU 2.5 的参数
        if 'enable_debug' in merged_kwargs:
            enable_debug = merged_kwargs.pop('enable_debug')
            if enable_debug:
                merged_kwargs.setdefault('dump_layout_bbox', True)
                merged_kwargs.setdefault('dump_span_bbox', True)
        
        # MinerUConfig 支持的字段
        known_fields = {
            'dump_md', 'dump_middle_json', 'dump_content_list',
            'dump_layout_bbox', 'dump_span_bbox',
            'server_url', 'gpu_memory_utilization', 'batch_size'
        }
        
        # 分离已知字段和额外参数
        config_kwargs = {}
        extra_args = {}
        for key, value in merged_kwargs.items():
            if key in known_fields:
                config_kwargs[key] = value
            else:
                extra_args[key] = value
        
        # 如果有额外参数，添加到 extra_args
        if extra_args:
            config_kwargs['extra_args'] = extra_args
        
        # 🎯 性能优化：VLM 增强启用时禁用 Pipeline 对应模块（避免重复计算）
        vlm_provider = kwargs.get('vlm_provider', 'gemini')
        formula_processing = kwargs.get('formula_processing', False)
        table_processing = kwargs.get('table_processing', False)
        
        logger.debug(f"🔍 VLM 配置检查:")
        logger.debug(f"   - vlm_provider: {vlm_provider}")
        logger.debug(f"   - formula_processing: {formula_processing}")
        logger.debug(f"   - table_processing: {table_processing}")
        logger.debug(f"   - use_backend: {use_backend}")
        logger.debug(f"   - formula_enable (初始): {formula_enable}")
        logger.debug(f"   - table_enable (初始): {table_enable}")
        
        # 只要启用了 VLM 增强（任何 VLM），就禁用 Pipeline 对应模块
        # VLM 失败时会自动 fallback 到图片
        if use_backend == 'pipeline':
            if formula_processing and formula_enable:
                formula_enable = False
                logger.info(f"⚡ 禁用 Pipeline 公式识别 (将由 {vlm_provider.upper()} VLM 增强)")
            elif not formula_processing:
                logger.debug(f"   ℹ️  formula_processing=False，保持 Pipeline 公式识别")
            elif not formula_enable:
                logger.debug(f"   ℹ️  formula_enable 已经是 False")
            
            if table_processing and table_enable:
                table_enable = False
                logger.info(f"⚡ 禁用 Pipeline 表格识别 (将由 {vlm_provider.upper()} VLM 增强)")
            elif not table_processing:
                logger.debug(f"   ℹ️  table_processing=False，保持 Pipeline 表格识别")
            elif not table_enable:
                logger.debug(f"   ℹ️  table_enable 已经是 False")
        
        # 创建配置
        config = MinerUConfig(
            output_dir=Path(output_dir),
            pdf_bytes=pdf_bytes,
            pdf_name=pdf_path.stem,
            lang=lang,
            parse_method=parse_method,
            formula_enable=formula_enable,
            table_enable=table_enable,
            backend=use_backend,
            **config_kwargs
        )
        
        # 调用 API
        logger.info(f"📄 处理 PDF: {pdf_path.name}")
        api_result = self.api.parse_pdf(config)
        
        # 转换为 MinerUResult
        result = self._convert_result(api_result, output_dir)
        
        return result
    
    def _select_backend(self) -> str:
        """智能选择 backend
        
        Returns:
            str: 选择的 backend
        """
        info = self.api.get_api_info()
        
        # v2.5: 优先 VLM
        if self.version.startswith("2.5"):
            if info.get('vlm_available'):
                # Windows: 使用 transformers（兼容性好）
                # Linux: 可选 vllm-engine（性能好）
                logger.info("🤖 自动选择: vlm-transformers (MinerU 2.5 VLM, Windows兼容)")
                return "vlm-transformers"
            else:
                logger.info("⚙️  自动选择: pipeline (VLM 不可用)")
                return "pipeline"
        
        # v2.0: 只能 pipeline
        else:
            logger.info("⚙️  自动选择: pipeline (MinerU 2.0)")
            return "pipeline"
    
    def _convert_result(
        self,
        api_result: APIOutput,
        output_dir: Path
    ) -> MinerUResult:
        """转换 API 结果为 MinerUResult
        
        Args:
            api_result: API 输出
            output_dir: 输出目录
            
        Returns:
            MinerUResult: 转换后的结果
        """
        return MinerUResult(
            success=api_result.success,
            output_dir=api_result.output_dir or output_dir,
            middle_json_path=api_result.middle_json_path,
            content_list_path=api_result.content_list_path,
            markdown_path=api_result.markdown_path,
            images_dir=api_result.images_dir,
            error_message=api_result.error_message,
            processing_time=api_result.processing_time,
            # v2 新增
            version=api_result.version,
            backend=api_result.backend,
            api_changes=api_result.api_changes
        )
    
    def read_middle_json(self, middle_json_path: Path) -> Dict:
        """读取 middle.json
        
        Args:
            middle_json_path: middle.json 路径
            
        Returns:
            Dict: 解析后的数据
        """
        import json
        return json.loads(middle_json_path.read_text(encoding='utf-8'))
    
    def read_content_list(self, content_list_path: Path) -> list:
        """读取 content_list.json
        
        Args:
            content_list_path: content_list.json 路径
            
        Returns:
            List: 内容列表
        """
        import json
        return json.loads(content_list_path.read_text(encoding='utf-8'))
    
    def get_api_info(self) -> Dict[str, Any]:
        """获取 API 信息
        
        Returns:
            Dict: API 信息
        """
        return self.api.get_api_info()
    
    def print_info(self):
        """打印 Handler 信息"""
        info = self.get_api_info()
        
        print("\n" + "=" * 60)
        print("MinerU Handler v2 信息")
        print("=" * 60)
        print(f"版本: {info['version']}")
        print(f"包名: {info['package']}")
        print(f"可用: {'✅' if info['available'] else '❌'}")
        print(f"支持的 backends: {', '.join(info['supported_backends'])}")
        
        if 'vlm_available' in info:
            print(f"VLM 支持: {'✅' if info['vlm_available'] else '❌'}")
        
        print("\n特性:")
        for feature, supported in info.get('features', {}).items():
            status = "✅" if supported else "❌"
            print(f"  {status} {feature}")
        
        if 'improvements' in info:
            print("\n改进 (相比 v2.0):")
            for improvement in info['improvements']:
                print(f"  • {improvement}")
        
        print("=" * 60 + "\n")

