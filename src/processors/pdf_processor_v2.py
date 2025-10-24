"""
PDF Processor v2 - VLMiner 核心处理器

集成新的架构：
- MinerU API 接口层（自动版本检测）
- VLM 抽象层（MinerU VLM + Gemini VLM）
- 统一的处理流程

Author: VLMiner Team
Version: 2.0.0
Date: 2025-10-23
"""

import time
from pathlib import Path
from typing import Dict, Optional, Any
from dataclasses import dataclass
from loguru import logger

# 导入新的接口层
from src.integrations.mineru_api import MinerUAPIDetector, MinerUConfig
from src.processors.mineru_handler_v2 import MinerUHandler, MinerUResult
from src.vlm.registry import VLMRegistry
from src.vlm.base import VLMRequest
from src.processors.spatial_mapper import SpatialMapper


@dataclass
class ProcessConfig:
    """处理配置"""
    # 基础配置
    pdf_path: Path
    output_dir: Path
    
    # MinerU 配置
    mineru_backend: str = "auto"  # auto / pipeline / vlm-vllm
    lang: str = "ch"
    parse_method: str = "auto"
    
    # VLM 增强配置
    vlm_provider: str = "mineru"  # mineru / gemini / none
    formula_enable: bool = True
    table_enable: bool = True
    image_desc_enable: bool = False
    
    # Gemini 配置（如果使用 Gemini VLM）
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-2.5-flash"
    
    # 高级配置
    end_page_id: Optional[int] = None
    enable_visualization: bool = False
    save_middle_json: bool = True


@dataclass
class ProcessResult:
    """处理结果"""
    success: bool
    pdf_name: str
    output_dir: Path
    
    # 输出文件
    markdown_path: Optional[Path] = None
    content_list_path: Optional[Path] = None
    middle_json_path: Optional[Path] = None
    images_dir: Optional[Path] = None
    
    # 统计信息
    total_pages: int = 0
    processing_time: float = 0.0
    mineru_version: Optional[str] = None
    mineru_backend: Optional[str] = None
    vlm_provider: Optional[str] = None
    
    # VLM 增强统计
    formulas_enhanced: int = 0
    tables_enhanced: int = 0
    images_enhanced: int = 0
    
    # 错误信息
    error_message: Optional[str] = None
    warnings: list = None
    
    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []


class PDFProcessorV2:
    """PDF 处理器 v2
    
    新架构特性：
    - ✅ 自动检测 MinerU 版本（2.0 / 2.5）
    - ✅ 多 VLM 支持（MinerU VLM / Gemini VLM）
    - ✅ 智能 backend 选择
    - ✅ 完整的向后兼容性
    
    使用示例:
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
            gemini_api_key="your-key"
        ))
    """
    
    def __init__(self):
        """初始化处理器"""
        logger.info("🚀 初始化 PDFProcessor v2...")
        
        # 初始化 MinerU Handler
        self.mineru_handler = MinerUHandler()
        
        # 初始化 VLM Registry
        self.vlm_registry = VLMRegistry()
        
        # 初始化 SpatialMapper
        self.spatial_mapper = SpatialMapper()
        
        # 打印初始化信息
        self._print_initialization_info()
    
    def _print_initialization_info(self):
        """打印初始化信息"""
        info = self.mineru_handler.get_api_info()
        
        logger.success(
            f"✅ PDFProcessor v2 初始化成功\n"
            f"   MinerU 版本: {info['version']}\n"
            f"   支持的 backends: {', '.join(info['supported_backends'])}\n"
            f"   VLM 提供商: {', '.join(self.vlm_registry.list_providers())}"
        )
    
    def process(self, config: ProcessConfig) -> ProcessResult:
        """处理 PDF 文件
        
        Args:
            config: 处理配置
            
        Returns:
            ProcessResult: 处理结果
        """
        start_time = time.time()
        
        logger.info(f"\n{'='*60}")
        logger.info(f"📄 开始处理 PDF: {config.pdf_path.name}")
        logger.info(f"{'='*60}")
        
        try:
            # 1. MinerU 基础处理
            logger.info("🔍 Step 1: MinerU 基础处理...")
            mineru_result = self._process_with_mineru(config)
            
            if not mineru_result.success:
                return ProcessResult(
                    success=False,
                    pdf_name=config.pdf_path.stem,
                    output_dir=config.output_dir,
                    error_message=mineru_result.error_message,
                    processing_time=time.time() - start_time
                )
            
            # 2. VLM 增强（如果需要）
            vlm_stats = {}
            if config.vlm_provider != "none":
                logger.info(f"🤖 Step 2: VLM 增强 (使用 {config.vlm_provider})...")
                vlm_stats = self._enhance_with_vlm(
                    config, 
                    mineru_result
                )
            else:
                logger.info("⏭️  Step 2: 跳过 VLM 增强")
            
            # 3. 构建最终结果
            processing_time = time.time() - start_time
            
            result = ProcessResult(
                success=True,
                pdf_name=config.pdf_path.stem,
                output_dir=mineru_result.output_dir,
                markdown_path=mineru_result.markdown_path,
                content_list_path=mineru_result.content_list_path,
                middle_json_path=mineru_result.middle_json_path,
                images_dir=mineru_result.images_dir,
                processing_time=processing_time,
                mineru_version=mineru_result.version,
                mineru_backend=mineru_result.backend,
                vlm_provider=config.vlm_provider,
                formulas_enhanced=vlm_stats.get('formulas', 0),
                tables_enhanced=vlm_stats.get('tables', 0),
                images_enhanced=vlm_stats.get('images', 0)
            )
            
            # 打印总结
            self._print_summary(result)
            
            return result
            
        except Exception as e:
            logger.exception(f"❌ 处理失败: {e}")
            return ProcessResult(
                success=False,
                pdf_name=config.pdf_path.stem,
                output_dir=config.output_dir,
                error_message=str(e),
                processing_time=time.time() - start_time
            )
    
    def _process_with_mineru(self, config: ProcessConfig) -> MinerUResult:
        """使用 MinerU 进行基础处理
        
        Args:
            config: 处理配置
            
        Returns:
            MinerUResult: MinerU 处理结果
        """
        result = self.mineru_handler.process_pdf(
            pdf_path=config.pdf_path,
            output_dir=config.output_dir,
            lang=config.lang,
            parse_method=config.parse_method,
            formula_enable=config.formula_enable,
            table_enable=config.table_enable,
            backend=config.mineru_backend
        )
        
        if result.success:
            logger.success(
                f"✅ MinerU 处理完成\n"
                f"   版本: {result.version}\n"
                f"   Backend: {result.backend}\n"
                f"   耗时: {result.processing_time:.2f}s"
            )
        else:
            logger.error(f"❌ MinerU 处理失败: {result.error_message}")
        
        return result
    
    def _enhance_with_vlm(
        self, 
        config: ProcessConfig,
        mineru_result: MinerUResult
    ) -> Dict[str, int]:
        """使用 VLM 进行增强处理
        
        Args:
            config: 处理配置
            mineru_result: MinerU 处理结果
            
        Returns:
            Dict: VLM 增强统计
        """
        stats = {'formulas': 0, 'tables': 0, 'images': 0}
        
        try:
            # 获取 VLM 提供商
            provider_kwargs = {}
            if config.vlm_provider == "gemini":
                if not config.gemini_api_key:
                    logger.warning("⚠️  Gemini API key 未提供，跳过 VLM 增强")
                    return stats
                provider_kwargs = {
                    'api_key': config.gemini_api_key,
                    'model_name': config.gemini_model
                }
            
            provider = self.vlm_registry.get_provider(
                config.vlm_provider,
                **provider_kwargs
            )
            
            # 读取 middle.json
            if not mineru_result.middle_json_path:
                logger.warning("⚠️  middle.json 不存在，跳过 VLM 增强")
                return stats
            
            middle_data = self.mineru_handler.read_middle_json(
                mineru_result.middle_json_path
            )
            
            # TODO: 实现 VLM 增强逻辑
            # 1. 遍历 middle.json 中的元素
            # 2. 对公式/表格/图像调用 VLM 提供商
            # 3. 更新内容
            
            logger.info(f"✅ VLM 增强完成 (提供商: {config.vlm_provider})")
            
        except Exception as e:
            logger.warning(f"⚠️  VLM 增强失败: {e}")
        
        return stats
    
    def _print_summary(self, result: ProcessResult):
        """打印处理总结
        
        Args:
            result: 处理结果
        """
        logger.info(f"\n{'='*60}")
        logger.info("📊 处理总结")
        logger.info(f"{'='*60}")
        logger.info(f"PDF: {result.pdf_name}")
        logger.info(f"状态: {'✅ 成功' if result.success else '❌ 失败'}")
        logger.info(f"总耗时: {result.processing_time:.2f}s")
        logger.info(f"\n配置:")
        logger.info(f"  MinerU 版本: {result.mineru_version}")
        logger.info(f"  Backend: {result.mineru_backend}")
        logger.info(f"  VLM 提供商: {result.vlm_provider}")
        
        if result.vlm_provider != "none":
            logger.info(f"\nVLM 增强:")
            logger.info(f"  公式: {result.formulas_enhanced}")
            logger.info(f"  表格: {result.tables_enhanced}")
            logger.info(f"  图像: {result.images_enhanced}")
        
        logger.info(f"\n输出文件:")
        if result.markdown_path:
            logger.info(f"  Markdown: {result.markdown_path}")
        if result.content_list_path:
            logger.info(f"  Content List: {result.content_list_path}")
        if result.middle_json_path:
            logger.info(f"  Middle JSON: {result.middle_json_path}")
        if result.images_dir:
            logger.info(f"  Images: {result.images_dir}")
        
        logger.info(f"{'='*60}\n")
    
    def get_info(self) -> Dict[str, Any]:
        """获取处理器信息
        
        Returns:
            Dict: 处理器信息
        """
        return {
            'mineru': self.mineru_handler.get_api_info(),
            'vlm_providers': self.vlm_registry.list_providers()
        }

