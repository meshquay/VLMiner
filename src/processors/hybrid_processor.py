"""
Hybrid Processor - Pipeline + VLM 混合处理器

结合 MinerU Pipeline (快速布局) + 可选 VLM (精准增强)
"""

import time
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass
from loguru import logger

from .block_extractor import BlockExtractor, ExtractedBlock
from .mineru_handler_v2 import MinerUHandler, MinerUResult
from src.vlm.base import VLMRequest, VLMResponse, VLMCapability
from src.vlm.registry import VLMRegistry


@dataclass
class HybridConfig:
    """混合处理配置"""
    # MinerU Pipeline 配置
    use_pipeline: bool = True
    parse_method: str = 'auto'  # auto / txt / ocr
    
    # VLM 增强配置
    enable_vlm_formula: bool = True  # VLM 增强公式
    enable_vlm_table: bool = True    # VLM 增强表格
    enable_vlm_image_desc: bool = False  # VLM 图片描述
    
    vlm_provider: str = "gemini"  # gemini / mineru / none
    vlm_model: str = "gemini-2.0-flash-exp"
    
    # Gemini 提示词（复用之前的）
    formula_prompt: str = """请将图片中的数学公式识别为LaTeX格式。
    
规则:
1. 只返回LaTeX代码，不要任何解释
2. 行内公式不需要\\[\\]包裹
3. 保持原有的空格和格式
4. 如果是多行公式，使用aligned环境"""
    
    table_prompt: str = """请将图片中的表格转换为Markdown格式。

规则:
1. 使用标准Markdown表格语法
2. 保持原表格的结构和对齐
3. 如果有合并单元格，尽量用文本说明
4. 不要添加额外的解释"""
    
    image_desc_prompt: str = """请用中文简洁描述这张图片的内容，重点关注：
1. 图表类型（如折线图、柱状图）
2. 主要数据和趋势
3. 关键信息

限制在100字以内。"""


@dataclass
class HybridResult:
    """混合处理结果"""
    success: bool
    output_dir: Path
    
    # MinerU Pipeline 输出
    mineru_result: Optional[MinerUResult] = None
    
    # VLM 增强统计
    enhanced_blocks: int = 0
    formula_enhanced: int = 0
    table_enhanced: int = 0
    image_described: int = 0
    
    # 最终输出
    final_markdown_path: Optional[Path] = None
    images_dir: Optional[Path] = None
    
    # 性能统计
    pipeline_time: float = 0.0
    vlm_time: float = 0.0
    total_time: float = 0.0
    
    error_message: Optional[str] = None


class HybridProcessor:
    """
    混合处理器
    
    工作流程：
    1. MinerU Pipeline 快速提取布局 (YOLO + OCR)
    2. BlockExtractor 提取需要增强的块
    3. VLM 对关键块进行二次识别（公式/表格）
    4. 整合结果，生成最终 Markdown
    """
    
    def __init__(self, config: Optional[HybridConfig] = None):
        self.config = config or HybridConfig()
        self.logger = logger
        
        # 初始化组件
        self.mineru_handler = MinerUHandler(
            prefer_version=None,
            backend="auto"  # 会自动选择 pipeline（如果未安装 VLM）
        )
        self.block_extractor = BlockExtractor()
        
        # 初始化 VLM（如果需要）
        self.vlm_provider = None
        if self.config.vlm_provider != "none":
            try:
                self.vlm_provider = VLMRegistry.get_provider(
                    self.config.vlm_provider,
                    model_name=self.config.vlm_model
                )
                self.logger.info(f"✅ VLM 提供商初始化: {self.config.vlm_provider}")
            except Exception as e:
                self.logger.warning(f"⚠️  VLM 初始化失败: {e}")
    
    def process(
        self,
        pdf_path: Path,
        output_dir: Path,
        **kwargs
    ) -> HybridResult:
        """
        混合处理 PDF
        
        Args:
            pdf_path: PDF 文件路径
            output_dir: 输出目录
            **kwargs: 额外配置
        
        Returns:
            HybridResult: 处理结果
        """
        start_time = time.time()
        
        try:
            self.logger.info(f"🔬 混合处理模式启动: {pdf_path.name}")
            self.logger.info(
                f"   Pipeline: ✅ | VLM: {self.config.vlm_provider} "
                f"(公式: {'✅' if self.config.enable_vlm_formula else '❌'}, "
                f"表格: {'✅' if self.config.enable_vlm_table else '❌'})"
            )
            
            # ============ 阶段 1: MinerU Pipeline ============
            self.logger.info("📄 阶段1: MinerU Pipeline 布局检测...")
            pipeline_start = time.time()
            
            mineru_result = self.mineru_handler.process_pdf(
                pdf_path=pdf_path,
                output_dir=output_dir,
                lang='ch',
                parse_method=self.config.parse_method,
                formula_enable=False,  # Pipeline 不识别公式，留给 VLM
                table_enable=False,    # Pipeline 不识别表格，留给 VLM
                backend='pipeline'     # 强制使用 Pipeline
            )
            
            pipeline_time = time.time() - pipeline_start
            
            if not mineru_result.success:
                raise Exception(f"Pipeline 处理失败: {mineru_result.error_message}")
            
            self.logger.info(f"✅ Pipeline 完成 ({pipeline_time:.2f}s)")
            
            # ============ 阶段 2: 提取需要 VLM 增强的块 ============
            if self.vlm_provider is None:
                self.logger.info("⏭️  跳过 VLM 增强（未配置）")
                return HybridResult(
                    success=True,
                    output_dir=output_dir,
                    mineru_result=mineru_result,
                    pipeline_time=pipeline_time,
                    total_time=time.time() - start_time,
                    final_markdown_path=mineru_result.markdown_path
                )
            
            self.logger.info("🔍 阶段2: 提取需要增强的块...")
            
            # 确定提取哪些类型
            extract_types = []
            if self.config.enable_vlm_formula:
                extract_types.extend(['equation', 'interline_equation'])
            if self.config.enable_vlm_table:
                extract_types.append('table')
            if self.config.enable_vlm_image_desc:
                extract_types.extend(['image', 'figure'])
            
            if not extract_types:
                self.logger.info("⏭️  无需 VLM 增强")
                return HybridResult(
                    success=True,
                    output_dir=output_dir,
                    mineru_result=mineru_result,
                    pipeline_time=pipeline_time,
                    total_time=time.time() - start_time,
                    final_markdown_path=mineru_result.markdown_path
                )
            
            blocks = self.block_extractor.extract_blocks_from_middle_json(
                middle_json_path=mineru_result.middle_json_path,
                pdf_path=pdf_path,
                block_types=extract_types
            )
            
            self.logger.info(f"📦 提取 {len(blocks)} 个块待增强")
            
            # ============ 阶段 3: VLM 增强 ============
            self.logger.info(f"🤖 阶段3: VLM 增强 (提供商: {self.config.vlm_provider})...")
            vlm_start = time.time()
            
            enhanced_count = 0
            formula_count = 0
            table_count = 0
            image_desc_count = 0
            
            for block in blocks:
                try:
                    enhanced_content = self._enhance_block_with_vlm(block)
                    
                    if enhanced_content:
                        block.original_content = enhanced_content
                        enhanced_count += 1
                        
                        if block.block_type in ['equation', 'interline_equation']:
                            formula_count += 1
                        elif block.block_type == 'table':
                            table_count += 1
                        elif block.block_type in ['image', 'figure']:
                            image_desc_count += 1
                
                except Exception as e:
                    self.logger.warning(f"块增强失败 {block.block_id}: {e}")
            
            vlm_time = time.time() - vlm_start
            
            self.logger.info(
                f"✅ VLM 增强完成 ({vlm_time:.2f}s)\n"
                f"   增强: {enhanced_count}/{len(blocks)} | "
                f"公式: {formula_count} | 表格: {table_count} | 图片: {image_desc_count}"
            )
            
            # ============ 阶段 4: 整合结果 ============
            # TODO: 将 VLM 增强的内容写回 middle.json/content_list.json
            # 然后重新生成 Markdown
            
            total_time = time.time() - start_time
            
            return HybridResult(
                success=True,
                output_dir=output_dir,
                mineru_result=mineru_result,
                enhanced_blocks=enhanced_count,
                formula_enhanced=formula_count,
                table_enhanced=table_count,
                image_described=image_desc_count,
                pipeline_time=pipeline_time,
                vlm_time=vlm_time,
                total_time=total_time,
                final_markdown_path=mineru_result.markdown_path
            )
        
        except Exception as e:
            self.logger.error(f"混合处理失败: {e}")
            return HybridResult(
                success=False,
                output_dir=output_dir,
                error_message=str(e),
                total_time=time.time() - start_time
            )
    
    def _enhance_block_with_vlm(self, block: ExtractedBlock) -> Optional[str]:
        """使用 VLM 增强单个块"""
        if not block.image or not self.vlm_provider:
            return None
        
        # 确定任务类型和提示词
        if block.block_type in ['equation', 'interline_equation']:
            capability = VLMCapability.FORMULA_RECOGNITION
            prompt = self.config.formula_prompt
        elif block.block_type == 'table':
            capability = VLMCapability.TABLE_EXTRACTION
            prompt = self.config.table_prompt
        elif block.block_type in ['image', 'figure']:
            capability = VLMCapability.IMAGE_DESCRIPTION
            prompt = self.config.image_desc_prompt
        else:
            return None
        
        # 构建 VLM 请求
        request = VLMRequest(
            image=block.image,
            task=capability,
            context=prompt,
            metadata={
                'block_id': block.block_id,
                'page_num': block.page_num,
                'original_content': block.original_content
            }
        )
        
        # 调用 VLM
        try:
            if capability == VLMCapability.FORMULA_RECOGNITION:
                response = self.vlm_provider.process_formula(request)
            elif capability == VLMCapability.TABLE_EXTRACTION:
                response = self.vlm_provider.process_table(request)
            elif capability == VLMCapability.IMAGE_DESCRIPTION:
                response = self.vlm_provider.process_image_description(request)
            else:
                return None
            
            if response.success:
                self.logger.debug(f"✅ {block.block_id} 增强成功")
                return response.content
            else:
                self.logger.warning(f"❌ {block.block_id} 增强失败: {response.error_message}")
                return None
        
        except Exception as e:
            self.logger.warning(f"VLM 调用失败 {block.block_id}: {e}")
            return None


# 测试代码
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python hybrid_processor.py <pdf_file>")
        sys.exit(1)
    
    config = HybridConfig(
        vlm_provider="gemini",
        enable_vlm_formula=True,
        enable_vlm_table=True
    )
    
    processor = HybridProcessor(config)
    result = processor.process(
        pdf_path=Path(sys.argv[1]),
        output_dir=Path("output_hybrid")
    )
    
    print(f"\n处理结果:")
    print(f"  成功: {result.success}")
    print(f"  总耗时: {result.total_time:.2f}s")
    print(f"    - Pipeline: {result.pipeline_time:.2f}s")
    print(f"    - VLM: {result.vlm_time:.2f}s")
    print(f"  增强: {result.enhanced_blocks} 个块")

