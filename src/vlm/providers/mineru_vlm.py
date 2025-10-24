"""
MinerU VLM 提供商

基于 MinerU 2.5 的免费本地 VLM 模型

注意：
- 使用 LLMScheduler 管理单例模型和并发
- 避免多线程重复加载模型导致 OOM
"""

import time
from typing import Optional
from PIL import Image
from loguru import logger

from ..base import (
    VLMProvider,
    VLMRequest,
    VLMResponse,
    VLMCapability,
    VLMModelInfo,
)
from ..llm_scheduler import LLMScheduler


class MinerUVLMProvider(VLMProvider):
    """MinerU VLM 提供商
    
    使用 MinerU2.5-1.2B 模型进行文档元素识别
    
    特点:
    - 完全免费
    - 本地部署
    - SOTA 性能（超越 Gemini 2.5 Pro）
    - 端到端处理
    
    配置参数:
        backend: str = 'vlm-vllm-engine'  # vlm-vllm-engine / vlm-transformers / vlm-http-client
        model_path: str = None  # 模型路径（None表示自动下载）
        server_url: str = None  # 服务器地址（vlm-client模式）
        gpu_memory_utilization: float = 0.6  # GPU内存利用率
    """
    
    PROVIDER_NAME = "mineru"
    
    def __init__(
        self,
        backend: str = 'vllm-engine',
        model_path: Optional[str] = None,
        server_url: Optional[str] = None,
        gpu_memory_utilization: float = 0.6,
        **kwargs
    ):
        """初始化 MinerU VLM 提供商
        
        Args:
            backend: VLM backend类型 (transformers/vllm-engine/http-client)
            model_path: 模型路径（None自动下载）
            server_url: 服务器地址（client模式）
            gpu_memory_utilization: GPU内存利用率
            **kwargs: 额外参数
        """
        super().__init__(
            backend=backend,
            model_path=model_path,
            server_url=server_url,
            gpu_memory_utilization=gpu_memory_utilization,
            **kwargs
        )
        
        self.backend = backend
        self.model_path = model_path
        self.server_url = server_url
        self.gpu_memory = gpu_memory_utilization
        
        # 使用 LLMScheduler（单例 + 并发控制）
        self._scheduler = None
        self._available = None
        self._error_message = None
        
        # 错误统计
        self._error_stats = {
            'tensor_error': 0,
            'oom_error': 0,
            'empty_result': 0,
            'other_error': 0,
            'total_requests': 0,
            'success_count': 0
        }
    
    def _init_scheduler(self):
        """初始化 LLM 调度器（单例 + 并发控制）"""
        if self._scheduler is not None:
            return True
        
        if self._available is False:
            return False
        
        try:
            logger.info(f"🔄 初始化 MinerU VLM 调度器 (backend={self.backend})...")
            
            # 定义模型加载器
            def model_loader(**kwargs):
                from mineru.backend.vlm.vlm_analyze import ModelSingleton
                return ModelSingleton().get_model(
                    backend=self.backend,
                    model_path=self.model_path,
                    server_url=self.server_url,
                    **kwargs
                )
            
            # 初始化调度器（单例）
            self._scheduler = LLMScheduler.get_instance(
                model_loader=model_loader,
                max_concurrent=None,  # 自动根据显存计算
                vram_threshold=0.85,
                gpu_memory_utilization=self.gpu_memory
            )
            
            self._available = True
            logger.success(f"✅ MinerU VLM 调度器初始化成功")
            return True
            
        except ImportError as e:
            self._available = False
            self._error_message = (
                f"MinerU VLM 不可用: {str(e)}\n"
                "请安装: pip install mineru[vlm-vllm-engine] 或 pip install -e MinerU25/"
            )
            logger.error(self._error_message)
            return False
        
        except Exception as e:
            self._available = False
            self._error_message = f"MinerU VLM 调度器初始化失败: {str(e)}"
            logger.error(self._error_message)
            return False
    
    def get_model_info(self) -> VLMModelInfo:
        """获取模型信息"""
        return VLMModelInfo(
            provider="mineru",
            model_name="MinerU2.5-1.2B",
            version="2.5.4",
            capabilities=[
                VLMCapability.FORMULA_RECOGNITION,
                VLMCapability.TABLE_EXTRACTION,
                VLMCapability.OCR,
                VLMCapability.DOCUMENT_LAYOUT,
            ],
            cost_per_image=0.0,  # 免费
            free=True,
            requires_gpu=True,
            min_vram_gb=8.0,
            supports_local=True,
            supports_remote=self.backend == 'vlm-client',
            avg_latency_ms=200.0,  # 单张图片约200ms (vLLM加速)
            max_batch_size=8
        )
    
    def process(self, request: VLMRequest) -> VLMResponse:
        """处理 VLM 请求
        
        Args:
            request: VLM请求
            
        Returns:
            VLMResponse: 处理结果
        """
        # 初始化调度器（单例）
        if not self._init_scheduler():
            return VLMResponse(
                success=False,
                content="",
                provider=self.PROVIDER_NAME,
                model_name="MinerU2.5-1.2B",
                error_message=self._error_message or "VLM 调度器初始化失败"
            )
        
        start_time = time.time()
        self._error_stats['total_requests'] += 1
        
        try:
            # 图片预检查
            image = request.image
            if isinstance(image, str):
                from PIL import Image
                image = Image.open(image).convert('RGB')
            
            # 检查图片尺寸（MinerU VLM 对极端尺寸敏感）
            width, height = image.size
            
            # 过滤异常图片
            if width < 10 or height < 10:
                self._error_stats['other_error'] += 1
                return VLMResponse(
                    success=False,
                    content="",
                    provider=self.PROVIDER_NAME,
                    model_name="MinerU2.5-1.2B",
                    processing_time=time.time() - start_time,
                    error_message=f"图片尺寸过小: {width}x{height}"
                )
            
            # 尺寸过大时缩放（避免 OOM）
            max_size = 4096
            if width > max_size or height > max_size:
                scale = min(max_size / width, max_size / height)
                new_size = (int(width * scale), int(height * scale))
                logger.debug(f"缩放图片: {width}x{height} -> {new_size[0]}x{new_size[1]}")
                image = image.resize(new_size, Image.Resampling.LANCZOS)
            
            # 使用调度器推理（自动并发控制）
            # MinerU VLM 使用 batch_two_step_extract
            images = [image]
            results = self._scheduler.infer(images=images)
            
            # 解析结果
            if not results or len(results) == 0:
                self._error_stats['empty_result'] += 1
                return VLMResponse(
                    success=False,
                    content="",
                    provider=self.PROVIDER_NAME,
                    model_name="MinerU2.5-1.2B",
                    processing_time=time.time() - start_time,
                    error_message="VLM 返回空结果"
                )
            
            result = results[0]
            
            # 根据任务类型提取相应内容
            response = self._parse_result(result, request.task, request.metadata)
            response.processing_time = time.time() - start_time
            response.cost = 0.0  # 免费
            
            # 更新统计
            if response.success:
                self._error_stats['success_count'] += 1
            
            self._update_cost(0.0)
            self._record_call(request, response)
            
            # 定期输出统计（每100次请求）
            if self._error_stats['total_requests'] % 100 == 0:
                self._log_error_stats()
            
            return response
            
        except Exception as e:
            processing_time = time.time() - start_time
            error_str = str(e)
            
            # 识别特定错误类型
            if "Sizes of tensors must match" in error_str:
                error_type = "模型 tensor 错误"
                self._error_stats['tensor_error'] += 1
                # 这是模型内部错误，通常由图片内容/格式触发
                logger.debug(f"⚠️ {error_type}: 图片可能包含模型无法处理的特征")
            elif "CUDA out of memory" in error_str or "OOM" in error_str:
                error_type = "显存不足"
                self._error_stats['oom_error'] += 1
            else:
                error_type = "未知错误"
                self._error_stats['other_error'] += 1
            
            error_msg = f"MinerU VLM {error_type}: {error_str}"
            logger.error(error_msg)
            
            return VLMResponse(
                success=False,
                content="",
                provider=self.PROVIDER_NAME,
                model_name="MinerU2.5-1.2B",
                processing_time=processing_time,
                error_message=error_msg
            )
    
    def _log_error_stats(self):
        """输出错误统计"""
        total = self._error_stats['total_requests']
        success = self._error_stats['success_count']
        tensor_err = self._error_stats['tensor_error']
        oom_err = self._error_stats['oom_error']
        empty_err = self._error_stats['empty_result']
        other_err = self._error_stats['other_error']
        
        success_rate = (success / total * 100) if total > 0 else 0
        
        logger.info("=" * 60)
        logger.info(f"📊 MinerU VLM 错误统计 (共 {total} 次请求)")
        logger.info(f"  ✅ 成功: {success} ({success_rate:.1f}%)")
        logger.info(f"  ❌ Tensor 错误: {tensor_err} ({tensor_err/total*100:.1f}%)")
        logger.info(f"  ❌ OOM 错误: {oom_err} ({oom_err/total*100:.1f}%)")
        logger.info(f"  ❌ 空结果: {empty_err} ({empty_err/total*100:.1f}%)")
        logger.info(f"  ❌ 其他错误: {other_err} ({other_err/total*100:.1f}%)")
        logger.info("=" * 60)
    
    def process_formula(self, request: VLMRequest) -> VLMResponse:
        """处理公式识别请求"""
        request.task = VLMCapability.FORMULA_RECOGNITION
        return self.process(request)
    
    def process_table(self, request: VLMRequest) -> VLMResponse:
        """处理表格提取请求"""
        request.task = VLMCapability.TABLE_EXTRACTION
        return self.process(request)
    
    def process_image_description(self, request: VLMRequest) -> VLMResponse:
        """处理图像描述请求"""
        request.task = VLMCapability.IMAGE_DESCRIPTION
        return self.process(request)
    
    def process_classification(self, request: VLMRequest) -> VLMResponse:
        """处理图像分类请求"""
        request.task = VLMCapability.IMAGE_CLASSIFICATION
        return self.process(request)
    
    def _parse_result(
        self,
        result: list,
        task: VLMCapability,
        metadata: dict
    ) -> VLMResponse:
        """解析 MinerU VLM 的输出结果
        
        Args:
            result: MinerU VLM 返回的结果（单页的 blocks 列表）
            task: 任务类型
            metadata: 元数据
            
        Returns:
            VLMResponse: 解析后的响应
        """
        # MinerU VLM 返回的是单页的 blocks 列表
        # 每个 block 是一个 dict，包含 type, bbox, content 等字段
        
        # result 本身就是 page_blocks（列表）
        if not isinstance(result, list):
            logger.warning(f"期望 result 是 list，实际是 {type(result)}")
            return VLMResponse(
                success=False,
                content="",
                provider=self.PROVIDER_NAME,
                model_name="MinerU2.5-1.2B",
                error_message=f"返回格式错误: {type(result)}"
            )
        
        page_blocks = result
        
        if task == VLMCapability.FORMULA_RECOGNITION:
            # 提取公式
            formulas = [
                block for block in page_blocks
                if isinstance(block, dict) and block.get('type') in ['equation', 'interline_equation', 'inline_equation']
            ]
            
            if not formulas:
                logger.debug("MinerU VLM 未检测到公式块")
                return VLMResponse(
                    success=False,
                    content="",
                    provider=self.PROVIDER_NAME,
                    model_name="MinerU2.5-1.2B",
                    error_message="未检测到公式"
                )
            
            # 取第一个公式（或合并所有公式）
            for formula in formulas:
                if not isinstance(formula, dict):
                    continue
                
                latex = formula.get('content', '').strip()
                if latex:
                    logger.debug(f"✅ 识别到公式: {latex[:50]}...")
                    return VLMResponse(
                        success=True,
                        content=latex,
                        latex_formula=latex,
                        confidence=formula.get('score', 0.9),
                        provider=self.PROVIDER_NAME,
                        model_name="MinerU2.5-1.2B"
                    )
            
            # 检测到公式块但内容为空
            logger.debug(f"⚠️ 检测到 {len(formulas)} 个公式块，但内容均为空")
            return VLMResponse(
                success=False,
                content="",
                provider=self.PROVIDER_NAME,
                model_name="MinerU2.5-1.2B",
                error_message=f"检测到 {len(formulas)} 个公式块，但内容为空"
            )
        
        elif task == VLMCapability.TABLE_EXTRACTION:
            # 提取表格
            tables = [
                block for block in page_blocks
                if isinstance(block, dict) and block.get('type') == 'table'
            ]
            
            if not tables:
                logger.debug("MinerU VLM 未检测到表格块")
                return VLMResponse(
                    success=False,
                    content="",
                    provider=self.PROVIDER_NAME,
                    model_name="MinerU2.5-1.2B",
                    error_message="未检测到表格"
                )
            
            # 取第一个表格
            for table in tables:
                if not isinstance(table, dict):
                    continue
                
                html_content = table.get('content', '').strip()
                if not html_content:
                    continue
                
                logger.debug(f"✅ 识别到表格: {html_content[:100]}...")
                
                # 转换为 Markdown（如果需要）
                output_format = metadata.get('output_format', 'markdown')
                if output_format == 'markdown':
                    # 简单的 HTML -> Markdown 转换
                    markdown = self._html_to_markdown(html_content)
                    return VLMResponse(
                        success=True,
                        content=markdown,
                        table_html=html_content,
                        table_markdown=markdown,
                        confidence=table.get('score', 0.92),
                        provider=self.PROVIDER_NAME,
                        model_name="MinerU2.5-1.2B"
                    )
                else:
                    return VLMResponse(
                        success=True,
                        content=html_content,
                        table_html=html_content,
                        confidence=table.get('score', 0.92),
                        provider=self.PROVIDER_NAME,
                        model_name="MinerU2.5-1.2B"
                    )
            
            # 检测到表格块但内容为空
            logger.debug(f"⚠️ 检测到 {len(tables)} 个表格块，但内容均为空")
            return VLMResponse(
                success=False,
                content="",
                provider=self.PROVIDER_NAME,
                model_name="MinerU2.5-1.2B",
                error_message=f"检测到 {len(tables)} 个表格块，但内容为空"
            )
        
        elif task == VLMCapability.OCR:
            # 提取所有文本
            text_blocks = [
                block for block in page_blocks
                if isinstance(block, dict) and block.get('type') in ['text', 'title', 'paragraph']
            ]
            
            text_content = '\n'.join(
                block.get('content', '').strip() for block in text_blocks if block.get('content')
            ).strip()
            
            return VLMResponse(
                success=True,
                content=text_content,
                ocr_text=text_content,
                confidence=0.95,
                provider=self.PROVIDER_NAME,
                model_name="MinerU2.5-1.2B"
            )
        
        elif task == VLMCapability.IMAGE_DESCRIPTION:
            # ⚠️ MinerU VLM 专注于文档结构理解，不适合通用图像描述
            # 它会把裁剪图片本身识别为 "1个图片"，缺乏语义描述能力
            # 对于图像描述任务，建议使用 Gemini VLM
            
            # 提取所有文本内容作为简单描述
            text_blocks = []
            for block in page_blocks:
                if isinstance(block, dict):
                    block_type = block.get('type', 'unknown')
                    content = block.get('content', '').strip()
                    
                    # 收集文本内容
                    if content and block_type in ['text', 'paragraph', 'title']:
                        text_blocks.append(content)
            
            # 如果有文本，返回文本作为描述
            if text_blocks:
                description = ' '.join(text_blocks[:3])  # 最多前3段
                if len(description) > 200:
                    description = description[:200] + '...'
                
                logger.debug(f"✅ 提取到文本描述: {description[:50]}...")
                return VLMResponse(
                    success=True,
                    content=description,
                    image_description=description,
                    confidence=0.6,  # 较低置信度（因为不是真正的图像描述）
                    provider=self.PROVIDER_NAME,
                    model_name="MinerU2.5-1.2B"
                )
            
            # 无有效文本，返回失败（建议 fallback 到 Gemini）
            logger.debug("⚠️ MinerU VLM 不适合图像描述任务，建议使用 Gemini VLM")
            return VLMResponse(
                success=False,
                content="",
                provider=self.PROVIDER_NAME,
                model_name="MinerU2.5-1.2B",
                error_message="MinerU VLM 不支持通用图像描述，请使用 Gemini VLM"
            )
        
        elif task == VLMCapability.IMAGE_CLASSIFICATION:
            # 基于检测到的 block 类型进行分类
            # 优先级：公式 > 表格 > 图像 > 文本
            
            # 统计各类元素
            has_formula = False
            has_table = False
            has_image = False
            has_text = False
            
            for block in page_blocks:
                if isinstance(block, dict):
                    block_type = block.get('type', '')
                    if block_type in ['equation', 'interline_equation', 'inline_equation']:
                        has_formula = True
                    elif block_type == 'table':
                        has_table = True
                    elif block_type == 'image':
                        has_image = True
                    elif block_type in ['text', 'paragraph', 'title']:
                        has_text = True
            
            # 按优先级分类
            if has_formula:
                classification = 'formula'
                confidence = 0.95
            elif has_table:
                classification = 'table'
                confidence = 0.95
            elif has_image:
                classification = 'image'
                confidence = 0.9
            elif has_text:
                classification = 'text'
                confidence = 0.85
            else:
                # 无法识别
                classification = 'unknown'
                confidence = 0.3
            
            return VLMResponse(
                success=True,
                content=classification,
                classification=classification,
                confidence=confidence,
                provider=self.PROVIDER_NAME,
                model_name="MinerU2.5-1.2B"
            )
        
        else:
            # 不支持的任务
            return VLMResponse(
                success=False,
                content="",
                provider=self.PROVIDER_NAME,
                model_name="MinerU2.5-1.2B",
                error_message=f"MinerU VLM 不支持任务: {task.value}"
            )
    
    def _html_to_markdown(self, html: str) -> str:
        """简单的 HTML 表格转 Markdown
        
        注意：这是一个简化实现，实际应该使用专门的库
        """
        # 移除HTML标签的简单实现
        # 实际项目中应该使用 html2text 等库
        import re
        
        # 保留表格结构（简化版）
        if '<table' in html.lower():
            # 简单替换（实际需要更复杂的解析）
            markdown = html
            markdown = re.sub(r'<table[^>]*>', '', markdown)
            markdown = re.sub(r'</table>', '', markdown)
            markdown = re.sub(r'<thead[^>]*>', '', markdown)
            markdown = re.sub(r'</thead>', '', markdown)
            markdown = re.sub(r'<tbody[^>]*>', '', markdown)
            markdown = re.sub(r'</tbody>', '', markdown)
            markdown = re.sub(r'<tr[^>]*>', '', markdown)
            markdown = re.sub(r'</tr>', '\n', markdown)
            markdown = re.sub(r'<th[^>]*>', '| ', markdown)
            markdown = re.sub(r'</th>', ' ', markdown)
            markdown = re.sub(r'<td[^>]*>', '| ', markdown)
            markdown = re.sub(r'</td>', ' ', markdown)
            return markdown.strip()
        
        return html

