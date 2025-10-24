"""
Gemini VLM 提供商

基于 Google Gemini API 的云端 VLM 服务
"""

import time
from typing import Optional
from PIL import Image
import io
from loguru import logger

from ..base import (
    VLMProvider,
    VLMRequest,
    VLMResponse,
    VLMCapability,
    VLMModelInfo,
)

# 导入现有的 GeminiClient
from src.processors.gemini_client import GeminiClient, GeminiResponse


class GeminiVLMProvider(VLMProvider):
    """Gemini VLM 提供商
    
    使用 Google Gemini API 进行视觉理解
    
    特点:
    - 强大的上下文理解
    - 通用视觉能力
    - 无需本地 GPU
    - 按量计费
    
    配置参数:
        api_key: str  # Gemini API Key (必需)
        model_name: str = 'gemini-2.5-flash'  # 模型名称
        temperature: float = 0.0  # 温度参数
        max_tokens: int = 60000  # 最大 token 数
        max_retries: int = 3  # 最大重试次数
    """
    
    PROVIDER_NAME = "gemini"
    
    # Gemini 定价 (USD)
    PRICING = {
        "gemini-2.5-flash": {
            "cost_per_image": 0.00025,  # $0.00025 per image
            "cost_per_1k_tokens_input": 0.0001875,  # $0.0001875 per 1k tokens
            "cost_per_1k_tokens_output": 0.00075,  # $0.00075 per 1k tokens
        },
        "gemini-2.5-pro": {
            "cost_per_image": 0.0025,
            "cost_per_1k_tokens_input": 0.00125,
            "cost_per_1k_tokens_output": 0.005,
        }
    }
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = 'gemini-2.5-flash',
        temperature: float = 0.0,
        max_tokens: int = 60000,
        max_retries: int = 3,
        **kwargs
    ):
        """初始化 Gemini VLM 提供商
        
        Args:
            api_key: Gemini API Key
            model_name: 模型名称
            temperature: 温度参数
            max_tokens: 最大 token 数
            max_retries: 最大重试次数
            **kwargs: 额外参数
        """
        super().__init__(
            api_key=api_key,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=max_retries,
            **kwargs
        )
        
        self.model_name = model_name
        self.api_key = api_key
        
        # 获取定价信息
        pricing = self.PRICING.get(model_name, self.PRICING["gemini-2.5-flash"])
        self.cost_per_image = pricing["cost_per_image"]
        
        # 初始化 GeminiClient（懒加载）
        self._client: Optional[GeminiClient] = None
        self._available = None
        self._error_message = None
    
    def _init_client(self):
        """初始化 Gemini 客户端（懒加载）"""
        if self._client is not None:
            return True
        
        if self._available is False:
            return False
        
        if not self.api_key:
            self._available = False
            self._error_message = "Gemini API Key 未提供"
            logger.error(self._error_message)
            return False
        
        try:
            logger.info(f"🔄 初始化 Gemini VLM ({self.model_name})...")
            
            self._client = GeminiClient(
                api_key=self.api_key,
                model_name=self.model_name,
                **self.config
            )
            
            # 测试连接
            if self._client.test_connection():
                self._available = True
                logger.success(f"✅ Gemini VLM 初始化成功")
                return True
            else:
                self._available = False
                self._error_message = "Gemini API 连接测试失败"
                logger.error(self._error_message)
                return False
                
        except Exception as e:
            self._available = False
            self._error_message = f"Gemini 初始化失败: {str(e)}"
            logger.error(self._error_message)
            return False
    
    def get_model_info(self) -> VLMModelInfo:
        """获取模型信息"""
        pricing = self.PRICING.get(self.model_name, self.PRICING["gemini-2.5-flash"])
        
        return VLMModelInfo(
            provider="gemini",
            model_name=self.model_name,
            version="2.5",
            capabilities=[
                VLMCapability.FORMULA_RECOGNITION,
                VLMCapability.TABLE_EXTRACTION,
                VLMCapability.IMAGE_DESCRIPTION,
                VLMCapability.IMAGE_CLASSIFICATION,
                VLMCapability.OCR,
                VLMCapability.CHART_ANALYSIS,
            ],
            cost_per_image=pricing["cost_per_image"],
            cost_per_1k_tokens=pricing["cost_per_1k_tokens_input"],
            free=False,
            requires_gpu=False,
            supports_local=False,
            supports_remote=True,
            avg_latency_ms=500.0,  # 网络延迟较高
            max_batch_size=1  # Gemini API 不支持批处理
        )
    
    def process(self, request: VLMRequest) -> VLMResponse:
        """处理 VLM 请求
        
        Args:
            request: VLM请求
            
        Returns:
            VLMResponse: 处理结果
        """
        # 初始化客户端
        if not self._init_client():
            return VLMResponse(
                success=False,
                content="",
                provider=self.PROVIDER_NAME,
                model_name=self.model_name,
                error_message=self._error_message or "Gemini 初始化失败"
            )
        
        start_time = time.time()
        
        try:
            # 将 PIL Image 转换为字节
            image_bytes = self._image_to_bytes(request.image)
            
            # 根据任务类型调用相应的方法
            if request.task == VLMCapability.FORMULA_RECOGNITION:
                gemini_response = self._client.process_formula(
                    formula_content=image_bytes,
                    context=request.context
                )
                
                response = VLMResponse(
                    success=gemini_response.success,
                    content=gemini_response.content,
                    latex_formula=gemini_response.content if gemini_response.success else None,
                    confidence=0.95 if gemini_response.success else 0.0,
                    provider=self.PROVIDER_NAME,
                    model_name=self.model_name,
                    processing_time=gemini_response.processing_time,
                    cost=self.cost_per_image,
                    error_message=gemini_response.error_message
                )
            
            elif request.task == VLMCapability.TABLE_EXTRACTION:
                gemini_response = self._client.process_table(
                    table_content=image_bytes,
                    context=request.context
                )
                
                output_format = request.metadata.get('output_format', 'markdown')
                
                response = VLMResponse(
                    success=gemini_response.success,
                    content=gemini_response.content,
                    table_markdown=gemini_response.content if output_format == 'markdown' else None,
                    table_html=gemini_response.content if output_format == 'html' else None,
                    confidence=0.92 if gemini_response.success else 0.0,
                    provider=self.PROVIDER_NAME,
                    model_name=self.model_name,
                    processing_time=gemini_response.processing_time,
                    cost=self.cost_per_image,
                    error_message=gemini_response.error_message
                )
            
            elif request.task == VLMCapability.IMAGE_CLASSIFICATION:
                gemini_response = self._client.classify_image(
                    image_bytes=image_bytes,
                    context=request.context
                )
                
                response = VLMResponse(
                    success=gemini_response.success,
                    content=gemini_response.content,
                    classification=gemini_response.content if gemini_response.success else None,
                    confidence=0.9 if gemini_response.success else 0.0,
                    provider=self.PROVIDER_NAME,
                    model_name=self.model_name,
                    processing_time=gemini_response.processing_time,
                    cost=self.cost_per_image,
                    error_message=gemini_response.error_message
                )
            
            elif request.task == VLMCapability.IMAGE_DESCRIPTION:
                gemini_response = self._client.describe_image(
                    image_bytes=image_bytes,
                    context=request.context
                )
                
                response = VLMResponse(
                    success=gemini_response.success,
                    content=gemini_response.content,
                    image_description=gemini_response.content if gemini_response.success else None,
                    confidence=0.95 if gemini_response.success else 0.0,
                    provider=self.PROVIDER_NAME,
                    model_name=self.model_name,
                    processing_time=gemini_response.processing_time,
                    cost=self.cost_per_image,
                    error_message=gemini_response.error_message
                )
            
            else:
                # 不支持的任务，使用通用调用
                response = VLMResponse(
                    success=False,
                    content="",
                    provider=self.PROVIDER_NAME,
                    model_name=self.model_name,
                    processing_time=time.time() - start_time,
                    error_message=f"任务类型 {request.task.value} 暂不支持"
                )
            
            # 更新统计
            if response.success:
                self._update_cost(response.cost)
            self._record_call(request, response)
            
            return response
            
        except Exception as e:
            processing_time = time.time() - start_time
            error_msg = f"Gemini 处理失败: {str(e)}"
            logger.error(error_msg)
            
            return VLMResponse(
                success=False,
                content="",
                provider=self.PROVIDER_NAME,
                model_name=self.model_name,
                processing_time=processing_time,
                error_message=error_msg
            )
    
    def _image_to_bytes(self, image: Image.Image) -> bytes:
        """将 PIL Image 转换为字节
        
        Args:
            image: PIL Image
            
        Returns:
            bytes: 图像字节数据
        """
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        return buffer.getvalue()

