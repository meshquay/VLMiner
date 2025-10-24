"""
VLM 调度器 - 支持不同的 VLM 提供商

统一调用接口，根据 vlm_provider 参数动态选择不同的 VLM 实现
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Any
from PIL import Image

from src.vlm.registry import VLMRegistry
from src.vlm.base import VLMRequest, VLMResponse, VLMCapability


class VLMDispatcher:
    """
    VLM 调度器 - 统一调用不同的 VLM 提供商
    
    职责：
    1. 根据 vlm_provider 选择对应的 VLM implementation
    2. 提供统一的调用接口（公式、表格、图像描述）
    3. 处理图片加载、错误处理、日志记录
    4. 支持 Gemini、MinerU、未来的其他 VLM
    
    使用示例：
        dispatcher = VLMDispatcher(vlm_provider='gemini', api_key='xxx')
        result = dispatcher.process_formula(image_path, prompt)
        if result.success:
            print(result.content)
    """
    
    def __init__(
        self,
        vlm_provider: str = 'gemini',
        logger: Optional[logging.Logger] = None,
        **provider_config
    ):
        """
        初始化 VLM 调度器
        
        Args:
            vlm_provider: VLM 提供商名称 ('gemini', 'mineru', etc.)
            logger: 日志记录器
            **provider_config: 传递给 VLM provider 的配置参数
                - 对于 Gemini: api_key, model, base_url, etc.
                - 对于 MinerU: backend, batch_size, etc.
        """
        self.vlm_provider = vlm_provider
        self.logger = logger or logging.getLogger(__name__)
        self.provider_config = provider_config
        
        # 获取 VLM Registry
        self.registry = VLMRegistry()
        
        # 初始化对应的 VLM provider
        try:
            self.provider = self.registry.get_provider(vlm_provider, **provider_config)
            self.logger.info(f"✅ VLM 调度器初始化成功: {vlm_provider.upper()}")
        except Exception as e:
            self.logger.error(f"❌ 无法初始化 VLM provider '{vlm_provider}': {e}")
            raise
    
    def _load_image(self, image_path: Path) -> Optional[Image.Image]:
        """加载图片"""
        try:
            if not image_path.exists():
                self.logger.error(f"❌ 图片不存在: {image_path}")
                return None
            
            image = Image.open(image_path)
            # 转换为 RGB（确保兼容性）
            if image.mode not in ('RGB', 'RGBA'):
                image = image.convert('RGB')
            return image
        except Exception as e:
            self.logger.error(f"❌ 加载图片失败: {image_path}, 错误: {e}")
            return None
    
    def process_formula(
        self,
        image_path: Path,
        prompt: str,
        language: str = "ch",
        **kwargs
    ) -> VLMResponse:
        """
        处理公式图片 → 返回 LaTeX
        
        Args:
            image_path: 公式图片路径
            prompt: 提示词
            language: 语言 (ch/en)
            **kwargs: 其他参数
            
        Returns:
            VLMResponse with latex_formula
        """
        image = self._load_image(image_path)
        if image is None:
            return VLMResponse(
                success=False,
                content="",
                provider=self.vlm_provider,
                error_message=f"无法加载图片: {image_path}"
            )
        
        # 创建 VLM 请求
        request = VLMRequest(
            image=image,
            task=VLMCapability.FORMULA_RECOGNITION,
            context=prompt,
            language=language,
            metadata=kwargs
        )
        
        # 调用 provider
        try:
            response = self.provider.process_formula(request)
            self.logger.debug(f"✅ 公式识别成功: {image_path.name}")
            return response
        except Exception as e:
            self.logger.error(f"❌ 公式识别失败: {image_path.name}, 错误: {e}")
            return VLMResponse(
                success=False,
                content="",
                provider=self.vlm_provider,
                error_message=str(e)
            )
    
    def process_table(
        self,
        image_path: Path,
        prompt: str,
        language: str = "ch",
        **kwargs
    ) -> VLMResponse:
        """
        处理表格图片 → 返回 Markdown 表格
        
        Args:
            image_path: 表格图片路径
            prompt: 提示词
            language: 语言 (ch/en)
            **kwargs: 其他参数
            
        Returns:
            VLMResponse with table_markdown
        """
        image = self._load_image(image_path)
        if image is None:
            return VLMResponse(
                success=False,
                content="",
                provider=self.vlm_provider,
                error_message=f"无法加载图片: {image_path}"
            )
        
        # 创建 VLM 请求
        request = VLMRequest(
            image=image,
            task=VLMCapability.TABLE_EXTRACTION,
            context=prompt,
            language=language,
            metadata=kwargs
        )
        
        # 调用 provider
        try:
            response = self.provider.process_table(request)
            self.logger.debug(f"✅ 表格提取成功: {image_path.name}")
            return response
        except Exception as e:
            self.logger.error(f"❌ 表格提取失败: {image_path.name}, 错误: {e}")
            return VLMResponse(
                success=False,
                content="",
                provider=self.vlm_provider,
                error_message=str(e)
            )
    
    def process_image_description(
        self,
        image_path: Path,
        prompt: str,
        language: str = "ch",
        **kwargs
    ) -> VLMResponse:
        """
        处理普通图片 → 返回描述
        
        Args:
            image_path: 图片路径
            prompt: 提示词
            language: 语言 (ch/en)
            **kwargs: 其他参数
            
        Returns:
            VLMResponse with image_description
        """
        image = self._load_image(image_path)
        if image is None:
            return VLMResponse(
                success=False,
                content="",
                provider=self.vlm_provider,
                error_message=f"无法加载图片: {image_path}"
            )
        
        # 创建 VLM 请求
        request = VLMRequest(
            image=image,
            task=VLMCapability.IMAGE_DESCRIPTION,
            context=prompt,
            language=language,
            metadata=kwargs
        )
        
        # 调用 provider
        try:
            response = self.provider.process_image_description(request)
            self.logger.debug(f"✅ 图像描述成功: {image_path.name}")
            return response
        except Exception as e:
            self.logger.error(f"❌ 图像描述失败: {image_path.name}, 错误: {e}")
            return VLMResponse(
                success=False,
                content="",
                provider=self.vlm_provider,
                error_message=str(e)
            )
    
    def process_image_classification(
        self,
        image_path: Path,
        prompt: str,
        language: str = "ch",
        **kwargs
    ) -> VLMResponse:
        """
        处理图片分类
        
        Args:
            image_path: 图片路径
            prompt: 提示词
            language: 语言 (ch/en)
            **kwargs: 其他参数
            
        Returns:
            VLMResponse with classification
        """
        image = self._load_image(image_path)
        if image is None:
            return VLMResponse(
                success=False,
                content="",
                provider=self.vlm_provider,
                error_message=f"无法加载图片: {image_path}"
            )
        
        # 创建 VLM 请求
        request = VLMRequest(
            image=image,
            task=VLMCapability.IMAGE_CLASSIFICATION,
            context=prompt,
            language=language,
            metadata=kwargs
        )
        
        # 调用 provider
        try:
            response = self.provider.process_classification(request)
            self.logger.debug(f"✅ 图像分类成功: {image_path.name}")
            return response
        except Exception as e:
            self.logger.error(f"❌ 图像分类失败: {image_path.name}, 错误: {e}")
            return VLMResponse(
                success=False,
                content="",
                provider=self.vlm_provider,
                error_message=str(e)
            )
    
    def get_provider_info(self) -> Dict[str, Any]:
        """
        获取当前 VLM provider 的信息
        
        Returns:
            包含 provider 信息的字典
        """
        try:
            model_info = self.provider.get_model_info()
            return {
                "provider": model_info.provider,
                "model_name": model_info.model_name,
                "version": model_info.version,
                "capabilities": [cap.value for cap in model_info.capabilities],
                "free": model_info.free,
                "requires_gpu": model_info.requires_gpu,
                "supports_local": model_info.supports_local,
                "supports_remote": model_info.supports_remote
            }
        except Exception as e:
            self.logger.warning(f"⚠️ 无法获取 provider 信息: {e}")
            return {
                "provider": self.vlm_provider,
                "error": str(e)
            }

