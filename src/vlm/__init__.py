"""
VLMiner - VLM (Vision Language Model) 抽象层

支持多种VLM提供商的统一接口：
- MinerU VLM (免费, 本地)
- Gemini VLM (付费, 云端)
- 未来可扩展: OpenAI GPT-4V, Qwen-VL 等

使用示例:
    from src.vlm import VLMRegistry
    
    # 获取MinerU VLM
    provider = VLMRegistry.get_provider('mineru')
    
    # 处理公式
    response = provider.process_formula(image)
"""

from .base import (
    VLMProvider,
    VLMRequest,
    VLMResponse,
    VLMCapability,
    VLMModelInfo,
)
from .registry import VLMRegistry

__all__ = [
    'VLMProvider',
    'VLMRequest',
    'VLMResponse',
    'VLMCapability',
    'VLMModelInfo',
    'VLMRegistry',
]

