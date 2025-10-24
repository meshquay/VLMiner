"""
VLM 提供商实现

支持的提供商:
- MinerU VLM: 基于 MinerU2.5 的免费本地 VLM
- Gemini VLM: 基于 Google Gemini 的云端 VLM
"""

from .mineru_vlm import MinerUVLMProvider
from .gemini_vlm import GeminiVLMProvider
from .openai_vlm import OpenAIVLMProvider

__all__ = [
    'MinerUVLMProvider',
    'GeminiVLMProvider',
    'OpenAIVLMProvider',
]

