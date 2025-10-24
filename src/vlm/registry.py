"""
VLM 提供商注册表

管理所有可用的VLM提供商，提供统一的获取和配置接口
"""

from typing import Dict, Optional, Type, List
from loguru import logger

from .base import VLMProvider
from .providers.mineru_vlm import MinerUVLMProvider
from .providers.gemini_vlm import GeminiVLMProvider
from .providers.openai_vlm import OpenAIVLMProvider


class VLMRegistry:
    """VLM 提供商注册表
    
    单例模式，管理所有已注册的VLM提供商
    """
    
    _instance = None
    _providers: Dict[str, Type[VLMProvider]] = {}
    _initialized_providers: Dict[str, VLMProvider] = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._register_builtin_providers()
        return cls._instance
    
    @classmethod
    def _register_builtin_providers(cls):
        """注册内置提供商"""
        cls.register('mineru', MinerUVLMProvider)
        cls.register('gemini', GeminiVLMProvider)
        cls.register('openai', OpenAIVLMProvider)
        logger.info("✅ VLM 注册表初始化完成，已注册 3 个提供商")
    
    @classmethod
    def register(cls, name: str, provider_class: Type[VLMProvider]):
        """注册VLM提供商
        
        Args:
            name: 提供商名称
            provider_class: 提供商类
        """
        cls._providers[name] = provider_class
        logger.debug(f"注册 VLM 提供商: {name} -> {provider_class.__name__}")
    
    @classmethod
    def get_provider(
        cls,
        name: str,
        **config
    ) -> VLMProvider:
        """获取VLM提供商实例
        
        Args:
            name: 提供商名称 ("mineru", "gemini", "hybrid")
            **config: 提供商配置参数
            
        Returns:
            VLMProvider: 提供商实例
            
        Raises:
            ValueError: 提供商不存在
            
        Example:
            >>> # MinerU VLM (免费本地)
            >>> provider = VLMRegistry.get_provider('mineru', backend='vlm-vllm')
            >>> response = provider.process_formula(image)
            >>> 
            >>> # Gemini VLM (付费云端)
            >>> provider = VLMRegistry.get_provider('gemini', api_key='your-key')
            >>> response = provider.process_formula(image)
        """
        if name not in cls._providers:
            raise ValueError(
                f"未知的 VLM 提供商: '{name}'\n"
                f"可用提供商: {list(cls._providers.keys())}"
            )
        
        provider_class = cls._providers[name]
        
        # 创建新实例（不缓存，每次都是新的）
        try:
            provider = provider_class(**config)
            logger.info(f"✅ 创建 VLM 提供商: {name}")
            return provider
        except Exception as e:
            logger.error(f"❌ 创建 VLM 提供商失败: {name}, 错误: {e}")
            raise
    
    @classmethod
    def get_available_providers(cls) -> List[str]:
        """获取所有已注册的提供商名称
        
        Returns:
            List[str]: 提供商名称列表
        """
        return list(cls._providers.keys())
    
    @classmethod
    def list_providers(cls) -> Dict[str, Dict]:
        """列出所有提供商及其信息
        
        Returns:
            Dict: 提供商信息字典
        """
        info = {}
        for name, provider_class in cls._providers.items():
            try:
                # 创建临时实例获取信息
                temp_provider = provider_class()
                model_info = temp_provider.get_model_info()
                info[name] = {
                    "class": provider_class.__name__,
                    "model": model_info.model_name,
                    "version": model_info.version,
                    "free": model_info.free,
                    "requires_gpu": model_info.requires_gpu,
                    "capabilities": [c.value for c in model_info.capabilities]
                }
            except Exception as e:
                info[name] = {
                    "class": provider_class.__name__,
                    "error": str(e)
                }
        return info
    
    @classmethod
    def print_providers(cls):
        """打印所有可用提供商的信息"""
        providers = cls.list_providers()
        
        print("\n" + "=" * 80)
        print("VLM 提供商列表")
        print("=" * 80)
        
        for name, info in providers.items():
            if "error" in info:
                print(f"\n❌ {name}: {info['error']}")
                continue
            
            print(f"\n✅ {name}")
            print(f"   模型: {info['model']} (v{info['version']})")
            print(f"   成本: {'免费' if info['free'] else '付费'}")
            print(f"   GPU: {'需要' if info['requires_gpu'] else '可选'}")
            print(f"   能力: {', '.join(info['capabilities'])}")
        
        print("=" * 80 + "\n")

