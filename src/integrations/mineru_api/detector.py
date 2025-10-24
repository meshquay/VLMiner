"""
MinerU API 版本自动检测器

自动检测系统中可用的 MinerU 版本并返回最佳匹配的 API
"""

from typing import Optional, Dict, Type
from loguru import logger

from .base import MinerUAPIBase
from .version_20 import MinerU20API
from .version_25 import MinerU25API


class MinerUAPIDetector:
    """MinerU API 自动检测器
    
    按优先级检测可用的 MinerU 版本（优先使用新版本）
    """
    
    SUPPORTED_VERSIONS = {
        "2.5": MinerU25API,
        "2.0": MinerU20API,
    }
    
    # 版本优先级（数字越大优先级越高）
    VERSION_PRIORITY = {
        "2.5": 2,
        "2.0": 1,
    }
    
    @classmethod
    def detect(cls, prefer_version: Optional[str] = None) -> MinerUAPIBase:
        """自动检测可用的 MinerU 版本
        
        Args:
            prefer_version: 优先使用的版本 ("2.0" or "2.5")
                           如果指定版本不可用，会自动降级到其他版本
        
        Returns:
            可用的 MinerU API 实例
            
        Example:
            >>> # 自动检测（优先新版本）
            >>> api = MinerUAPIDetector.detect()
            >>> 
            >>> # 指定优先使用 2.5
            >>> api = MinerUAPIDetector.detect(prefer_version="2.5")
        """
        logger.info("🔍 检测可用的 MinerU 版本...")
        
        # 如果指定了优先版本，先尝试
        if prefer_version:
            if prefer_version not in cls.SUPPORTED_VERSIONS:
                logger.warning(
                    f"未知版本 '{prefer_version}'，支持的版本: {list(cls.SUPPORTED_VERSIONS.keys())}"
                )
            else:
                api_class = cls.SUPPORTED_VERSIONS[prefer_version]
                api = api_class()
                if api.is_available:
                    logger.success(f"✅ 使用指定版本: MinerU {api.VERSION}")
                    return api
                else:
                    logger.warning(
                        f"⚠️  指定版本 {prefer_version} 不可用: {api.error}\n"
                        "   尝试其他版本..."
                    )
        
        # 按优先级尝试（新版本优先）
        sorted_versions = sorted(
            cls.SUPPORTED_VERSIONS.keys(),
            key=lambda v: cls.VERSION_PRIORITY.get(v, 0),
            reverse=True
        )
        
        for version in sorted_versions:
            api_class = cls.SUPPORTED_VERSIONS[version]
            api = api_class()
            if api.is_available:
                logger.success(f"✅ 检测到可用版本: MinerU {api.VERSION}")
                return api
        
        # 都不可用，返回最新版本（带错误信息）
        logger.error("❌ 未检测到任何可用的 MinerU 版本！")
        logger.info("   请安装 MinerU:")
        logger.info("   - MinerU 2.5: pip install mineru")
        logger.info("   - MinerU 2.0: 使用本地 mineru20 副本")
        
        return MinerU25API()  # 返回最新版本实例（不可用）
    
    @classmethod
    def get_all_available(cls) -> Dict[str, MinerUAPIBase]:
        """获取所有可用的版本
        
        Returns:
            版本号 -> API 实例的映射
            
        Example:
            >>> available = MinerUAPIDetector.get_all_available()
            >>> if "2.5" in available:
            >>>     print("MinerU 2.5 可用")
        """
        available = {}
        for version, api_class in cls.SUPPORTED_VERSIONS.items():
            api = api_class()
            if api.is_available:
                available[version] = api
        return available
    
    @classmethod
    def compare_versions(cls) -> Dict:
        """对比所有版本的差异
        
        Returns:
            包含版本对比信息的字典
            
        Example:
            >>> comparison = MinerUAPIDetector.compare_versions()
            >>> print(comparison["feature_matrix"])
        """
        all_apis = {
            ver: api_class()
            for ver, api_class in cls.SUPPORTED_VERSIONS.items()
        }
        
        comparison = {
            "versions": {},
            "feature_matrix": {},
            "recommendation": None
        }
        
        # 收集版本信息
        for version, api in all_apis.items():
            info = api.get_api_info()
            comparison["versions"][version] = {
                "available": info["available"],
                "package": info["package"],
                "backends": info["supported_backends"],
                "vlm_support": info.get("vlm_available", False)
            }
            
            # 构建特性矩阵
            for feature, supported in info.get("features", {}).items():
                if feature not in comparison["feature_matrix"]:
                    comparison["feature_matrix"][feature] = {}
                comparison["feature_matrix"][feature][version] = supported
        
        # 生成推荐
        available_versions = [
            ver for ver, data in comparison["versions"].items()
            if data["available"]
        ]
        
        if available_versions:
            # 优先推荐最新版本
            latest = max(available_versions, key=lambda v: cls.VERSION_PRIORITY.get(v, 0))
            comparison["recommendation"] = {
                "version": latest,
                "reason": f"最新可用版本，功能最完整",
                "has_vlm": comparison["versions"][latest].get("vlm_support", False)
            }
        else:
            comparison["recommendation"] = {
                "version": None,
                "reason": "无可用版本",
                "has_vlm": False
            }
        
        return comparison
    
    @classmethod
    def print_comparison(cls):
        """打印版本对比表格
        
        Example:
            >>> MinerUAPIDetector.print_comparison()
        """
        comparison = cls.compare_versions()
        
        print("\n" + "=" * 80)
        print("MinerU 版本对比")
        print("=" * 80)
        
        # 版本信息
        print("\n【可用版本】")
        for version, data in comparison["versions"].items():
            status = "✅ 可用" if data["available"] else "❌ 不可用"
            vlm = "🤖 VLM✅" if data.get("vlm_support") else "VLM❌"
            print(f"  v{version}: {status:10s} | 包: {data['package']:10s} | {vlm}")
        
        # 特性矩阵
        print("\n【特性对比】")
        features = comparison["feature_matrix"]
        print(f"  {'特性':<25s} | v2.0  | v2.5")
        print("  " + "-" * 50)
        for feature, versions in features.items():
            v20 = "✅" if versions.get("2.0") else "❌"
            v25 = "✅" if versions.get("2.5") else "❌"
            feature_name = feature.replace("_", " ").title()
            print(f"  {feature_name:<25s} | {v20:4s} | {v25:4s}")
        
        # 推荐
        print("\n【推荐】")
        rec = comparison["recommendation"]
        if rec["version"]:
            print(f"  ⭐ 推荐使用: MinerU v{rec['version']}")
            print(f"  📝 原因: {rec['reason']}")
        else:
            print(f"  ⚠️  {rec['reason']}")
            print(f"  请先安装 MinerU")
        
        print("=" * 80 + "\n")

