"""
MinerU API 接口层

提供版本无关的 MinerU API 抽象，支持：
- MinerU 2.0.x (mineru20 包)
- MinerU 2.5.x (mineru 包)

使用示例:
    from src.integrations.mineru_api import MinerUAPIDetector, MinerUConfig
    
    # 自动检测可用版本
    api = MinerUAPIDetector.detect()
    
    # 配置并处理 PDF
    config = MinerUConfig(
        output_dir=Path("output"),
        pdf_bytes=pdf_data,
        pdf_name="example"
    )
    result = api.parse_pdf(config)
"""

from .base import MinerUAPIBase, MinerUConfig, MinerUOutput
from .detector import MinerUAPIDetector

__all__ = [
    'MinerUAPIBase',
    'MinerUConfig',
    'MinerUOutput',
    'MinerUAPIDetector',
]

