"""
MinerU 2.0.x 适配器

支持 mineru20 包 (MinerU 2.0.6)
"""

import json
import time
from pathlib import Path
from typing import Dict, Any
from loguru import logger

from .base import MinerUAPIBase, MinerUConfig, MinerUOutput


class MinerU20API(MinerUAPIBase):
    """MinerU 2.0.x 适配器
    
    兼容 mineru20 包（重命名的 MinerU 2.0.6）
    """
    
    VERSION = "2.0.6"
    SUPPORTED_BACKENDS = ["pipeline"]
    
    def __init__(self):
        """初始化 MinerU 2.0 API"""
        super().__init__()
        
        try:
            # 尝试导入 mineru20
            from mineru20.cli.common import do_parse
            from mineru20.utils.enum_class import MakeMode
            
            self.do_parse = do_parse
            self.MakeMode = MakeMode
            self._available = True
            
            logger.info(f"✅ MinerU {self.VERSION} 可用 (包: mineru20)")
            
        except ImportError as e:
            self._available = False
            self._error = f"无法导入 mineru20: {str(e)}"
            logger.warning(f"⚠️  MinerU {self.VERSION} 不可用: {self._error}")
    
    def parse_pdf(self, config: MinerUConfig) -> MinerUOutput:
        """解析 PDF - MinerU 2.0 实现
        
        Args:
            config: MinerU 配置
            
        Returns:
            MinerU 输出结果
        """
        if not self._available:
            return MinerUOutput(
                success=False,
                version=self.VERSION,
                backend="pipeline",
                error_message=f"MinerU 2.0 不可用: {self._error}"
            )
        
        # 验证配置
        try:
            self.validate_config(config)
        except ValueError as e:
            return MinerUOutput(
                success=False,
                version=self.VERSION,
                backend=config.backend or "pipeline",
                error_message=str(e)
            )
        
        start_time = time.time()
        
        try:
            # 准备 v2.0 API 参数
            parse_args = config.to_v20_args()
            parse_args["f_make_md_mode"] = self.MakeMode.MM_MD
            
            logger.info(f"📄 使用 MinerU {self.VERSION} 处理: {config.pdf_name}")
            logger.debug(f"Backend: pipeline, 语言: {config.lang}, 解析方法: {config.parse_method}")
            
            # 调用 MinerU 2.0 API
            self.do_parse(**parse_args)
            
            # 定位输出文件
            output_base = config.output_dir / config.pdf_name / config.parse_method
            middle_json_path = output_base / f"{config.pdf_name}_middle.json"
            content_list_path = output_base / f"{config.pdf_name}_content_list.json"
            markdown_path = output_base / f"{config.pdf_name}.md"
            images_dir = output_base / "images"
            
            # 验证文件存在
            if not middle_json_path.exists():
                raise FileNotFoundError(f"未找到 middle.json: {middle_json_path}")
            if not content_list_path.exists():
                raise FileNotFoundError(f"未找到 content_list.json: {content_list_path}")
            
            # 读取并解析输出
            middle_json = json.loads(middle_json_path.read_text(encoding='utf-8'))
            content_list = json.loads(content_list_path.read_text(encoding='utf-8'))
            
            processing_time = time.time() - start_time
            
            logger.success(
                f"✅ MinerU 2.0 处理完成 ({processing_time:.2f}s)\n"
                f"   输出: {output_base}\n"
                f"   页数: {len(middle_json.get('pdf_info', []))}\n"
                f"   元素数: {len(content_list)}"
            )
            
            return MinerUOutput(
                success=True,
                version=self.VERSION,
                backend="pipeline",
                output_dir=output_base,
                middle_json_path=middle_json_path,
                content_list_path=content_list_path,
                markdown_path=markdown_path,
                images_dir=images_dir,
                middle_json=middle_json,
                content_list=content_list,
                processing_time=processing_time
            )
        
        except Exception as e:
            processing_time = time.time() - start_time
            error_msg = f"MinerU 2.0 处理失败: {str(e)}"
            logger.error(error_msg)
            
            return MinerUOutput(
                success=False,
                version=self.VERSION,
                backend="pipeline",
                error_message=error_msg,
                processing_time=processing_time
            )
    
    def get_api_info(self) -> Dict[str, Any]:
        """获取 API 信息
        
        Returns:
            API 信息字典
        """
        return {
            "version": self.VERSION,
            "package": "mineru20",
            "import_path": "mineru20.cli.common",
            "supported_backends": self.SUPPORTED_BACKENDS,
            "available": self._available,
            "error": self._error if not self._available else None,
            "features": {
                "vlm_support": False,
                "vllm_acceleration": False,
                "remote_server": False,
                "enhanced_layout": False,
                "improved_formula": False,
                "complex_table": False,
            },
            "limitations": [
                "仅支持 pipeline backend",
                "不支持 VLM 模型",
                "布局类型有限（8种）"
            ]
        }

