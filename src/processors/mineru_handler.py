"""
MinerU Handler Module

MinerU PDF 处理引擎的封装，支持：
- MinerU 2.0.6 官方 API
- magic-pdf 1.x 回退 API
- 自动配置和路径管理
- 完整的错误处理

Author: Geminer Team
Version: 1.0.0
Date: 2025-10-23
"""

import os
import sys
import logging
from pathlib import Path
from typing import Optional, Dict, List, Any
from dataclasses import dataclass


@dataclass
class MinerUResult:
    """MinerU 处理结果"""
    success: bool
    output_dir: Path
    middle_json_path: Optional[Path] = None
    content_list_path: Optional[Path] = None
    markdown_path: Optional[Path] = None
    images_dir: Optional[Path] = None
    error_message: Optional[str] = None
    processing_time: float = 0.0


class MinerUHandler:
    """
    MinerU 处理器
    
    功能：
    1. 自动检测和导入 MinerU API（2.0.6 或 1.x）
    2. 配置管理
    3. PDF 处理调用
    4. 输出文件管理
    5. 完整的错误处理
    
    使用示例：
        handler = MinerUHandler(config_path="mineru20_config.json")
        result = handler.process_pdf(
            pdf_path="document.pdf",
            output_dir="output",
            formula_enable=False,
            table_enable=True
        )
    """
    
    def __init__(
        self,
        config_path: Optional[str] = None,
        models_dir: Optional[str] = None,
        device_mode: str = "cuda",
        debug: bool = False
    ):
        """
        初始化 MinerU Handler
        
        Args:
            config_path: MinerU 配置文件路径
            models_dir: 模型目录路径
            device_mode: 设备模式 (cuda/cpu/mps)
            debug: 是否启用调试
        """
        self.config_path = config_path
        self.models_dir = models_dir
        self.device_mode = device_mode
        self.debug = debug
        
        self.logger = logging.getLogger(__name__)
        if debug:
            self.logger.setLevel(logging.DEBUG)
        
        # 检测并导入 MinerU API
        self.api_type, self.do_parse, self.MakeMode = self._detect_and_import_api()
        
        # 设置环境变量
        self._setup_environment()
    
    def _debug_log(self, message: str):
        """调试日志"""
        if self.debug:
            self.logger.debug(message)
    
    def _detect_and_import_api(self):
        """
        检测并导入 MinerU API
        
        优先级：
        1. MinerU 2.0.6 (mineru20.cli.common)
        2. magic-pdf (modern) (magic_pdf.tools.common)
        3. magic-pdf (legacy) (magic_pdf.tools.cli)
        
        Returns:
            (api_type, do_parse, MakeMode)
        """
        # 1. 尝试 MinerU 2.0.6
        try:
            mineru20_path = str(Path(".").absolute())
            if mineru20_path not in sys.path:
                sys.path.insert(0, mineru20_path)
            
            from mineru20.cli.common import do_parse
            from mineru20.utils.enum_class import MakeMode
            self._debug_log("✅ Using MinerU 2.0.6 API")
            return ("mineru20", do_parse, MakeMode)
        except ImportError:
            pass
        
        # 2. 尝试 magic-pdf (modern)
        try:
            from magic_pdf.tools.common import do_parse
            from magic_pdf.config.make_content_config import MakeMode
            self._debug_log("✅ Using magic-pdf tools.common API")
            return ("magic_pdf_modern", do_parse, MakeMode)
        except ImportError:
            pass
        
        # 3. 尝试 magic-pdf (cli)
        try:
            from magic_pdf.tools.cli import do_parse
            from magic_pdf.config.make_content_config import MakeMode
            self._debug_log("✅ Using magic-pdf tools.cli API")
            return ("magic_pdf_cli", do_parse, MakeMode)
        except ImportError:
            pass
        
        # 4. 尝试 magic-pdf (legacy)
        try:
            from magic_pdf.cli.magicpdf import do_parse
            from magic_pdf.config.make_content_config import MakeMode
            self._debug_log("✅ Using magic-pdf legacy API")
            return ("magic_pdf_legacy", do_parse, MakeMode)
        except ImportError as e:
            raise ImportError(f"无法导入任何 MinerU API: {e}")
    
    def _setup_environment(self):
        """设置环境变量"""
        # 设置配置文件路径
        if self.config_path:
            os.environ['MINERU_TOOLS_CONFIG_JSON'] = str(self.config_path)
            self._debug_log(f"Set config path: {self.config_path}")
        
        # 设置设备模式
        os.environ['MINERU_DEVICE_MODE'] = self.device_mode
        
        # 设置模型源
        os.environ['MINERU_MODEL_SOURCE'] = 'local'
        
        self._debug_log(f"Environment setup complete: device={self.device_mode}")
    
    def process_pdf(
        self,
        pdf_path: Path,
        output_dir: Path,
        formula_enable: bool = False,
        table_enable: bool = True,
        parse_method: str = "auto",
        lang: str = "ch",
        enable_debug: bool = False,
        start_page: Optional[int] = None,
        end_page: Optional[int] = None
    ) -> MinerUResult:
        """
        处理 PDF 文件
        
        Args:
            pdf_path: PDF 文件路径
            output_dir: 输出目录
            formula_enable: 是否启用公式识别
            table_enable: 是否启用表格识别
            parse_method: 解析方法 (auto/txt/ocr)
            lang: 语言 (ch/en)
            enable_debug: 是否启用调试输出
            start_page: 起始页码（仅 MinerU 2.0.6 支持）
            end_page: 结束页码（仅 MinerU 2.0.6 支持）
        
        Returns:
            MinerUResult 对象
        """
        import time
        start_time = time.time()
        
        try:
            # 读取 PDF 字节
            with open(pdf_path, 'rb') as f:
                pdf_bytes = f.read()
            
            pdf_file_name = pdf_path.stem
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            self._debug_log(f"🚀 Processing PDF: {pdf_file_name}")
            self._debug_log(f"📄 PDF size: {len(pdf_bytes):,} bytes")
            self._debug_log(f"📁 Output dir: {output_dir}")
            
            # 根据 API 类型调用
            if self.api_type == "mineru20":
                self._call_mineru20(
                    output_dir, pdf_file_name, pdf_bytes, lang,
                    parse_method, formula_enable, table_enable,
                    enable_debug, start_page, end_page
                )
            else:
                self._call_magic_pdf(
                    output_dir, pdf_file_name, pdf_bytes, lang,
                    parse_method, formula_enable, table_enable,
                    enable_debug
                )
            
            # 查找输出文件
            result = self._locate_output_files(
                output_dir, pdf_file_name, parse_method
            )
            
            result.processing_time = time.time() - start_time
            result.success = True
            
            self._debug_log(f"✅ Processing complete in {result.processing_time:.2f}s")
            
            return result
        
        except Exception as e:
            self.logger.error(f"❌ Processing failed: {e}")
            return MinerUResult(
                success=False,
                output_dir=output_dir,
                error_message=str(e),
                processing_time=time.time() - start_time
            )
    
    def _call_mineru20(
        self,
        output_dir, pdf_file_name, pdf_bytes, lang,
        parse_method, formula_enable, table_enable,
        enable_debug, start_page, end_page
    ):
        """调用 MinerU 2.0.6 API"""
        self._debug_log("📞 Calling MinerU 2.0.6 API...")
        
        self.do_parse(
            output_dir=str(output_dir),
            pdf_file_names=[pdf_file_name],
            pdf_bytes_list=[pdf_bytes],
            p_lang_list=[lang],
            backend="pipeline",
            parse_method=parse_method,
            p_formula_enable=formula_enable,
            p_table_enable=table_enable,
            server_url=None,
            f_draw_layout_bbox=enable_debug,
            f_draw_span_bbox=enable_debug,
            f_dump_md=True,
            f_dump_middle_json=True,
            f_dump_model_output=enable_debug,
            f_dump_orig_pdf=enable_debug,
            f_dump_content_list=True,
            f_make_md_mode=self.MakeMode.MM_MD,
            start_page_id=start_page or 0,
            end_page_id=end_page
        )
    
    def _call_magic_pdf(
        self,
        output_dir, pdf_file_name, pdf_bytes, lang,
        parse_method, formula_enable, table_enable,
        enable_debug
    ):
        """调用 magic-pdf API (回退)"""
        self._debug_log("📞 Calling magic-pdf API...")
        
        self.do_parse(
            output_dir=str(output_dir),
            pdf_file_name=pdf_file_name,
            pdf_bytes_or_dataset=pdf_bytes,
            model_list=[],
            parse_method=parse_method,
            lang=lang,
            formula_enable=formula_enable,
            table_enable=table_enable,
            debug_able=enable_debug,
            f_draw_layout_bbox=enable_debug,
            f_draw_span_bbox=enable_debug,
            f_dump_md=True,
            f_dump_middle_json=True,
            f_dump_model_json=enable_debug,
            f_dump_orig_pdf=enable_debug,
            f_dump_content_list=True,
            f_make_md_mode=self.MakeMode.MM_MD
        )
    
    def _locate_output_files(
        self,
        base_output_dir: Path,
        pdf_file_name: str,
        parse_method: str
    ) -> MinerUResult:
        """
        定位输出文件
        
        MinerU 输出结构:
        output_dir/
          pdf_name/
            parse_method/
              pdf_name.md
              pdf_name_middle.json
              pdf_name_content_list.json
              images/
        """
        # 尝试标准路径
        output_dir = base_output_dir / pdf_file_name / parse_method
        
        if not output_dir.exists():
            # 尝试替代路径
            alt_paths = [
                base_output_dir / pdf_file_name / "auto",
                base_output_dir / pdf_file_name,
                base_output_dir / "auto"
            ]
            
            for alt_path in alt_paths:
                if alt_path.exists():
                    output_dir = alt_path
                    self._debug_log(f"✅ Found output at: {output_dir}")
                    break
        
        result = MinerUResult(
            success=False,
            output_dir=output_dir
        )
        
        # 查找文件
        if output_dir.exists():
            result.markdown_path = output_dir / f"{pdf_file_name}.md"
            result.middle_json_path = output_dir / f"{pdf_file_name}_middle.json"
            result.content_list_path = output_dir / f"{pdf_file_name}_content_list.json"
            result.images_dir = output_dir / "images"
            
            self._debug_log(f"📄 Markdown: {result.markdown_path.exists()}")
            self._debug_log(f"📊 Middle JSON: {result.middle_json_path.exists()}")
            self._debug_log(f"📋 Content List: {result.content_list_path.exists()}")
            self._debug_log(f"🖼️  Images: {result.images_dir.exists()}")
        
        return result
    
    def read_middle_json(self, middle_json_path: Path) -> Optional[Dict]:
        """读取 middle.json"""
        import json
        
        try:
            with open(middle_json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self._debug_log(f"✅ Read middle.json: {len(data.get('pdf_info', []))} pages")
            return data
        except Exception as e:
            self.logger.error(f"❌ Failed to read middle.json: {e}")
            return None
    
    def read_content_list(self, content_list_path: Path) -> Optional[List]:
        """读取 content_list.json"""
        import json
        
        try:
            with open(content_list_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self._debug_log(f"✅ Read content_list.json: {len(data)} items")
            return data
        except Exception as e:
            self.logger.error(f"❌ Failed to read content_list.json: {e}")
            return None
    
    def get_api_info(self) -> Dict[str, str]:
        """获取当前 API 信息"""
        return {
            "api_type": self.api_type,
            "config_path": self.config_path,
            "device_mode": self.device_mode,
            "models_dir": self.models_dir
        }


# 便捷函数
def create_mineru_handler(
    config_path: Optional[str] = None,
    **kwargs
) -> MinerUHandler:
    """
    工厂函数创建 MinerUHandler
    
    Args:
        config_path: 配置文件路径
        **kwargs: 其他参数
    
    Returns:
        MinerUHandler 实例
    """
    return MinerUHandler(config_path=config_path, **kwargs)


if __name__ == "__main__":
    print("=" * 80)
    print("  MinerU Handler Module")
    print("=" * 80)
    print()
    print("✅ Module loaded successfully!")
    print()
    print("Available classes:")
    print("  - MinerUHandler")
    print("  - MinerUResult (dataclass)")
    print()
    print("Available functions:")
    print("  - create_mineru_handler()")
    print()
    print("Usage:")
    print("  from src.processors.mineru_handler import MinerUHandler")
    print("  handler = MinerUHandler(config_path='mineru20_config.json')")
    print("  result = handler.process_pdf('document.pdf', 'output')")
    print()
    print("=" * 80)

