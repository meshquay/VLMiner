"""
MinerU 2.5.x 适配器

支持 mineru 包 (MinerU 2.5.4+)
"""

import json
import time
from pathlib import Path
from typing import Dict, Any, List
from loguru import logger

from .base import MinerUAPIBase, MinerUConfig, MinerUOutput


class MinerU25API(MinerUAPIBase):
    """MinerU 2.5.x 适配器
    
    兼容 mineru 包（MinerU 2.5.4+）
    支持 pipeline 和 VLM backends
    """
    
    VERSION = "2.5.4"
    SUPPORTED_BACKENDS = ["pipeline", "vllm-engine", "transformers", "http-client"]
    
    def __init__(self):
        """初始化 MinerU 2.5 API"""
        super().__init__()
        
        try:
            # 方法1: 尝试从 MinerU25 文件夹导入
            import sys
            from pathlib import Path
            
            mineru25_path = Path(__file__).parent.parent.parent.parent / "MinerU25"
            if mineru25_path.exists():
                logger.debug(f"尝试从本地路径加载 MinerU 2.5: {mineru25_path}")
                sys.path.insert(0, str(mineru25_path))
            
            # 尝试导入 mineru 2.5
            from mineru.cli.common import do_parse, read_fn
            from mineru.utils.enum_class import MakeMode
            
            self.do_parse = do_parse
            self.read_fn = read_fn
            self.MakeMode = MakeMode
            self._available = True
            
            # 检查 VLM 支持
            try:
                from mineru.backend.vlm.vlm_analyze import ModelSingleton
                self._vlm_available = True
                logger.info(f"✅ MinerU {self.VERSION} 可用 (包: mineru, VLM✅)")
            except ImportError as e:
                self._vlm_available = False
                logger.info(f"✅ MinerU {self.VERSION} 可用 (包: mineru, VLM❌)")
                logger.warning(f"   VLM 功能未安装: {e}")
            
        except ImportError as e:
            self._available = False
            self._vlm_available = False
            self._error = f"无法导入 mineru: {str(e)}"
            logger.warning(f"⚠️  MinerU {self.VERSION} 不可用: {self._error}")
            logger.info(f"💡 提示: 运行 'pip install -e MinerU25/' 安装 MinerU 2.5")
    
    def parse_pdf(self, config: MinerUConfig) -> MinerUOutput:
        """解析 PDF - MinerU 2.5 实现
        
        Args:
            config: MinerU 配置
            
        Returns:
            MinerU 输出结果
        """
        if not self._available:
            return MinerUOutput(
                success=False,
                version=self.VERSION,
                backend=config.backend or "pipeline",
                error_message=f"MinerU 2.5 不可用: {self._error}"
            )
        
        # 确定 backend
        backend = config.backend or "pipeline"
        
        # VLM backend 需要额外检查
        if backend.startswith("vlm") and not self._vlm_available:
            return MinerUOutput(
                success=False,
                version=self.VERSION,
                backend=backend,
                error_message=(
                    f"VLM backend '{backend}' 需要额外依赖。\n"
                    "请安装: pip install mineru[vlm-vllm] 或 pip install mineru[vlm-transformers]"
                )
            )
        
        # 验证配置
        try:
            self.validate_config(config)
        except ValueError as e:
            return MinerUOutput(
                success=False,
                version=self.VERSION,
                backend=backend,
                error_message=str(e)
            )
        
        start_time = time.time()
        
        try:
            # 准备 v2.5 API 参数
            parse_args = config.to_v25_args()
            parse_args["f_make_md_mode"] = self.MakeMode.MM_MD
            
            logger.info(
                f"📄 使用 MinerU {self.VERSION} 处理: {config.pdf_name}\n"
                f"   Backend: {backend}"
            )
            
            if backend == "pipeline":
                logger.debug(
                    f"   语言: {config.lang}, 解析方法: {config.parse_method}\n"
                    f"   公式: {'✅' if config.formula_enable else '❌'}, "
                    f"表格: {'✅' if config.table_enable else '❌'}"
                )
            else:
                logger.debug(
                    f"   VLM 模式: 端到端识别\n"
                    f"   服务器: {config.server_url or '本地'}\n"
                    f"   GPU 利用率: {config.gpu_memory_utilization or '默认'}"
                )
                
                # 设置 VLM batch_size（通过环境变量控制）
                # MinerU 规则：vram<8→bs=1, 8≤vram<16→bs=4, vram≥16→bs=8
                if config.batch_size is not None:
                    import os
                    # 反推所需虚拟显存
                    if config.batch_size == 1:
                        vram_size = 4  # → batch_size=1
                    elif config.batch_size <= 3:
                        vram_size = 6  # → batch_size=1 (保守)
                    elif config.batch_size <= 6:
                        vram_size = 12  # → batch_size=4
                    else:
                        vram_size = 16  # → batch_size=8
                    
                    os.environ['MINERU_VIRTUAL_VRAM_SIZE'] = str(vram_size)
                    logger.debug(f"   🔧 设置虚拟VRAM={vram_size}GB (请求batch_size={config.batch_size})")
            
            # 调用 MinerU 2.5 API
            self.do_parse(**parse_args)
            
            # 定位输出文件（v2.5 路径结构）
            if backend == "pipeline":
                output_base = config.output_dir / config.pdf_name / config.parse_method
            else:
                output_base = config.output_dir / config.pdf_name / "vlm"
            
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
            
            # 检测格式变化
            api_changes = self._detect_format_changes(middle_json, content_list, backend)
            
            processing_time = time.time() - start_time
            
            logger.success(
                f"✅ MinerU 2.5 处理完成 ({processing_time:.2f}s)\n"
                f"   输出: {output_base}\n"
                f"   页数: {len(middle_json.get('pdf_info', []))}\n"
                f"   元素数: {len(content_list)}"
            )
            
            if api_changes and api_changes.get("new_features"):
                logger.info(f"   🆕 使用的新特性: {', '.join(api_changes['new_features'])}")
            
            return MinerUOutput(
                success=True,
                version=self.VERSION,
                backend=backend,
                output_dir=output_base,
                middle_json_path=middle_json_path,
                content_list_path=content_list_path,
                markdown_path=markdown_path,
                images_dir=images_dir,
                middle_json=middle_json,
                content_list=content_list,
                processing_time=processing_time,
                api_changes=api_changes
            )
        
        except Exception as e:
            processing_time = time.time() - start_time
            error_msg = f"MinerU 2.5 处理失败: {str(e)}"
            logger.error(error_msg)
            
            import traceback
            logger.debug(f"详细错误:\n{traceback.format_exc()}")
            
            return MinerUOutput(
                success=False,
                version=self.VERSION,
                backend=backend,
                error_message=error_msg,
                processing_time=processing_time
            )
    
    def _detect_format_changes(
        self,
        middle_json: Dict,
        content_list: List,
        backend: str
    ) -> Dict[str, Any]:
        """检测输出格式的新特性
        
        Args:
            middle_json: middle.json 数据
            content_list: content_list.json 数据
            backend: 使用的 backend
            
        Returns:
            检测到的新特性字典
        """
        changes = {
            "backend": backend,
            "new_features": [],
            "format_changes": []
        }
        
        # 检查 VLM backend
        if backend != "pipeline":
            changes["new_features"].append(f"VLM backend ({backend})")
        
        # 检查 middle.json 新字段
        if middle_json.get("pdf_info"):
            first_page = middle_json["pdf_info"][0]
            if first_page.get("layout_dets"):
                first_det = first_page["layout_dets"][0]
                
                if "type" in first_det:
                    changes["format_changes"].append("layout_det 新增 type 字段")
                if "content" in first_det:
                    changes["format_changes"].append("layout_det 新增 content 字段")
                if "angle" in first_det:
                    changes["format_changes"].append("layout_det 新增 angle 字段")
        
        # 检查 content_list 新字段
        if content_list:
            has_bbox = any("bbox" in item for item in content_list)
            if has_bbox:
                changes["format_changes"].append("content_list 新增 bbox 字段")
            
            # 检查公式新字段
            for item in content_list:
                if item.get("type") == "equation":
                    if "latex_text" in item:
                        changes["format_changes"].append("equation 新增 latex_text 字段")
                        break
        
        return changes
    
    def get_api_info(self) -> Dict[str, Any]:
        """获取 API 信息
        
        Returns:
            API 信息字典
        """
        return {
            "version": self.VERSION,
            "package": "mineru",
            "import_path": "mineru.cli.common",
            "supported_backends": self.SUPPORTED_BACKENDS,
            "available": self._available,
            "vlm_available": self._vlm_available,
            "error": self._error if not self._available else None,
            "features": {
                "vlm_support": self._vlm_available,
                "vllm_acceleration": self._vlm_available,
                "remote_server": True,
                "enhanced_layout": True,
                "improved_formula": True,
                "complex_table": True,
            },
            "improvements": [
                "支持 4 种 backend (pipeline + 3 种 VLM)",
                "VLM 端到端处理，准确率大幅提升",
                "支持 16 种布局类型（v2.0 仅 8 种）",
                "增强的公式和表格识别能力",
                "支持远程服务器部署"
            ]
        }

