"""
MinerU API 抽象基类

定义 MinerU API 的统一接口，屏蔽不同版本之间的差异
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from pathlib import Path


@dataclass
class MinerUConfig:
    """MinerU 配置统一格式
    
    此数据类定义了所有版本 MinerU 的通用配置参数。
    版本特定的参数通过 extra_args 传递。
    """
    
    # 必需参数
    output_dir: Path
    pdf_bytes: bytes
    pdf_name: str
    
    # 通用参数
    lang: str = 'ch'
    parse_method: str = 'auto'          # auto / txt / ocr (v2.0 & v2.5 pipeline)
    formula_enable: bool = True         # 仅 pipeline backend
    table_enable: bool = True           # 仅 pipeline backend
    
    # 输出控制
    dump_md: bool = True
    dump_middle_json: bool = True
    dump_content_list: bool = True
    dump_layout_bbox: bool = False      # 调试用：生成 layout.pdf
    dump_span_bbox: bool = False        # 调试用：生成 span.pdf
    
    # v2.5 新增参数
    backend: Optional[str] = None       # pipeline / vlm-vllm-engine / vlm-transformers / vlm-http-client
    server_url: Optional[str] = None    # VLM 远程服务器地址
    gpu_memory_utilization: Optional[float] = None  # GPU 内存利用率 (0.4-0.9)
    batch_size: Optional[int] = None    # VLM batch_size (transformers backend, 建议 2-4)
    
    # 扩展参数（用于未来版本或特殊需求）
    extra_args: Dict[str, Any] = field(default_factory=dict)
    
    def to_v20_args(self) -> Dict[str, Any]:
        """转换为 MinerU 2.0 API 参数"""
        return {
            "output_dir": str(self.output_dir),
            "pdf_file_names": [self.pdf_name],
            "pdf_bytes_list": [self.pdf_bytes],
            "p_lang_list": [self.lang],
            "backend": 'pipeline',  # v2.0 只支持 pipeline
            "parse_method": self.parse_method,
            "p_formula_enable": self.formula_enable,
            "p_table_enable": self.table_enable,
            "f_dump_md": self.dump_md,
            "f_dump_middle_json": self.dump_middle_json,
            "f_dump_content_list": self.dump_content_list,
            "f_draw_layout_bbox": self.dump_layout_bbox,
            "f_draw_span_bbox": self.dump_span_bbox,
            **self.extra_args
        }
    
    def to_v25_args(self) -> Dict[str, Any]:
        """转换为 MinerU 2.5 API 参数"""
        backend = self.backend or 'pipeline'
        
        args = {
            "output_dir": str(self.output_dir),
            "pdf_file_names": [self.pdf_name],
            "pdf_bytes_list": [self.pdf_bytes],
            "p_lang_list": [self.lang],
            "backend": backend,
            "f_dump_md": self.dump_md,
            "f_dump_middle_json": self.dump_middle_json,
            "f_dump_content_list": self.dump_content_list,
            "f_draw_layout_bbox": self.dump_layout_bbox,
            "f_draw_span_bbox": self.dump_span_bbox,
        }
        
        # Pipeline backend 参数
        if backend == 'pipeline':
            args.update({
                "parse_method": self.parse_method,
                "formula_enable": self.formula_enable,  # 修正：移除 "p_" 前缀
                "table_enable": self.table_enable,      # 修正：移除 "p_" 前缀
            })
        
        # VLM backend 参数
        else:
            if self.server_url:
                args["server_url"] = self.server_url
            if self.gpu_memory_utilization is not None:
                args["gpu_memory_utilization"] = self.gpu_memory_utilization
            if self.batch_size is not None:
                args["batch_size"] = self.batch_size
        
        args.update(self.extra_args)
        return args


@dataclass
class MinerUOutput:
    """MinerU 输出统一格式
    
    此数据类封装了 MinerU 处理后的所有输出信息，
    包括文件路径、解析后的数据和元信息。
    """
    
    # 状态
    success: bool
    version: str                        # "2.0.6" or "2.5.4"
    backend: str                        # "pipeline" / "vlm-vllm" / etc.
    
    # 输出路径
    output_dir: Optional[Path] = None
    middle_json_path: Optional[Path] = None
    content_list_path: Optional[Path] = None
    markdown_path: Optional[Path] = None
    images_dir: Optional[Path] = None
    
    # 解析后的数据
    middle_json: Optional[Dict] = None
    content_list: Optional[List[Dict]] = None
    
    # 性能指标
    processing_time: float = 0.0
    
    # 错误信息
    error_message: Optional[str] = None
    
    # API 变化追踪（v2.5+）
    api_changes: Optional[Dict[str, Any]] = None
    
    def __post_init__(self):
        """验证输出完整性"""
        if self.success:
            assert self.output_dir is not None, "成功时必须有 output_dir"
            assert self.middle_json is not None, "成功时必须有 middle_json"
            assert self.content_list is not None, "成功时必须有 content_list"


class MinerUAPIBase(ABC):
    """MinerU API 抽象基类
    
    所有版本的 MinerU 适配器都继承此基类，
    确保提供统一的接口。
    """
    
    VERSION: str = "unknown"
    SUPPORTED_BACKENDS: List[str] = []
    
    def __init__(self):
        """初始化适配器"""
        self._available = False
        self._error = None
    
    @abstractmethod
    def parse_pdf(self, config: MinerUConfig) -> MinerUOutput:
        """解析 PDF
        
        Args:
            config: MinerU 配置
            
        Returns:
            MinerU 输出结果
        """
        pass
    
    @abstractmethod
    def get_api_info(self) -> Dict[str, Any]:
        """获取 API 信息
        
        Returns:
            包含版本、特性、可用性等信息的字典
        """
        pass
    
    def validate_config(self, config: MinerUConfig) -> bool:
        """验证配置兼容性
        
        Args:
            config: MinerU 配置
            
        Returns:
            配置是否有效
            
        Raises:
            ValueError: 配置不兼容时
        """
        if config.backend and config.backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"Backend '{config.backend}' 不支持此版本 (v{self.VERSION})。\n"
                f"支持的 backends: {self.SUPPORTED_BACKENDS}"
            )
        return True
    
    @property
    def is_available(self) -> bool:
        """检查此版本是否可用"""
        return self._available
    
    @property
    def error(self) -> Optional[str]:
        """获取错误信息（如果不可用）"""
        return self._error

