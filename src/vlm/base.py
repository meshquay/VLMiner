"""
VLM 抽象基类

定义所有VLM提供商必须实现的统一接口
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from PIL import Image
from enum import Enum


class VLMCapability(Enum):
    """VLM 能力枚举"""
    FORMULA_RECOGNITION = "formula"      # 公式识别 → LaTeX
    TABLE_EXTRACTION = "table"           # 表格提取 → HTML/Markdown
    IMAGE_DESCRIPTION = "image"          # 图像描述
    IMAGE_CLASSIFICATION = "classification"  # 图像分类
    OCR = "ocr"                          # 文本识别
    CHART_ANALYSIS = "chart"             # 图表分析
    DOCUMENT_LAYOUT = "layout"           # 文档布局分析


@dataclass
class VLMModelInfo:
    """VLM 模型信息"""
    provider: str                        # "mineru" / "gemini" / "openai"
    model_name: str                      # 具体模型名称
    version: str                         # 版本号
    capabilities: List[VLMCapability]    # 支持的能力
    
    # 成本信息
    cost_per_image: float = 0.0          # 每张图片成本（美元）
    cost_per_1k_tokens: float = 0.0      # 每1k token成本
    free: bool = False                   # 是否免费
    
    # 部署要求
    requires_gpu: bool = False           # 是否需要GPU
    min_vram_gb: Optional[float] = None  # 最小显存要求（GB）
    supports_local: bool = True          # 是否支持本地部署
    supports_remote: bool = False        # 是否支持远程API
    
    # 性能指标
    avg_latency_ms: Optional[float] = None  # 平均延迟（毫秒）
    max_image_size: Optional[int] = None    # 最大图片尺寸（像素）
    max_batch_size: int = 1              # 最大批处理大小


@dataclass
class VLMRequest:
    """VLM 请求"""
    image: Image.Image                   # 输入图像
    task: VLMCapability                  # 任务类型
    context: str = ""                    # 上下文信息（前后文本等）
    language: str = "ch"                 # 语言
    confidence_threshold: float = 0.8    # 置信度阈值
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VLMResponse:
    """VLM 响应统一格式"""
    success: bool
    content: str                         # 主要内容
    confidence: float = 0.0              # 置信度 (0-1)
    
    # 任务特定字段
    latex_formula: Optional[str] = None  # LaTeX 公式
    table_html: Optional[str] = None     # HTML 表格
    table_markdown: Optional[str] = None # Markdown 表格
    image_description: Optional[str] = None  # 图像描述
    ocr_text: Optional[str] = None       # OCR 文本
    classification: Optional[str] = None  # 分类结果
    
    # 元信息
    provider: str = "unknown"
    model_name: str = "unknown"
    processing_time: float = 0.0         # 处理时间（秒）
    cost: float = 0.0                    # 成本（美元）
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class VLMProvider(ABC):
    """VLM 提供商抽象基类
    
    所有VLM提供商都继承此基类，确保提供统一的接口。
    """
    
    PROVIDER_NAME: str = "unknown"
    
    def __init__(self, **config):
        """初始化提供商
        
        Args:
            **config: 提供商特定的配置参数
        """
        self.config = config
        self._total_cost = 0.0
        self._total_calls = 0
        self._call_history: List[Dict] = []
    
    @abstractmethod
    def get_model_info(self) -> VLMModelInfo:
        """获取模型信息
        
        Returns:
            VLMModelInfo: 模型详细信息
        """
        pass
    
    @abstractmethod
    def process(self, request: VLMRequest) -> VLMResponse:
        """处理VLM请求（通用接口）
        
        Args:
            request: VLM请求对象
            
        Returns:
            VLMResponse: 处理结果
        """
        pass
    
    def process_formula(
        self,
        image: Image.Image,
        context: str = "",
        **kwargs
    ) -> VLMResponse:
        """处理公式识别
        
        Args:
            image: 公式图像
            context: 上下文信息
            **kwargs: 额外参数
            
        Returns:
            VLMResponse: 包含LaTeX公式的响应
        """
        request = VLMRequest(
            image=image,
            task=VLMCapability.FORMULA_RECOGNITION,
            context=context,
            metadata=kwargs
        )
        return self.process(request)
    
    def process_table(
        self,
        image: Image.Image,
        context: str = "",
        output_format: str = "markdown",  # "markdown" or "html"
        **kwargs
    ) -> VLMResponse:
        """处理表格提取
        
        Args:
            image: 表格图像
            context: 上下文信息
            output_format: 输出格式 ("markdown" or "html")
            **kwargs: 额外参数
            
        Returns:
            VLMResponse: 包含表格的响应
        """
        request = VLMRequest(
            image=image,
            task=VLMCapability.TABLE_EXTRACTION,
            context=context,
            metadata={"output_format": output_format, **kwargs}
        )
        return self.process(request)
    
    def describe_image(
        self,
        image: Image.Image,
        context: str = "",
        **kwargs
    ) -> VLMResponse:
        """生成图像描述
        
        Args:
            image: 输入图像
            context: 上下文信息
            **kwargs: 额外参数
            
        Returns:
            VLMResponse: 包含图像描述的响应
        """
        request = VLMRequest(
            image=image,
            task=VLMCapability.IMAGE_DESCRIPTION,
            context=context,
            metadata=kwargs
        )
        return self.process(request)
    
    def classify_image(
        self,
        image: Image.Image,
        context: str = "",
        **kwargs
    ) -> VLMResponse:
        """图像分类
        
        Args:
            image: 输入图像
            context: 上下文信息（用于判断图像类型）
            **kwargs: 额外参数
            
        Returns:
            VLMResponse: 包含分类结果的响应
        """
        request = VLMRequest(
            image=image,
            task=VLMCapability.IMAGE_CLASSIFICATION,
            context=context,
            metadata=kwargs
        )
        return self.process(request)
    
    def supports(self, capability: VLMCapability) -> bool:
        """检查是否支持某个能力
        
        Args:
            capability: 要检查的能力
            
        Returns:
            bool: 是否支持
        """
        model_info = self.get_model_info()
        return capability in model_info.capabilities
    
    def get_cost_info(self) -> Dict[str, Any]:
        """获取成本统计信息
        
        Returns:
            Dict: 成本信息
        """
        model_info = self.get_model_info()
        return {
            "provider": self.PROVIDER_NAME,
            "model": model_info.model_name,
            "total_cost": self._total_cost,
            "total_calls": self._total_calls,
            "cost_per_call": model_info.cost_per_image,
            "free": model_info.free,
            "avg_cost_per_call": self._total_cost / max(self._total_calls, 1)
        }
    
    def _update_cost(self, cost: float):
        """更新成本统计（内部方法）
        
        Args:
            cost: 本次调用的成本
        """
        self._total_cost += cost
        self._total_calls += 1
    
    def _record_call(self, request: VLMRequest, response: VLMResponse):
        """记录调用历史（内部方法）
        
        Args:
            request: 请求
            response: 响应
        """
        self._call_history.append({
            "task": request.task.value,
            "success": response.success,
            "cost": response.cost,
            "processing_time": response.processing_time,
            "confidence": response.confidence
        })
        
        # 限制历史记录数量
        if len(self._call_history) > 1000:
            self._call_history = self._call_history[-1000:]
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取使用统计
        
        Returns:
            Dict: 统计信息
        """
        if not self._call_history:
            return {
                "total_calls": 0,
                "success_rate": 0.0,
                "avg_processing_time": 0.0,
                "avg_confidence": 0.0
            }
        
        successful_calls = [c for c in self._call_history if c["success"]]
        
        return {
            "total_calls": len(self._call_history),
            "successful_calls": len(successful_calls),
            "success_rate": len(successful_calls) / len(self._call_history),
            "avg_processing_time": sum(c["processing_time"] for c in self._call_history) / len(self._call_history),
            "avg_confidence": sum(c["confidence"] for c in successful_calls) / max(len(successful_calls), 1),
            "task_breakdown": self._get_task_breakdown()
        }
    
    def _get_task_breakdown(self) -> Dict[str, int]:
        """获取任务类型分布（内部方法）"""
        breakdown = {}
        for call in self._call_history:
            task = call["task"]
            breakdown[task] = breakdown.get(task, 0) + 1
        return breakdown

