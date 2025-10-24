"""
OpenAI 兼容 VLM Provider

支持：
- OpenAI GPT-4V / GPT-4O / GPT-4O-mini
- 兼容 OpenAI API 的本地/云端 VLM：
  * Ollama (llava, llava-llama3, etc.)
  * vLLM (OpenAI-compatible server)
  * LM Studio
  * LocalAI
  * 其他兼容 OpenAI API 格式的服务
"""

import time
import base64
from pathlib import Path
from typing import Optional, Dict, Any, List
from PIL import Image
import io

from ..base import VLMProvider, VLMRequest, VLMResponse, VLMCapability, VLMModelInfo
from loguru import logger


class OpenAIVLMProvider(VLMProvider):
    """OpenAI 兼容 VLM Provider"""
    
    PROVIDER_NAME = "openai"
    
    # 预定义的模型配置
    MODEL_CONFIGS = {
        # OpenAI 官方模型
        'gpt-4o': {
            'cost_per_1k_tokens': 0.005,
            'supports_vision': True,
            'max_tokens': 4096,
            'description': 'OpenAI GPT-4O (Omni) - 最新多模态模型'
        },
        'gpt-4o-mini': {
            'cost_per_1k_tokens': 0.00015,
            'supports_vision': True,
            'max_tokens': 4096,
            'description': 'OpenAI GPT-4O-mini - 性价比最高'
        },
        'gpt-4-vision-preview': {
            'cost_per_1k_tokens': 0.01,
            'supports_vision': True,
            'max_tokens': 4096,
            'description': 'OpenAI GPT-4 Vision Preview'
        },
        'gpt-4-turbo': {
            'cost_per_1k_tokens': 0.01,
            'supports_vision': True,
            'max_tokens': 4096,
            'description': 'OpenAI GPT-4 Turbo with Vision'
        },
        # Ollama 本地模型
        'llava': {
            'cost_per_1k_tokens': 0.0,
            'supports_vision': True,
            'max_tokens': 2048,
            'description': 'Ollama LLaVA - 免费本地 VLM'
        },
        'llava-llama3': {
            'cost_per_1k_tokens': 0.0,
            'supports_vision': True,
            'max_tokens': 4096,
            'description': 'Ollama LLaVA-Llama3 - 基于 Llama3 的 VLM'
        },
        'llava-phi3': {
            'cost_per_1k_tokens': 0.0,
            'supports_vision': True,
            'max_tokens': 4096,
            'description': 'Ollama LLaVA-Phi3 - 小型高效 VLM'
        },
        'minicpm-v': {
            'cost_per_1k_tokens': 0.0,
            'supports_vision': True,
            'max_tokens': 4096,
            'description': 'Ollama MiniCPM-V - 面壁智能开源 VLM'
        },
    }
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = 'NexaAI/Qwen3-VL-8B-Instruct-GGUF',
        timeout: int = 180,  # 降低超时时间（本地模型应该更快）
        max_retries: int = 2,  # 降低重试次数（本地模型快速失败）
        **kwargs
    ):
        """初始化 OpenAI VLM Provider
        
        Args:
            api_key: API 密钥（本地模型可为空）
            base_url: API 基础 URL（默认 OpenAI 官方）
            model: 模型名称
            timeout: 超时时间（秒）
            max_retries: 最大重试次数
        """
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            model=model,
            **kwargs
        )
        
        # 设置实例属性（修复：必须在 super().__init__() 之后）
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self._client = None
        self._available = None
        self._error_message = None
        
        # 判断是否为本地模型
        self.is_local = self._is_local_model(base_url, model)
        
        logger.info(f"🔧 初始化 OpenAI VLM Provider")
        logger.info(f"   模型: {model}")
        logger.info(f"   Base URL: {base_url or 'https://api.openai.com/v1'}")
        logger.info(f"   类型: {'本地模型' if self.is_local else 'OpenAI 官方'}")
    
    def _is_local_model(self, base_url: Optional[str], model: str) -> bool:
        """判断是否为本地模型（包括局域网模型）"""
        if base_url:
            # 本地/局域网指示符
            local_indicators = [
                'localhost', '127.0.0.1', '0.0.0.0', 
                'ollama', 'vllm', 'lm-studio', 'lmstudio',
                '192.168.', '10.', '172.16.', '172.17.', '172.18.',  # 局域网 IP
                ':11434', ':8000', ':8080', ':18181'  # 常见本地端口
            ]
            return any(indicator in base_url.lower() for indicator in local_indicators)
        
        # 根据模型名判断
        local_models = ['llava', 'minicpm', 'qwen-vl', 'cogvlm']
        return any(local in model.lower() for local in local_models)
    
    def _init_client(self):
        """初始化 OpenAI 客户端"""
        if self._client is not None:
            return True
        
        if self._available is False:
            return False
        
        try:
            from openai import OpenAI
            
            # 构建客户端配置
            client_kwargs = {
                'timeout': self.timeout,
                'max_retries': self.max_retries
            }
            
            if self.base_url:
                client_kwargs['base_url'] = self.base_url
            
            # 设置 API key（不验证，让云服务商返回错误）
            if self.api_key:
                client_kwargs['api_key'] = self.api_key
            else:
                # 没有 key 时使用占位符（本地模型或让 API 返回错误）
                client_kwargs['api_key'] = 'local-model-placeholder'
            
            self._client = OpenAI(**client_kwargs)
            self._available = True
            logger.info(f"✅ OpenAI 客户端初始化成功")
            return True
            
        except ImportError:
            logger.error("❌ 缺少 openai 库，请安装: pip install openai")
            self._available = False
            self._error_message = "缺少 openai 库"
            return False
        except Exception as e:
            logger.error(f"❌ OpenAI 客户端初始化失败: {e}")
            self._available = False
            self._error_message = str(e)
            return False
    
    def is_available(self) -> bool:
        """检查 provider 是否可用"""
        if self._available is None:
            self._init_client()
        return self._available is True
    
    def get_model_info(self) -> VLMModelInfo:
        """获取模型信息"""
        model_config = self.MODEL_CONFIGS.get(
            self.model,
            {
                'cost_per_1k_tokens': 0.0 if self.is_local else 0.01,
                'supports_vision': True,
                'max_tokens': 4096,
                'description': f'{self.model} (自定义模型)'
            }
        )
        
        return VLMModelInfo(
            provider=self.PROVIDER_NAME,
            model_name=self.model,
            capabilities=[
                VLMCapability.FORMULA_RECOGNITION,
                VLMCapability.TABLE_EXTRACTION,
                VLMCapability.IMAGE_DESCRIPTION,
                VLMCapability.IMAGE_CLASSIFICATION,
                VLMCapability.OCR,
                VLMCapability.CHART_ANALYSIS
            ],
            cost_per_image=model_config['cost_per_1k_tokens'] * 0.5,  # 估算
            free=self.is_local,
            requires_gpu=self.is_local,
            min_vram_gb=8.0 if self.is_local else 0.0,
            supports_local=self.is_local,
            supports_remote=not self.is_local,
            avg_latency_ms=500.0 if self.is_local else 2000.0,
            max_batch_size=1  # OpenAI API 不支持批处理
        )
    
    def _image_to_base64(self, image, max_size: int = 1024) -> str:
        """将图片转换为 base64 编码（自动缩放以节省内存）
        
        Args:
            image: PIL.Image 对象或文件路径
            max_size: 最大边长（像素），默认 1024
            
        Returns:
            base64 编码的图片字符串
        """
        from PIL import Image
        
        # 加载图片
        if isinstance(image, (str, Path)):
            pil_image = Image.open(image).convert('RGB')
        else:
            pil_image = image.convert('RGB') if image.mode != 'RGB' else image
        
        # 缩放图片（保持宽高比）
        width, height = pil_image.size
        if width > max_size or height > max_size:
            scale = min(max_size / width, max_size / height)
            new_size = (int(width * scale), int(height * scale))
            pil_image = pil_image.resize(new_size, Image.Resampling.LANCZOS)
            logger.info(f"🔧 图片缩放: {width}x{height} → {new_size[0]}x{new_size[1]}")
        
        # 转换为 base64
        buffer = io.BytesIO()
        pil_image.save(buffer, format='PNG', optimize=True)
        buffer.seek(0)
        return base64.b64encode(buffer.getvalue()).decode('utf-8')
    
    def process(self, request: VLMRequest) -> VLMResponse:
        """处理 VLM 请求
        
        Args:
            request: VLM 请求
            
        Returns:
            VLMResponse: 处理结果
        """
        if not self._init_client():
            return VLMResponse(
                success=False,
                content="",
                provider=self.PROVIDER_NAME,
                model_name=self.model,
                error_message=self._error_message or "OpenAI 客户端初始化失败"
            )
        
        start_time = time.time()
        
        try:
            # 构建 prompt
            prompt = self._build_prompt(request)
            
            # 准备图片（本地模型使用更小的尺寸以节省 VRAM）
            max_image_size = request.metadata.get('max_image_size', 768 if self.is_local else 1536)
            image_b64 = self._image_to_base64(request.image, max_size=max_image_size)
            
            # 构建消息
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_b64}"
                            }
                        }
                    ]
                }
            ]
            
            # 调用 API（本地模型限制 max_tokens 避免 OOM）
            default_max_tokens = 512 if self.is_local else 1000
            requested_tokens = request.metadata.get('max_tokens', default_max_tokens)
            max_limit = 2048 if self.is_local else 8192
            max_tokens = min(requested_tokens, max_limit)
            
            # 调试日志：显示实际使用的参数
            logger.info(f"🔧 API 请求参数:")
            logger.info(f"   - is_local: {self.is_local}")
            logger.info(f"   - requested_tokens: {requested_tokens}")
            logger.info(f"   - max_limit: {max_limit}")
            logger.info(f"   - final max_tokens: {max_tokens}")
            logger.info(f"   - temperature: {request.metadata.get('temperature', 0.0)}")
            logger.info(f"   - metadata: {request.metadata}")
            
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=request.metadata.get('temperature', 0.0)
            )
            
            # 解析结果
            if not response or not response.choices or len(response.choices) == 0:
                raise ValueError("API 返回空响应或无 choices")
            
            if not response.choices[0].message or not response.choices[0].message.content:
                raise ValueError("API 返回的 message.content 为空")
            
            content = response.choices[0].message.content.strip()
            
            # 计算成本
            usage = response.usage
            cost = 0.0
            if not self.is_local and usage:
                model_config = self.MODEL_CONFIGS.get(self.model, {})
                cost_per_1k = model_config.get('cost_per_1k_tokens', 0.01)
                cost = (usage.total_tokens / 1000.0) * cost_per_1k
            
            processing_time = time.time() - start_time
            
            # 更新统计
            self._update_cost(cost)
            
            # 构建响应
            vlm_response = VLMResponse(
                success=True,
                content=content,
                provider=self.PROVIDER_NAME,
                model_name=self.model,
                processing_time=processing_time,
                cost=cost
            )
            
            # 根据任务类型填充特定字段
            if request.task == VLMCapability.FORMULA_RECOGNITION:
                vlm_response.latex_formula = content
                vlm_response.confidence = 0.95
            elif request.task == VLMCapability.TABLE_EXTRACTION:
                if request.metadata.get('output_format') == 'html':
                    vlm_response.table_html = content
                else:
                    vlm_response.table_markdown = content
                vlm_response.confidence = 0.92
            elif request.task == VLMCapability.IMAGE_DESCRIPTION:
                vlm_response.image_description = content
                vlm_response.confidence = 0.9
            elif request.task == VLMCapability.IMAGE_CLASSIFICATION:
                vlm_response.classification = content
                vlm_response.confidence = 0.88
            elif request.task == VLMCapability.OCR:
                vlm_response.ocr_text = content
                vlm_response.confidence = 0.95
            
            self._record_call(request, vlm_response)
            
            return vlm_response
            
        except Exception as e:
            processing_time = time.time() - start_time
            error_msg = f"OpenAI VLM 处理失败: {str(e)}"
            logger.error(error_msg)
            
            # 针对常见错误提供诊断信息
            if "502" in str(e) or "Bad Gateway" in str(e):
                logger.warning("💡 502 错误可能原因：")
                logger.warning("   1. 本地模型服务未启动或正在重启")
                logger.warning("   2. 模型推理超时（图片太大或模型太慢）")
                logger.warning("   3. 请求格式不兼容（检查 base_url 是否包含 /v1）")
                logger.warning(f"   当前配置: {self.base_url} | {self.model}")
            elif "401" in str(e) or "Unauthorized" in str(e):
                logger.warning("💡 401 错误：API Key 无效或缺失")
            elif "404" in str(e) or "Not Found" in str(e):
                logger.warning("💡 404 错误：模型不存在或 base_url 错误")
            
            return VLMResponse(
                success=False,
                content="",
                provider=self.PROVIDER_NAME,
                model_name=self.model,
                processing_time=processing_time,
                error_message=error_msg
            )
    
    def _build_prompt(self, request: VLMRequest) -> str:
        """根据任务类型构建 prompt（复用通用 prompts）"""
        from src.config.prompts import (
            FORMULA_ANALYSIS_PROMPT,
            TABLE_ANALYSIS_PROMPT,
            IMAGE_CLASSIFICATION_PROMPT
        )
        
        task = request.task
        
        # 如果提供了自定义 prompt，优先使用
        if 'prompt' in request.metadata:
            return request.metadata['prompt']
        
        # 否则根据任务类型使用通用 prompt
        if task == VLMCapability.FORMULA_RECOGNITION:
            return FORMULA_ANALYSIS_PROMPT
        
        elif task == VLMCapability.TABLE_EXTRACTION:
            return TABLE_ANALYSIS_PROMPT
        
        elif task == VLMCapability.IMAGE_DESCRIPTION:
            # 图像描述使用 IMAGE_CLASSIFICATION_PROMPT（它实际上是多功能的）
            context_section = ""
            if 'block_context' in request.metadata:
                from src.config.prompts import build_context_enhanced_prompt
                return build_context_enhanced_prompt(
                    IMAGE_CLASSIFICATION_PROMPT,
                    request.metadata['block_context']
                )
            return IMAGE_CLASSIFICATION_PROMPT.format(context_section=context_section)
        
        elif task == VLMCapability.IMAGE_CLASSIFICATION:
            context_section = ""
            return IMAGE_CLASSIFICATION_PROMPT.format(context_section=context_section)
        
        elif task == VLMCapability.OCR:
            # OCR 使用通用的文本提取 prompt
            language = request.metadata.get('language', 'zh')
            if language == 'zh':
                return "请识别图片中的所有文字内容，按照原文顺序输出。只输出文字，不要有其他说明。"
            else:
                return "Please recognize all text content in the image and output it in the original order. Only output the text without any explanations."
        
        elif task == VLMCapability.CHART_ANALYSIS:
            # 图表分析使用 IMAGE_CLASSIFICATION_PROMPT（支持多种内容类型）
            context_section = ""
            return IMAGE_CLASSIFICATION_PROMPT.format(context_section=context_section)
        
        else:
            # 默认使用通用描述
            return "Please describe this image."
    
    def process_formula(self, request: VLMRequest) -> VLMResponse:
        """处理公式识别请求"""
        request.task = VLMCapability.FORMULA_RECOGNITION
        return self.process(request)
    
    def process_table(self, request: VLMRequest) -> VLMResponse:
        """处理表格提取请求"""
        request.task = VLMCapability.TABLE_EXTRACTION
        return self.process(request)
    
    def process_image_description(self, request: VLMRequest) -> VLMResponse:
        """处理图像描述请求"""
        request.task = VLMCapability.IMAGE_DESCRIPTION
        return self.process(request)
    
    def process_classification(self, request: VLMRequest) -> VLMResponse:
        """处理图像分类请求"""
        request.task = VLMCapability.IMAGE_CLASSIFICATION
        return self.process(request)

