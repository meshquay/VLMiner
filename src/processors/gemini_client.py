"""
Gemini AI Client Module

完整的 Google Gemini AI 客户端实现，支持：
- 多模态内容处理（文本 + 图像）
- 公式识别（LaTeX 转换）
- 表格提取（Markdown 格式）
- 图像分类和描述
- 完整的错误处理和重试机制

基于 legacy_main.py 提取和优化

Author: Geminer Team
Version: 1.0.0
Date: 2025-10-23
"""

import base64
import io
import logging
import random
import re
import threading
import time
from pathlib import Path
from typing import Optional, Dict, List, Any
from dataclasses import dataclass

# Import PIL for image processing
try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None
    logging.warning("PIL not installed. Image processing will be limited.")

# Import Google Generative AI
try:
    import google.generativeai as genai
except ImportError:
    genai = None
    logging.warning("google-generativeai not installed. Gemini features will be disabled.")

# Import LiteLLM as fallback
try:
    import litellm
except ImportError:
    litellm = None


@dataclass
class GeminiResponse:
    """Gemini API 响应封装"""
    success: bool
    content: str
    error_message: Optional[str] = None
    processing_time: float = 0.0
    element_type: Optional[str] = None
    retry_count: int = 0


class GeminiClient:
    """
    Google Gemini AI 客户端
    
    功能：
    1. 多模态 API 调用（文本 + 图像）
    2. 公式识别（LaTeX 转换）
    3. 表格提取（Markdown 格式）
    4. 图像分类和描述
    5. 完整的错误处理和重试机制
    6. 双后端支持（Google API + LiteLLM）
    
    使用示例：
        client = GeminiClient(api_key="your-key")
        result = client.classify_image(image_bytes, context_text)
    """
    
    # === Prompt 模板 ===
    FORMULA_PROMPT_TEMPLATE = """请将以下工程公式转换为标准的LaTeX格式。要求：

1. **标准符号**: 使用标准的工程符号
   - σ (应力) 用 \\sigma
   - τ (剪应力) 用 \\tau  
   - ≤ 用 \\leq
   - ≥ 用 \\geq
   - ² 用 ^{{2}}

2. **单位处理**: 单位用 \\mathrm{{}} 包围
   - MPa → \\mathrm{{MPa}}
   - N/mm² → \\mathrm{{N/mm^2}}
   - kN → \\mathrm{{kN}}

3. **定义符号**: 使用 := 或 = 而不是带引号的符号

4. **数值格式**: 确保数字格式正确，去除多余的引号和符号

原始公式: {formula_content}

请只输出清理后的LaTeX格式公式，不要包含解释。如果是验算或比较，请用适当的LaTeX不等式格式。"""

    TABLE_PROMPT_TEMPLATE = """请将以下表格转换为标准的Markdown格式。要求：

1. **表格结构**: 确保表格有清晰的表头和数据行
2. **对齐方式**: 使用适当的对齐符号 (左对齐 :-- 右对齐 --: 居中对齐 :-:)
3. **数据格式**: 保持数值精度，统一单位格式
4. **中文处理**: 正确处理中文内容，保持原有含义
5. **清理格式**: 去除多余的空格和格式化字符

原始表格:
{table_content}

请只输出格式化后的Markdown表格，不要包含其他解释。"""

    IMAGE_CLASSIFICATION_PROMPT = """分析这个图像并按以下格式输出：

类型: [公式/表格/图表/照片/其他]
置信度: [0-100]
描述: [简短描述]

上下文提示: {context}"""

    IMAGE_DESCRIPTION_PROMPT = """请详细描述这个图像的内容，包括：
1. 主要对象和元素
2. 布局和结构
3. 关键信息和数据
4. 相关的专业术语

上下文提示: {context}"""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-2.5-flash",
        temperature: float = 0.0,
        max_tokens: int = 60000,
        max_retries: int = 3,
        retry_delay: int = 1,
        timeout: int = 120,
        debug: bool = False
    ):
        """
        初始化 Gemini 客户端
        
        Args:
            api_key: Google API 密钥
            model_name: Gemini 模型名称
            temperature: 温度参数（0-1）
            max_tokens: 最大输出 token 数
            max_retries: 最大重试次数
            retry_delay: 重试延迟（秒）
            timeout: API 调用超时（秒）
            debug: 是否启用调试日志
        """
        if not genai:
            raise ImportError("google-generativeai not installed. Please install: pip install google-generativeai")
        
        self.api_key = api_key
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout = timeout
        self.debug = debug
        
        # Configure API
        genai.configure(api_key=api_key)
        
        # Logger
        self.logger = logging.getLogger(__name__)
        if debug:
            self.logger.setLevel(logging.DEBUG)
    
    def _debug_log(self, message: str):
        """调试日志"""
        if self.debug:
            self.logger.debug(message)
    
    # === 核心 API 调用方法 ===
    
    def call_api(
        self,
        messages: List[Dict],
        custom_config: Optional[Dict] = None
    ) -> GeminiResponse:
        """
        主 API 调用方法
        
        包含：
        - 消息验证
        - 多后端尝试（Google API → LiteLLM → 再次 Google API）
        - 完整的错误处理
        
        Args:
            messages: 消息列表，格式：
                [{"role": "user", "content": "text"}]
                或
                [{"role": "user", "content": [
                    {"type": "text", "text": "..."},
                    {"type": "image_url", "image_url": {"url": "data:image/..."}}
                ]}]
            custom_config: 自定义配置（覆盖默认值）
        
        Returns:
            GeminiResponse 对象
        """
        start_time = time.time()
        
        try:
            self._debug_log(f"🚀 Starting Gemini API call with model: {self.model_name}")
            self._debug_log(f"📝 Input messages count: {len(messages) if messages else 0}")
            
            # 1. 验证消息
            valid_messages = self._validate_messages(messages)
            if not valid_messages:
                return GeminiResponse(
                    success=False,
                    content="",
                    error_message="No valid messages after validation",
                    processing_time=time.time() - start_time
                )
            
            # 2. 应用自定义配置
            config = self._merge_config(custom_config)
            
            # 3. 大文档速率限制
            total_content_size = sum(len(str(msg.get('content', ''))) for msg in valid_messages)
            if total_content_size > 8000:
                rate_limit_delay = random.uniform(0.3, 1.5)
                time.sleep(rate_limit_delay)
                self._debug_log(f"⏱️ Rate limiting: {rate_limit_delay:.2f}s for {total_content_size} chars")
            
            # 4. 尝试直接调用 Google API
            try:
                self._debug_log("🔗 Attempting direct Gemini API call...")
                response = self._call_direct(valid_messages, config)
                if response.success:
                    return response
                else:
                    self.logger.warning("Direct Gemini API call returned empty result")
            except Exception as e:
                self.logger.error(f"Direct Gemini API call failed: {e}")
                self._debug_log(f"🔍 Direct API error details: {str(e)}")
            
            # 5. 回退到 LiteLLM
            if litellm:
                try:
                    self._debug_log("🔗 Attempting LiteLLM fallback...")
                    response = self._call_litellm(valid_messages, config)
                    if response.success:
                        return response
                except Exception as e:
                    self.logger.error(f"LiteLLM call also failed: {e}")
                    self._debug_log(f"🔍 LiteLLM error details: {str(e)}")
            
            # 6. 最后再次尝试直接调用
            try:
                self.logger.info("🔄 Final fallback: retrying direct Gemini API call...")
                response = self._call_direct(valid_messages, config, retry_count=max(1, config['max_retries'] // 2))
                if response.success:
                    return response
            except Exception as e:
                self.logger.error(f"Final direct retry failed: {e}")
            
            return GeminiResponse(
                success=False,
                content="",
                error_message="All API call attempts failed",
                processing_time=time.time() - start_time
            )
        
        except Exception as e:
            self.logger.error(f"Unexpected error in call_api: {e}")
            return GeminiResponse(
                success=False,
                content="",
                error_message=str(e),
                processing_time=time.time() - start_time
            )
    
    def _call_direct(
        self,
        messages: List[Dict],
        config: Dict,
        retry_count: Optional[int] = None
    ) -> GeminiResponse:
        """
        直接调用 Google Generative AI API
        
        包含：
        - 消息格式转换
        - 图像处理（解码、调整大小、格式转换）
        - 安全设置配置
        - 超时处理（使用线程）
        - 响应解析
        """
        start_time = time.time()
        retry_count = retry_count or config.get('max_retries', self.max_retries)
        
        self._debug_log(f"🔗 Direct API call starting: model={self.model_name}, timeout={self.timeout}s")
        
        # 响应变量
        response_result = None
        api_exception = None
        
        def api_call_with_timeout():
            nonlocal response_result, api_exception
            try:
                self._debug_log("🔧 Converting messages to Gemini format...")
                
                # 转换消息格式
                gemini_parts = self._convert_to_gemini_format(messages)
                
                if not gemini_parts:
                    self.logger.error("🚨 CRITICAL: No valid parts found after conversion!")
                    gemini_parts = ["请分析此内容并提供相关信息。"]
                
                # 配置安全设置
                safety_settings = [
                    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"}
                ]
                
                # 创建生成配置
                generation_config = genai.types.GenerationConfig(
                    temperature=config.get('temperature', self.temperature),
                    max_output_tokens=config.get('max_tokens', self.max_tokens),
                )
                
                # 创建模型
                model = genai.GenerativeModel(
                    self.model_name,
                    generation_config=generation_config,
                    safety_settings=safety_settings
                )
                
                # 发送请求
                response = model.generate_content(gemini_parts)
                
                self._debug_log("📨 Received response from Gemini API")
                
                # 解析响应
                response_result = self._parse_response(response)
                
            except Exception as e:
                api_exception = e
                self.logger.error(f"🔍 Exception in _call_direct: {e}")
                self._debug_log(f"🚨 API call exception: {type(e).__name__}: {str(e)}")
                response_result = None
        
        # 在线程中执行 API 调用（实现超时）
        api_thread = threading.Thread(target=api_call_with_timeout)
        api_thread.daemon = True
        api_thread.start()
        
        # 等待线程完成或超时
        api_thread.join(timeout=self.timeout)
        
        if api_thread.is_alive():
            self.logger.warning(f"🔧 API call timed out after {self.timeout} seconds")
            return GeminiResponse(
                success=False,
                content="",
                error_message=f"API call timed out after {self.timeout}s",
                processing_time=time.time() - start_time
            )
        
        if api_exception:
            raise api_exception
        
        if response_result:
            self._debug_log(f"✅ Direct API call success: {len(response_result)} characters")
            return GeminiResponse(
                success=True,
                content=response_result,
                processing_time=time.time() - start_time
            )
        
        return GeminiResponse(
            success=False,
            content="",
            error_message="No response from API",
            processing_time=time.time() - start_time
        )
    
    def _call_litellm(
        self,
        messages: List[Dict],
        config: Dict
    ) -> GeminiResponse:
        """
        使用 LiteLLM 调用 Gemini API（回退方案）
        """
        if not litellm:
            return GeminiResponse(
                success=False,
                content="",
                error_message="LiteLLM not installed"
            )
        
        start_time = time.time()
        
        try:
            self._debug_log("🔗 LiteLLM API call starting...")
            
            # 调用 LiteLLM
            response = litellm.completion(
                model=f"gemini/{self.model_name}",
                messages=messages,
                api_key=self.api_key,
                temperature=config.get('temperature', self.temperature),
                max_tokens=config.get('max_tokens', self.max_tokens),
                timeout=self.timeout
            )
            
            if response and response.choices and response.choices[0].message.content:
                content = response.choices[0].message.content
                return GeminiResponse(
                    success=True,
                    content=content,
                    processing_time=time.time() - start_time
                )
            
            return GeminiResponse(
                success=False,
                content="",
                error_message="Empty response from LiteLLM",
                processing_time=time.time() - start_time
            )
        
        except Exception as e:
            return GeminiResponse(
                success=False,
                content="",
                error_message=str(e),
                processing_time=time.time() - start_time
            )
    
    # === 专业处理方法 ===
    
    def process_formula(
        self,
        formula_content: str,
        context: str = "",
        run_config: Dict = None
    ) -> GeminiResponse:
        """
        公式识别和 LaTeX 转换
        
        Args:
            formula_content: 公式内容（可以是文本或图像描述）
            context: 上下文信息
            run_config: 运行配置（可选，用于传递API参数）
        
        Returns:
            GeminiResponse 包含 LaTeX 格式的公式
        """
        try:
            prompt = self.FORMULA_PROMPT_TEMPLATE.format(formula_content=formula_content)
            if context:
                prompt += f"\n\n上下文: {context}"
            
            messages = [{"role": "user", "content": prompt}]
            # 使用run_config或默认配置
            config = run_config if run_config else {}
            response = self.call_api(messages, config)
            
            if response.success:
                # 清理 LaTeX 公式
                cleaned_formula = self._clean_latex_formula(response.content)
                response.content = cleaned_formula
                response.element_type = "formula"
            
            return response
        
        except Exception as e:
            return GeminiResponse(
                success=False,
                content="",
                error_message=str(e),
                element_type="formula"
            )
    
    def process_table(
        self,
        table_content: str,
        context: str = "",
        run_config: Dict = None
    ) -> GeminiResponse:
        """
        表格提取和 Markdown 转换
        
        Args:
            table_content: 表格内容
            context: 上下文信息
            run_config: 运行配置（可选，用于传递API参数）
        
        Returns:
            GeminiResponse 包含 Markdown 格式的表格
        """
        try:
            prompt = self.TABLE_PROMPT_TEMPLATE.format(table_content=table_content)
            if context:
                prompt += f"\n\n上下文: {context}"
            
            messages = [{"role": "user", "content": prompt}]
            # 使用run_config或默认配置
            config = run_config if run_config else {}
            response = self.call_api(messages, config)
            
            if response.success:
                # 清理 Markdown 表格
                cleaned_table = self._clean_table_markdown(response.content)
                response.content = cleaned_table
                response.element_type = "table"
            
            return response
        
        except Exception as e:
            return GeminiResponse(
                success=False,
                content="",
                error_message=str(e),
                element_type="table"
            )
    
    def classify_image(
        self,
        image_bytes: bytes,
        context: str = ""
    ) -> GeminiResponse:
        """
        图像分类（公式/表格/图表等）
        
        Args:
            image_bytes: 图像字节数据
            context: 上下文信息
        
        Returns:
            GeminiResponse 包含分类结果
        """
        try:
            prompt = self.IMAGE_CLASSIFICATION_PROMPT.format(context=context)
            
            # 创建多模态消息
            image_data_url = f"data:image/png;base64,{base64.b64encode(image_bytes).decode('utf-8')}"
            
            messages = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}}
                ]
            }]
            
            response = self.call_api(messages)
            response.element_type = "image_classification"
            return response
        
        except Exception as e:
            return GeminiResponse(
                success=False,
                content="",
                error_message=str(e),
                element_type="image_classification"
            )
    
    def describe_image(
        self,
        image_bytes: bytes,
        context: str = ""
    ) -> GeminiResponse:
        """
        图像描述生成
        
        Args:
            image_bytes: 图像字节数据
            context: 上下文信息
        
        Returns:
            GeminiResponse 包含图像描述
        """
        try:
            prompt = self.IMAGE_DESCRIPTION_PROMPT.format(context=context)
            
            # 创建多模态消息
            image_data_url = f"data:image/png;base64,{base64.b64encode(image_bytes).decode('utf-8')}"
            
            messages = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}}
                ]
            }]
            
            response = self.call_api(messages)
            response.element_type = "image_description"
            return response
        
        except Exception as e:
            return GeminiResponse(
                success=False,
                content="",
                error_message=str(e),
                element_type="image_description"
            )
    
    # === 辅助方法 ===
    
    def _validate_messages(self, messages: List[Dict]) -> List[Dict]:
        """验证并过滤消息列表"""
        if not messages:
            self.logger.error("Empty messages list")
            return []
        
        valid_messages = []
        for i, message in enumerate(messages):
            if not isinstance(message, dict):
                self.logger.warning(f"Invalid message type at index {i}: {type(message)}")
                continue
            
            content = message.get("content")
            if not content:
                self.logger.warning(f"Empty content in message {i}")
                continue
            
            # 验证文本内容
            if isinstance(content, str):
                if content.strip():
                    valid_messages.append(message)
                    self._debug_log(f"✅ Valid text message {i}: {len(content)} characters")
            
            # 验证多模态内容
            elif isinstance(content, list):
                has_valid_parts = any(
                    isinstance(part, dict) and (
                        (part.get("type") == "text" and part.get("text", "").strip()) or
                        (part.get("type") == "image_url" and part.get("image_url", {}).get("url"))
                    )
                    for part in content
                )
                if has_valid_parts:
                    valid_messages.append(message)
        
        if not valid_messages:
            # 创建紧急回退消息
            self.logger.warning("No valid messages - creating fallback")
            valid_messages = [{"role": "user", "content": "请分析提供的内容。"}]
        
        return valid_messages
    
    def _convert_to_gemini_format(self, messages: List[Dict]) -> List:
        """转换消息格式为 Gemini API 格式"""
        gemini_parts = []
        
        for i, message in enumerate(messages):
            content = message.get("content", "")
            
            if isinstance(content, str):
                if content.strip():
                    gemini_parts.append(content.strip())
            
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    
                    part_type = part.get("type", "")
                    
                    if part_type == "text":
                        text_content = part.get("text", "")
                        if text_content and text_content.strip():
                            gemini_parts.append(text_content.strip())
                    
                    elif part_type == "image_url":
                        image_url_data = part.get("image_url", {})
                        if isinstance(image_url_data, dict):
                            url = image_url_data.get("url", "")
                            if url and url.startswith("data:image/"):
                                try:
                                    # 解码并处理图像
                                    image = self._process_image_data(url)
                                    if image:
                                        gemini_parts.append(image)
                                        self._debug_log(f"✅ Added processed image: {image.size} pixels")
                                except Exception as e:
                                    self.logger.warning(f"Could not process image: {e}")
        
        return gemini_parts
    
    def _process_image_data(self, data_url: str):
        """
        处理图像数据
        
        包含：
        - Base64 解码
        - 尺寸调整（最大 2048px）
        - 格式转换（RGBA → RGB）
        """
        if not PILImage:
            raise ImportError("PIL not installed")
        
        # 解析 data URL
        parts = data_url.split(",", 1)
        if len(parts) != 2:
            raise ValueError("Invalid data URL format")
        
        base64_data = parts[1]
        image_bytes = base64.b64decode(base64_data)
        image = PILImage.open(io.BytesIO(image_bytes))
        
        # 调整尺寸
        width, height = image.size
        max_dimension = 2048
        
        if width > max_dimension or height > max_dimension:
            if width > height:
                new_width = max_dimension
                new_height = int(height * (max_dimension / width))
            else:
                new_height = max_dimension
                new_width = int(width * (max_dimension / height))
            
            image = image.resize((new_width, new_height), PILImage.LANCZOS)
            self.logger.info(f"Resized image from {width}x{height} to {new_width}x{new_height}")
        
        # 转换为 RGB
        if image.mode in ('RGBA', 'LA') or (image.mode == 'P' and 'transparency' in image.info):
            background = PILImage.new('RGB', image.size, (255, 255, 255))
            if image.mode == 'RGBA':
                background.paste(image, mask=image.split()[-1])
            else:
                background.paste(image)
            image = background
        
        return image
    
    def _parse_response(self, response) -> Optional[str]:
        """解析 Gemini API 响应"""
        if not response:
            self.logger.warning("Empty response from API")
            return None
        
        try:
            # 检查 finish_reason
            if hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                finish_reason = candidate.finish_reason
                
                # finish_reason 映射
                FINISH_REASON_MAP = {
                    0: "UNSPECIFIED",
                    1: "STOP",  # 正常完成
                    2: "SAFETY",  # 安全过滤
                    3: "MAX_TOKENS",  # 截断
                    4: "RECITATION",  # 版权问题
                    5: "OTHER"
                }
                
                reason_name = FINISH_REASON_MAP.get(finish_reason, "UNKNOWN")
                self._debug_log(f"Response finish_reason: {reason_name}")
                
                if finish_reason == 0:  # UNSPECIFIED
                    self.logger.warning("⚠️ Response finished with unspecified reason")
                    return None
                elif finish_reason == 1:  # STOP - 正常完成
                    try:
                        text = response.text
                        if text and text.strip():
                            self._debug_log(f"✅ Full response extracted: {len(text)} characters")
                            return text
                        else:
                            self.logger.warning("⚠️ Response text is empty despite STOP finish_reason")
                            return None
                    except Exception as text_error:
                        self.logger.warning(f"🔧 Could not extract text from completed response: {text_error}")
                        # 尝试从parts中提取
                        try:
                            if hasattr(candidate, 'content') and candidate.content and candidate.content.parts:
                                parts_text = ''.join([part.text for part in candidate.content.parts if hasattr(part, 'text')])
                                if parts_text:
                                    self._debug_log(f"✅ Extracted from parts: {len(parts_text)} characters")
                                    return parts_text
                        except:
                            pass
                        return None
                elif finish_reason == 2:  # SAFETY - 安全过滤
                    self.logger.warning("🛡️ Response was blocked by safety filters")
                    if hasattr(candidate, 'safety_ratings') and candidate.safety_ratings:
                        self._debug_log("🛡️ Safety ratings:")
                        for rating in candidate.safety_ratings:
                            self._debug_log(f"  - {rating.category}: {rating.probability}")
                    return None
                elif finish_reason == 3:  # MAX_TOKENS - 截断
                    self.logger.warning("⚠️ Response was truncated due to max tokens")
                    try:
                        if hasattr(candidate, 'content') and candidate.content and candidate.content.parts:
                            partial_text = candidate.content.parts[0].text
                            if partial_text:
                                self._debug_log(f"✅ Partial response extracted: {len(partial_text)} characters")
                                return partial_text
                    except Exception as partial_error:
                        self.logger.warning(f"🔧 Could not extract partial response: {partial_error}")
                    return None
                elif finish_reason == 4:  # RECITATION - 版权问题
                    self.logger.warning("📚 Response was blocked due to recitation concerns")
                    return None
                elif finish_reason == 5:  # OTHER
                    self.logger.warning("❓ Response finished for other unspecified reasons")
                    return None
                else:
                    self.logger.warning(f"❓ Unknown finish_reason: {finish_reason}")
                    return None
            else:
                # 回退到直接文本访问
                try:
                    text = response.text
                    if text and text.strip():
                        self._debug_log(f"✅ Response text extracted: {len(text)} characters")
                        return text
                    else:
                        self.logger.warning("⚠️ Empty response text")
                        return None
                except Exception as text_error:
                    self.logger.warning(f"🔧 Could not access response text: {text_error}")
                    return None
        
        except Exception as e:
            self.logger.warning(f"Error parsing response: {e}")
            return None
    
    def _clean_latex_formula(self, formula: str) -> str:
        """清理 LaTeX 公式"""
        if not formula:
            return formula
        
        # 移除周围的 $ 符号
        cleaned = formula.strip('$').strip()
        
        # 移除过多的空格
        cleaned = re.sub(r'\s{3,}([=+\-*/])\s{3,}', r' \1 ', cleaned)
        
        # 移除首尾空格
        cleaned = cleaned.strip()
        
        return cleaned
    
    def _clean_table_markdown(self, table: str) -> str:
        """清理 Markdown 表格"""
        if not table:
            return table
        
        cleaned = table.strip()
        
        # 移除代码块标记
        cleaned = re.sub(r'^```.*?\n', '', cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r'\n```$', '', cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r'```', '', cleaned)
        
        # 清理表格行
        lines = cleaned.split('\n')
        cleaned_lines = []
        for line in lines:
            if '|' in line:
                cells = line.split('|')
                cleaned_cells = [f' {cell.strip()} ' if cell.strip() else '' for cell in cells]
                cleaned_line = '|'.join(cleaned_cells)
                if cleaned_line.strip():
                    cleaned_lines.append(cleaned_line)
            else:
                cleaned_lines.append(line.strip())
        
        cleaned = '\n'.join(cleaned_lines)
        
        # 移除过多的空行
        cleaned = re.sub(r'\n\s*\n\s*\n', '\n\n', cleaned)
        
        return cleaned.strip()
    
    def _merge_config(self, custom_config: Optional[Dict]) -> Dict:
        """合并默认配置和自定义配置"""
        config = {
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
            'max_retries': self.max_retries,
            'retry_delay': self.retry_delay,
            'timeout': self.timeout
        }
        if custom_config:
            config.update(custom_config)
        return config
    
    def test_connection(self) -> bool:
        """测试 API 连接"""
        try:
            messages = [{"role": "user", "content": "Hello, this is a connection test."}]
            response = self.call_api(messages)
            return response.success
        except Exception as e:
            self.logger.error(f"Connection test failed: {e}")
            return False


# === 便捷函数 ===

def create_gemini_client(api_key: str, **kwargs) -> GeminiClient:
    """
    工厂函数创建 GeminiClient
    
    Args:
        api_key: Google API 密钥
        **kwargs: 其他参数传递给 GeminiClient
    
    Returns:
        GeminiClient 实例
    """
    return GeminiClient(api_key=api_key, **kwargs)


if __name__ == "__main__":
    print("=" * 80)
    print("  Gemini Client Module")
    print("=" * 80)
    print()
    print("✅ Module loaded successfully!")
    print()
    print("Available classes:")
    print("  - GeminiClient")
    print("  - GeminiResponse (dataclass)")
    print()
    print("Available functions:")
    print("  - create_gemini_client()")
    print()
    print("Usage:")
    print("  from src.processors.gemini_client import GeminiClient")
    print("  client = GeminiClient(api_key='your-key')")
    print("  result = client.classify_image(image_bytes)")
    print()
    print("=" * 80)
