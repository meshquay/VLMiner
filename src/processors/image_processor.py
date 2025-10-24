"""
Image Processor - 图像处理模块

负责图像OCR、Base64编码、Markdown链接生成和上下文感知描述。
"""

import base64
import io
import re
import shutil
import logging
from pathlib import Path
from typing import Optional, Dict
from urllib.parse import quote

try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None

# Import with fallback
try:
    from ..config.prompts import IMAGE_CLASSIFICATION_PROMPT
except ImportError:
    import sys
    from pathlib import Path as P
    sys.path.insert(0, str(P(__file__).parent.parent))
    from config.prompts import IMAGE_CLASSIFICATION_PROMPT


class ImageProcessor:
    """
    完整的图像处理器
    
    职责：
    1. 图像OCR识别
    2. Base64编码转换
    3. Markdown链接生成
    4. 上下文感知描述
    5. 智能图像分类
    """
    
    def __init__(self, gemini_client=None, logger: Optional[logging.Logger] = None):
        """
        初始化图像处理器
        
        Args:
            gemini_client: GeminiClient 实例（用于OCR）
            logger: 日志记录器
        """
        self.gemini_client = gemini_client
        self.logger = logger if logger else logging.getLogger(__name__)
        self.base_prompt_template = IMAGE_CLASSIFICATION_PROMPT
    
    def ocr_image(self, image_path: Path, model_name: str, run_config: Dict, ocr_prompt: str) -> Optional[str]:
        """
        使用 Gemini Vision API 对图像进行 OCR
        
        Args:
            image_path: 图像文件路径
            model_name: Gemini 模型名称
            run_config: 运行配置
            ocr_prompt: OCR 提示词
            
        Returns:
            str: OCR 结果文本
        """
        # 确保 prompt 不为空
        if not ocr_prompt or not ocr_prompt.strip():
            self.logger.error(f"🚨 Empty prompt for {image_path}")
            ocr_prompt = "Extract all text, formulas, and content from this image. Be concise and accurate."
        
        # 验证图像文件
        if not image_path.exists():
            self.logger.error(f"🚨 Image file does not exist: {image_path}")
            return None
        
        try:
            # 检查文件大小
            image_size = image_path.stat().st_size
            self.logger.debug(f"📏 Image file size: {image_size / 1024:.1f} KB")
            
            if image_size == 0:
                self.logger.error(f"🚨 Image file is empty: {image_path}")
                return None
            
            if image_size > 20 * 1024 * 1024:  # 20MB
                self.logger.warning(f"⚠️ Large image file ({image_size / 1024 / 1024:.1f}MB): {image_path}")
            
            # 转换为 base64
            base64_data = self.image_to_base64(image_path)
            if not base64_data:
                self.logger.error(f"🚨 Failed to convert image to base64: {image_path}")
                return None
            
            self.logger.debug(f"✅ Base64 conversion successful: {len(base64_data)} chars")
            
        except Exception as e:
            self.logger.error(f"🚨 Error validating image {image_path}: {e}")
            return None
        
        # 构造消息
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": ocr_prompt.strip()},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_data}"}}
            ]
        }]
        
        # 验证消息结构
        content_parts = messages[0]["content"]
        text_parts = [p for p in content_parts if p.get("type") == "text" and p.get("text", "").strip()]
        image_parts = [p for p in content_parts if p.get("type") == "image_url"]
        
        if not text_parts or not image_parts:
            self.logger.error(f"🚨 Invalid message structure for {image_path}")
            return None
        
        # 使用 GeminiClient 调用 API
        if not self.gemini_client:
            self.logger.error("🚨 GeminiClient not initialized")
            return None
        
        try:
            response = self.gemini_client.call_api(messages, run_config)
            
            if response.success and response.content:
                self.logger.debug(f"✅ OCR successful for {image_path.name}, length: {len(response.content)}")
                return response.content
            else:
                self.logger.warning(f"❌ OCR failed for {image_path.name}: {response.error_message}")
                return None
                
        except Exception as e:
            self.logger.error(f"❌ OCR error for {image_path.name}: {e}")
            return None
    
    def image_to_base64(self, image_path: Path) -> str:
        """
        将图像文件转换为 base64 字符串
        
        包含自动压缩和尺寸调整
        
        Args:
            image_path: 图像文件路径
            
        Returns:
            str: Base64 编码的字符串
        """
        if not PILImage:
            self.logger.error("PIL not available, cannot convert image to base64")
            return ""
        
        try:
            # 打开并验证图像
            with PILImage.open(image_path) as img:
                # 检查尺寸
                width, height = img.size
                max_dimension = 2048
                
                # 如果需要，调整尺寸
                if width > max_dimension or height > max_dimension:
                    if width > height:
                        new_width = max_dimension
                        new_height = int(height * (max_dimension / width))
                    else:
                        new_height = max_dimension
                        new_width = int(width * (max_dimension / height))
                    
                    img = img.resize((new_width, new_height), PILImage.LANCZOS)
                    self.logger.info(f"Resized image from {width}x{height} to {new_width}x{new_height}")
                
                # 转换为 RGB
                if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
                    background = PILImage.new('RGB', img.size, (255, 255, 255))
                    background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
                    img = background
                
                # 保存为 JPEG 并压缩
                img_byte_arr = io.BytesIO()
                img.save(img_byte_arr, format='JPEG', quality=85, optimize=True)
                img_byte_arr.seek(0)
                
                # 转换为 base64
                base64_str = base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')
                
                # 记录压缩信息
                original_size = image_path.stat().st_size
                compressed_size = len(base64_str)
                self.logger.info(f"Image compression: {original_size/1024:.1f}KB -> {compressed_size/1024:.1f}KB")
                
                return base64_str
                
        except Exception as e:
            self.logger.error(f"Failed to convert image to base64: {e}")
            return ""
    
    def construct_markdown_link(self, full_image_path: Path, pdf_output_dir: Path, 
                                ext_http_config: Dict) -> str:
        """
        构造图像的 Markdown 链接
        
        支持本地文件 URI 和外部 HTTP 服务器
        
        Args:
            full_image_path: 图像完整路径
            pdf_output_dir: PDF 输出目录
            ext_http_config: 外部 HTTP 配置
            
        Returns:
            str: Markdown 格式的图像链接
        """
        image_alt_text = f"Image: {full_image_path.name}"
        
        self.logger.debug(
            f"🖼️ Constructing link: {full_image_path.as_posix()}\n"
            f"   Base dir: {pdf_output_dir.as_posix()}\n"
            f"   HTTP config: {ext_http_config}"
        )
        
        # 检查是否使用外部 HTTP 服务器
        if ext_http_config.get("use_external_http_server") and ext_http_config.get("http_image_url_template"):
            url_template = ext_http_config["http_image_url_template"].strip()
            
            # 构造 URL 组件
            folder_name = quote(pdf_output_dir.name)
            
            # 计算相对路径
            try:
                resolved_full = full_image_path.resolve()
                resolved_base = pdf_output_dir.resolve()
                relative_image_path = resolved_full.relative_to(resolved_base)
                image_file_segment = quote(relative_image_path.as_posix(), safe="/")
            except ValueError:
                self.logger.warning(f"Could not determine relative path for {full_image_path}")
                image_file_segment = quote(full_image_path.name)
                relative_image_path = Path(full_image_path.name)
            
            # 复制图像到 HTTP 服务器目录
            server_directory = ext_http_config.get("server_directory")
            if server_directory and Path(server_directory).exists():
                try:
                    server_dir_path = Path(server_directory)
                    target_folder = server_dir_path / pdf_output_dir.name
                    target_folder.mkdir(parents=True, exist_ok=True)
                    
                    target_image_path = target_folder / relative_image_path
                    target_image_path.parent.mkdir(parents=True, exist_ok=True)
                    
                    if not target_image_path.exists() or \
                       target_image_path.stat().st_size != full_image_path.stat().st_size:
                        shutil.copy2(full_image_path, target_image_path)
                        self.logger.info(f"📁 Copied image to server: {target_image_path}")
                except Exception as e:
                    self.logger.error(f"Failed to copy image to server: {e}")
            
            # 智能模板处理
            if "{FOLDER_NAME}" in url_template and "{IMAGE_FILENAME}" in url_template:
                # 显式占位符
                http_url = url_template.replace("{FOLDER_NAME}", folder_name)
                http_url = http_url.replace("{IMAGE_FILENAME}", image_file_segment)
                self.logger.info(f"✅ Generated HTTP URL (explicit): {http_url}")
            elif "{FOLDER_NAME}" in url_template or "{IMAGE_FILENAME}" in url_template:
                # 不完整的占位符
                self.logger.warning("Incomplete placeholders in HTTP URL template")
                image_file_uri = full_image_path.resolve().as_uri()
                return f"![{image_alt_text}]({image_file_uri})"
            else:
                # 简单基础 URL
                base_url = url_template.rstrip('/')
                http_url = f"{base_url}/{folder_name}/{image_file_segment}"
                self.logger.info(f"✅ Generated HTTP URL (auto-append): {http_url}")
            
            return f"![{image_alt_text}]({http_url})"
        
        # 默认：使用本地文件 URI
        image_file_uri = full_image_path.resolve().as_uri()
        self.logger.info(f"Using local file URI: {image_file_uri}")
        return f"![{image_alt_text}]({image_file_uri})"
    
    def extract_image_context(self, content: str, image_name: str, image_stem: str) -> Dict:
        """
        从内容中提取图像的上下文信息
        
        Args:
            content: 文档内容
            image_name: 图像文件名
            image_stem: 图像文件名（无扩展名）
            
        Returns:
            Dict: 包含前后文和原始 alt 文本的上下文字典
        """
        try:
            lines = content.split('\n')
            image_line_index = -1
            
            # 多种图像引用模式
            image_patterns = [
                rf'!\[\]\({re.escape(image_name)}\)',
                rf'!\[([^\]]*)\]\({re.escape(image_name)}\)',
                rf'!\[\]\(auto/images/{re.escape(image_name)}\)',
                rf'!\[([^\]]*)\]\(auto/images/{re.escape(image_name)}\)',
                rf'!\[\]\(images/{re.escape(image_name)}\)',
                rf'!\[([^\]]*)\]\(images/{re.escape(image_name)}\)',
                rf'!\[\]\([^)]*{re.escape(image_stem)}[^)]*\)',
            ]
            
            # 查找包含图像的行
            for i, line in enumerate(lines):
                for pattern in image_patterns:
                    if re.search(pattern, line):
                        image_line_index = i
                        break
                if image_line_index != -1:
                    break
            
            # 提取上下文
            before_text = ""
            after_text = ""
            original_alt_text = ""
            
            if image_line_index != -1:
                # 提取原始 alt 文本
                for pattern in image_patterns:
                    match = re.search(pattern, lines[image_line_index])
                    if match and len(match.groups()) > 0:
                        original_alt_text = match.group(1) if match.group(1) else ""
                        break
                
                # 提取前文（前3行非空行）
                before_lines = []
                for i in range(max(0, image_line_index - 10), image_line_index):
                    line = lines[i].strip()
                    if line and not line.startswith('![') and not line.startswith('#'):
                        before_lines.append(line)
                        if len(before_lines) >= 3:
                            break
                before_text = ' '.join(reversed(before_lines))
                
                # 提取后文（后3行非空行）
                after_lines = []
                for i in range(image_line_index + 1, min(len(lines), image_line_index + 11)):
                    line = lines[i].strip()
                    if line and not line.startswith('![') and not line.startswith('#'):
                        after_lines.append(line)
                        if len(after_lines) >= 3:
                            break
                after_text = ' '.join(after_lines)
            
            # 限制长度
            before_text = before_text[-300:] if len(before_text) > 300 else before_text
            after_text = after_text[:300] if len(after_text) > 300 else after_text
            
            context = {
                'before_text': before_text.strip(),
                'after_text': after_text.strip(),
                'original_alt_text': original_alt_text.strip(),
                'line_index': image_line_index
            }
            
            self.logger.debug(
                f"📄 Context for {image_name}: before={len(before_text)} chars, "
                f"after={len(after_text)} chars, alt='{original_alt_text[:50]}...'"
            )
            
            return context
            
        except Exception as e:
            self.logger.error(f"Error extracting context for {image_name}: {e}")
            return {
                'before_text': '',
                'after_text': '',
                'original_alt_text': f"Image: {image_name}",
                'line_index': -1
            }
    
    def generate_contextual_description(self, image_path: Path, image_context: dict, 
                                       run_config: Dict) -> Optional[str]:
        """
        生成上下文感知的图像描述
        
        使用智能分类或回退到简单 OCR
        
        Args:
            image_path: 图像路径
            image_context: 上下文信息
            run_config: 运行配置
            
        Returns:
            str: 图像描述或 OCR 结果
        """
        try:
            # 检查是否启用智能处理
            use_intelligent = run_config.get('intelligent_image_processing', True)
            
            if not use_intelligent:
                self.logger.debug(f"🔄 Using fallback for {image_path.name}")
                return self._generate_fallback_description(image_path, image_context, run_config)
            
            # 构建上下文
            before_text = image_context.get('before_text', '')
            after_text = image_context.get('after_text', '')
            original_alt_text = image_context.get('original_alt_text', '')
            
            # 创建块上下文
            block_context = {
                'before_text': before_text,
                'after_text': after_text,
                'original_alt_text': original_alt_text,
                'block_type': '',
            }
            
            # 从上下文推断类型
            context_combined = f"{before_text} {after_text} {original_alt_text}".lower()
            if any(kw in context_combined for kw in ['formula', 'equation', 'math']):
                block_context['block_type'] = 'equation'
            elif any(kw in context_combined for kw in ['table', 'tabular']):
                block_context['block_type'] = 'table'
            elif any(kw in context_combined for kw in ['diagram', 'chart', 'figure', 'plot']):
                block_context['block_type'] = 'diagram'
            
            # 使用智能处理
            result = self.process_intelligently(image_path, run_config, block_context)
            
            if result:
                self.logger.debug(f"✅ Intelligent processing successful for {image_path.name}")
                return result
            else:
                self.logger.warning(f"⚠️ Intelligent processing failed, trying fallback")
                return self._generate_fallback_description(image_path, image_context, run_config)
                
        except Exception as e:
            self.logger.error(f"Failed intelligent description for {image_path.name}: {e}")
            return self._generate_fallback_description(image_path, image_context, run_config)
    
    def _generate_fallback_description(self, image_path: Path, image_context: dict, 
                                       run_config: Dict) -> Optional[str]:
        """简单 OCR 回退方法"""
        try:
            # 简单的 OCR 提示
            ocr_prompt = """提取此图像中的所有文字、公式和内容：

要求：
- 完全按显示内容提取所有可见文字
- 数学公式使用LaTeX格式 (例如：$\\sigma = 25.5 \\text{ MPa}$)
- 表格数据使用markdown表格格式
- 图表只提取文字标签和尺寸标注
- 简洁准确，不要冗长描述
- 只输出提取的内容

请直接提取内容："""
            
            description = self.ocr_image(
                image_path,
                run_config.get("model", "gemini-2.5-flash"),
                run_config,
                ocr_prompt
            )
            
            return description
            
        except Exception as e:
            self.logger.error(f"Failed fallback description for {image_path.name}: {e}")
            return None
    
    def process_intelligently(self, image_path: Path, run_config: Dict, 
                             block_context: Dict = None) -> Optional[str]:
        """
        使用上下文增强的智能处理
        
        Args:
            image_path: 图像路径
            run_config: 运行配置
            block_context: 块上下文信息
            
        Returns:
            str: 处理结果
        """
        try:
            self.logger.debug(f"Processing {image_path.name} with intelligent classification")
            
            # 构建上下文增强提示
            context_prompt = self._build_context_enhanced_prompt(block_context)
            
            # 使用 Gemini 处理
            model_name = run_config.get("model", "gemini-2.5-flash")
            result = self.ocr_image(image_path, model_name, run_config, context_prompt)
            
            if result:
                cleaned = result.strip()
                self.logger.debug(f"Context-aware result for {image_path.name}: {cleaned[:100]}...")
                return cleaned
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error in intelligent processing for {image_path}: {e}")
            # 简单回退
            try:
                return self.ocr_image(
                    image_path,
                    run_config.get("model", "gemini-2.5-flash"),
                    run_config,
                    "准确提取图像中的所有内容。如果是公式用LaTeX格式，如果是图表用一句话描述。"
                )
            except Exception as fallback_error:
                self.logger.error(f"Fallback OCR failed for {image_path}: {fallback_error}")
                return None
    
    def _build_context_enhanced_prompt(self, block_context: Dict = None) -> str:
        """构建上下文增强提示"""
        if not block_context:
            return self.base_prompt_template.format(context_section="")
        
        before_text = block_context.get('before_text', '').strip()
        after_text = block_context.get('after_text', '').strip()
        original_alt_text = block_context.get('original_alt_text', '').strip()
        block_type = block_context.get('block_type', '').strip()
        
        context_parts = []
        
        if before_text or after_text or original_alt_text:
            context_parts.append("**文档上下文信息：**")
            
            if before_text:
                truncated = before_text[-200:] if len(before_text) > 200 else before_text
                context_parts.append(f"前文：{truncated}")
            
            if after_text:
                truncated = after_text[:200] if len(after_text) > 200 else after_text
                context_parts.append(f"后文：{truncated}")
            
            if original_alt_text:
                context_parts.append(f"原始描述：{original_alt_text}")
            
            if block_type:
                context_parts.append(f"推断类型：{block_type}")
            
            context_parts.append("请结合上下文信息来理解图像的用途和含义。")
        
        context_section = "\n".join(context_parts) + "\n" if context_parts else ""
        return self.base_prompt_template.format(context_section=context_section)


# 工厂函数
def create_image_processor(gemini_client=None, logger: Optional[logging.Logger] = None) -> ImageProcessor:
    """创建 ImageProcessor 实例"""
    return ImageProcessor(gemini_client, logger)


# 独立测试
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    print("ImageProcessor module loaded successfully")
    print("=" * 60)
    print("Available methods:")
    print("- ocr_image()")
    print("- image_to_base64()")
    print("- construct_markdown_link()")
    print("- extract_image_context()")
    print("- generate_contextual_description()")
    print("- process_intelligently()")
    print("=" * 60)
