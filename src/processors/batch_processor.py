"""
Batch Processor - 批处理模块

负责批量PDF处理、进度管理和ZIP打包。
"""

import logging
import zipfile
import shutil
import sys
import io
import re
import datetime
from pathlib import Path
from typing import Dict, List, Optional, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass


@dataclass
class BatchResult:
    """批处理结果"""
    success: bool
    total_files: int
    processed_files: int
    failed_files: int
    output_files: List[str]
    zip_file: Optional[str] = None
    error_message: Optional[str] = None
    processing_time: float = 0.0


class LogBufferHandler(logging.Handler):
    """自定义日志处理器 - 将日志写入缓冲区"""
    def __init__(self, log_buffer):
        super().__init__()
        self.log_buffer = log_buffer
        self.setLevel(logging.INFO)  # 设置处理器级别
    
    def emit(self, record):
        try:
            timestamp = datetime.datetime.now().strftime("%H:%M:%S")
            # 只记录 INFO 及以上级别的日志
            if record.levelno >= logging.INFO:
                # 移除日志前缀（如 "INFO:__main__:"）
                msg = record.getMessage()
                log_entry = f"[{timestamp}] {msg}"
                self.log_buffer.append(log_entry)
        except Exception as e:
            # 调试：打印异常
            print(f"LogBufferHandler error: {e}", file=sys.stderr)


class StreamCapture(io.StringIO):
    """捕获 stdout/stderr 输出到缓冲区（包括 tqdm、print、loguru）"""
    def __init__(self, log_buffer, original_stream, stream_name="stdout"):
        super().__init__()
        self.log_buffer = log_buffer
        self.original_stream = original_stream
        self.stream_name = stream_name
        self._line_buffer = ""
    
    def write(self, text):
        # 同时写入原始流（保持终端输出）
        if self.original_stream:
            self.original_stream.write(text)
            self.original_stream.flush()
        
        if text and text.strip():
            # 累积文本直到遇到换行符
            self._line_buffer += text
            
            # 处理完整的行
            while '\n' in self._line_buffer:
                line, self._line_buffer = self._line_buffer.split('\n', 1)
                if line.strip():
                    timestamp = datetime.datetime.now().strftime("%H:%M:%S")
                    # 移除 ANSI 转义序列（颜色代码）
                    clean_line = re.sub(r'\x1b\[[0-9;]*m', '', line)
                    # 移除 \r（回车符，tqdm 用于更新同一行）
                    clean_line = clean_line.replace('\r', '')
                    if clean_line.strip():
                        log_entry = f"[{timestamp}] {clean_line}"
                        self.log_buffer.append(log_entry)
        return len(text)
    
    def flush(self):
        # 刷新到原始流
        if self.original_stream:
            self.original_stream.flush()
        
        # 刷新剩余的缓冲内容
        if self._line_buffer.strip():
            timestamp = datetime.datetime.now().strftime("%H:%M:%S")
            clean_line = re.sub(r'\x1b\[[0-9;]*m', '', self._line_buffer)
            clean_line = clean_line.replace('\r', '')
            if clean_line.strip():
                log_entry = f"[{timestamp}] {clean_line}"
                self.log_buffer.append(log_entry)
            self._line_buffer = ""


class BatchProcessor:
    """批处理器 - 管理多个PDF文件的处理"""
    
    def __init__(self, pdf_processor, logger: Optional[logging.Logger] = None):
        """
        初始化批处理器
        
        Args:
            pdf_processor: PDFProcessor实例
            logger: 日志记录器
        """
        self.pdf_processor = pdf_processor
        self.logger = logger if logger else logging.getLogger(__name__)
        self.progress_callback = None
        self._cancel_requested = False
        self._log_buffer = []  # 日志缓冲区
        
        # 保存原始的 stdout/stderr
        self._original_stdout = sys.stdout
        self._original_stderr = sys.stderr
        self._stdout_capture = None
        self._stderr_capture = None
        
        # 添加自定义日志处理器到根日志记录器
        self._log_handler = LogBufferHandler(self._log_buffer)
        self._log_handler.setLevel(logging.INFO)
        
        # 获取根日志记录器并添加处理器
        root_logger = logging.getLogger()
        root_logger.addHandler(self._log_handler)
        
        # 确保根日志记录器级别不高于 INFO
        if root_logger.level > logging.INFO:
            root_logger.setLevel(logging.INFO)
        
        # 调试信息
        self._add_log(f"✅ 日志处理器已初始化 (handlers: {len(root_logger.handlers)})")
    
    def set_progress_callback(self, callback: Callable[[float, str], None]):
        """设置进度回调"""
        self.progress_callback = callback
    
    def _start_stream_capture(self):
        """启动 stdout/stderr 捕获"""
        if not self._stdout_capture:
            self._stdout_capture = StreamCapture(self._log_buffer, self._original_stdout, "stdout")
            sys.stdout = self._stdout_capture
            self._add_log("✅ 已启动终端输出捕获")
        
        if not self._stderr_capture:
            self._stderr_capture = StreamCapture(self._log_buffer, self._original_stderr, "stderr")
            sys.stderr = self._stderr_capture
    
    def _stop_stream_capture(self):
        """停止 stdout/stderr 捕获"""
        if self._stdout_capture:
            sys.stdout = self._original_stdout
            self._stdout_capture = None
        
        if self._stderr_capture:
            sys.stderr = self._original_stderr
            self._stderr_capture = None
    
    def cancel_processing(self):
        """取消处理"""
        self._cancel_requested = True
        self.logger.info("🛑 Processing cancellation requested")
        return "⏸️ 正在取消处理...", "取消请求已发送，等待当前任务完成..."
    
    def process_batch(self, pdf_files: List[Path], output_dir: Path,
                     run_config: Dict, text_revision_prompt: str,
                     create_zip: bool = False, parallel: bool = False,
                     max_workers: int = 4) -> BatchResult:
        """
        批量处理PDF文件
        
        Args:
            pdf_files: PDF文件列表
            output_dir: 输出目录
            run_config: 运行配置
            text_revision_prompt: 文本修订提示
            create_zip: 是否创建ZIP包
            parallel: 是否并行处理
            max_workers: 最大工作线程数
            
        Returns:
            BatchResult: 批处理结果
        """
        import time
        start_time = time.time()
        
        try:
            self.logger.info(f"🚀 Starting batch processing of {len(pdf_files)} PDFs")
            self._cancel_requested = False
            
            # 创建输出目录
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # 选择处理方式
            if parallel and len(pdf_files) > 1:
                result = self._process_parallel(
                    pdf_files, output_dir, run_config,
                    text_revision_prompt, max_workers
                )
            else:
                result = self._process_sequential(
                    pdf_files, output_dir, run_config,
                    text_revision_prompt
                )
            
            # 创建ZIP包
            if create_zip and result.output_files:
                try:
                    zip_file = self._create_zip_archive(output_dir, result.output_files)
                    result.zip_file = str(zip_file)
                    self.logger.info(f"✅ Created ZIP archive: {zip_file.name}")
                except Exception as e:
                    self.logger.warning(f"Failed to create ZIP: {e}")
            
            result.processing_time = time.time() - start_time
            self.logger.info(f"✅ Batch processing complete: {result.processed_files}/{result.total_files} files in {result.processing_time:.1f}s")
            
            return result
            
        except Exception as e:
            self.logger.error(f"❌ Batch processing error: {e}")
            return BatchResult(
                success=False,
                total_files=len(pdf_files),
                processed_files=0,
                failed_files=len(pdf_files),
                output_files=[],
                error_message=str(e),
                processing_time=time.time() - start_time
            )
    
    def _process_sequential(self, pdf_files: List[Path], output_dir: Path,
                           run_config: Dict, text_revision_prompt: str) -> BatchResult:
        """顺序处理PDF文件"""
        output_files = []
        processed_count = 0
        failed_count = 0
        
        for i, pdf_path in enumerate(pdf_files):
            if self._cancel_requested:
                self.logger.info("🛑 Processing cancelled by user")
                break
            
            try:
                # 更新进度
                progress = (i + 1) / len(pdf_files) * 100
                status = f"Processing {i + 1}/{len(pdf_files)}: {pdf_path.name}"
                
                if self.progress_callback:
                    self.progress_callback(progress, status)
                
                self.logger.info(f"📄 Processing {i + 1}/{len(pdf_files)}: {pdf_path.name}")
                
                # 处理单个PDF
                result = self._process_single_pdf(
                    pdf_path, output_dir, run_config, text_revision_prompt
                )
                
                if result and result.get('success'):
                    processed_count += 1
                    if result.get('output_files'):
                        output_files.extend(result['output_files'])
                else:
                    failed_count += 1
                    self.logger.warning(f"❌ Failed: {pdf_path.name}")
                
            except Exception as e:
                failed_count += 1
                self.logger.error(f"❌ Error processing {pdf_path.name}: {e}")
        
        return BatchResult(
            success=processed_count > 0,
            total_files=len(pdf_files),
            processed_files=processed_count,
            failed_files=failed_count,
            output_files=output_files
        )
    
    def _process_parallel(self, pdf_files: List[Path], output_dir: Path,
                         run_config: Dict, text_revision_prompt: str,
                         max_workers: int) -> BatchResult:
        """并行处理PDF文件"""
        output_files = []
        processed_count = 0
        failed_count = 0
        
        actual_workers = min(max_workers, len(pdf_files))
        self.logger.info(f"👥 Using {actual_workers} parallel workers")
        
        with ThreadPoolExecutor(max_workers=actual_workers) as executor:
            # 提交任务
            future_to_pdf = {}
            for pdf_path in pdf_files:
                if not self._cancel_requested:
                    future = executor.submit(
                        self._process_single_pdf,
                        pdf_path, output_dir, run_config, text_revision_prompt
                    )
                    future_to_pdf[future] = pdf_path
            
            # 收集结果
            completed = 0
            for future in as_completed(future_to_pdf):
                if self._cancel_requested:
                    self.logger.info("🛑 Cancelling remaining tasks")
                    break
                
                pdf_path = future_to_pdf[future]
                completed += 1
                
                try:
                    result = future.result(timeout=300)
                    
                    if result and result.get('success'):
                        processed_count += 1
                        if result.get('output_files'):
                            output_files.extend(result['output_files'])
                        self.logger.info(f"✅ Completed: {pdf_path.name}")
                    else:
                        failed_count += 1
                        self.logger.warning(f"❌ Failed: {pdf_path.name}")
                    
                    # 更新进度
                    progress = completed / len(pdf_files) * 100
                    status = f"Completed {completed}/{len(pdf_files)} PDFs"
                    
                    if self.progress_callback:
                        self.progress_callback(progress, status)
                    
                except Exception as e:
                    failed_count += 1
                    self.logger.error(f"❌ Error processing {pdf_path.name}: {e}")
        
        return BatchResult(
            success=processed_count > 0,
            total_files=len(pdf_files),
            processed_files=processed_count,
            failed_files=failed_count,
            output_files=output_files
        )
    
    def _process_single_pdf(self, pdf_path: Path, output_dir: Path,
                           run_config: Dict, text_revision_prompt: str) -> Dict:
        """
        处理单个PDF文件
        
        Args:
            pdf_path: PDF文件路径
            output_dir: 输出目录
            run_config: 运行配置
            text_revision_prompt: 文本修订提示
            
        Returns:
            Dict: 处理结果
        """
        try:
            # 创建PDF专属输出目录
            pdf_name = pdf_path.stem
            pdf_output_dir = output_dir / f"{pdf_name}_output"
            pdf_output_dir.mkdir(parents=True, exist_ok=True)
            
            # 调用PDFProcessor处理
            # 注意：这里需要PDFProcessor的实际实现
            # 这是一个简化的接口
            if hasattr(self.pdf_processor, 'process_document'):
                result = self.pdf_processor.process_document(
                    pdf_path=pdf_path,
                    output_dir=pdf_output_dir,
                    run_config=run_config,
                    text_revision_prompt=text_revision_prompt
                )
            else:
                # 后备：使用旧接口
                self.logger.warning("Using legacy processing interface")
                result = {'success': False, 'error': 'Legacy interface not implemented'}
            
            # 使用PDFProcessor返回的输出文件（包括ZIP）
            output_files = result.get('output_files', [])
            
            # 如果PDFProcessor没有返回output_files，回退到搜索MD文件
            if not output_files and result.get('success'):
                self.logger.debug("PDFProcessor没有返回output_files，尝试查找MD文件")
                md_files = list(pdf_output_dir.glob("*.md"))
                output_files.extend([str(f) for f in md_files])
            
            return {
                'success': result.get('success', False),
                'output_files': output_files,
                'output_dir': str(pdf_output_dir)
            }
            
        except Exception as e:
            self.logger.error(f"Error processing {pdf_path.name}: {e}")
            return {
                'success': False,
                'error': str(e),
                'output_files': []
            }
    
    def _create_zip_archive(self, output_dir: Path, output_files: List[str]) -> Path:
        """
        创建ZIP压缩包
        
        Args:
            output_dir: 输出目录
            output_files: 输出文件列表
            
        Returns:
            Path: ZIP文件路径
        """
        import time
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        zip_filename = f"batch_output_{timestamp}.zip"
        zip_path = output_dir / zip_filename
        
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for file_path_str in output_files:
                file_path = Path(file_path_str)
                
                if file_path.exists():
                    # 计算相对路径
                    try:
                        rel_path = file_path.relative_to(output_dir)
                    except ValueError:
                        rel_path = file_path.name
                    
                    zipf.write(file_path, rel_path)
        
        self.logger.info(f"📦 Created ZIP archive: {zip_path.name} ({len(output_files)} files)")
        return zip_path
    
    def process_batch_with_mineru(self, api_key, files_input, input_folder_textbox,
                                  use_external_http_server_checkbox, http_image_url_template_textbox,
                                  server_directory_textbox, create_zip_checkbox, output_folder_textbox,
                                  cfg_model_name, cfg_max_tokens, cfg_temperature, cfg_max_workers,
                                  cfg_max_retries, cfg_retry_delay, cfg_timeout, cfg_text_revision_prompt,
                                  gemini_image_descriptions_checkbox, intelligent_image_processing_checkbox,
                                  gemini_formula_processing_checkbox, gemini_table_processing_checkbox,
                                  show_formula_images_checkbox, show_table_images_checkbox,
                                  include_page_numbers_checkbox, page_number_style_dropdown,
                                  use_gemini_text_ocr_checkbox, gemini_ocr_workers_input,
                                  enable_debug_outputs_checkbox,
                                  parallel_pdf_processing_checkbox, max_parallel_pdfs_slider,
                                  vlm_workers,  # 新增：VLM 并发数
                                  show_terminal_logs,  # 新增：是否显示详细日志
                                  cfg_run_config_overrides, detailed_debug_checkbox, mineru_processing_mode,
                                  mineru_backend="auto", vlm_provider="gemini"):
        """Gradio UI入口方法 - 处理批量PDF（generator）"""
        import os
        import time
        
        try:
            # 清空日志缓冲区
            self._log_buffer = []
            
            # 启动终端输出捕获
            self._start_stream_capture()
            
            self._add_log("🚀 开始处理...")
            yield 0, "🚀 正在开始处理...", "🔄 初始化中...", None, self._get_current_logs()
            
            # 设置环境变量（不验证，让云服务商返回错误）
            if api_key and api_key.strip():
                os.environ["GEMINI_API_KEY"] = api_key.strip()
                self._add_log(f"✅ API Key 已设置")
            
            # 获取PDF文件
            pdf_files = []
            if files_input:
                pdf_files = [Path(f.name) for f in files_input if f.name.endswith('.pdf')]
            elif input_folder_textbox and input_folder_textbox.strip():
                input_folder = Path(input_folder_textbox.strip())
                if input_folder.exists():
                    pdf_files = list(input_folder.glob("*.pdf"))
            
            if not pdf_files:
                yield 0, "❌ Error: No PDF files found", "❌ 未找到PDF文件", None, self._get_current_logs()
                return
            
            self._add_log(f"📁 找到 {len(pdf_files)} 个PDF文件")
            yield 5, f"📁 找到 {len(pdf_files)} 个PDF文件", f"📄 准备处理 {len(pdf_files)} 个文件", None, self._get_current_logs()
            
            # 构建配置
            run_config = {
                'model_name': cfg_model_name,
                'api_key': api_key,
                'max_tokens': cfg_max_tokens,
                'temperature': cfg_temperature,
                'max_workers': cfg_max_workers,
                'max_retries': cfg_max_retries,
                'retry_delay': cfg_retry_delay,
                'timeout': cfg_timeout,
                'image_descriptions': gemini_image_descriptions_checkbox,
                'intelligent_image_processing': intelligent_image_processing_checkbox,
                'formula_processing': gemini_formula_processing_checkbox,
                'table_processing': gemini_table_processing_checkbox,
                'show_formula_images': show_formula_images_checkbox,
                'show_table_images': show_table_images_checkbox,
                'include_page_numbers': include_page_numbers_checkbox,
                'page_number_style': page_number_style_dropdown,
                'use_gemini_text_ocr': use_gemini_text_ocr_checkbox,
                'gemini_ocr_workers': gemini_ocr_workers_input,
                'enable_debug_outputs': enable_debug_outputs_checkbox,
                'mineru_backend': mineru_backend,  # MinerU backend 选择
                'vlm_provider': vlm_provider,  # VLM 提供商（gemini/mineru/openai/none）
                'image_workers': vlm_workers,  # VLM 并发 worker 数量
                'show_terminal_logs': show_terminal_logs,  # 是否显示详细日志
                'ext_http_config': {
                    'use_external_http_server': use_external_http_server_checkbox,
                    'http_image_url_template': http_image_url_template_textbox,
                    'server_directory': server_directory_textbox
                }
            }
            
            # 合并 run_config_overrides (包含 OpenAI VLM 配置等)
            if cfg_run_config_overrides:
                import json
                try:
                    overrides = json.loads(cfg_run_config_overrides)
                    run_config.update(overrides)
                    self.logger.info(f"✅ 应用配置覆盖: {list(overrides.keys())}")
                except json.JSONDecodeError as e:
                    self.logger.warning(f"⚠️ 配置覆盖解析失败: {e}")
            
            output_dir = Path(output_folder_textbox) if output_folder_textbox else Path('output_pdfs')
            output_dir.mkdir(parents=True, exist_ok=True)
            
            self._add_log("⚙️ 配置完成，开始处理...")
            yield 10, "⚙️ 配置完成，开始处理...", "⚙️ 配置已加载", None, self._get_current_logs()
            
            # 处理PDF文件
            total_pdfs = len(pdf_files)
            output_files = []
            
            for idx, pdf_file in enumerate(pdf_files, 1):
                if self._cancel_requested:
                    yield 100, "⏹️ 处理已取消", "⏹️ 用户取消", output_files, self._get_current_logs()
                    return
                
                progress = int(10 + (idx / total_pdfs) * 85)
                current_task = f"🔄 正在处理: {pdf_file.name} ({idx}/{total_pdfs})"
                self._add_log(f"📄 开始处理: {pdf_file.name} ({idx}/{total_pdfs})")
                yield progress, f"📄 处理中 ({idx}/{total_pdfs}): {pdf_file.name}", current_task, None, self._get_current_logs()
                
                try:
                    result = self.pdf_processor.process_document(pdf_file, output_dir, run_config)
                    
                    if result.get('success'):
                        # 优先使用output_files（包含ZIP），否则使用output_file
                        if 'output_files' in result and result['output_files']:
                            output_files.extend(result['output_files'])
                            self._add_log(f"✅ 完成: {pdf_file.name} ({len(result['output_files'])} 文件)")
                        elif 'output_file' in result:
                            output_files.append(result['output_file'])
                            self._add_log(f"✅ 完成: {pdf_file.name}")
                    else:
                        self._add_log(f"❌ 失败: {pdf_file.name}")
                except Exception as e:
                    self._add_log(f"❌ 错误: {pdf_file.name} - {str(e)[:100]}")
            
            self._add_log(f"✅ 全部完成！成功处理 {len(output_files)}/{total_pdfs} 个文件")
            yield 100, f"✅ 完成！处理了 {len(output_files)}/{total_pdfs} 个文件", "✅ 全部完成", output_files, self._get_current_logs()
            
        except Exception as e:
            self._add_log(f"❌ 严重错误: {str(e)}")
            self.logger.error(f"Error: {e}", exc_info=True)
            yield 0, f"❌ Error: {str(e)}", f"❌ 错误: {str(e)[:50]}", None, self._get_current_logs()
        finally:
            # 停止终端输出捕获
            self._stop_stream_capture()
            # 清理日志处理器
            self._cleanup_log_handler()
    
    def _add_log(self, message: str):
        """添加日志到缓冲区"""
        import datetime
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {message}"
        self._log_buffer.append(log_entry)
        self.logger.info(message)

    def _get_current_logs(self) -> str:
        """获取当前日志"""
        if hasattr(self, '_log_buffer') and self._log_buffer:
            return '\n'.join(self._log_buffer[-200:])  # 返回最后200行
        return "等待日志输出..."
    
    def _cleanup_log_handler(self):
        """清理日志处理器"""
        if hasattr(self, '_log_handler'):
            logging.getLogger().removeHandler(self._log_handler)


# 工厂函数
def create_batch_processor(pdf_processor, logger: Optional[logging.Logger] = None) -> BatchProcessor:
    """创建 BatchProcessor 实例"""
    return BatchProcessor(pdf_processor, logger)


# 独立测试
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Mock PDFProcessor
    class MockPDFProcessor:
        def process_document(self, pdf_path, output_dir, run_config, text_revision_prompt):
            import time
            time.sleep(0.5)  # 模拟处理
            return {'success': True}
    
    # 创建处理器
    mock_processor = MockPDFProcessor()
    batch_processor = BatchProcessor(mock_processor, logger)
    
    print("BatchProcessor module created successfully!")
    print(f"Available methods: {[m for m in dir(batch_processor) if not m.startswith('_')]}")

