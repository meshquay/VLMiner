"""Enhanced logging utilities for PDF processing"""

import logging
import time
import traceback
from pathlib import Path
from typing import Dict, Optional
from datetime import datetime


class DebugFileHandler:
    """Comprehensive debug logging for PDF processing pipeline analysis"""
    
    def __init__(self, output_dir: Path):
        """
        Initialize debug file handler.
        
        Args:
            output_dir: Directory to store debug log file
        """
        self.output_dir = output_dir
        self.debug_file = output_dir / "debug_processing_detailed.log"
        self.start_time = datetime.now()
        
        # Create debug file and write header
        with open(self.debug_file, 'w', encoding='utf-8') as f:
            f.write("=== MinerU + Gemini OCR Debug Processing Log ===\n")
            f.write(f"Processing started: {self.start_time}\n")
            f.write(f"Output directory: {output_dir}\n")
            f.write("=" * 80 + "\n\n")
    
    def log(self, message: str, level: str = "INFO"):
        """Write log message with timestamp"""
        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        with open(self.debug_file, 'a', encoding='utf-8') as f:
            f.write(f"[{timestamp}] {level}: {message}\n")
            f.flush()
    
    def log_config(self, config: Dict, title: str = "Configuration"):
        """Log configuration dictionary"""
        self.log(f"=== {title} ===", "CONFIG")
        for key, value in config.items():
            self.log(f"  {key}: {value}", "CONFIG")
        self.log("=" * 50, "CONFIG")
    
    def log_pipeline_selection(self, use_gemini_text_ocr: bool, mineru_processing_mode: str):
        """Log pipeline selection details"""
        self.log("=== PIPELINE SELECTION ANALYSIS ===", "CRITICAL")
        self.log(f"use_gemini_text_ocr_checkbox: {use_gemini_text_ocr}", "CRITICAL")
        self.log(f"mineru_processing_mode: '{mineru_processing_mode}'", "CRITICAL")
        
        if use_gemini_text_ocr:
            self.log(
                "PIPELINE SELECTED: Pipeline 2 (Gemini full-page text + MinerU structure)", 
                "CRITICAL"
            )
            self.log(
                "This means: Gemini extracts ALL page text + MinerU provides structure + "
                "Gemini handles images", 
                "CRITICAL"
            )
        else:
            self.log(
                "PIPELINE SELECTED: Pipeline 1 (MinerU text + Gemini image assistance)", 
                "CRITICAL"
            )
            self.log(
                "This means: MinerU extracts text + Gemini provides image descriptions", 
                "CRITICAL"
            )
        self.log("=" * 50, "CRITICAL")
    
    def log_content_sample(self, content: str, title: str, max_chars: int = 500):
        """Log content sample with length information"""
        self.log(f"=== {title} ===", "CONTENT")
        if len(content) > max_chars:
            sample = content[:max_chars] + "..."
            self.log(f"Content length: {len(content)} characters", "CONTENT")
            self.log(f"Sample: {sample}", "CONTENT")
        else:
            self.log(f"Full content: {content}", "CONTENT")
        self.log("=" * 50, "CONTENT")
    
    def log_function_call(self, func_name: str, args: Dict = None):
        """Log function call with arguments"""
        self.log(f"CALLING FUNCTION: {func_name}", "FUNCTION")
        if args:
            for key, value in args.items():
                if isinstance(value, str) and len(value) > 100:
                    self.log(f"  {key}: {value[:100]}...", "FUNCTION")
                else:
                    self.log(f"  {key}: {value}", "FUNCTION")
    
    def log_checkpoint(self, checkpoint_name: str, data: Dict = None):
        """Log processing checkpoint"""
        self.log(f"=== CHECKPOINT: {checkpoint_name} ===", "CHECKPOINT")
        if data:
            for key, value in data.items():
                self.log(f"  {key}: {value}", "CHECKPOINT")
        self.log("=" * 50, "CHECKPOINT")
    
    def log_error(self, error: Exception, context: str = ""):
        """Log error with traceback"""
        self.log(f"ERROR in {context}: {str(error)}", "ERROR")
        self.log(f"Traceback: {traceback.format_exc()}", "ERROR")


class PerFileLogger:
    """Enhanced external logging system that captures ALL console information for each PDF"""
    
    def __init__(self, output_base_dir: Path):
        """
        Initialize per-file logger.
        
        Args:
            output_base_dir: Base directory for log files
        """
        self.output_base_dir = output_base_dir
        self.current_file_logger = None
        self.current_log_file = None
        self.current_pdf_name = None
        self.original_handlers = {}
        
    def start_file_logging(self, pdf_name: str) -> logging.Logger:
        """
        Start comprehensive logging for a specific PDF file.
        
        Args:
            pdf_name: Name of PDF being processed
            
        Returns:
            Logger instance for this PDF
        """
        self.current_pdf_name = pdf_name
        
        # Create log directory for this PDF
        pdf_log_dir = self.output_base_dir / f"{pdf_name}_logs"
        pdf_log_dir.mkdir(exist_ok=True)
        
        # Create log file with timestamp
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        log_file = pdf_log_dir / f"{pdf_name}_{timestamp}.log"
        
        # Create file-specific logger
        logger_name = f"PDF_{pdf_name}_{timestamp}"
        file_logger = logging.getLogger(logger_name)
        file_logger.setLevel(logging.DEBUG)
        
        # Remove existing handlers
        for handler in file_logger.handlers[:]:
            file_logger.removeHandler(handler)
        
        # Add file handler
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        
        # Detailed format for file logs
        formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(name)-15s | %(funcName)-20s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(formatter)
        file_logger.addHandler(file_handler)
        
        # Capture ALL logging from root logger and major libraries
        self._redirect_all_logging_to_file(file_handler)
        
        self.current_file_logger = file_logger
        self.current_log_file = log_file
        
        file_logger.info("=" * 100)
        file_logger.info(f"[START] PDF PROCESSING: {pdf_name}")
        file_logger.info(f"[Log File] {log_file}")
        file_logger.info(f"[Time] {time.strftime('%Y-%m-%d %H:%M:%S')}")
        file_logger.info("=" * 100)
        
        return file_logger
    
    def _redirect_all_logging_to_file(self, file_handler):
        """Redirect ALL logging to our log file WITHOUT DUPLICATES"""
        # Only add handler to root logger to prevent duplicates
        root_logger = logging.getLogger()
        self.original_handlers['root'] = root_logger.handlers.copy()
        
        # Check if file handler already exists to prevent duplicates
        existing_file_handlers = [
            h for h in root_logger.handlers 
            if isinstance(h, logging.FileHandler)
        ]
        
        handler_exists = any(
            str(getattr(h, 'baseFilename', '')) == str(getattr(file_handler, 'baseFilename', ''))
            for h in existing_file_handlers
        )
        
        if not handler_exists:
            root_logger.addHandler(file_handler)
        
        # Set appropriate logging levels for key loggers
        library_loggers = [
            'mineru', 'litellm', 'magic_pdf', 'gradio', 'concurrent.futures',
            'httpcore', 'httpx', 'urllib3', 'requests', 'openai',
            'google', 'google.generativeai', 'PIL', 'cv2', 'torch',
            'transformers', 'timm', 'numpy', 'torch.nn', 'matplotlib'
        ]
        
        for logger_name in library_loggers:
            logger = logging.getLogger(logger_name)
            self.original_handlers[logger_name] = logger.handlers.copy()
            logger.setLevel(logging.DEBUG)
        
        # Ensure we capture warnings
        logging.captureWarnings(True)
    
    def log_processing_stage(self, stage_name: str, details: Dict = None):
        """Log a specific processing stage with details"""
        if not self.current_file_logger:
            return
            
        self.current_file_logger.info(f"[Stage] {stage_name}")
        if details:
            for key, value in details.items():
                self.current_file_logger.info(f"   {key}: {value}")
    
    def log_document_result(self, document_result):
        """Log comprehensive document processing results"""
        if not self.current_file_logger:
            return
        
        summary = document_result.get_processing_summary()
        self.current_file_logger.info("=" * 100)
        self.current_file_logger.info("[RESULTS] Document Processing Summary")
        for key, value in summary.items():
            self.current_file_logger.info(f"   {key}: {value}")
        self.current_file_logger.info("=" * 100)
    
    def stop_file_logging(self):
        """Stop file logging and restore original handlers"""
        if self.current_file_logger:
            self.current_file_logger.info("=" * 100)
            self.current_file_logger.info(f"[END] PDF Processing Complete: {self.current_pdf_name}")
            self.current_file_logger.info(f"[Time] {time.strftime('%Y-%m-%d %H:%M:%S')}")
            self.current_file_logger.info("=" * 100)
        
        # Restore original handlers
        for logger_name, handlers in self.original_handlers.items():
            logger = logging.getLogger(logger_name)
            for handler in logger.handlers[:]:
                logger.removeHandler(handler)
            for handler in handlers:
                logger.addHandler(handler)
        
        self.original_handlers.clear()
        self.current_file_logger = None
        self.current_log_file = None
        self.current_pdf_name = None
    
    def get_log_file_path(self) -> Optional[Path]:
        """Get current log file path"""
        return self.current_log_file


class UILogHandler(logging.Handler):
    """Custom log handler that captures logs for UI display"""
    
    def __init__(self):
        """Initialize UI log handler"""
        super().__init__()
        self.log_records = []
        self.max_records = 1000  # Keep last 1000 log records
    
    def emit(self, record):
        """Emit a log record"""
        try:
            # Format the record
            log_entry = self.format(record)
            self.log_records.append(log_entry)
            
            # Keep only the latest records
            if len(self.log_records) > self.max_records:
                self.log_records = self.log_records[-self.max_records:]
            
        except Exception:
            self.handleError(record)
    
    def get_logs(self) -> str:
        """Get all captured logs as a single string"""
        return "\n".join(self.log_records)
    
    def clear_logs(self):
        """Clear all captured logs"""
        self.log_records.clear()
    
    def get_recent_logs(self, count: int = 100) -> str:
        """Get recent N log entries"""
        recent = self.log_records[-count:] if len(self.log_records) > count else self.log_records
        return "\n".join(recent)

