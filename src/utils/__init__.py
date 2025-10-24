"""Utility functions and helpers"""

# Core patches - must be imported first
from . import timm_patch
# Note: mineru_runtime33_patches requires PDFProcessor, import manually when needed
from . import parallel_formula_enhancer

# Error handling
from .error_handling import CircuitBreaker

# Async processing
from .async_processor import AsyncRetryQueue, AsyncFallbackProcessor

# Logging
from .logger import DebugFileHandler, PerFileLogger, UILogHandler

# Monitoring
from .monitor import CrashMonitor, setup_crash_monitoring, monitored_function_wrapper

# Document utilities
from .document_utils import (
    safe_get_pdf_info,
    safe_get_layout_dets,
    sort_elements_by_reading_order,
    load_middle_json,
    validate_page_index,
    validate_page_completeness,
    bboxes_overlap,
    extract_text_from_lines
)

__all__ = [
    'timm_patch',
    'parallel_formula_enhancer',
    'CircuitBreaker',
    'AsyncRetryQueue',
    'AsyncFallbackProcessor',
    'DebugFileHandler',
    'PerFileLogger',
    'UILogHandler',
    'CrashMonitor',
    'setup_crash_monitoring',
    'monitored_function_wrapper',
    'safe_get_pdf_info',
    'safe_get_layout_dets',
    'sort_elements_by_reading_order',
    'load_middle_json',
    'validate_page_index',
    'validate_page_completeness',
    'bboxes_overlap',
    'extract_text_from_lines'
]

# Runtime patches module available for manual import:
# from src.utils import mineru_runtime33_patches
# mineru_runtime33_patches.apply_patches()

