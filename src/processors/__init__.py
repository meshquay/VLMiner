"""PDF processing modules"""

from .image_processor import ImageProcessor
from .enhancement_reporter import EnhancementReporter
from .gemini_client import GeminiClient, GeminiResponse
from .mineru_handler import MinerUHandler, MinerUResult, create_mineru_handler
from .spatial_mapper import (
    SpatialMapper, 
    BoundingBox, 
    LayoutElement, 
    PageInfo, 
    ElementType,
    create_spatial_mapper
)
from .formula_processor import FormulaProcessor, create_formula_processor
from .table_processor import TableProcessor, create_table_processor
from .content_processor import ContentProcessor, create_content_processor
from .enhancement_manager import EnhancementManager, create_enhancement_manager
from .document_builder import DocumentBuilder, create_document_builder
from .batch_processor import BatchProcessor, BatchResult, create_batch_processor
from .pdf_processor import PDFProcessor, create_pdf_processor
from .enhancement_extractor import (
    EnhancementExtractor,
    ImageElement,
    create_enhancement_extractor
)
from .concurrent_image_processor import (
    ConcurrentImageProcessor,
    create_concurrent_image_processor
)

__all__ = [
    # Legacy processors
    'EnhancementReporter',
    # Phase 1: Gemini Client
    'GeminiClient',
    'GeminiResponse',
    # Phase 2: MinerU Handler
    'MinerUHandler',
    'MinerUResult',
    'create_mineru_handler',
    # Phase 3: Spatial Mapper
    'SpatialMapper',
    'BoundingBox',
    'LayoutElement',
    'PageInfo',
    'ElementType',
    'create_spatial_mapper',
    # Enhancement Extractor (NEW)
    'EnhancementExtractor',
    'ImageElement',
    'create_enhancement_extractor',
    # Concurrent Image Processor (NEW)
    'ConcurrentImageProcessor',
    'create_concurrent_image_processor',
    # Phase 5: Core Processors
    'ImageProcessor',
    'FormulaProcessor',
    'create_formula_processor',
    'TableProcessor',
    'create_table_processor',
    'ContentProcessor',
    'create_content_processor',
    'EnhancementManager',
    'create_enhancement_manager',
    'DocumentBuilder',
    'create_document_builder',
    # Phase 6: Batch Processing
    'BatchProcessor',
    'BatchResult',
    'create_batch_processor',
    # Phase 7: Simplified PDF Processor
    'PDFProcessor',
    'create_pdf_processor'
]
