"""核心配置项"""

CONFIG = {
    # Processing settings
    "quality_threshold_conservative": 0.2,
    "quality_threshold_aggressive": 0.4,
    "garbled_text_threshold": 0.4,
    "min_chars_per_page": 50,
    "min_content_length": 100,  # Minimum content length for validation
    
    # Gemini API settings - Updated to latest 2.5 Flash specifications
    "temperature": 0.0,
    "max_tokens": 60000,  # Maximum for Gemini 2.5 Flash
    "max_retries": 3,     # Retries for better reliability
    "retry_delay": 1,     # Delay between retries (seconds)
    "timeout": 120,       # Timeout for large pages (seconds)
    "model": "gemini-2.5-flash",  # Latest Gemini model
    "use_system_prompt": True,
    "chunk_size": 30000,  # Size for chunking large content
    "overlap_size": 1000, # Overlap between chunks
    "force_json_output": True,  # Force structured output
    "validate_json": True,      # Validate responses
    
    # Multi-threading settings
    "max_workers": 20,         # Default max workers for concurrent processing
    "image_ocr_workers": 20,   # Workers for image OCR
    
    # Content analysis settings
    "enable_formula_analysis": True,
    "enable_table_analysis": True,
    
    # Layout analysis
    "use_visual_analysis": False,  # Disabled in favor of OpenCV validation
    "use_opencv_validation": True,  # Enable OpenCV-based validation
    "use_independent_visual_validation": False,  # Disable expensive visual validation
    "opencv_quality_threshold": 0.6,  # OpenCV validation sensitivity (0.0-1.0)
    "max_validation_pages": 10,  # Limit OpenCV validation to first N pages
    
    # Output format settings
    "use_gemini_text_ocr": False,
    "enable_image_descriptions": True,
    
    # Prompt configurations
    "default_text_revision_prompt": """Please review the following text and fix any obvious OCR errors, maintain technical accuracy, and preserve the original language. Format equations in LaTeX when appropriate, and keep the original structure intact:""",
    
    # OpenCV validation settings
    "opencv_validation": {
        "enabled": True,
        "quality_threshold": 0.6,
        "max_pages": 10,
        "detect_formulas": True,
        "detect_tables": True,
        "detect_layout": True
    }
}

