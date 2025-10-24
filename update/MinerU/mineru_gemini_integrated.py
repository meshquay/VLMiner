#!/usr/bin/env python3

import os
import time
import json
import base64
import logging
import random
import gradio as gr
import fitz  # PyMuPDF
from PIL import Image as PILImage
import io
import threading
import shutil
import re
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote

# MinerU Official Imports
from mineru.cli.common import do_parse, read_fn, pdf_suffixes, image_suffixes, prepare_env
from mineru.data.data_reader_writer import FileBasedDataWriter
from mineru.utils.config_reader import get_device
from mineru.utils.model_utils import get_vram
from mineru.version import __version__
from mineru.backend.pipeline.pipeline_analyze import doc_analyze as pipeline_doc_analyze
from mineru.backend.pipeline.model_json_to_middle_json import result_to_middle_json as pipeline_result_to_middle_json
from mineru.backend.pipeline.pipeline_middle_json_mkcontent import union_make as pipeline_union_make
from mineru.utils.enum_class import MakeMode

# MinerU additional imports for enhanced functionality
from mineru.utils.pdf_classify import classify
from mineru.utils.pdf_image_tools import load_images_from_pdf

# Gemini and other imports
import google.generativeai as genai
from litellm import completion
import concurrent.futures
import zipfile
import tempfile
import fasttext
import numpy as np
import cv2


class ContentType:
    Image = 'image'
    Table = 'table'
    Text = 'text'
    InlineEquation = 'inline_equation'
    InterlineEquation = 'interline_equation'


class BlockType:
    Image = 'image'
    ImageBody = 'image_body'
    ImageCaption = 'image_caption'
    ImageFootnote = 'image_footnote'
    Table = 'table'
    TableBody = 'table_body'
    TableCaption = 'table_caption'
    TableFootnote = 'table_footnote'
    Text = 'text'
    Title = 'title'
    InterlineEquation = 'interline_equation'
    Footnote = 'footnote'
    Discarded = 'discarded'
    List = 'list'
    Index = 'index'


class GeminiMinerUProcessor:
    """Integrated processor that uses official MinerU pipeline with Gemini OCR enhancement"""
    
    # Thresholds for PDF type analysis
    TEXT_CONTENT_THRESHOLD_CHARS_PER_PAGE = 100
    AVG_TEXT_CONTENT_THRESHOLD_CHARS_PER_DOC = 50
    MIN_PAGES_FOR_AVG_TEXT_CHECK = 3
    MIN_TEXT_BLOCK_CHAR_LENGTH = 20

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(self.__class__.__name__)
        self.processing_cancelled = False
        
        # Initialize language detection model
        try:
            self.lang_model = fasttext.load_model('mineru/resources/fasttext-langdetect/lid.176.bin')
        except Exception as e:
            self.logger.warning(f"Could not load language detection model: {e}")
            self.lang_model = None

    def call_gemini(self, model_name: str, messages: List[Dict], run_config: Dict) -> Optional[str]:
        """Call Gemini API with proper error handling and retries"""
        max_retries = run_config.get('max_retries', 3)
        retry_delay = run_config.get('retry_delay', 2)
        temperature = run_config.get('temperature', 0.1)
        max_tokens = run_config.get('max_tokens', 4096)
        api_key = run_config.get('api_key', '')
        timeout_seconds = run_config.get('timeout', 60)
        use_litellm = run_config.get('use_litellm', False)

        if not api_key:
            self.logger.error("No API key provided")
            return None

        for attempt in range(max_retries):
            try:
                if use_litellm:
                    return self._call_gemini_litellm(
                        model_name, messages, max_retries, retry_delay,
                        temperature, max_tokens, api_key, timeout_seconds
                    )
                else:
                    return self._call_gemini_direct(
                        model_name, messages, max_retries, retry_delay,
                        temperature, max_tokens, api_key, timeout_seconds
                    )
            except Exception as e:
                self.logger.warning(f"Attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay * (attempt + 1))
                
        return None

    def _call_gemini_direct(self, model_name: str, messages: List[Dict], actual_retries: int, 
                           retry_delay: int, temperature: float, max_tokens: int, 
                           api_key: str, timeout_seconds: int) -> Optional[str]:
        """Direct Gemini API call"""
        import signal
        
        def api_call_with_timeout():
            try:
                genai.configure(api_key=api_key)
                model = genai.GenerativeModel(model_name)
                
                # Convert messages to Gemini format
                if len(messages) > 0 and 'content' in messages[0]:
                    content_parts = []
                    for item in messages[0]['content']:
                        if item['type'] == 'text':
                            content_parts.append(item['text'])
                        elif item['type'] == 'image_url':
                            # Handle base64 image
                            image_data = item['image_url']['url'].split(',')[1]
                            image_bytes = base64.b64decode(image_data)
                            image = PILImage.open(io.BytesIO(image_bytes))
                            content_parts.append(image)
                    
                    response = model.generate_content(
                        content_parts,
                        generation_config={
                            'temperature': temperature,
                            'max_output_tokens': max_tokens,
                        }
                    )
                    return response.text
                    
            except Exception as e:
                self.logger.error(f"Gemini API error: {e}")
                return None

        try:
            def timeout_handler(signum, frame):
                raise TimeoutError("API call timed out")
            
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout_seconds)
            
            try:
                result = api_call_with_timeout()
                signal.alarm(0)
                return result
            except TimeoutError:
                self.logger.error(f"API call timed out after {timeout_seconds} seconds")
                return None
        except Exception as e:
            self.logger.error(f"Error in API call: {e}")
            return None

    def _call_gemini_litellm(self, model_name: str, messages: List[Dict], actual_retries: int,
                            retry_delay: int, temperature: float, max_tokens: int,
                            api_key: str, timeout_seconds: int) -> Optional[str]:
        """LiteLLM wrapper for Gemini"""
        try:
            response = completion(
                model=f"gemini/{model_name}",
                messages=messages,
                api_key=api_key,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout_seconds
            )
            return response.choices[0].message.content
        except Exception as e:
            self.logger.error(f"LiteLLM error: {e}")
            return None

    def process_pdf_with_mineru_and_gemini(self, pdf_path: Path, output_dir: Path, 
                                         run_config: Dict) -> Dict[str, Any]:
        """
        Core PDF processing using enhanced MinerU + Gemini integration:
        - Uses official MinerU pipeline for initial processing
        - Applies intelligent Gemini OCR enhancement where needed
        - Maintains all MinerU's advanced features while adding Gemini capabilities
        """
        try:
            self.logger.info(f"🚀 Starting integrated processing for {pdf_path.name}")
            
            # Prepare directories
            pdf_stem = pdf_path.stem
            output_dir_for_md = output_dir / f"{pdf_stem}_output"
            actual_image_save_dir_on_disk = output_dir_for_md / "images"
            
            output_dir_for_md.mkdir(parents=True, exist_ok=True)
            actual_image_save_dir_on_disk.mkdir(parents=True, exist_ok=True)
            
            # Process with MinerU pipeline first
            mineru_result = self._process_with_mineru_pipeline(pdf_path, output_dir_for_md, run_config)
            
            # Analyze if Gemini enhancement is needed
            enhancement_analysis = self._analyze_content_for_enhancement(pdf_path, mineru_result, run_config)
            
            # Apply Gemini enhancement if beneficial
            if enhancement_analysis.get('needs_enhancement', False):
                self.logger.info("🤖 Applying Gemini OCR enhancement")
                enhanced_result = self._enhance_with_gemini_ocr(pdf_path, mineru_result, output_dir_for_md, run_config)
            else:
                self.logger.info("✅ MinerU results are sufficient, skipping Gemini enhancement")
                enhanced_result = mineru_result
            
            # Create final outputs
            final_result = self._create_final_outputs(pdf_path, enhanced_result, output_dir_for_md, run_config)
            
            return final_result
            
        except Exception as e:
            self.logger.error(f"Error in integrated processing: {e}")
            return {"success": False, "error": str(e)}

    def _process_with_mineru_pipeline(self, pdf_path: Path, output_dir: Path, 
                                    run_config: Dict) -> Dict[str, Any]:
        """Process PDF using official MinerU pipeline"""
        
        try:
            self.logger.info("🔧 Running MinerU pipeline processing...")
            
            # Prepare environment and configuration
            prepare_env()
            
            # Get configuration parameters
            lang_hint = run_config.get("mineru_lang_hint_default", "ch")
            formula_enable = run_config.get("mineru_formula_enable", True)
            table_enable = run_config.get("mineru_table_enable", True)
            
            # Create image writer for handling extracted images
            image_dir = output_dir / "images"
            image_dir.mkdir(parents=True, exist_ok=True)
            image_writer = FileBasedDataWriter(parent_dir=str(image_dir))
            
            # Process using MinerU's official pipeline
            with open(pdf_path, 'rb') as f:
                pdf_bytes = f.read()
            
            # Initialize the document dataset
            from mineru.data.dataset import PymuDocDataset
            pdf_doc = PymuDocDataset(bits=pdf_bytes, lang=lang_hint)
            
            # Classify PDF type
            pdf_classification = pdf_doc.classify()
            self.logger.info(f"PDF classified as: {pdf_classification}")
            
            # Run document analysis
            if pdf_classification.name == "OCR":
                self.logger.info("Using OCR mode for image-based PDF")
                infer_result = pdf_doc.apply(
                    pipeline_doc_analyze,
                    ocr=True,
                    lang=lang_hint,
                    layout_model="doclayout_yolo",
                    formula_enable=formula_enable,
                    table_enable=table_enable,
                )
            else:
                self.logger.info("Using TXT mode for text-based PDF")
                infer_result = pdf_doc.apply(
                    pipeline_doc_analyze,
                    ocr=False,
                    lang=lang_hint,
                    layout_model="doclayout_yolo",
                    formula_enable=formula_enable,
                    table_enable=table_enable,
                )
            
            # Convert to middle JSON format
            middle_json_result = pipeline_result_to_middle_json(
                infer_result.get_infer_res(),
                pdf_doc,
                image_writer,
                pdf_classification
            )
            
            # Generate markdown content
            markdown_content = pipeline_union_make(
                middle_json_result,
                MakeMode.FULL,
                ""  # No image directory prefix for cleaner paths
            )
            
            # Fix image paths in markdown
            fixed_markdown = self._fix_image_paths_in_markdown(markdown_content)
            
            return {
                "success": True,
                "markdown_content": fixed_markdown,
                "infer_result": infer_result,
                "middle_json": middle_json_result,
                "pdf_doc": pdf_doc,
                "image_writer": image_writer,
                "classification": pdf_classification
            }
            
        except Exception as e:
            self.logger.error(f"MinerU pipeline processing failed: {e}")
            return {"success": False, "error": str(e)}

    def _enhance_with_gemini_ocr(self, pdf_path: Path, mineru_result: Dict, 
                               output_dir: Path, run_config: Dict) -> Dict[str, Any]:
        """Apply Gemini OCR enhancement to improve MinerU results"""
        
        try:
            # Get pages that need enhancement
            enhancement_analysis = self._analyze_content_for_enhancement(pdf_path, mineru_result, run_config)
            target_pages = enhancement_analysis.get('target_pages', [])
            
            if not target_pages:
                self.logger.info("No pages require Gemini enhancement")
                return mineru_result
            
            self.logger.info(f"Enhancing {len(target_pages)} pages with Gemini OCR")
            
            # Extract and process target pages with Gemini
            gemini_content = self._extract_and_process_pages_with_gemini(pdf_path, target_pages, run_config)
            
            # Integrate Gemini results with MinerU structure
            enhanced_markdown = self._integrate_gemini_with_mineru(
                mineru_result.get('markdown_content', ''),
                gemini_content,
                run_config
            )
            
            # Update result
            enhanced_result = mineru_result.copy()
            enhanced_result['markdown_content'] = enhanced_markdown
            enhanced_result['gemini_enhanced'] = True
            enhanced_result['enhanced_pages'] = target_pages
            
            return enhanced_result
            
        except Exception as e:
            self.logger.error(f"Gemini enhancement failed: {e}")
            return mineru_result

    def _analyze_content_for_enhancement(self, pdf_path: Path, mineru_result: Dict, 
                                       run_config: Dict) -> Dict[str, Any]:
        """Analyze MinerU results to determine if Gemini enhancement would be beneficial"""
        
        if not mineru_result.get('success', False):
            return {'needs_enhancement': False, 'target_pages': []}
        
        markdown_content = mineru_result.get('markdown_content', '')
        
        # Simple heuristics for enhancement decision
        needs_enhancement = False
        target_pages = []
        
        # Check for common issues that Gemini can help with
        quality_issues = []
        
        # 1. Check for broken formulas
        if self._has_extraction_issues(markdown_content):
            quality_issues.append("formula_issues")
            needs_enhancement = True
        
        # 2. Check for very short content (possible OCR failure)
        if len(markdown_content.strip()) < 500:
            quality_issues.append("short_content")
            needs_enhancement = True
        
        # 3. Check for garbled text patterns
        garbled_ratio = self._detect_garbled_text_ratio(markdown_content)
        if garbled_ratio > 0.1:
            quality_issues.append("garbled_text")
            needs_enhancement = True
        
        # If enhancement is needed, determine target pages
        if needs_enhancement:
            total_pages = self._get_pdf_page_count(pdf_path)
            if total_pages <= 10:
                # For small PDFs, enhance all pages
                target_pages = list(range(total_pages))
            else:
                # For larger PDFs, enhance first few pages as sample
                target_pages = list(range(min(3, total_pages)))
        
        return {
            'needs_enhancement': needs_enhancement,
            'target_pages': target_pages,
            'quality_issues': quality_issues,
            'garbled_ratio': garbled_ratio
        }

    def _extract_and_process_pages_with_gemini(self, pdf_path: Path, target_pages: List[int],
                                             run_config: Dict) -> str:
        """Extract specific pages and process them with Gemini OCR"""
        
        try:
            gemini_pages = []
            
            # Open PDF for page extraction
            doc = fitz.open(pdf_path)
            
            for page_num in target_pages:
                if page_num >= len(doc):
                    continue
                
                # Convert page to image
                page = doc.load_page(page_num)
                mat = fitz.Matrix(2.0, 2.0)  # 2x zoom for better quality
                pix = page.get_pixmap(matrix=mat)
                img_data = pix.tobytes("png")
                
                # Process with Gemini
                page_content = self._process_page_image_with_gemini(img_data, page_num, run_config)
                if page_content:
                    gemini_pages.append(f"# Page {page_num + 1}\n\n{page_content}")
            
            doc.close()
            
            return "\n\n".join(gemini_pages)
            
        except Exception as e:
            self.logger.error(f"Failed to process pages with Gemini: {e}")
            return ""

    def _process_page_image_with_gemini(self, img_data: bytes, page_num: int,
                                      run_config: Dict) -> str:
        """Process a single page image with Gemini OCR"""
        
        try:
            # Convert image data to base64
            img_base64 = base64.b64encode(img_data).decode('utf-8')
            
            # Get OCR prompt
            ocr_prompt = self._get_ocr_prompt(run_config)
            
            # Prepare message for Gemini
            messages = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": ocr_prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img_base64}"}
                    }
                ]
            }]
            
            # Call Gemini
            model_name = run_config.get("model_name", "gemini-1.5-flash")
            result = self.call_gemini(model_name, messages, run_config)
            
            return result if result else ""
            
        except Exception as e:
            self.logger.error(f"Failed to process page {page_num} with Gemini: {e}")
            return ""

    def _get_ocr_prompt(self, run_config: Dict) -> str:
        """Get OCR prompt based on configuration"""
        
        lang_hint = run_config.get("mineru_lang_hint_default", "ch")
        
        if lang_hint == "ch":
            return """请仔细分析这个页面的内容，包括文本、公式、表格等，并按以下要求输出：

1. 保持原有的布局和格式
2. 数学公式用LaTeX格式（用$$包围块级公式，用$包围行内公式）
3. 表格用Markdown格式
4. 保持段落结构和层次
5. 确保所有文字都准确识别

请直接输出处理后的内容，不需要额外说明。"""
        
        else:
            return """Please carefully analyze the content of this page, including text, formulas, tables, etc., and output according to the following requirements:

1. Maintain the original layout and format
2. Mathematical formulas in LaTeX format (use $$ for block formulas, $ for inline formulas)
3. Tables in Markdown format
4. Maintain paragraph structure and hierarchy
5. Ensure all text is accurately recognized

Please output the processed content directly without additional explanations."""

    def _integrate_gemini_with_mineru(self, mineru_content: str, gemini_content: str,
                                    run_config: Dict) -> str:
        """Intelligently integrate Gemini OCR results with MinerU structure"""
        
        if not gemini_content.strip():
            return mineru_content
        
        # For now, use a simple integration strategy
        # In production, this could be more sophisticated
        integration_mode = run_config.get("integration_mode", "replace_enhanced_pages")
        
        if integration_mode == "replace_enhanced_pages":
            # Replace the enhanced pages with Gemini results
            return self.integrate_gemini_ocr_with_mineru_structure(mineru_content, gemini_content, "")
        elif integration_mode == "append":
            # Append Gemini results
            return f"{mineru_content}\n\n## Enhanced Content\n\n{gemini_content}"
        else:
            # Default: prefer MinerU structure with Gemini enhancement
            return self.integrate_gemini_ocr_with_mineru_structure(mineru_content, gemini_content, "")

    def _create_final_outputs(self, pdf_path: Path, processing_result: Dict,
                            output_dir: Path, run_config: Dict) -> Dict[str, Any]:
        """Create final output files and summary"""
        
        try:
            pdf_stem = pdf_path.stem
            
            # Save markdown file
            markdown_path = output_dir / f"{pdf_stem}.md"
            with open(markdown_path, 'w', encoding='utf-8') as f:
                f.write(processing_result.get('markdown_content', ''))
            
            # Save metadata
            metadata = {
                'pdf_name': pdf_path.name,
                'processing_time': time.time(),
                'mineru_version': __version__,
                'gemini_enhanced': processing_result.get('gemini_enhanced', False),
                'enhanced_pages': processing_result.get('enhanced_pages', []),
                'classification': str(processing_result.get('classification', '')),
                'success': processing_result.get('success', False)
            }
            
            metadata_path = output_dir / f"{pdf_stem}_metadata.json"
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)
            
            # Create ZIP if requested
            zip_path = None
            if run_config.get('create_zip', False):
                zip_path = self._create_zip_archive(output_dir, pdf_stem)
            
            return {
                'success': True,
                'markdown_path': markdown_path,
                'metadata_path': metadata_path,
                'zip_path': zip_path,
                'output_dir': output_dir,
                'metadata': metadata
            }
            
        except Exception as e:
            self.logger.error(f"Failed to create final outputs: {e}")
            return {'success': False, 'error': str(e)}

    def _create_zip_archive(self, source_dir: Path, pdf_stem: str) -> Optional[Path]:
        """Create ZIP archive of all outputs"""
        try:
            zip_path = source_dir.parent / f"{pdf_stem}_output.zip"
            
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                for file_path in source_dir.rglob('*'):
                    if file_path.is_file():
                        arcname = file_path.relative_to(source_dir)
                        zipf.write(file_path, arcname)
            
            self.logger.info(f"📦 Created ZIP archive: {zip_path}")
            return zip_path
            
        except Exception as e:
            self.logger.error(f"Failed to create ZIP archive: {e}")
            return None

    def _get_pdf_page_count(self, pdf_path: Path) -> int:
        """Get total number of pages in PDF"""
        try:
            doc = fitz.open(pdf_path)
            page_count = len(doc)
            doc.close()
            return page_count
        except Exception as e:
            self.logger.error(f"Failed to get page count: {e}")
            return 0

    def _has_extraction_issues(self, content: str) -> bool:
        """Check if content has common extraction issues"""
        
        # Check for broken formulas
        if re.search(r'[\\$]{2,}', content):  # Multiple dollar signs or backslashes
            return True
        
        # Check for too many special characters (OCR artifacts)
        special_char_ratio = len(re.findall(r'[^\w\s\-.,!?()[\]{}]', content)) / max(len(content), 1)
        if special_char_ratio > 0.1:
            return True
        
        # Check for repeated characters (OCR errors)
        if re.search(r'(.)\1{4,}', content):  # Same character repeated 5+ times
            return True
        
        return False

    def _detect_garbled_text_ratio(self, content: str) -> float:
        """Detect ratio of potentially garbled text"""
        
        if not content:
            return 0.0
        
        # Count suspicious patterns
        suspicious_patterns = [
            r'[^\w\s]{3,}',  # 3+ consecutive special characters
            r'\w{15,}',      # Very long words (15+ chars)
            r'[A-Z]{5,}',    # 5+ consecutive capitals
            r'\d{10,}'       # 10+ consecutive digits
        ]
        
        total_matches = 0
        for pattern in suspicious_patterns:
            matches = re.findall(pattern, content)
            total_matches += len(matches)
        
        # Calculate ratio
        words = len(content.split())
        return total_matches / max(words, 1)

    def integrate_gemini_ocr_with_mineru_structure(self, mineru_markdown: str, gemini_ocr_content: str, pdf_stem: str) -> str:
        """Intelligently integrate Gemini OCR content with MinerU's structure"""
        
        self.logger.info(f"🔄 Integrating Gemini OCR with MinerU structure for {pdf_stem}")
        
        # Extract images from MinerU markdown for strategic placement
        images_with_descriptions = self._extract_images_with_descriptions(mineru_markdown)
        
        # Clean and process Gemini content
        clean_gemini_content = self._clean_page_content(gemini_ocr_content)
        
        # Insert images strategically into Gemini text
        enhanced_content = self._insert_images_into_gemini_text(clean_gemini_content, images_with_descriptions)
        
        return enhanced_content

    def _extract_images_with_descriptions(self, mineru_markdown: str) -> List[Dict]:
        """Extract images with their contextual descriptions from MinerU markdown"""
        images = []
        lines = mineru_markdown.split('\n')
        
        for i, line in enumerate(lines):
            # Pattern for markdown images: ![alt text](path)
            image_match = re.search(r'!\[([^\]]*)\]\(([^)]+)\)', line)
            if image_match:
                alt_text = image_match.group(1)
                image_path = image_match.group(2)
                
                # Extract contextual description from surrounding lines
                description = self._extract_image_description_from_context(lines, i, alt_text)
                
                images.append({
                    'filename': Path(image_path).name,
                    'path': image_path,
                    'alt_text': alt_text,
                    'description': description,
                    'line_index': i
                })
                
        self.logger.info(f"📸 Extracted {len(images)} images with descriptions")
        return images

    def _extract_image_description_from_context(self, lines: List[str], image_line: int, alt_text: str) -> str:
        """Extract meaningful description from context around an image"""
        
        # Look for context in surrounding lines
        context_lines = []
        
        # Check lines before the image
        for i in range(max(0, image_line - 3), image_line):
            line = lines[i].strip()
            if line and not line.startswith('![') and not line.startswith('#'):
                context_lines.append(line)
        
        # Check lines after the image
        for i in range(image_line + 1, min(len(lines), image_line + 4)):
            line = lines[i].strip()
            if line and not line.startswith('![') and not line.startswith('#'):
                context_lines.append(line)
        
        # Combine context
        context = ' '.join(context_lines).strip()
        
        # If no meaningful context, use alt text
        if len(context) < 20:
            return alt_text if alt_text else "Image"
        
        return context[:200]  # Limit description length

    def _insert_images_into_gemini_text(self, gemini_text: str, images_with_descriptions: List[Dict]) -> str:
        """Strategically insert images into Gemini OCR text based on context matching"""
        
        if not images_with_descriptions:
            return gemini_text
        
        lines = gemini_text.split('\n')
        enhanced_lines = []
        already_inserted = set()
        
        for i, line in enumerate(lines):
            enhanced_lines.append(line)
            
            # Skip empty lines or headers
            if not line.strip() or line.strip().startswith('#'):
                continue
            
            # Find best matching image for this context
            best_image = self._find_best_image_for_context(line, images_with_descriptions, already_inserted)
            
            if best_image:
                # Insert image after this line
                enhanced_lines.append("")  # Empty line for spacing
                enhanced_lines.append(f"![{best_image['alt_text']}]({best_image['path']})")
                enhanced_lines.append("")  # Empty line for spacing
                already_inserted.add(best_image['filename'])
        
        # Add any remaining images at the end
        remaining_images = [img for img in images_with_descriptions if img['filename'] not in already_inserted]
        if remaining_images:
            enhanced_lines.append("\n## Additional Images\n")
            for img in remaining_images:
                enhanced_lines.append(f"![{img['alt_text']}]({img['path']})")
                enhanced_lines.append("")
        
        return '\n'.join(enhanced_lines)

    def _find_best_image_for_context(self, text_line: str, images: List[Dict], already_inserted: set) -> Dict:
        """Find the best matching image for a given text context"""
        
        available_images = [img for img in images if img['filename'] not in already_inserted]
        if not available_images:
            return None
        
        best_image = None
        best_score = 0
        
        for image in available_images:
            # Calculate similarity score based on description and alt text
            score = 0
            
            # Check for keyword matches
            text_lower = text_line.lower()
            desc_lower = image['description'].lower()
            alt_lower = image['alt_text'].lower()
            
            # Direct keyword matching
            common_words = set(text_lower.split()) & set(desc_lower.split())
            score += len(common_words) * 2
            
            # Alt text matching
            alt_words = set(alt_lower.split()) & set(text_lower.split())
            score += len(alt_words) * 3
            
            # Formula/equation context
            if any(keyword in text_lower for keyword in ['formula', 'equation', 'math', '=', '$']):
                if any(keyword in desc_lower for keyword in ['formula', 'equation', 'math']):
                    score += 5
            
            # Table context
            if any(keyword in text_lower for keyword in ['table', 'data', 'result']):
                if any(keyword in desc_lower for keyword in ['table', 'data']):
                    score += 5
            
            if score > best_score:
                best_score = score
                best_image = image
        
        # Only return if score is meaningful
        return best_image if best_score > 1 else None

    def _clean_page_content(self, page_content: str) -> str:
        """Clean and normalize page content"""
        if not page_content:
            return ""
        
        # Remove excessive whitespace
        content = re.sub(r'\n\s*\n\s*\n', '\n\n', page_content)
        
        # Fix common OCR artifacts
        content = re.sub(r'([a-z])([A-Z])', r'\1 \2', content)  # Add space between camelCase
        content = re.sub(r'(\d)([A-Za-z])', r'\1 \2', content)  # Add space between numbers and letters
        
        # Clean up mathematical expressions
        content = re.sub(r'\s+([+\-=*/])\s+', r' \1 ', content)  # Normalize operators
        
        return content.strip()

    def ocr_selected_image(self, image_path: Path, model_name: str, run_config: Dict, ocr_prompt: str) -> Optional[str]:
        """Enhanced OCR for a single image with comprehensive validation and processing"""
        
        if not image_path.exists():
            self.logger.error(f"🚨 CRITICAL: Image file not found: {image_path}")
            return None
        
        try:
            # Convert image to base64
            image_base64 = self._image_to_base64(image_path)
            if not image_base64:
                self.logger.error(f"Failed to convert image to base64: {image_path}")
                return None
            
            # Prepare messages for Gemini
            messages = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": ocr_prompt},
                    {
                        "type": "image_url", 
                        "image_url": {"url": f"data:image/png;base64,{image_base64}"}
                    }
                ]
            }]
            
            # Validate message structure
            content_parts = messages[0]["content"]
            text_parts = [part for part in content_parts if part.get("type") == "text" and part.get("text", "").strip()]
            image_parts = [part for part in content_parts if part.get("type") == "image_url"]
            
            if not text_parts or not image_parts:
                self.logger.error(f"🚨 CRITICAL: Missing text or image parts for {image_path}")
                return None
            
            self.logger.debug(f"🔧 Sending validated message: {len(text_parts)} text parts, {len(image_parts)} image parts")
            
            result = self.call_gemini(model_name, messages, run_config)
            
            # Debug log result
            if result:
                self.logger.debug(f"✅ OCR successful for {image_path.name}, result length: {len(result)}")
            else:
                self.logger.warning(f"❌ OCR failed for {image_path.name}")
                
            return result
            
        except Exception as e:
            self.logger.error(f"Error in OCR processing for {image_path}: {e}")
            return None

    def _construct_image_markdown_link(self, full_image_path: Path, pdf_output_dir: Path, ext_http_config: Dict) -> str:
        """Constructs a Markdown link for an image, handling local URI and external HTTP server cases."""
        
        # For the final markdown, the image 'alt text' will just be its filename.
        image_alt_text = f"Image: {full_image_path.name}"

        # Debug logging for HTTP configuration
        self.logger.debug(f"Constructing image link for: {full_image_path.name}")
        self.logger.debug(f"HTTP server enabled: {ext_http_config.get('use_external_http_server', False)}")
        self.logger.debug(f"HTTP template: {ext_http_config.get('http_image_url_template', 'None')}")

        if ext_http_config.get("use_external_http_server") and ext_http_config.get("http_image_url_template"):
            url_template_input = ext_http_config["http_image_url_template"].strip()
            
            # {FOLDER_NAME} is the PDF's specific output directory name, e.g., "MyDoc_output"
            folder_name_segment = quote(pdf_output_dir.name)
            
            # {IMAGE_FILENAME} is the relative path of the image within that folder, e.g., "mineru_elements/images/formula_0.png"
            try:
                relative_image_path = full_image_path.relative_to(pdf_output_dir)
                # Convert to forward slashes for URL compatibility
                image_file_segment = quote(relative_image_path.as_posix())
            except ValueError:
                self.logger.warning(f"Could not determine relative path for image {full_image_path} against base {pdf_output_dir}. Using filename only for URL.")
                image_file_segment = quote(full_image_path.name)

            # Copy image to HTTP server directory if server_directory is specified
            server_directory = ext_http_config.get("server_directory")
            if server_directory and Path(server_directory).exists():
                try:
                    server_dir_path = Path(server_directory)
                    # Create the same folder structure in server directory
                    target_folder = server_dir_path / pdf_output_dir.name
                    target_folder.mkdir(parents=True, exist_ok=True)
                    
                    # Copy the image file maintaining the relative path structure
                    target_image_path = target_folder / relative_image_path
                    target_image_path.parent.mkdir(parents=True, exist_ok=True)
                    
                    if not target_image_path.exists() or target_image_path.stat().st_size != full_image_path.stat().st_size:
                        shutil.copy2(full_image_path, target_image_path)
                        self.logger.info(f"📁 Copied image to server directory: {target_image_path}")
                    else:
                        self.logger.debug(f"Image already exists in server directory: {target_image_path}")
                        
                except Exception as e:
                    self.logger.error(f"Failed to copy image to server directory: {e}")

            # Smart template handling: support both explicit placeholders and simple base URLs
            if "{FOLDER_NAME}" in url_template_input and "{IMAGE_FILENAME}" in url_template_input:
                # User provided explicit placeholders - use them
                http_image_url = url_template_input.replace("{FOLDER_NAME}", folder_name_segment)
                http_image_url = http_image_url.replace("{IMAGE_FILENAME}", image_file_segment)
                self.logger.info(f"✅ Generated HTTP URL (explicit placeholders): {http_image_url}")
            elif "{FOLDER_NAME}" in url_template_input or "{IMAGE_FILENAME}" in url_template_input:
                # Partial placeholders - warn and fall back
                self.logger.warning("HTTP URL template has incomplete placeholders. Use both {FOLDER_NAME} and {IMAGE_FILENAME} or provide a simple base URL.")
                # Fall through to local file URI logic
                image_file_uri = full_image_path.resolve().as_uri()
                self.logger.info(f"Using local file URI for image link: {image_file_uri}")
                return f"![{image_alt_text}]({image_file_uri})"
            else:
                # Simple base URL provided - automatically append folder and image path
                base_url = url_template_input.rstrip('/')  # Remove trailing slash if present
                http_image_url = f"{base_url}/{folder_name_segment}/{image_file_segment}"
                self.logger.info(f"✅ Generated HTTP URL (auto-append): {http_image_url}")
            
            return f"![{image_alt_text}]({http_image_url})"
        
        # Default case: Not using external HTTP server or template is invalid
        image_file_uri = full_image_path.resolve().as_uri()
        self.logger.info(f"Using local file URI for image link: {image_file_uri}")
        return f"![{image_alt_text}]({image_file_uri})"

    def _fix_image_paths_in_markdown(self, markdown_content: str) -> str:
        """Fix image paths in markdown content to remove MinerU's automatic prefixes"""
        
        def fix_image_path(match):
            original_path = match.group(1)
            # Remove 'mineru_elements/' prefix that MinerU automatically adds
            if original_path.startswith('mineru_elements/'):
                fixed_path = original_path.replace('mineru_elements/', '', 1)
                return f"![{match.group(0).split('](')[0][2:]}]({fixed_path})"
            return match.group(0)
        
        # Pattern to match markdown images: ![alt text](path)
        pattern = r'!\[([^\]]*)\]\(([^)]+)\)'
        fixed_content = re.sub(pattern, fix_image_path, markdown_content)
        
        return fixed_content

    def _image_to_base64(self, image_path: Path) -> str:
        """Convert image file to base64 string"""
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            self.logger.error(f"Failed to convert image to base64: {e}")
            return ""

    def save_layout_data_to_json(self, layout_data: Dict[str, Any], output_json_path: Path):
        """Saves the aggregated layout data for a PDF to a JSON file."""
        try:
            with open(output_json_path, 'w', encoding='utf-8') as f_json:
                json.dump(layout_data, f_json, ensure_ascii=False, indent=4)
            self.logger.info(f"Successfully saved layout metadata to: {output_json_path}")
        except Exception as e:
            self.logger.error(f"Failed to save layout metadata to {output_json_path}: {e}", exc_info=True)


class WebUI:
    """Comprehensive Web UI for Gemini-Enhanced MinerU"""

    class UILogger(logging.Handler):
        def __init__(self, max_individual_line_length: int = 8000):
            super().__init__()
            self.logs = []
            self.max_individual_line_length = max_individual_line_length

        def emit(self, record):
            log_entry = self.format(record)
            if len(log_entry) > self.max_individual_line_length:
                log_entry = log_entry[:self.max_individual_line_length] + f" ... [truncated, was {len(log_entry)} chars]"
            
            self.logs.append(log_entry)
            if len(self.logs) > 1000:  # Keep only last 1000 log entries
                self.logs.pop(0)

        def get_logs_str(self):
            return '\n'.join(self.logs)

    def __init__(self, initial_config: Dict):
        self.config = initial_config
        self.processor = None
        self.cancel_flag = threading.Event()
        self.setup_logging()

    def setup_logging(self):
        """Setup comprehensive logging"""
        self.ui_logger = self.UILogger()
        self.ui_logger.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        self.ui_logger.setFormatter(formatter)

    def cancel_processing(self):
        """Cancel ongoing processing"""
        self.cancel_flag.set()
        if self.processor:
            self.processor.logger.info("🛑 Processing cancelled by user")

    def process_batch_with_mineru(
        self, api_key_val: str, files_list, folder_path_str: str,
        use_ext_http: bool, ext_http_url_template: str, server_directory: str,
        create_zip: bool, output_base_dir_str: str,
        ui_model_name: str, ui_max_tokens: int, ui_temperature: float,
        ui_max_workers: int, ui_max_retries: int, ui_retry_delay: int, ui_timeout: int,
        ui_text_revision_prompt: str,
        gemini_image_descriptions: bool, gemini_formula_processing: bool,
        gemini_table_processing: bool, ui_use_gemini_text_ocr: bool,
        gemini_ocr_workers: int, run_config_overrides_json: str,
        progress=gr.Progress(track_tqdm=True)
    ):
        """Comprehensive batch processing with full feature support"""
        
        try:
            # Reset cancel flag
            self.cancel_flag.clear()
            
            # Validate inputs
            if not api_key_val.strip():
                return "❌ Error: Gemini API key is required", "", ""
            
            # Determine input source
            pdf_files = []
            if files_list:
                pdf_files = [f.name for f in files_list if f.name.lower().endswith('.pdf')]
            elif folder_path_str and Path(folder_path_str).exists():
                folder_path = Path(folder_path_str)
                pdf_files = [str(f) for f in folder_path.glob("*.pdf")]
            
            if not pdf_files:
                return "❌ Error: No PDF files found to process", "", ""
            
            # Prepare output directory
            output_base_dir = Path(output_base_dir_str)
            output_base_dir.mkdir(parents=True, exist_ok=True)
            
            # Parse run config overrides
            run_config_overrides = {}
            if run_config_overrides_json.strip():
                try:
                    run_config_overrides = json.loads(run_config_overrides_json)
                except json.JSONDecodeError as e:
                    return f"❌ Error: Invalid JSON in run config overrides: {e}", "", ""
            
            # Prepare comprehensive run configuration
            run_config = {
                "api_key": api_key_val,
                "model_name": ui_model_name,
                "max_tokens": ui_max_tokens,
                "temperature": ui_temperature,
                "max_retries": ui_max_retries,
                "retry_delay": ui_retry_delay,
                "timeout_seconds": ui_timeout,
                "text_revision_prompt": ui_text_revision_prompt,
                "gemini_image_descriptions": gemini_image_descriptions,
                "gemini_formula_processing": gemini_formula_processing,
                "gemini_table_processing": gemini_table_processing,
                "use_gemini_text_ocr": ui_use_gemini_text_ocr,
                "gemini_ocr_workers": gemini_ocr_workers,
                "create_zip": create_zip,
                "mineru_lang_hint_default": "ch",  # Can be made configurable
                "mineru_formula_enable": True,
                "mineru_table_enable": True,
                **run_config_overrides
            }
            
            # HTTP configuration
            ext_http_config = {
                "use_external_http_server": use_ext_http,
                "http_image_url_template": ext_http_url_template,
                "server_directory": server_directory
            }
            
            # Initialize processor with UI logger
            logger = logging.getLogger("GeminiMinerU")
            logger.addHandler(self.ui_logger)
            logger.setLevel(logging.INFO)
            
            self.processor = GeminiMinerUProcessor(logger=logger)
            
            # Process files
            total_files = len(pdf_files)
            successful_files = []
            failed_files = []
            all_output_dirs = []
            
            progress(0, desc=f"Starting batch processing of {total_files} files...")
            
            for i, pdf_file in enumerate(pdf_files):
                if self.cancel_flag.is_set():
                    logger.info("🛑 Processing cancelled by user")
                    break
                
                try:
                    pdf_path = Path(pdf_file)
                    progress((i / total_files) * 0.9, desc=f"Processing {pdf_path.name}...")
                    
                    logger.info(f"🚀 Starting processing for {pdf_path.name} ({i+1}/{total_files})")
                    
                    # Process individual PDF
                    result = self.processor.process_pdf_with_mineru_and_gemini(
                        pdf_path, output_base_dir, run_config
                    )
                    
                    if result.get('success', False):
                        successful_files.append(pdf_path.name)
                        all_output_dirs.append(result['output_dir'])
                        logger.info(f"✅ Successfully processed {pdf_path.name}")
                    else:
                        failed_files.append(f"{pdf_path.name}: {result.get('error', 'Unknown error')}")
                        logger.error(f"❌ Failed to process {pdf_path.name}: {result.get('error', 'Unknown error')}")
                    
                except Exception as e:
                    failed_files.append(f"{pdf_file}: {str(e)}")
                    logger.error(f"❌ Error processing {pdf_file}: {e}")
            
            # Create summary
            progress(0.95, desc="Creating summary...")
            
            summary_lines = [
                f"📊 **Batch Processing Summary**",
                f"",
                f"**Total Files:** {total_files}",
                f"**Successful:** {len(successful_files)}",
                f"**Failed:** {len(failed_files)}",
                f"",
                f"**Configuration Used:**",
                f"- Model: {ui_model_name}",
                f"- Gemini Text OCR: {'Enabled' if ui_use_gemini_text_ocr else 'Disabled'}",
                f"- Image Descriptions: {'Enabled' if gemini_image_descriptions else 'Disabled'}",
                f"- Formula Processing: {'Enabled' if gemini_formula_processing else 'Disabled'}",
                f"- Table Processing: {'Enabled' if gemini_table_processing else 'Disabled'}",
                f"- ZIP Creation: {'Enabled' if create_zip else 'Disabled'}",
                f""
            ]
            
            if successful_files:
                summary_lines.extend([
                    f"**✅ Successfully Processed Files:**"
                ] + [f"- {name}" for name in successful_files] + [""])
            
            if failed_files:
                summary_lines.extend([
                    f"**❌ Failed Files:**"
                ] + [f"- {error}" for error in failed_files] + [""])
            
            # Output paths
            output_info_lines = [
                f"**📁 Output Directory:** `{output_base_dir}`",
                f"",
                f"**Generated Files:**"
            ]
            
            for output_dir in all_output_dirs:
                output_info_lines.append(f"- {output_dir.name}/")
                for item in output_dir.iterdir():
                    if item.is_file():
                        output_info_lines.append(f"  - {item.name}")
            
            summary_text = "\n".join(summary_lines)
            output_info = "\n".join(output_info_lines)
            logs_text = self.ui_logger.get_logs_str()
            
            progress(1.0, desc="✅ Batch processing complete!")
            
            return summary_text, output_info, logs_text
            
        except Exception as e:
            error_msg = f"❌ Batch processing error: {str(e)}"
            logger.error(error_msg)
            return error_msg, "", self.ui_logger.get_logs_str()

    def launch_gradio_ui(self):
        """Launch comprehensive Gradio interface"""
        
        with gr.Blocks(
            title="Gemini-Enhanced MinerU",
            theme=gr.themes.Soft(),
            css="""
            .gradio-container {
                max-width: 1200px !important;
            }
            .output-html {
                max-height: 500px;
                overflow-y: auto;
            }
            """
        ) as interface:
            
            gr.Markdown("""
            # 🤖 Gemini-Enhanced MinerU
            
            **Advanced PDF Processing with Official MinerU + Gemini AI**
            
            This tool combines the power of **official MinerU** for document analysis with **Gemini AI** for enhanced OCR, 
            formula recognition, and intelligent content enhancement.
            
            ## ✨ Key Features
            - 🔧 **Official MinerU Pipeline**: Complete document analysis with layout detection
            - 🤖 **Gemini Enhancement**: Intelligent OCR improvements where needed
            - 📊 **Smart Analysis**: Automatic quality assessment and selective enhancement
            - 🖼️ **Image Processing**: Advanced image extraction and description
            - 📱 **Formula Support**: LaTeX formula extraction and enhancement
            - 📊 **Table Processing**: Sophisticated table detection and formatting
            - 🌐 **HTTP Server Support**: External image serving capabilities
            - 📦 **Batch Processing**: Handle multiple PDFs efficiently
            """)
            
            with gr.Tab("📊 Batch Processing"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 🔑 API Configuration")
                        api_key_input = gr.Textbox(
                            label="Gemini API Key",
                            placeholder="Enter your Gemini API key...",
                            type="password",
                            info="Required for Gemini AI features"
                        )
                        
                        gr.Markdown("### 📁 Input Selection")
                        input_method = gr.Radio(
                            choices=["Upload Files", "Local Folder"],
                            value="Upload Files",
                            label="Input Method",
                            info="Choose how to provide PDF files"
                        )
                        
                        files_input = gr.File(
                            label="Upload PDF Files",
                            file_count="multiple",
                            file_types=[".pdf"],
                            visible=True
                        )
                        
                        folder_input = gr.Textbox(
                            label="Local Folder Path",
                            placeholder="Enter path to folder containing PDFs...",
                            visible=False,
                            info="Absolute path to folder with PDF files"
                        )
                        
                        def toggle_input_method(choice):
                            return (
                                gr.update(visible=choice == "Upload Files"),
                                gr.update(visible=choice == "Local Folder")
                            )
                        
                        input_method.change(
                            toggle_input_method,
                            inputs=[input_method],
                            outputs=[files_input, folder_input]
                        )
                        
                        gr.Markdown("### 📁 Output Configuration")
                        output_dir_input = gr.Textbox(
                            label="Output Directory",
                            value=str(Path.cwd() / "mineru_output"),
                            info="Directory where processed files will be saved"
                        )
                        
                        create_zip_input = gr.Checkbox(
                            label="Create ZIP archives",
                            value=False,
                            info="Create ZIP archives for each processed PDF"
                        )
                    
                    with gr.Column(scale=1):
                        gr.Markdown("### 🤖 Gemini Model Configuration")
                        
                        model_name_input = gr.Dropdown(
                            choices=[
                                "gemini-1.5-flash",
                                "gemini-1.5-pro",
                                "gemini-1.0-pro-vision"
                            ],
                            value="gemini-1.5-flash",
                            label="Gemini Model",
                            info="Choose Gemini model for processing"
                        )
                        
                        max_tokens_input = gr.Slider(
                            minimum=1000,
                            maximum=8000,
                            value=4000,
                            step=100,
                            label="Max Tokens",
                            info="Maximum tokens per API call"
                        )
                        
                        temperature_input = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=0.1,
                            step=0.1,
                            label="Temperature",
                            info="Model creativity (0.0 = deterministic)"
                        )
                        
                        gr.Markdown("### ⚙️ Processing Configuration")
                        
                        max_workers_input = gr.Slider(
                            minimum=1,
                            maximum=8,
                            value=3,
                            step=1,
                            label="Max Workers",
                            info="Parallel processing workers"
                        )
                        
                        max_retries_input = gr.Slider(
                            minimum=1,
                            maximum=10,
                            value=3,
                            step=1,
                            label="Max Retries",
                            info="API retry attempts"
                        )
                        
                        retry_delay_input = gr.Slider(
                            minimum=1,
                            maximum=30,
                            value=5,
                            step=1,
                            label="Retry Delay (seconds)",
                            info="Delay between retry attempts"
                        )
                        
                        timeout_input = gr.Slider(
                            minimum=30,
                            maximum=300,
                            value=120,
                            step=10,
                            label="Timeout (seconds)",
                            info="API call timeout"
                        )
                
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### 🎯 Feature Configuration")
                        
                        use_gemini_text_ocr = gr.Checkbox(
                            label="🤖 Enable Gemini Text OCR",
                            value=False,
                            info="Use Gemini for full text OCR (slower but more accurate)"
                        )
                        
                        gemini_image_descriptions = gr.Checkbox(
                            label="🖼️ Generate Image Descriptions",
                            value=True,
                            info="Generate contextual descriptions for images"
                        )
                        
                        gemini_formula_processing = gr.Checkbox(
                            label="📐 Enhanced Formula Processing",
                            value=True,
                            info="Use Gemini for better formula recognition"
                        )
                        
                        gemini_table_processing = gr.Checkbox(
                            label="📊 Enhanced Table Processing",
                            value=True,
                            info="Use Gemini for better table extraction"
                        )
                        
                        gemini_ocr_workers = gr.Slider(
                            minimum=1,
                            maximum=5,
                            value=2,
                            step=1,
                            label="Gemini OCR Workers",
                            info="Parallel workers for Gemini OCR"
                        )
                    
                    with gr.Column():
                        gr.Markdown("### 🌐 HTTP Server Configuration")
                        
                        use_ext_http = gr.Checkbox(
                            label="Enable External HTTP Server",
                            value=False,
                            info="Serve images via external HTTP server"
                        )
                        
                        ext_http_url_template = gr.Textbox(
                            label="HTTP URL Template",
                            placeholder="http://localhost:8000/{FOLDER_NAME}/{IMAGE_FILENAME}",
                            info="Template for image URLs. Use {FOLDER_NAME} and {IMAGE_FILENAME} placeholders"
                        )
                        
                        server_directory = gr.Textbox(
                            label="Server Directory",
                            placeholder="/path/to/web/server/directory",
                            info="Directory where images should be copied for HTTP serving"
                        )
                        
                        gr.Markdown("### 📝 Advanced Configuration")
                        
                        text_revision_prompt = gr.Textbox(
                            label="Text Revision Prompt",
                            value="Please improve the text quality while maintaining accuracy and formatting.",
                            lines=3,
                            info="Custom prompt for text revision"
                        )
                        
                        run_config_overrides = gr.Textbox(
                            label="Run Config Overrides (JSON)",
                            placeholder='{"mineru_lang_hint_default": "en", "custom_setting": "value"}',
                            lines=3,
                            info="Advanced configuration overrides in JSON format"
                        )
                
                with gr.Row():
                    process_btn = gr.Button("🚀 Start Batch Processing", variant="primary", size="lg")
                    cancel_btn = gr.Button("🛑 Cancel Processing", variant="secondary")
                
                cancel_btn.click(self.cancel_processing)
                
                with gr.Row():
                    with gr.Column():
                        summary_output = gr.Markdown(label="📊 Processing Summary")
                    with gr.Column():
                        output_info = gr.Markdown(label="📁 Output Information")
                
                with gr.Row():
                    logs_output = gr.Textbox(
                        label="📋 Processing Logs",
                        lines=15,
                        max_lines=20,
                        interactive=False,
                        show_copy_button=True
                    )
                
                # Connect processing function
                process_btn.click(
                    self.process_batch_with_mineru,
                    inputs=[
                        api_key_input, files_input, folder_input,
                        use_ext_http, ext_http_url_template, server_directory,
                        create_zip_input, output_dir_input,
                        model_name_input, max_tokens_input, temperature_input,
                        max_workers_input, max_retries_input, retry_delay_input, timeout_input,
                        text_revision_prompt,
                        gemini_image_descriptions, gemini_formula_processing,
                        gemini_table_processing, use_gemini_text_ocr,
                        gemini_ocr_workers, run_config_overrides
                    ],
                    outputs=[summary_output, output_info, logs_output]
                )
            
            with gr.Tab("ℹ️ Information"):
                gr.Markdown("""
                ## 📖 About Gemini-Enhanced MinerU
                
                This application combines the robust **official MinerU** document processing pipeline with **Gemini AI** 
                for enhanced OCR and content understanding.
                
                ### 🔧 MinerU Features
                - Advanced layout detection and analysis
                - Formula extraction and recognition
                - Table detection and processing
                - Image extraction and handling
                - Multi-language support
                - Robust PDF parsing
                
                ### 🤖 Gemini AI Enhancements
                - Intelligent OCR for complex documents
                - Enhanced formula recognition to LaTeX
                - Contextual image descriptions
                - Content quality assessment
                - Smart text improvement
                - Multi-modal understanding
                
                ### 🚀 Processing Pipeline
                1. **Initial Analysis**: MinerU analyzes document structure
                2. **Quality Assessment**: System evaluates extraction quality
                3. **Selective Enhancement**: Gemini improves problematic areas
                4. **Integration**: Results are intelligently merged
                5. **Output Generation**: Final markdown and metadata created
                
                ### 💡 Best Practices
                - Use **gemini-1.5-flash** for speed, **gemini-1.5-pro** for quality
                - Enable Gemini Text OCR only for challenging documents
                - Configure HTTP server for web-based image serving
                - Use batch processing for multiple PDFs
                - Check logs for detailed processing information
                
                ### 🛠️ Technical Details
                - **MinerU Version**: {mineru_version}
                - **Supported Formats**: PDF
                - **Output**: Markdown, JSON metadata, images
                - **Languages**: Chinese, English, and others
                
                ### 🔗 Links
                - [MinerU GitHub](https://github.com/opendatalab/MinerU)
                - [Gemini API Documentation](https://ai.google.dev/docs)
                """.format(mineru_version=__version__))
        
        return interface


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="MinerU + Gemini OCR Integration")
    parser.add_argument("--api-key", default="", help="Gemini API key")
    parser.add_argument("--port", type=int, default=7860, help="Port for Gradio UI")
    parser.add_argument("--share", action="store_true", help="Create public link")
    
    args = parser.parse_args()
    
    initial_config = {
        'api_key': args.api_key or os.getenv('GEMINI_API_KEY', '')
    }
    
    ui = WebUI(initial_config)
    demo = ui.launch_gradio_ui()
    
    demo.launch(
        server_port=args.port,
        share=args.share,
        inbrowser=True
    )


if __name__ == "__main__":
    main() 