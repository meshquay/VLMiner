"""
Content Processor - 内容处理模块

负责PDF页面处理、文本提取和内容重建。
"""

import logging
import concurrent.futures
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None
    logging.warning("PyMuPDF (fitz) not installed. PDF page processing will be limited.")

# 尝试导入 PageResult 和 DocumentResult
try:
    from ..models.results import PageResult, DocumentResult
except ImportError:
    # 如果导入失败，定义简单版本
    @dataclass
    class PageResult:
        page_idx: int
        content: str
        success: bool = True
        error_message: Optional[str] = None
    
    @dataclass
    class DocumentResult:
        content: str
        total_pages: int
        total_elements: int = 0
        successful_elements: int = 0
        failed_elements: int = 0


class ContentProcessor:
    """内容处理器 - 处理PDF页面内容、文本提取和结构重建"""
    
    def __init__(self, gemini_client, logger: Optional[logging.Logger] = None):
        """
        初始化内容处理器
        
        Args:
            gemini_client: GeminiClient 实例
            logger: 日志记录器
        """
        self.gemini_client = gemini_client
        self.logger = logger if logger else logging.getLogger(__name__)
    
    def process_pdf_pages_parallel(self, pdf_path: Path, run_config: Dict, 
                                   max_workers: int = 50) -> Dict:
        """
        并行处理PDF页面（使用Gemini OCR）
        
        Args:
            pdf_path: PDF文件路径
            run_config: 运行配置
            max_workers: 最大工作线程数
            
        Returns:
            Dict: 处理结果
        """
        if not fitz:
            self.logger.error("PyMuPDF not available. Cannot process PDF pages.")
            return {'success': False, 'error': 'PyMuPDF not available'}
        
        try:
            self.logger.info(f"🚀 Starting parallel Gemini OCR for {pdf_path.name}")
            
            # 打开PDF
            doc = fitz.open(str(pdf_path))
            total_pages = len(doc)
            self.logger.info(f"📄 PDF has {total_pages} pages")
            
            if total_pages == 0:
                doc.close()
                return {'success': False, 'error': 'PDF has no pages'}
            
            # 限制工作线程数
            actual_max_workers = min(max_workers, total_pages, 50)
            self.logger.info(f"👥 Using {actual_max_workers} workers")
            
            # 并行处理页面
            page_results = []
            
            with concurrent.futures.ThreadPoolExecutor(max_workers=actual_max_workers) as executor:
                future_to_page = {}
                for page_num in range(total_pages):
                    future = executor.submit(
                        self._process_single_page,
                        doc, page_num, run_config
                    )
                    future_to_page[future] = page_num
                
                # 收集结果
                completed_pages = 0
                failed_pages = 0
                
                for future in concurrent.futures.as_completed(future_to_page, timeout=300):
                    page_num = future_to_page[future]
                    try:
                        result = future.result(timeout=60)
                        if result and result.get('success', False):
                            page_results.append({
                                'page_num': page_num,
                                'content': result.get('content', ''),
                                'success': True
                            })
                            completed_pages += 1
                            
                            if total_pages > 10 and (completed_pages % 10 == 0 or completed_pages == total_pages):
                                self.logger.info(f"📄 Progress: {completed_pages}/{total_pages} pages")
                        else:
                            failed_pages += 1
                    except Exception as e:
                        failed_pages += 1
                        self.logger.warning(f"❌ Page {page_num + 1} error: {str(e)}")
            
            doc.close()
            
            # 合并结果
            if page_results:
                page_results.sort(key=lambda x: x['page_num'])
                combined_content = "\n\n".join([
                    f"# Page {r['page_num'] + 1}\n\n{r['content']}"
                    for r in page_results if r['content'].strip()
                ])
                
                if combined_content:
                    self.logger.info(f"✅ Processed {len(page_results)}/{total_pages} pages")
                    return {
                        'success': True,
                        'gemini_ocr_content': combined_content,
                        'pages_processed': len(page_results),
                        'pages_failed': failed_pages,
                        'total_pages': total_pages
                    }
            
            self.logger.error("❌ No content extracted from any pages")
            return {'success': False, 'error': 'No content extracted'}
            
        except Exception as e:
            self.logger.error(f"❌ Parallel processing error: {e}")
            return {'success': False, 'error': str(e)}
    
    def _process_single_page(self, doc, page_num: int, run_config: Dict) -> Dict:
        """
        处理单个PDF页面
        
        Args:
            doc: PyMuPDF文档对象
            page_num: 页码
            run_config: 运行配置
            
        Returns:
            Dict: 页面处理结果
        """
        try:
            page = doc[page_num]
            
            # 渲染页面为图像
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom
            img_data = pix.tobytes("png")
            
            # 构建OCR提示
            ocr_prompt = """提取此页面中的所有文字、公式和内容：

要求：
- 完全按显示内容提取所有可见文字
- 数学公式使用LaTeX格式
- 表格使用markdown表格格式
- 保持原有的段落结构
- 简洁准确，不要冗长描述

请直接提取内容："""
            
            # 使用 GeminiClient 进行OCR
            if self.gemini_client:
                # 准备图像数据
                import base64
                base64_data = base64.b64encode(img_data).decode('utf-8')
                
                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": ocr_prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_data}"}}
                    ]
                }]
                
                response = self.gemini_client.call_api(messages, run_config)
                
                if response.success:
                    return {
                        'success': True,
                        'content': response.content,
                        'page_num': page_num
                    }
            
            return {'success': False, 'error': 'GeminiClient not available'}
            
        except Exception as e:
            self.logger.error(f"Error processing page {page_num}: {e}")
            return {'success': False, 'error': str(e)}
    
    def rebuild_content_with_structure(self, content_list_data: List[Dict],
                                      mineru_content: str, run_config: Dict,
                                      page_style: str = "# 第 {page} 页") -> str:
        """
        使用结构信息重建内容
        
        Args:
            content_list_data: 内容列表数据
            mineru_content: MinerU原始内容
            run_config: 运行配置
            page_style: 页码样式
            
        Returns:
            str: 重建后的内容
        """
        try:
            self.logger.info("🔧 Rebuilding content with structure...")
            
            # 按页面和位置排序
            content_list_data = sorted(content_list_data, key=lambda x: (
                x.get('page_idx', 0),
                x.get('bbox', [0, 0, 0, 0])[1],  # Y position
                x.get('bbox', [0, 0, 0, 0])[0]   # X position
            ))
            
            # 按页面分组
            pages_content = {}
            max_page = 0
            
            for item in content_list_data:
                page_idx = item.get('page_idx', 0)
                max_page = max(max_page, page_idx)
                
                if page_idx not in pages_content:
                    pages_content[page_idx] = []
                pages_content[page_idx].append(item)
            
            # 处理每个页面
            page_results = []
            for page_idx in range(max_page + 1):
                if page_idx in pages_content:
                    page_content = self._process_page_elements(
                        pages_content[page_idx],
                        run_config
                    )
                    
                    page_results.append(PageResult(
                        page_idx=page_idx,
                        content=page_content,
                        success=True
                    ))
            
            # 组装文档
            document_result = self._assemble_document(
                page_results,
                max_page + 1,
                page_style
            )
            
            return document_result.content
            
        except Exception as e:
            self.logger.error(f"❌ Error rebuilding content: {e}")
            return mineru_content
    
    def _process_page_elements(self, page_elements: List[Dict],
                              run_config: Dict) -> str:
        """处理页面元素"""
        content_parts = []
        
        for item in page_elements:
            # 提取文本
            text = self._extract_text_content(item)
            
            if text and text.strip():
                content_parts.append(text)
        
        return '\n\n'.join(content_parts)
    
    def _extract_text_content(self, item: Dict) -> str:
        """
        提取元素的文本内容
        
        Args:
            item: 内容元素
            
        Returns:
            str: 提取的文本
        """
        try:
            # 尝试多种文本字段
            for field in ['text', 'content', 'md', 'markdown']:
                if field in item and item[field]:
                    text = item[field]
                    if isinstance(text, str) and text.strip():
                        return text.strip()
            
            # 检查lines字段
            if 'lines' in item and isinstance(item['lines'], list):
                lines_text = []
                for line in item['lines']:
                    if isinstance(line, dict):
                        for text_field in ['text', 'content', 'spans']:
                            if text_field in line:
                                line_content = line[text_field]
                                if isinstance(line_content, str):
                                    lines_text.append(line_content)
                                elif isinstance(line_content, list):
                                    for span in line_content:
                                        if isinstance(span, dict) and 'text' in span:
                                            lines_text.append(span['text'])
                if lines_text:
                    return ' '.join(lines_text).strip()
            
            return ""
            
        except Exception as e:
            self.logger.debug(f"Error extracting text: {e}")
            return ""
    
    def _assemble_document(self, page_results: List[PageResult],
                          total_pages: int, page_style: str) -> DocumentResult:
        """
        从页面结果组装文档
        
        Args:
            page_results: 页面结果列表
            total_pages: 总页数
            page_style: 页码样式
            
        Returns:
            DocumentResult: 文档结果
        """
        content_parts = []
        
        for result in page_results:
            if result.success and result.content.strip():
                # 添加页眉
                page_header = page_style.format(page=result.page_idx + 1)
                content_parts.append(f"{page_header}\n\n{result.content}")
        
        final_content = "\n\n---\n\n".join(content_parts)
        
        return DocumentResult(
            content=final_content,
            total_pages=total_pages,
            total_elements=len(page_results)
        )


# 工厂函数
def create_content_processor(gemini_client, logger: Optional[logging.Logger] = None) -> ContentProcessor:
    """创建 ContentProcessor 实例"""
    return ContentProcessor(gemini_client, logger)


# 独立测试
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Mock GeminiClient for testing
    class MockGeminiClient:
        def call_api(self, messages, run_config):
            from dataclasses import dataclass
            @dataclass
            class Response:
                success: bool
                content: str
            return Response(success=True, content="Extracted page content...")
    
    # 创建处理器
    mock_client = MockGeminiClient()
    processor = ContentProcessor(mock_client, logger)
    
    print("ContentProcessor module created successfully!")
    print(f"Available methods: {[m for m in dir(processor) if not m.startswith('_')]}")

