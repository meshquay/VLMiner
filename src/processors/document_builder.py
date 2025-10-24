"""
Document Builder - 文档构建模块

负责内容构建、分页和页码添加。
"""

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional


class DocumentBuilder:
    """文档构建器 - 负责组装最终文档"""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        初始化文档构建器
        
        Args:
            logger: 日志记录器
        """
        self.logger = logger if logger else logging.getLogger(__name__)
    
    def build_basic_content(self, content_list: List[Dict],
                           run_config: Optional[Dict] = None) -> str:
        """
        构建基础MinerU内容
        
        Args:
            content_list: 内容列表
            run_config: 运行配置
            
        Returns:
            str: 构建的内容
        """
        try:
            self.logger.info("🔧 Building basic content...")
            
            # 按页面和位置排序
            sorted_content = sorted(content_list, key=lambda x: (
                x.get('page_idx', 0),
                x.get('bbox', [0, 0, 0, 0])[1],  # Y position
                x.get('bbox', [0, 0, 0, 0])[0]   # X position
            ))
            
            # 提取文本
            content_parts = []
            current_page = -1
            
            for item in sorted_content:
                page_idx = item.get('page_idx', 0)
                
                # 添加页面分隔
                if page_idx != current_page:
                    if current_page != -1:
                        content_parts.append("\n\n---\n\n")
                    content_parts.append(f"# 第 {page_idx + 1} 页\n\n")
                    current_page = page_idx
                
                # 提取文本
                text = self._extract_text(item)
                if text and text.strip():
                    content_parts.append(text)
            
            return '\n\n'.join(content_parts)
            
        except Exception as e:
            self.logger.error(f"❌ Error building basic content: {e}")
            return ""
    
    def build_structured_content_with_gemini(self, content_list: List[Dict],
                                            gemini_pages: Dict[int, str],
                                            run_config: Dict) -> str:
        """
        使用Gemini OCR构建结构化内容
        
        Args:
            content_list: 内容列表
            gemini_pages: Gemini页面OCR结果 {page_idx: content}
            run_config: 运行配置
            
        Returns:
            str: 构建的内容
        """
        try:
            self.logger.info("🔧 Building structured content with Gemini OCR...")
            
            # 找出所有页面
            pages = set(item.get('page_idx', 0) for item in content_list)
            pages.update(gemini_pages.keys())
            pages = sorted(pages)
            
            content_parts = []
            
            for page_idx in pages:
                # 添加页眉
                content_parts.append(f"# 第 {page_idx + 1} 页\n\n")
                
                # 优先使用 Gemini OCR
                if page_idx in gemini_pages and gemini_pages[page_idx].strip():
                    content_parts.append(gemini_pages[page_idx])
                else:
                    # 使用 MinerU 内容
                    page_elements = [
                        item for item in content_list
                        if item.get('page_idx', 0) == page_idx
                    ]
                    
                    for item in page_elements:
                        text = self._extract_text(item)
                        if text and text.strip():
                            content_parts.append(text)
                
                content_parts.append("\n\n---\n\n")
            
            return '\n\n'.join(content_parts)
            
        except Exception as e:
            self.logger.error(f"❌ Error building structured content: {e}")
            return self.build_basic_content(content_list, run_config)
    
    def add_page_numbers(self, content: str, total_pages: int,
                        page_style: str = "# 第 {page} 页") -> str:
        """
        添加页码（传统方式）
        
        Args:
            content: 内容
            total_pages: 总页数
            page_style: 页码样式
            
        Returns:
            str: 添加页码后的内容
        """
        try:
            self.logger.info(f"📄 Adding page numbers for {total_pages} pages...")
            
            # 按页面分割内容
            pages_content = []
            lines = content.split('\n')
            current_page_content = []
            
            for line in lines:
                if line.strip().startswith('---'):
                    # 页面分隔符
                    if current_page_content:
                        pages_content.append('\n'.join(current_page_content))
                        current_page_content = []
                else:
                    current_page_content.append(line)
            
            # 添加最后一页
            if current_page_content:
                pages_content.append('\n'.join(current_page_content))
            
            # 添加页码
            numbered_pages = []
            for i, page_content in enumerate(pages_content):
                page_num = i + 1
                header = page_style.format(page=page_num)
                numbered_pages.append(f"{header}\n\n{page_content}")
            
            return "\n\n---\n\n".join(numbered_pages)
            
        except Exception as e:
            self.logger.error(f"❌ Error adding page numbers: {e}")
            return content
    
    def add_intelligent_page_breaks(self, content: str, num_pages: int,
                                   page_style: str = "# 第 {page} 页") -> str:
        """
        添加智能分页
        
        Args:
            content: 内容
            num_pages: 页面数量
            page_style: 页码样式
            
        Returns:
            str: 添加分页后的内容
        """
        try:
            self.logger.info(f"📄 Adding intelligent page breaks for {num_pages} pages...")
            
            # 估算每页长度
            total_length = len(content)
            avg_page_length = total_length // num_pages if num_pages > 0 else total_length
            
            pages = []
            lines = content.split('\n')
            current_page_lines = []
            current_length = 0
            current_page_num = 1
            
            for line in lines:
                current_page_lines.append(line)
                current_length += len(line) + 1  # +1 for newline
                
                # 检查是否需要分页
                if current_length >= avg_page_length and current_page_num < num_pages:
                    # 在合适的位置分页（段落边界）
                    if line.strip() == '':
                        # 组装页面
                        page_content = '\n'.join(current_page_lines)
                        header = page_style.format(page=current_page_num)
                        pages.append(f"{header}\n\n{page_content}")
                        
                        # 重置
                        current_page_lines = []
                        current_length = 0
                        current_page_num += 1
            
            # 添加最后一页
            if current_page_lines:
                page_content = '\n'.join(current_page_lines)
                header = page_style.format(page=current_page_num)
                pages.append(f"{header}\n\n{page_content}")
            
            return "\n\n---\n\n".join(pages)
            
        except Exception as e:
            self.logger.error(f"❌ Error adding intelligent page breaks: {e}")
            return content
    
    def add_simple_page_header(self, content: str, page_style: str = "# 第 {page} 页") -> str:
        """
        添加简单页眉
        
        Args:
            content: 内容
            page_style: 页码样式
            
        Returns:
            str: 添加页眉后的内容
        """
        try:
            # 检测已有的页面标记
            pages = re.split(r'\n\s*---\s*\n', content)
            
            # 为每页添加页眉
            numbered_pages = []
            for i, page in enumerate(pages):
                page_num = i + 1
                header = page_style.format(page=page_num)
                
                # 如果页面已有标题，不重复添加
                if not page.strip().startswith('#'):
                    numbered_pages.append(f"{header}\n\n{page.strip()}")
                else:
                    numbered_pages.append(page.strip())
            
            return "\n\n---\n\n".join(numbered_pages)
            
        except Exception as e:
            self.logger.error(f"❌ Error adding simple page header: {e}")
            return content
    
    def _extract_text(self, item: Dict) -> str:
        """提取元素文本"""
        try:
            # 尝试多个字段
            for field in ['text', 'content', 'md', 'markdown']:
                if field in item and item[field]:
                    text = item[field]
                    if isinstance(text, str) and text.strip():
                        return text.strip()
            
            # 检查lines字段
            if 'lines' in item and isinstance(item['lines'], list):
                lines_text = []
                for line in item['lines']:
                    if isinstance(line, dict) and 'text' in line:
                        lines_text.append(line['text'])
                    elif isinstance(line, str):
                        lines_text.append(line)
                
                if lines_text:
                    return ' '.join(lines_text).strip()
            
            return ""
            
        except Exception as e:
            self.logger.debug(f"Error extracting text: {e}")
            return ""


# 工厂函数
def create_document_builder(logger: Optional[logging.Logger] = None) -> DocumentBuilder:
    """创建 DocumentBuilder 实例"""
    return DocumentBuilder(logger)


# 独立测试
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # 创建构建器
    builder = DocumentBuilder(logger)
    
    # 测试内容
    test_content = """这是第一页的内容。

这是一些文本。

这是第二页的内容。

更多文本。"""
    
    # 测试添加页码
    numbered = builder.add_intelligent_page_breaks(test_content, 2)
    print("=" * 60)
    print("Numbered content:")
    print(numbered)
    print("=" * 60)
    
    print("\nDocumentBuilder module created successfully!")

