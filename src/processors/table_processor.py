"""
Table Processor - 表格处理模块

负责处理文档中的表格，包括检测、提取和 Markdown 格式化。
"""

import re
import logging
from typing import Optional, Dict
from pathlib import Path


class TableProcessor:
    """表格处理器 - 使用 GeminiClient 进行表格提取和格式化"""
    
    def __init__(self, gemini_client, logger: Optional[logging.Logger] = None):
        """
        初始化表格处理器
        
        Args:
            gemini_client: GeminiClient 实例
            logger: 日志记录器
        """
        self.gemini_client = gemini_client
        self.logger = logger if logger else logging.getLogger(__name__)
        
        # 表格检测模式
        self.table_patterns = [
            # Markdown 表格
            r'(\|[^|\n]*\|[^|\n]*\|[\s\S]*?\|[^|\n]*\|[^|\n]*\|)',
            # HTML 表格
            r'(<table[\s\S]*?</table>)',
            # 中文表格指示符
            r'(表\s*\d+[\-\.\s]*[\d\w]*[:：][\s\S]{0,100})',
            # 英文表格标题
            r'(Table\s+\d+[\-\.\s]*[^.\n]{0,100})',
            # 表格结构指示符
            r'(\n[^\n]*\|[^\n]*\|[^\n]*\n[^\n]*\|[^\n]*\|[^\n]*\n)',
        ]
    
    def process_tables(self, content: str, run_config: Dict) -> str:
        """
        处理内容中的表格
        
        Args:
            content: 文档内容
            run_config: 运行配置
            
        Returns:
            str: 处理后的内容
        """
        if not run_config.get('table_processing', True):
            self.logger.info("📊 Table processing disabled in config")
            return content
        
        try:
            self.logger.info("📊 Processing tables with Gemini...")
            
            # 安全限制
            if len(content) > 1000000:
                self.logger.warning(f"⚠️ Content too large ({len(content)} chars), skipping table processing")
                return content
            
            # 检测并处理表格
            enhanced_content = self._detect_and_enhance_tables(content, run_config)
            
            return enhanced_content
            
        except Exception as e:
            self.logger.error(f"❌ Error in table processing: {e}")
            return content
    
    def _detect_and_enhance_tables(self, content: str, run_config: Dict) -> str:
        """检测并使用 Gemini 增强表格"""
        enhanced_content = content
        all_tables = []
        max_tables = 3  # 限制为3个表格，避免API过度使用
        
        self.logger.info(f"🔍 Scanning for tables (max: {max_tables})...")
        
        # Step 1: 收集所有匹配的表格
        for pattern in self.table_patterns:
            if len(all_tables) >= max_tables * 3:  # 收集候选，但限制总数
                break
            
            try:
                matches = re.findall(pattern, enhanced_content, re.IGNORECASE | re.MULTILINE)
                self.logger.debug(f"Pattern {pattern[:30]}... found {len(matches)} matches")
                
                for match in matches:
                    if len(all_tables) >= max_tables * 3:
                        break
                    
                    # 提取表格文本
                    if isinstance(match, tuple):
                        table_text = next((m for m in match if m), "")
                    else:
                        table_text = str(match) if match else ""
                    
                    # 验证表格大小
                    if table_text and 10 < len(table_text.strip()) < 2000:
                        all_tables.append(table_text.strip())
                    
            except Exception as e:
                self.logger.warning(f"⚠️ Error in pattern matching: {e}")
                continue
        
        # Step 2: 去重
        unique_tables = []
        seen = set()
        for table in all_tables:
            if table not in seen and len(table.strip()) > 10:
                unique_tables.append(table.strip())
                seen.add(table)
        
        if not unique_tables:
            self.logger.info("✅ No tables found to process")
            return enhanced_content
        
        # Step 3: 限制处理数量
        tables_to_process = unique_tables[:max_tables]
        self.logger.info(f"📊 Found {len(unique_tables)} unique tables, processing {len(tables_to_process)}...")
        
        # Step 4: 处理每个表格
        processed_count = 0
        for idx, table_text in enumerate(tables_to_process, 1):
            if processed_count >= 5:  # 额外的安全限制
                self.logger.warning("⚠️ Reached processing limit")
                break
            
            try:
                self.logger.info(f"🔄 Processing table {idx}/{len(tables_to_process)}: {len(table_text)} chars...")
                
                # 使用 Gemini 处理表格
                if self.gemini_client:
                    response = self.gemini_client.process_table(
                        table_content=table_text,
                        run_config=run_config
                    )
                    
                    if response.success and response.content:
                        # 清理 Markdown
                        cleaned_markdown = self.clean_markdown(response.content)
                        
                        # 替换原始表格（只替换第一次出现）
                        if cleaned_markdown and cleaned_markdown != table_text:
                            enhanced_content = enhanced_content.replace(
                                table_text,
                                cleaned_markdown,
                                1
                            )
                            processed_count += 1
                            self.logger.info(f"✅ Enhanced table {processed_count}")
                        else:
                            self.logger.debug(f"⏭️ Skipped table (no change or empty)")
                    else:
                        self.logger.warning(f"⚠️ Gemini failed: {response.error_message}")
                    
            except Exception as e:
                self.logger.warning(f"⚠️ Error processing table: {e}")
                continue
        
        if processed_count > 0:
            self.logger.info(f"✅ Successfully enhanced {processed_count} tables")
        else:
            self.logger.info("ℹ️ No tables were enhanced")
        
        return enhanced_content
    
    def clean_markdown(self, table: str) -> str:
        """
        清理 Markdown 表格格式
        
        Args:
            table: 原始表格 Markdown
            
        Returns:
            str: 清理后的表格
        """
        if not table:
            return table
        
        try:
            cleaned = table.strip()
            
            # 1. 移除代码块标记
            cleaned = re.sub(r'^```.*?\n', '', cleaned, flags=re.MULTILINE)
            cleaned = re.sub(r'\n```$', '', cleaned, flags=re.MULTILINE)
            cleaned = re.sub(r'```', '', cleaned)
            
            # 2. 修复表格对齐指示符
            cleaned = re.sub(r'\|\s*:--\s*\|', '| :-- |', cleaned)
            cleaned = re.sub(r'\|\s*--:\s*\|', '| --: |', cleaned)
            cleaned = re.sub(r'\|\s*:-:\s*\|', '| :-: |', cleaned)
            
            # 3. 清理单元格格式
            lines = cleaned.split('\n')
            cleaned_lines = []
            
            for line in lines:
                if '|' in line:
                    # 清理表格行
                    cells = line.split('|')
                    cleaned_cells = []
                    
                    for cell in cells:
                        cell = cell.strip()
                        if cell:
                            cleaned_cells.append(f' {cell} ')
                        else:
                            cleaned_cells.append('')
                    
                    cleaned_line = '|'.join(cleaned_cells)
                    if cleaned_line.strip():
                        cleaned_lines.append(cleaned_line)
                else:
                    cleaned_lines.append(line.strip())
            
            cleaned = '\n'.join(cleaned_lines)
            
            # 4. 移除过多的空行
            cleaned = re.sub(r'\n\s*\n\s*\n', '\n\n', cleaned)
            cleaned = cleaned.strip()
            
            self.logger.debug("✅ Applied table markdown cleanup")
            return cleaned
            
        except Exception as e:
            self.logger.error(f"❌ Error in table markdown cleanup: {e}")
            return table


# 工厂函数
def create_table_processor(gemini_client, logger: Optional[logging.Logger] = None) -> TableProcessor:
    """创建 TableProcessor 实例"""
    return TableProcessor(gemini_client, logger)


# 独立测试
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Mock GeminiClient for testing
    class MockGeminiClient:
        def process_table(self, table_content, run_config):
            from dataclasses import dataclass
            @dataclass
            class Response:
                success: bool
                content: str
            
            # 模拟返回清理后的 Markdown 表格
            return Response(success=True, content=f"""
| 列1 | 列2 | 列3 |
| :-- | :-: | --: |
| 数据1 | 数据2 | 数据3 |
| 数据4 | 数据5 | 数据6 |
""")
    
    # 创建处理器
    mock_client = MockGeminiClient()
    processor = TableProcessor(mock_client, logger)
    
    # 测试内容
    test_content = """
    这是一个测试文档。
    
    表1：测试数据
    | 项目 | 值 | 单位 |
    |---|---|---|
    | 温度 | 25 | ℃ |
    | 湿度 | 60 | % |
    
    结束。
    """
    
    # 测试处理
    result = processor.process_tables(test_content, {'table_processing': True, 'max_tables': 5})
    print("=" * 60)
    print("Original:")
    print(test_content)
    print("=" * 60)
    print("Processed:")
    print(result)
    print("=" * 60)
    
    # 测试清理
    dirty_table = """
```markdown
| 列1   |列2|   列3  |
|:--|:-:|--:|
|数据1|数据2|数据3|
```
"""
    clean_table = processor.clean_markdown(dirty_table)
    print("Clean table:")
    print(clean_table)

