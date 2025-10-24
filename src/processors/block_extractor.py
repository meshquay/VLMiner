"""
Block Extractor - 从 MinerU 输出提取裁剪块

从 middle.json 和原始 PDF 提取各类元素块（文本、表格、公式、图片）
供 VLM 进行二次识别和增强
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from PIL import Image
import pypdfium2 as pdfium
from loguru import logger


@dataclass
class ExtractedBlock:
    """提取的块数据"""
    block_type: str  # text / table / equation / image / figure
    bbox: List[float]  # [x0, y0, x1, y1] (normalized 0-1)
    page_num: int
    image: Optional[Image.Image] = None  # 裁剪的图片
    original_content: Optional[str] = None  # MinerU 原始识别结果
    block_id: str = ""  # 唯一标识


class BlockExtractor:
    """
    块提取器
    
    从 MinerU Pipeline 的输出中提取各类元素块，
    准备交给 VLM 进行二次识别
    """
    
    def __init__(self, logger_instance=None):
        self.logger = logger_instance or logger
    
    def extract_blocks_from_middle_json(
        self,
        middle_json_path: Path,
        pdf_path: Path,
        block_types: Optional[List[str]] = None
    ) -> List[ExtractedBlock]:
        """
        从 middle.json 提取需要 VLM 处理的块
        
        Args:
            middle_json_path: middle.json 路径
            pdf_path: 原始 PDF 路径
            block_types: 需要提取的块类型，None=全部
                        ['table', 'equation', 'image', 'figure']
        
        Returns:
            List[ExtractedBlock]: 提取的块列表
        """
        if block_types is None:
            # 默认只提取需要 VLM 增强的类型
            block_types = ['table', 'equation', 'interline_equation']
        
        self.logger.info(f"📄 从 middle.json 提取块: {block_types}")
        
        # 读取 middle.json
        with open(middle_json_path, 'r', encoding='utf-8') as f:
            middle_data = json.load(f)
        
        # 打开 PDF
        pdf_doc = pdfium.PdfDocument(pdf_path)
        
        extracted_blocks = []
        
        # 遍历所有页面
        for page_idx, page_data in enumerate(middle_data.get('pdf_info', [])):
            page_num = page_idx + 1
            page_width = page_data.get('page_size', {}).get('width', 595)
            page_height = page_data.get('page_size', {}).get('height', 842)
            
            # 获取页面图片（用于裁剪）
            pdf_page = pdf_doc[page_idx]
            page_image = pdf_page.render(scale=2.0).to_pil()  # 2x 分辨率
            
            # 提取布局块
            for block in page_data.get('preproc_blocks', []):
                block_type = block.get('type', '')
                
                # 只提取指定类型
                if block_type not in block_types:
                    continue
                
                # 获取 bbox（MinerU 格式：[x0, y0, x1, y1]）
                bbox = block.get('bbox', [])
                if len(bbox) != 4:
                    continue
                
                # 归一化 bbox (0-1)
                x0, y0, x1, y1 = bbox
                normalized_bbox = [
                    x0 / page_width,
                    y0 / page_height,
                    x1 / page_width,
                    y1 / page_height
                ]
                
                # 裁剪块图片（转换为图片坐标）
                img_w, img_h = page_image.size
                crop_box = (
                    int(normalized_bbox[0] * img_w),
                    int(normalized_bbox[1] * img_h),
                    int(normalized_bbox[2] * img_w),
                    int(normalized_bbox[3] * img_h)
                )
                
                try:
                    block_image = page_image.crop(crop_box)
                except Exception as e:
                    self.logger.warning(f"裁剪块失败: {e}")
                    continue
                
                # 获取原始识别内容
                original_content = None
                if block_type == 'table':
                    original_content = block.get('latex', '') or block.get('html', '')
                elif block_type in ['equation', 'interline_equation']:
                    original_content = block.get('latex', '')
                else:
                    original_content = block.get('text', '')
                
                # 创建块对象
                extracted_block = ExtractedBlock(
                    block_type=block_type,
                    bbox=normalized_bbox,
                    page_num=page_num,
                    image=block_image,
                    original_content=original_content,
                    block_id=f"p{page_num}_{block_type}_{len(extracted_blocks)}"
                )
                
                extracted_blocks.append(extracted_block)
        
        pdf_doc.close()
        
        self.logger.info(
            f"✅ 提取完成: {len(extracted_blocks)} 个块\n"
            f"   类型分布: {self._count_types(extracted_blocks)}"
        )
        
        return extracted_blocks
    
    def _count_types(self, blocks: List[ExtractedBlock]) -> Dict[str, int]:
        """统计块类型分布"""
        counts = {}
        for block in blocks:
            counts[block.block_type] = counts.get(block.block_type, 0) + 1
        return counts


# 测试代码
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python block_extractor.py <middle.json> <pdf_file>")
        sys.exit(1)
    
    extractor = BlockExtractor()
    blocks = extractor.extract_blocks_from_middle_json(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        block_types=['table', 'equation']
    )
    
    print(f"\n提取了 {len(blocks)} 个块:")
    for block in blocks[:5]:  # 显示前5个
        print(f"  - {block.block_id}: {block.block_type} @ page {block.page_num}")
        print(f"    原始内容: {block.original_content[:100] if block.original_content else 'N/A'}...")

