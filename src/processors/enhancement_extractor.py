"""
Enhancement Extractor - 从middle.json提取需要Gemini处理的图片

核心功能：
1. 解析middle.json获取MinerU切割的图片路径
2. 按类型分类：公式、表格、普通图像
3. 提取位置信息（页码、边界框）
4. 为Gemini批量处理做准备
"""

import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class ImageElement:
    """图像元素"""
    image_path: str          # 图片路径（相对于images目录）
    element_type: str        # 类型：formula/table/image
    page_idx: int           # 页面索引（0-based）
    bbox: List[float]       # 边界框 [x0, y0, x1, y1]
    source: str             # 来源：image_block/inline_equation/table_block
    context: Dict = None    # 上下文信息


class EnhancementExtractor:
    """从middle.json提取需要Gemini增强的图片"""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger if logger else logging.getLogger(__name__)
    
    def extract_from_content_list(
        self,
        content_list_path: Path,
        images_dir: Path
    ) -> Dict[str, List[ImageElement]]:
        """
        从content_list.json提取所有需要处理的图片 - 这是正确的方法！
        
        content_list.json包含MinerU切割好的所有图片及其类型。
        
        Args:
            content_list_path: content_list.json文件路径
            images_dir: 图片目录路径
            
        Returns:
            Dict: 按类型分类的图片元素
                {
                    'formulas': [ImageElement, ...],
                    'tables': [ImageElement, ...],
                    'images': [ImageElement, ...]
                }
        """
        try:
            self.logger.info(f"📖 Loading content_list.json: {content_list_path.name}")
            
            if not content_list_path.exists():
                self.logger.warning(f"⚠️ content_list.json not found")
                return {'formulas': [], 'tables': [], 'images': []}
            
            with open(content_list_path, 'r', encoding='utf-8') as f:
                content_list = json.load(f)
            
            # 初始化结果
            result = {
                'formulas': [],
                'tables': [],
                'images': []
            }
            
            self.logger.info(f"📄 Processing {len(content_list)} elements from content_list.json")
            
            for item in content_list:
                item_type = item.get('type', '')
                img_path = item.get('img_path', '')
                page_idx = item.get('page_idx', 0)
                bbox = item.get('bbox', [])
                
                # 跳过没有图片路径的元素
                if not img_path:
                    continue
                
                # 提取文件名（去掉images/前缀）
                if img_path.startswith('images/'):
                    img_filename = img_path[7:]
                else:
                    img_filename = img_path
                
                # 检查图片文件是否存在
                full_image_path = images_dir / img_filename
                if not full_image_path.exists():
                    self.logger.debug(f"⏭️ Image not found: {img_filename}")
                    continue
                
                # 根据类型分类
                if item_type == 'table':
                    result['tables'].append(ImageElement(
                        image_path=img_filename,
                        element_type='table',
                        page_idx=page_idx,
                        bbox=bbox,
                        source='content_list',
                        context={'table_body': item.get('table_body', '')}
                    ))
                    self.logger.debug(f"  📊 Table: {img_filename}")
                    
                elif item_type == 'image':
                    result['images'].append(ImageElement(
                        image_path=img_filename,
                        element_type='image',
                        page_idx=page_idx,
                        bbox=bbox,
                        source='content_list',
                        context={}
                    ))
                    self.logger.debug(f"  🖼️ Image: {img_filename}")
                    
                elif item_type == 'equation' or 'equation' in item_type.lower():
                    result['formulas'].append(ImageElement(
                        image_path=img_filename,
                        element_type='formula',
                        page_idx=page_idx,
                        bbox=bbox,
                        source='content_list',
                        context={'text': item.get('text', '')}
                    ))
                    self.logger.debug(f"  🧮 Formula: {img_filename}")
            
            # 统计
            total = sum(len(v) for v in result.values())
            self.logger.info(
                f"✅ Extracted {total} elements: "
                f"{len(result['formulas'])} formulas, "
                f"{len(result['tables'])} tables, "
                f"{len(result['images'])} images"
            )
            
            return result
            
        except Exception as e:
            self.logger.error(f"❌ Error extracting from content_list.json: {e}", exc_info=True)
            return {'formulas': [], 'tables': [], 'images': []}
    
    def extract_from_middle_json(
        self,
        middle_json_path: Path,
        images_dir: Path
    ) -> Dict[str, List[ImageElement]]:
        """
        从middle.json提取所有需要处理的图片 - 已废弃！
        
        ⚠️ 警告：这个方法已废弃，请使用 extract_from_content_list()
        middle.json的preproc_blocks没有image_path，应该使用content_list.json
        
        Args:
            middle_json_path: middle.json文件路径
            images_dir: 图片目录路径
            
        Returns:
            Dict: 按类型分类的图片元素
        """
        self.logger.warning("⚠️ extract_from_middle_json is deprecated! Use extract_from_content_list instead")
        
        try:
            self.logger.info(f"📖 Loading middle.json: {middle_json_path.name}")
            
            with open(middle_json_path, 'r', encoding='utf-8') as f:
                middle_data = json.load(f)
            
            # 初始化结果
            result = {
                'formulas': [],
                'tables': [],
                'images': []
            }
            
            # 遍历所有页面（安全提取pdf_info）
            pdf_info = self._safe_get_pdf_info(middle_data)
            self.logger.info(f"📄 Processing {len(pdf_info)} pages from middle.json")
            
            for page_info in pdf_info:
                page_idx = page_info.get('page_idx', 0)
                
                # 处理预处理块（preproc_blocks）
                for block in page_info.get('preproc_blocks', []):
                    elements = self._extract_from_block(
                        block, page_idx, images_dir
                    )
                    
                    # 按类型分类
                    for element in elements:
                        if element.element_type == 'formula':
                            result['formulas'].append(element)
                        elif element.element_type == 'table':
                            result['tables'].append(element)
                        else:
                            result['images'].append(element)
            
            # 统计
            total = sum(len(v) for v in result.values())
            self.logger.info(
                f"✅ Extracted {total} elements: "
                f"{len(result['formulas'])} formulas, "
                f"{len(result['tables'])} tables, "
                f"{len(result['images'])} images"
            )
            
            return result
            
        except Exception as e:
            self.logger.error(f"❌ Error extracting from middle.json: {e}", exc_info=True)
            return {'formulas': [], 'tables': [], 'images': []}
    
    def _extract_from_block(
        self,
        block: Dict,
        page_idx: int,
        images_dir: Path
    ) -> List[ImageElement]:
        """从单个block提取图片元素"""
        elements = []
        
        try:
            block_type = block.get('type', '')
            bbox = block.get('bbox', [0, 0, 0, 0])
            
            # 1. 图像块（可能是公式、表格或普通图像）
            if block_type == 'image' and block.get('image_path'):
                img_path = block['image_path']
                full_path = images_dir / img_path
                
                if full_path.exists():
                    # 根据文件名判断类型
                    element_type = self._classify_image(img_path)
                    
                    elements.append(ImageElement(
                        image_path=img_path,
                        element_type=element_type,
                        page_idx=page_idx,
                        bbox=bbox,
                        source='image_block',
                        context={}
                    ))
            
            # 2. 表格块
            elif block_type in ['table', 'table_caption', 'table_footnote']:
                # 表格可能有image_path或直接是HTML
                if block.get('image_path'):
                    img_path = block['image_path']
                    full_path = images_dir / img_path
                    
                    if full_path.exists():
                        elements.append(ImageElement(
                            image_path=img_path,
                            element_type='table',
                            page_idx=page_idx,
                            bbox=bbox,
                            source='table_block',
                            context={'table_body': block.get('table_body', '')}
                        ))
            
            # 3. 文本块中的行内公式
            elif block_type == 'text':
                for line in block.get('lines', []):
                    for span in line.get('spans', []):
                        if span.get('type') in ['inline_equation', 'interline_equation']:
                            if span.get('image_path'):
                                img_path = span['image_path']
                                full_path = images_dir / img_path
                                
                                if full_path.exists():
                                    elements.append(ImageElement(
                                        image_path=img_path,
                                        element_type='formula',
                                        page_idx=page_idx,
                                        bbox=span.get('bbox', bbox),
                                        source=f"{span['type']}",
                                        context={'latex': span.get('latex', '')}
                                    ))
            
        except Exception as e:
            self.logger.warning(f"⚠️ Error extracting from block: {e}")
        
        return elements
    
    def _safe_get_pdf_info(self, middle_data: Dict) -> List[Dict]:
        """安全地从middle_data中提取pdf_info"""
        if not middle_data:
            return []
        
        pdf_info = middle_data.get('pdf_info', [])
        
        # 兼容不同的middle.json格式
        if not pdf_info:
            # 尝试其他可能的键名
            pdf_info = middle_data.get('pages', [])
        
        if not isinstance(pdf_info, list):
            self.logger.warning(f"⚠️ pdf_info is not a list: {type(pdf_info)}")
            return []
        
        return pdf_info
    
    def _classify_image(self, image_path: str) -> str:
        """根据文件名分类图像类型"""
        image_path_lower = image_path.lower()
        
        # 公式图片通常以 eq_ 或 formula_ 开头
        if any(pattern in image_path_lower for pattern in ['eq_', 'formula_', 'equation_']):
            return 'formula'
        
        # 表格图片通常以 table_ 开头
        if any(pattern in image_path_lower for pattern in ['table_', 'tab_']):
            return 'table'
        
        # 默认为普通图像
        return 'image'


def create_enhancement_extractor(logger: Optional[logging.Logger] = None) -> EnhancementExtractor:
    """工厂函数：创建 EnhancementExtractor 实例"""
    return EnhancementExtractor(logger)


# 独立测试
if __name__ == "__main__":
    import sys
    
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    if len(sys.argv) < 3:
        print("Usage: python enhancement_extractor.py <middle.json> <images_dir>")
        sys.exit(1)
    
    middle_json_path = Path(sys.argv[1])
    images_dir = Path(sys.argv[2])
    
    extractor = EnhancementExtractor(logger)
    result = extractor.extract_from_middle_json(middle_json_path, images_dir)
    
    print(f"\n📊 Extraction Results:")
    print(f"   Formulas: {len(result['formulas'])}")
    print(f"   Tables: {len(result['tables'])}")
    print(f"   Images: {len(result['images'])}")
    
    if result['formulas']:
        print(f"\n🧮 Sample formulas:")
        for elem in result['formulas'][:3]:
            print(f"   - {elem.image_path} (Page {elem.page_idx + 1})")

