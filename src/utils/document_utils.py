"""
Document Utilities - 文档处理工具函数

提供文档处理过程中常用的工具函数。
"""

import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Any


def safe_get_pdf_info(middle_data: Any) -> List[Dict]:
    """
    安全地从middle_data中提取pdf_info
    
    Args:
        middle_data: middle.json数据
        
    Returns:
        List[Dict]: PDF页面信息列表
    """
    if isinstance(middle_data, dict):
        # 字典格式: {"pdf_info": [...]} 或 {"pdf_info": {"pages": [...]}}
        pdf_info = middle_data.get('pdf_info', [])
        if isinstance(pdf_info, dict):
            # 嵌套格式
            return pdf_info.get('pages', [])
        else:
            # 直接格式
            return pdf_info if isinstance(pdf_info, list) else []
    elif isinstance(middle_data, list):
        # 列表格式：middle_data就是pdf_info
        return middle_data
    else:
        return []


def safe_get_layout_dets(middle_data: Any, logger: Optional[logging.Logger] = None) -> List[Dict]:
    """
    安全地从middle_data中提取layout_dets并进行空间排序
    
    Args:
        middle_data: middle.json数据
        logger: 日志记录器
        
    Returns:
        List[Dict]: 排序后的布局检测结果
    """
    logger = logger if logger else logging.getLogger(__name__)
    
    try:
        layout_dets = []
        
        if isinstance(middle_data, dict):
            layout_dets = middle_data.get('layout_dets', [])
        elif isinstance(middle_data, list):
            layout_dets = []
        else:
            return []
        
        if not layout_dets:
            return []
        
        # 按页面分组
        pages_layout = {}
        for det in layout_dets:
            page_idx = det.get('page_idx', 0)
            if page_idx not in pages_layout:
                pages_layout[page_idx] = []
            pages_layout[page_idx].append(det)
        
        # 对每个页面进行空间排序
        sorted_layout_dets = []
        for page_idx in sorted(pages_layout.keys()):
            page_elements = pages_layout[page_idx]
            sorted_page_elements = sort_elements_by_reading_order(page_elements)
            sorted_layout_dets.extend(sorted_page_elements)
            logger.debug(f"📐 Page {page_idx}: Sorted {len(page_elements)} elements")
        
        logger.debug(f"✅ Layout sequence sorted: {len(sorted_layout_dets)} elements")
        return sorted_layout_dets
        
    except Exception as e:
        logger.error(f"Error in spatial sorting: {e}")
        if isinstance(middle_data, dict):
            return middle_data.get('layout_dets', [])
        return []


def sort_elements_by_reading_order(elements: List[Dict]) -> List[Dict]:
    """
    按阅读顺序排序元素：从上到下，从左到右
    
    Args:
        elements: 元素列表
        
    Returns:
        List[Dict]: 排序后的元素列表
    """
    try:
        if not elements:
            return elements
        
        def get_reading_order_key(element):
            bbox = element.get('bbox', [0, 0, 0, 0])
            if not bbox or len(bbox) < 4:
                return (999999, 999999, 0)
            
            try:
                x1, y1, x2, y2 = bbox[:4]
                
                # 验证坐标有效性
                if not all(isinstance(coord, (int, float)) for coord in [x1, y1, x2, y2]):
                    return (999999, 999999, 0)
                
                # 容差：同一行的元素
                tolerance = 20  # pixels
                
                # 主排序：Y坐标（从上到下）
                # 次排序：X坐标（从左到右）
                # 三级排序：确保稳定性
                return (int(y1) // tolerance, int(x1), hash(str(element)) % 1000)
                
            except (TypeError, ValueError, IndexError):
                return (999999, 999999, 999)
        
        return sorted(elements, key=get_reading_order_key)
        
    except Exception as e:
        logging.error(f"Error sorting elements: {e}")
        return elements


def load_middle_json(middle_json_path: Path, logger: Optional[logging.Logger] = None) -> Optional[Dict]:
    """
    加载middle.json文件
    
    Args:
        middle_json_path: middle.json文件路径
        logger: 日志记录器
        
    Returns:
        Optional[Dict]: middle.json数据，失败返回None
    """
    logger = logger if logger else logging.getLogger(__name__)
    
    try:
        if not middle_json_path.exists():
            logger.warning(f"middle.json not found: {middle_json_path}")
            return None
        
        with open(middle_json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        logger.debug(f"✅ Loaded middle.json: {middle_json_path.name}")
        return data
        
    except Exception as e:
        logger.error(f"Failed to load middle.json: {e}")
        return None


def validate_page_index(item: Dict, page_idx: int, max_pages: Optional[int] = None) -> int:
    """
    验证并修正页面索引
    
    Args:
        item: 元素数据
        page_idx: 当前页面索引
        max_pages: 最大页面数
        
    Returns:
        int: 修正后的页面索引
    """
    # 检查是否超出范围
    if page_idx < 0:
        return 0
    
    if max_pages and page_idx >= max_pages:
        # 根据bbox或其他信息推断页面
        bbox = item.get('bbox', [])
        if bbox and len(bbox) >= 4:
            # 简单推断：基于Y坐标
            y_coord = bbox[1]
            estimated_page = min(int(y_coord // 1000), max_pages - 1) if y_coord > 0 else 0
            return max(0, estimated_page)
        else:
            return max_pages - 1 if max_pages > 0 else 0
    
    return page_idx


def validate_page_completeness(pages_content: Dict, max_page: int, logger: Optional[logging.Logger] = None):
    """
    验证页面完整性，检测缺失页面
    
    Args:
        pages_content: 页面内容字典 {page_idx: [elements]}
        max_page: 最大页面索引
        logger: 日志记录器
    """
    logger = logger if logger else logging.getLogger(__name__)
    
    missing_pages = []
    for page_idx in range(max_page + 1):
        if page_idx not in pages_content or not pages_content[page_idx]:
            missing_pages.append(page_idx)
    
    if missing_pages:
        logger.warning(f"⚠️ Missing or empty pages detected: {missing_pages}")
        logger.warning(f"📊 Total pages expected: {max_page + 1}, Pages with content: {len(pages_content)}")


def bboxes_overlap(bbox1: List, bbox2: List, threshold: float = 0.5) -> bool:
    """
    检查两个边界框是否显著重叠
    
    Args:
        bbox1: 边界框1 [x0, y0, x1, y1]
        bbox2: 边界框2 [x0, y0, x1, y1]
        threshold: 重叠阈值
        
    Returns:
        bool: 是否显著重叠
    """
    try:
        if not bbox1 or not bbox2 or len(bbox1) < 4 or len(bbox2) < 4:
            return False
        
        x1_min, y1_min, x1_max, y1_max = bbox1[:4]
        x2_min, y2_min, x2_max, y2_max = bbox2[:4]
        
        # 计算重叠区域
        overlap_x = max(0, min(x1_max, x2_max) - max(x1_min, x2_min))
        overlap_y = max(0, min(y1_max, y2_max) - max(y1_min, y2_min))
        overlap_area = overlap_x * overlap_y
        
        # 计算各自面积
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)
        
        if area1 <= 0 or area2 <= 0:
            return False
        
        # 计算IoU (Intersection over Union)
        union_area = area1 + area2 - overlap_area
        iou = overlap_area / union_area if union_area > 0 else 0
        
        return iou >= threshold
        
    except Exception as e:
        logging.error(f"Error checking bbox overlap: {e}")
        return False


def extract_text_from_lines(item: Dict) -> str:
    """
    从lines字段提取文本
    
    Args:
        item: 包含lines字段的元素
        
    Returns:
        str: 提取的文本
    """
    try:
        if 'lines' not in item:
            return ""
        
        lines = item['lines']
        if not isinstance(lines, list):
            return ""
        
        text_parts = []
        for line in lines:
            if isinstance(line, dict):
                # 尝试多个文本字段
                for field in ['text', 'content']:
                    if field in line and line[field]:
                        text_parts.append(str(line[field]))
                        break
                
                # 检查spans字段
                if 'spans' in line and isinstance(line['spans'], list):
                    for span in line['spans']:
                        if isinstance(span, dict) and 'text' in span:
                            text_parts.append(str(span['text']))
            
            elif isinstance(line, str):
                text_parts.append(line)
        
        return ' '.join(text_parts).strip()
        
    except Exception as e:
        logging.error(f"Error extracting text from lines: {e}")
        return ""


# 导出所有工具函数
__all__ = [
    'safe_get_pdf_info',
    'safe_get_layout_dets',
    'sort_elements_by_reading_order',
    'load_middle_json',
    'validate_page_index',
    'validate_page_completeness',
    'bboxes_overlap',
    'extract_text_from_lines'
]


# 独立测试
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # 测试排序
    test_elements = [
        {'bbox': [100, 200, 150, 220], 'type': 'text'},
        {'bbox': [50, 100, 100, 120], 'type': 'text'},
        {'bbox': [200, 100, 250, 120], 'type': 'text'},
    ]
    
    sorted_elements = sort_elements_by_reading_order(test_elements)
    logger.info(f"✅ Sorted {len(sorted_elements)} elements")
    
    for i, elem in enumerate(sorted_elements):
        logger.info(f"  {i+1}. bbox={elem['bbox']}")
    
    print("\n✅ document_utils module created successfully!")

