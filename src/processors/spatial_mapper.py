"""
SpatialMapper Module - 空间映射系统

负责处理 MinerU middle.json 中的空间映射数据，管理 PDF 页面坐标和元素定位。
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum


class ElementType(Enum):
    """元素类型枚举
    
    兼容 MinerU 2.0 和 2.5 的所有元素类型
    """
    # === 基础类型 (v2.0 + v2.5) ===
    TEXT = "text"
    TITLE = "title"
    
    # === 图像类型 ===
    IMAGE = "image"
    IMAGE_BODY = "image_body"
    IMAGE_CAPTION = "image_caption"
    IMAGE_FOOTNOTE = "image_footnote"
    
    # === 表格类型 ===
    TABLE = "table"
    TABLE_BODY = "table_body"
    TABLE_CAPTION = "table_caption"
    TABLE_FOOTNOTE = "table_footnote"
    
    # === 公式类型 ===
    FORMULA = "interline_equation"
    INLINE_FORMULA = "inline_equation"
    EQUATION = "equation"  # v2.5 统一名称
    
    # === 列表和引用 ===
    LIST = "list"
    FOOTNOTE = "footnote"
    
    # === v2.5 新增类型 ===
    HEADER = "header"             # 页眉
    FOOTER = "footer"             # 页脚
    PAGE_NUMBER = "page_number"   # 页码
    ASIDE_TEXT = "aside_text"     # 旁注文本
    PAGE_FOOTNOTE = "page_footnote"  # 页面脚注
    CODE = "code"                 # 代码块
    CODE_BODY = "code_body"       # 代码主体
    CODE_CAPTION = "code_caption" # 代码标题
    ALGORITHM = "algorithm"       # 算法
    PHONETIC = "phonetic"         # 音标/读音
    REF_TEXT = "ref_text"         # 参考文献
    
    # === 未知类型 ===
    UNKNOWN = "unknown"


@dataclass
class BoundingBox:
    """边界框数据类"""
    x0: float
    y0: float
    x1: float
    y1: float
    
    @property
    def width(self) -> float:
        """边界框宽度"""
        return self.x1 - self.x0
    
    @property
    def height(self) -> float:
        """边界框高度"""
        return self.y1 - self.y0
    
    @property
    def area(self) -> float:
        """边界框面积"""
        return self.width * self.height
    
    @property
    def center(self) -> Tuple[float, float]:
        """边界框中心点"""
        return ((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)
    
    def contains_point(self, x: float, y: float) -> bool:
        """检查点是否在边界框内"""
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1
    
    def overlaps(self, other: 'BoundingBox') -> bool:
        """检查是否与另一个边界框重叠"""
        return not (self.x1 < other.x0 or self.x0 > other.x1 or 
                   self.y1 < other.y0 or self.y0 > other.y1)
    
    def intersection_area(self, other: 'BoundingBox') -> float:
        """计算与另一个边界框的重叠面积"""
        if not self.overlaps(other):
            return 0.0
        
        x_overlap = min(self.x1, other.x1) - max(self.x0, other.x0)
        y_overlap = min(self.y1, other.y1) - max(self.y0, other.y0)
        return x_overlap * y_overlap
    
    def iou(self, other: 'BoundingBox') -> float:
        """计算与另一个边界框的 IoU (Intersection over Union)"""
        intersection = self.intersection_area(other)
        if intersection == 0:
            return 0.0
        
        union = self.area + other.area - intersection
        return intersection / union if union > 0 else 0.0
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'x0': self.x0,
            'y0': self.y0,
            'x1': self.x1,
            'y1': self.y1
        }
    
    @classmethod
    def from_list(cls, bbox_list: List[float]) -> 'BoundingBox':
        """从列表创建 [x0, y0, x1, y1]"""
        if len(bbox_list) != 4:
            raise ValueError(f"BoundingBox requires 4 values, got {len(bbox_list)}")
        return cls(bbox_list[0], bbox_list[1], bbox_list[2], bbox_list[3])
    
    @classmethod
    def from_dict(cls, bbox_dict: Dict) -> 'BoundingBox':
        """从字典创建"""
        return cls(
            bbox_dict['x0'],
            bbox_dict['y0'],
            bbox_dict['x1'],
            bbox_dict['y1']
        )


@dataclass
class LayoutElement:
    """布局元素数据类"""
    element_id: str
    page_idx: int
    element_type: ElementType
    bbox: BoundingBox
    category_id: Optional[int] = None
    score: Optional[float] = None
    text: Optional[str] = None
    metadata: Optional[Dict] = None
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'element_id': self.element_id,
            'page_idx': self.page_idx,
            'element_type': self.element_type.value,
            'bbox': self.bbox.to_dict(),
            'category_id': self.category_id,
            'score': self.score,
            'text': self.text,
            'metadata': self.metadata
        }


@dataclass
class PageInfo:
    """页面信息数据类"""
    page_idx: int
    width: float
    height: float
    elements: List[LayoutElement]
    page_metadata: Optional[Dict] = None
    
    def get_elements_by_type(self, element_type: ElementType) -> List[LayoutElement]:
        """获取指定类型的元素"""
        return [e for e in self.elements if e.element_type == element_type]
    
    def get_elements_in_region(self, bbox: BoundingBox, 
                               min_overlap: float = 0.5) -> List[LayoutElement]:
        """获取指定区域内的元素（基于 IoU）"""
        result = []
        for element in self.elements:
            iou = element.bbox.iou(bbox)
            if iou >= min_overlap:
                result.append(element)
        return result
    
    def get_element_by_id(self, element_id: str) -> Optional[LayoutElement]:
        """根据 ID 获取元素"""
        for element in self.elements:
            if element.element_id == element_id:
                return element
        return None


class SpatialMapper:
    """
    空间映射管理器
    
    负责读取和管理 MinerU middle.json 中的空间映射数据。
    提供元素查询、坐标转换、区域分析等功能。
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        初始化 SpatialMapper
        
        Args:
            logger: 日志记录器（可选）
        """
        self.logger = logger if logger else logging.getLogger(__name__)
        self.pages: List[PageInfo] = []
        self.middle_data: Optional[Dict] = None
        self._element_index: Dict[str, LayoutElement] = {}
        
    def load_from_file(self, middle_json_path: Path) -> bool:
        """
        从文件加载 middle.json
        
        Args:
            middle_json_path: middle.json 文件路径
            
        Returns:
            bool: 是否加载成功
        """
        try:
            if not middle_json_path.exists():
                self.logger.error(f"Middle JSON not found: {middle_json_path}")
                return False
            
            with open(middle_json_path, 'r', encoding='utf-8') as f:
                self.middle_data = json.load(f)
            
            self.logger.info(f"Loaded middle.json: {middle_json_path.name}")
            return self._parse_middle_data()
            
        except Exception as e:
            self.logger.error(f"Failed to load middle.json: {e}")
            return False
    
    def load_from_dict(self, middle_data: Dict) -> bool:
        """
        从字典加载数据
        
        Args:
            middle_data: middle.json 数据字典
            
        Returns:
            bool: 是否加载成功
        """
        try:
            self.middle_data = middle_data
            return self._parse_middle_data()
        except Exception as e:
            self.logger.error(f"Failed to load middle data: {e}")
            return False
    
    def _parse_middle_data(self) -> bool:
        """
        解析 middle.json 数据
        
        Returns:
            bool: 是否解析成功
        """
        try:
            if not self.middle_data:
                self.logger.error("No middle data to parse")
                return False
            
            # 清空现有数据
            self.pages.clear()
            self._element_index.clear()
            
            # 获取页面信息列表
            pdf_info = self.middle_data.get('pdf_info', [])
            
            if not pdf_info:
                self.logger.warning("No pdf_info found in middle data")
                return False
            
            self.logger.info(f"Parsing {len(pdf_info)} pages from middle.json")
            
            # 解析每一页
            for page_idx, page_data in enumerate(pdf_info):
                page_info = self._parse_page(page_idx, page_data)
                if page_info:
                    self.pages.append(page_info)
            
            self.logger.info(f"Successfully parsed {len(self.pages)} pages, "
                           f"{len(self._element_index)} total elements")
            return True
            
        except Exception as e:
            self.logger.error(f"Error parsing middle data: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return False
    
    def _parse_page(self, page_idx: int, page_data: Dict) -> Optional[PageInfo]:
        """
        解析单个页面数据
        
        Args:
            page_idx: 页面索引
            page_data: 页面数据字典
            
        Returns:
            PageInfo: 页面信息对象（失败返回 None）
        """
        try:
            # 获取页面尺寸
            width = page_data.get('width', 0)
            height = page_data.get('height', 0)
            
            if width == 0 or height == 0:
                # 尝试从 preproc_blocks 获取
                preproc_blocks = page_data.get('preproc_blocks', [])
                if preproc_blocks:
                    # 从第一个块获取页面尺寸
                    first_block = preproc_blocks[0]
                    width = first_block.get('page_width', width)
                    height = first_block.get('page_height', height)
            
            # 获取布局检测结果
            layout_dets = page_data.get('layout_dets', [])
            
            # 解析元素
            elements = []
            for det_idx, det in enumerate(layout_dets):
                element = self._parse_element(page_idx, det_idx, det)
                if element:
                    elements.append(element)
                    # 添加到索引
                    self._element_index[element.element_id] = element
            
            # 创建页面信息
            page_info = PageInfo(
                page_idx=page_idx,
                width=width,
                height=height,
                elements=elements,
                page_metadata=page_data
            )
            
            self.logger.debug(f"Parsed page {page_idx}: {len(elements)} elements, "
                            f"size={width}x{height}")
            
            return page_info
            
        except Exception as e:
            self.logger.error(f"Error parsing page {page_idx}: {e}")
            return None
    
    def _parse_element(self, page_idx: int, det_idx: int, det: Dict) -> Optional[LayoutElement]:
        """
        解析单个元素
        
        Args:
            page_idx: 页面索引
            det_idx: 检测索引
            det: 检测数据字典
            
        Returns:
            LayoutElement: 布局元素对象（失败返回 None）
        """
        try:
            # 获取边界框
            bbox_list = det.get('bbox', [])
            if len(bbox_list) != 4:
                self.logger.warning(f"Invalid bbox on page {page_idx}, det {det_idx}")
                return None
            
            bbox = BoundingBox.from_list(bbox_list)
            
            # 获取类别
            category_id = det.get('category_id', -1)
            
            # 映射类别到元素类型
            element_type = self._map_category_to_type(category_id)
            
            # 创建元素 ID
            element_id = f"page{page_idx}_det{det_idx}"
            
            # 获取分数
            score = det.get('score', det.get('prob', None))
            
            # 获取文本（如果有）
            text = det.get('text', None)
            
            # 创建元素
            element = LayoutElement(
                element_id=element_id,
                page_idx=page_idx,
                element_type=element_type,
                bbox=bbox,
                category_id=category_id,
                score=score,
                text=text,
                metadata=det
            )
            
            return element
            
        except Exception as e:
            self.logger.error(f"Error parsing element on page {page_idx}, det {det_idx}: {e}")
            return None
    
    def _map_category_to_type(self, category_id: int) -> ElementType:
        """
        映射 MinerU 类别 ID 到元素类型
        
        基于 MinerU 的标准类别映射：
        0: text
        1-2: title
        3: image (image_body)
        4: image_caption
        5: table (table_body)
        6: table_caption
        7: interline_equation (公式)
        13-14: footnote
        15: list
        
        Args:
            category_id: MinerU 类别 ID
            
        Returns:
            ElementType: 元素类型
        """
        category_map = {
            0: ElementType.TEXT,
            1: ElementType.TITLE,
            2: ElementType.TITLE,
            3: ElementType.IMAGE_BODY,
            4: ElementType.IMAGE_CAPTION,
            5: ElementType.TABLE_BODY,
            6: ElementType.TABLE_CAPTION,
            7: ElementType.FORMULA,
            13: ElementType.FOOTNOTE,
            14: ElementType.FOOTNOTE,
            15: ElementType.LIST,
        }
        
        return category_map.get(category_id, ElementType.UNKNOWN)
    
    # === 查询接口 ===
    
    def get_page_count(self) -> int:
        """获取页面总数"""
        return len(self.pages)
    
    def get_page(self, page_idx: int) -> Optional[PageInfo]:
        """
        获取指定页面信息
        
        Args:
            page_idx: 页面索引（0-based）
            
        Returns:
            PageInfo: 页面信息（不存在返回 None）
        """
        if 0 <= page_idx < len(self.pages):
            return self.pages[page_idx]
        return None
    
    def get_element_by_id(self, element_id: str) -> Optional[LayoutElement]:
        """
        根据 ID 获取元素
        
        Args:
            element_id: 元素 ID
            
        Returns:
            LayoutElement: 元素对象（不存在返回 None）
        """
        return self._element_index.get(element_id)
    
    def get_elements_by_type(self, element_type: ElementType, 
                            page_idx: Optional[int] = None) -> List[LayoutElement]:
        """
        获取指定类型的元素
        
        Args:
            element_type: 元素类型
            page_idx: 页面索引（可选，None 表示所有页面）
            
        Returns:
            List[LayoutElement]: 元素列表
        """
        if page_idx is not None:
            page = self.get_page(page_idx)
            if page:
                return page.get_elements_by_type(element_type)
            return []
        else:
            # 所有页面
            result = []
            for page in self.pages:
                result.extend(page.get_elements_by_type(element_type))
            return result
    
    def get_images(self, page_idx: Optional[int] = None) -> List[LayoutElement]:
        """获取所有图像元素"""
        images = self.get_elements_by_type(ElementType.IMAGE_BODY, page_idx)
        images.extend(self.get_elements_by_type(ElementType.IMAGE_CAPTION, page_idx))
        return images
    
    def get_tables(self, page_idx: Optional[int] = None) -> List[LayoutElement]:
        """获取所有表格元素"""
        tables = self.get_elements_by_type(ElementType.TABLE_BODY, page_idx)
        tables.extend(self.get_elements_by_type(ElementType.TABLE_CAPTION, page_idx))
        return tables
    
    def get_formulas(self, page_idx: Optional[int] = None) -> List[LayoutElement]:
        """获取所有公式元素"""
        formulas = self.get_elements_by_type(ElementType.FORMULA, page_idx)
        formulas.extend(self.get_elements_by_type(ElementType.INLINE_FORMULA, page_idx))
        return formulas
    
    def get_elements_in_region(self, page_idx: int, bbox: BoundingBox,
                               min_overlap: float = 0.5) -> List[LayoutElement]:
        """
        获取指定区域内的元素
        
        Args:
            page_idx: 页面索引
            bbox: 边界框
            min_overlap: 最小重叠比例（IoU）
            
        Returns:
            List[LayoutElement]: 元素列表
        """
        page = self.get_page(page_idx)
        if page:
            return page.get_elements_in_region(bbox, min_overlap)
        return []
    
    def find_nearest_element(self, page_idx: int, x: float, y: float,
                            max_distance: float = 100.0) -> Optional[LayoutElement]:
        """
        查找最近的元素
        
        Args:
            page_idx: 页面索引
            x: X 坐标
            y: Y 坐标
            max_distance: 最大距离
            
        Returns:
            LayoutElement: 最近的元素（不存在返回 None）
        """
        page = self.get_page(page_idx)
        if not page:
            return None
        
        nearest_element = None
        min_distance = float('inf')
        
        for element in page.elements:
            # 计算到元素中心的距离
            center_x, center_y = element.bbox.center
            distance = ((x - center_x) ** 2 + (y - center_y) ** 2) ** 0.5
            
            if distance < min_distance and distance <= max_distance:
                min_distance = distance
                nearest_element = element
        
        return nearest_element
    
    # === 统计接口 ===
    
    def get_statistics(self) -> Dict:
        """
        获取统计信息
        
        Returns:
            Dict: 统计信息字典
        """
        stats = {
            'total_pages': len(self.pages),
            'total_elements': len(self._element_index),
            'elements_by_type': {},
            'elements_by_page': []
        }
        
        # 按类型统计
        for element_type in ElementType:
            count = len(self.get_elements_by_type(element_type))
            if count > 0:
                stats['elements_by_type'][element_type.value] = count
        
        # 按页面统计
        for page_idx, page in enumerate(self.pages):
            page_stats = {
                'page_idx': page_idx,
                'element_count': len(page.elements),
                'width': page.width,
                'height': page.height
            }
            stats['elements_by_page'].append(page_stats)
        
        return stats
    
    def print_statistics(self):
        """打印统计信息"""
        stats = self.get_statistics()
        
        self.logger.info("=" * 60)
        self.logger.info("Spatial Mapper Statistics")
        self.logger.info("=" * 60)
        self.logger.info(f"Total Pages: {stats['total_pages']}")
        self.logger.info(f"Total Elements: {stats['total_elements']}")
        self.logger.info("")
        self.logger.info("Elements by Type:")
        for element_type, count in stats['elements_by_type'].items():
            self.logger.info(f"  {element_type}: {count}")
        self.logger.info("=" * 60)


def create_spatial_mapper(middle_json_path: Optional[Path] = None,
                         middle_data: Optional[Dict] = None,
                         logger: Optional[logging.Logger] = None) -> SpatialMapper:
    """
    创建 SpatialMapper 实例的工厂函数
    
    Args:
        middle_json_path: middle.json 文件路径（可选）
        middle_data: middle.json 数据字典（可选）
        logger: 日志记录器（可选）
        
    Returns:
        SpatialMapper: SpatialMapper 实例
    """
    mapper = SpatialMapper(logger)
    
    if middle_json_path:
        mapper.load_from_file(middle_json_path)
    elif middle_data:
        mapper.load_from_dict(middle_data)
    
    return mapper


# === 独立测试代码 ===
if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger = logging.getLogger(__name__)
    
    # 测试用例 1: 从文件加载
    print("=" * 60)
    print("Test 1: Load from file")
    print("=" * 60)
    
    # 查找测试文件
    test_middle_json = Path("output_pdfs") / "test_middle.json"
    
    if test_middle_json.exists():
        mapper = create_spatial_mapper(middle_json_path=test_middle_json, logger=logger)
        
        # 打印统计信息
        mapper.print_statistics()
        
        # 测试查询
        print("\n" + "=" * 60)
        print("Test 2: Query elements")
        print("=" * 60)
        
        # 获取所有图像
        images = mapper.get_images()
        print(f"Total images: {len(images)}")
        
        # 获取所有表格
        tables = mapper.get_tables()
        print(f"Total tables: {len(tables)}")
        
        # 获取所有公式
        formulas = mapper.get_formulas()
        print(f"Total formulas: {len(formulas)}")
        
        # 测试第一页的元素
        if mapper.get_page_count() > 0:
            print(f"\nPage 0 elements:")
            page0 = mapper.get_page(0)
            if page0:
                print(f"  Size: {page0.width}x{page0.height}")
                print(f"  Elements: {len(page0.elements)}")
                
                # 打印前 5 个元素
                for i, element in enumerate(page0.elements[:5]):
                    print(f"  [{i}] {element.element_type.value}: "
                          f"bbox={element.bbox.to_dict()}, score={element.score:.3f}")
    else:
        print(f"Test file not found: {test_middle_json}")
        print("To test this module, place a middle.json file at the above path")
        
        # 测试用例 2: 从字典加载（模拟数据）
        print("\n" + "=" * 60)
        print("Test 2: Load from dict (mock data)")
        print("=" * 60)
        
        mock_data = {
            'pdf_info': [
                {
                    'width': 595.0,
                    'height': 842.0,
                    'layout_dets': [
                        {
                            'bbox': [100, 100, 500, 200],
                            'category_id': 1,
                            'score': 0.95,
                            'text': 'Test Title'
                        },
                        {
                            'bbox': [100, 250, 500, 400],
                            'category_id': 0,
                            'score': 0.88,
                            'text': 'Test paragraph content'
                        },
                        {
                            'bbox': [100, 450, 500, 650],
                            'category_id': 3,
                            'score': 0.92
                        }
                    ]
                }
            ]
        }
        
        mapper = create_spatial_mapper(middle_data=mock_data, logger=logger)
        mapper.print_statistics()
        
        # 测试查询
        page0 = mapper.get_page(0)
        if page0:
            print(f"\nPage 0 details:")
            print(f"  Size: {page0.width}x{page0.height}")
            print(f"  Elements: {len(page0.elements)}")
            
            for element in page0.elements:
                print(f"  - {element.element_type.value}: {element.bbox.to_dict()}")
                if element.text:
                    print(f"    Text: {element.text[:50]}...")
    
    print("\n" + "=" * 60)
    print("SpatialMapper tests completed")
    print("=" * 60)

