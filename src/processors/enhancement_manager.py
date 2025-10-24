"""
Enhancement Manager - 增强管理模块

负责预处理增强、图像/公式集成和Gemini增强应用。
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Set


class EnhancementManager:
    """增强管理器 - 管理内容增强流程"""
    
    def __init__(self, gemini_client, image_processor, formula_processor,
                 logger: Optional[logging.Logger] = None):
        """
        初始化增强管理器
        
        Args:
            gemini_client: GeminiClient 实例
            image_processor: ImageProcessor 实例
            formula_processor: FormulaProcessor 实例
            logger: 日志记录器
        """
        self.gemini_client = gemini_client
        self.image_processor = image_processor
        self.formula_processor = formula_processor
        self.logger = logger if logger else logging.getLogger(__name__)
    
    def pre_process_enhancements(self, image_dir: Path, run_config: Dict,
                                content_list_data: Optional[List[Dict]] = None,
                                mineru_content: Optional[str] = None) -> Dict:
        """
        预处理Gemini增强
        
        Args:
            image_dir: 图像目录
            run_config: 运行配置
            content_list_data: 内容列表数据
            mineru_content: MinerU原始内容
            
        Returns:
            Dict: 增强结果 {image_name: enhanced_content}
        """
        try:
            self.logger.info("🖼️ Pre-processing Gemini enhancements...")
            
            enhancements = {}
            
            if not image_dir.exists():
                self.logger.warning(f"Image directory does not exist: {image_dir}")
                return enhancements
            
            # 收集所有图像文件
            image_files = list(image_dir.glob("*.png")) + list(image_dir.glob("*.jpg"))
            
            if not image_files:
                self.logger.info("No images found in directory")
                return enhancements
            
            self.logger.info(f"Found {len(image_files)} images to process")
            
            # 处理每个图像
            for image_path in image_files:
                try:
                    # 提取上下文
                    image_context = self._extract_image_context(
                        mineru_content if mineru_content else "",
                        image_path.name
                    )
                    
                    # 使用 ImageProcessor 处理
                    if self.image_processor:
                        # 构建上下文字典
                        block_context = {
                            'before_text': image_context.get('before_text', ''),
                            'after_text': image_context.get('after_text', ''),
                            'original_alt_text': image_context.get('original_alt_text', ''),
                            'block_type': ''
                        }
                        
                        # 智能处理图像
                        result = self.image_processor.process_image_intelligently(
                            image_path,
                            run_config,
                            block_context
                        )
                        
                        if result:
                            enhancements[image_path.name] = result
                            self.logger.debug(f"✅ Enhanced: {image_path.name}")
                    
                except Exception as e:
                    self.logger.warning(f"Error processing {image_path.name}: {e}")
                    continue
            
            self.logger.info(f"✅ Pre-processed {len(enhancements)} enhancements")
            return enhancements
            
        except Exception as e:
            self.logger.error(f"❌ Error in pre-processing enhancements: {e}")
            return {}
    
    def integrate_missing_images(self, content_list_data: List[Dict],
                                 middle_data: Dict, image_dir: Path) -> List[Dict]:
        """
        从middle.json集成缺失的图像
        
        Args:
            content_list_data: 内容列表数据
            middle_data: middle.json数据
            image_dir: 图像目录
            
        Returns:
            List[Dict]: 更新后的内容列表
        """
        try:
            self.logger.info("🔧 Integrating missing images from middle.json...")
            
            # 提取现有图像
            existing_images = set()
            for item in content_list_data:
                if item.get('type') in ['image', 'image_body']:
                    img_path = item.get('img_path', '')
                    if img_path:
                        existing_images.add(Path(img_path).name)
            
            # 查找middle.json中的图像
            missing_count = 0
            
            if 'pdf_info' in middle_data:
                for page in middle_data['pdf_info']:
                    page_idx = page.get('page_idx', 0)
                    
                    # 检查布局检测结果
                    if 'layout_dets' in page:
                        for det in page['layout_dets']:
                            category_id = det.get('category_id', -1)
                            
                            # 图像/公式类别 (通常是13/14)
                            if category_id in [13, 14]:
                                bbox = det.get('bbox', [])
                                
                                # 构建图像元素
                                img_element = {
                                    'type': 'image_body',
                                    'page_idx': page_idx,
                                    'bbox': bbox,
                                    'category_id': category_id,
                                    'text': '',
                                    'source': 'middle_json'
                                }
                                
                                content_list_data.append(img_element)
                                missing_count += 1
            
            if missing_count > 0:
                self.logger.info(f"✅ Added {missing_count} missing images from middle.json")
            
            return content_list_data
            
        except Exception as e:
            self.logger.error(f"❌ Error integrating missing images: {e}")
            return content_list_data
    
    def integrate_enhanced_formulas(self, content_list_data: List[Dict],
                                   enhanced_formulas: List[Dict]) -> List[Dict]:
        """
        集成增强后的公式
        
        Args:
            content_list_data: 内容列表数据
            enhanced_formulas: 增强后的公式列表
            
        Returns:
            List[Dict]: 更新后的内容列表
        """
        try:
            if not enhanced_formulas:
                return content_list_data
            
            self.logger.info(f"🧮 Integrating {len(enhanced_formulas)} enhanced formulas...")
            
            # 创建公式映射 (按位置)
            formula_map = {}
            for formula in enhanced_formulas:
                page_idx = formula.get('page_idx', 0)
                bbox = formula.get('bbox', [])
                key = (page_idx, tuple(bbox))
                formula_map[key] = formula
            
            # 替换或添加公式
            integrated_count = 0
            
            for item in content_list_data:
                if item.get('type') in ['interline_equation', 'formula']:
                    page_idx = item.get('page_idx', 0)
                    bbox = item.get('bbox', [])
                    key = (page_idx, tuple(bbox))
                    
                    if key in formula_map:
                        # 替换为增强版本
                        enhanced = formula_map[key]
                        item['text'] = enhanced.get('latex', item.get('text', ''))
                        integrated_count += 1
            
            if integrated_count > 0:
                self.logger.info(f"✅ Integrated {integrated_count} enhanced formulas")
            
            return content_list_data
            
        except Exception as e:
            self.logger.error(f"❌ Error integrating formulas: {e}")
            return content_list_data
    
    def apply_enhancements_only(self, mineru_content: str, image_dir: Path,
                                run_config: Dict) -> str:
        """
        仅应用Gemini增强（不改变结构）
        
        Args:
            mineru_content: MinerU原始内容
            run_config: 运行配置
            image_dir: 图像目录
            
        Returns:
            str: 增强后的内容
        """
        try:
            self.logger.info("✨ Applying Gemini enhancements only...")
            
            enhanced_content = mineru_content
            
            # 1. 公式增强
            if run_config.get('formula_processing', True):
                if self.formula_processor:
                    enhanced_content = self.formula_processor.process_formulas(
                        enhanced_content,
                        run_config
                    )
            
            # 2. 图像描述增强
            if run_config.get('image_descriptions', True) and image_dir.exists():
                enhancements = self.pre_process_enhancements(
                    image_dir,
                    run_config,
                    mineru_content=mineru_content
                )
                
                # 替换图像占位符
                for img_name, description in enhancements.items():
                    # 查找图像引用
                    import re
                    patterns = [
                        rf'!\[\]\({re.escape(img_name)}\)',
                        rf'!\[([^\]]*)\]\({re.escape(img_name)}\)',
                        rf'!\[\]\(images/{re.escape(img_name)}\)',
                        rf'!\[([^\]]*)\]\(images/{re.escape(img_name)}\)'
                    ]
                    
                    for pattern in patterns:
                        if re.search(pattern, enhanced_content):
                            # 替换为增强描述
                            enhanced_content = re.sub(
                                pattern,
                                f'\n\n**图像内容:**\n{description}\n\n',
                                enhanced_content,
                                count=1
                            )
                            break
            
            self.logger.info("✅ Enhancements applied")
            return enhanced_content
            
        except Exception as e:
            self.logger.error(f"❌ Error applying enhancements: {e}")
            return mineru_content
    
    def _extract_image_context(self, content: str, image_name: str) -> Dict:
        """从内容中提取图像上下文"""
        try:
            import re
            
            lines = content.split('\n')
            image_line_index = -1
            
            # 查找图像引用
            image_patterns = [
                rf'!\[\]\({re.escape(image_name)}\)',
                rf'!\[([^\]]*)\]\({re.escape(image_name)}\)',
                rf'!\[\]\(images/{re.escape(image_name)}\)'
            ]
            
            for i, line in enumerate(lines):
                for pattern in image_patterns:
                    if re.search(pattern, line):
                        image_line_index = i
                        break
                if image_line_index != -1:
                    break
            
            before_text = ""
            after_text = ""
            original_alt_text = ""
            
            if image_line_index != -1:
                # 提取前文 (3行)
                before_lines = []
                for i in range(max(0, image_line_index - 10), image_line_index):
                    line = lines[i].strip()
                    if line and not line.startswith('!['):
                        before_lines.append(line)
                        if len(before_lines) >= 3:
                            break
                before_text = ' '.join(reversed(before_lines))
                
                # 提取后文 (3行)
                after_lines = []
                for i in range(image_line_index + 1, min(len(lines), image_line_index + 11)):
                    line = lines[i].strip()
                    if line and not line.startswith('!['):
                        after_lines.append(line)
                        if len(after_lines) >= 3:
                            break
                after_text = ' '.join(after_lines)
                
                # 限制长度
                before_text = before_text[-300:] if len(before_text) > 300 else before_text
                after_text = after_text[:300] if len(after_text) > 300 else after_text
            
            return {
                'before_text': before_text.strip(),
                'after_text': after_text.strip(),
                'original_alt_text': original_alt_text.strip()
            }
            
        except Exception as e:
            self.logger.debug(f"Error extracting context: {e}")
            return {
                'before_text': '',
                'after_text': '',
                'original_alt_text': f"Image: {image_name}"
            }


# 工厂函数
def create_enhancement_manager(gemini_client, image_processor, formula_processor,
                               logger: Optional[logging.Logger] = None) -> EnhancementManager:
    """创建 EnhancementManager 实例"""
    return EnhancementManager(gemini_client, image_processor, formula_processor, logger)


# 独立测试
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    print("EnhancementManager module created successfully!")

