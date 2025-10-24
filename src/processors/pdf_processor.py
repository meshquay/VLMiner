"""
PDF Processor - 完整的PDF处理协调器（支持CLI + WebUI）

支持两种运行模式：
1. CLI模式：process_document() 单个PDF处理
2. WebUI模式：launch_ui() 启动Gradio界面
"""

import logging
import os
from pathlib import Path
from typing import Dict, Optional

# 导入所有处理器模块
from .gemini_client import GeminiClient

# 优先使用 MinerUHandler v2（支持 MinerU 2.5 自动检测）
try:
    from .mineru_handler_v2 import MinerUHandler
    _USING_V2 = True
except ImportError:
    from .mineru_handler import MinerUHandler
    _USING_V2 = False

from .spatial_mapper import SpatialMapper
from .formula_processor import FormulaProcessor
from .table_processor import TableProcessor
from .image_processor import ImageProcessor
from .content_processor import ContentProcessor
from .enhancement_manager import EnhancementManager
from .document_builder import DocumentBuilder
from .batch_processor import BatchProcessor


class PDFProcessor:
    """
    PDF处理协调器（完整版）
    
    支持两种模式：
    - CLI模式：process_document() 处理单个PDF
    - WebUI模式：launch_ui() 启动Gradio界面
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """初始化PDF处理器"""
        self.logger = logger if logger else logging.getLogger(__name__)
        
        # 初始化标志
        self._initialized = False
        
        # 子模块（懒加载）
        self._gemini_client = None
        self._mineru_handler = None
        self._spatial_mapper = None
        self._formula_processor = None
        self._table_processor = None
        self._image_processor = None
        self._content_processor = None
        self._enhancement_manager = None
        self._document_builder = None
        self._batch_processor = None
        self._concurrent_processor = None  # 并发处理器
        
        # 配置
        self._config = {}
        
        self.logger.info("✅ PDFProcessor initialized")
    
    def initialize(self, run_config: Dict):
        """初始化所有子模块"""
        if self._initialized:
            self.logger.debug("PDFProcessor already initialized")
            return
        
        self.logger.info("🚀 Initializing PDFProcessor modules...")
        
        # 保存配置
        self._config = run_config
        
        # 1. 初始化GeminiClient
        api_key = run_config.get('api_key') or os.environ.get('GEMINI_API_KEY')
        if not api_key:
            self.logger.warning("Gemini API key not provided, will be required for processing")
        
        if api_key:
            self._gemini_client = GeminiClient(
                api_key=api_key,
                model_name=run_config.get('model_name', 'gemini-2.5-flash'),
                temperature=run_config.get('temperature', 0.0),
                max_tokens=run_config.get('max_tokens', 60000),
                max_retries=run_config.get('max_retries', 3),
                retry_delay=run_config.get('retry_delay', 1),
                timeout=run_config.get('timeout', 120),
                debug=run_config.get('detailed_debug', False)
            )
            self.logger.info("✅ GeminiClient initialized")
        
        # 2. 初始化MinerUHandler
        if _USING_V2:
            # v2: 自动检测 MinerU 版本，支持 2.0 和 2.5
            self._mineru_handler = MinerUHandler(
                prefer_version=None,  # 自动检测（优先 2.5）
                backend="auto",  # 自动选择 backend
                config_path=os.environ.get('MINERU_TOOLS_CONFIG_JSON'),
                device_mode=run_config.get('device_mode', 'cuda'),
                debug=run_config.get('detailed_debug', False)
            )
            self.logger.info(f"✅ MinerUHandler v2 initialized (version: {self._mineru_handler.version})")
        else:
            # v1: 固定使用 MinerU 2.0
            config_path = os.environ.get('MINERU_TOOLS_CONFIG_JSON')
            self._mineru_handler = MinerUHandler(
                config_path=config_path,
                device_mode=run_config.get('device_mode', 'cuda'),
                debug=run_config.get('detailed_debug', False)
            )
            self.logger.info("✅ MinerUHandler v1 initialized")
        
        # 3. 初始化SpatialMapper
        self._spatial_mapper = SpatialMapper(logger=self.logger)
        self.logger.info("✅ SpatialMapper initialized")
        
        # 4-6. 初始化处理器（需要GeminiClient）
        if self._gemini_client:
            self._formula_processor = FormulaProcessor(
                gemini_client=self._gemini_client,
                logger=self.logger
            )
            
            self._table_processor = TableProcessor(
                gemini_client=self._gemini_client,
                logger=self.logger
            )
            
            self._image_processor = ImageProcessor(
                gemini_client=self._gemini_client,
                logger=self.logger
            )
            
            self.logger.info("✅ Formula/Table/Image processors initialized")
            
            # 并发处理器延迟初始化（需要 run_config 中的 vlm_provider）
            self._concurrent_processor = None
        
        self._initialized = True
        self.logger.info("✅ All PDFProcessor modules initialized")
    
    def process_document(self, pdf_path: Path, output_dir: Path, run_config: Dict) -> Dict:
        """
        处理单个PDF文档 - 完整Pipeline 1实现
        
        Pipeline 1: MinerU-Primary (Default)
        1. MinerU提取PDF → middle.json, content_list.json, base markdown
        2. SpatialMapper加载空间映射
        3. Enhancement Loop (Formula, Table, Image)
        4. DocumentBuilder构建最终文档
        
        Args:
            pdf_path: PDF文件路径
            output_dir: 输出目录
            run_config: 运行配置
            
        Returns:
            处理结果字典
        """
        import time
        start_time = time.time()
        
        # 初始化（如果尚未初始化）
        if not self._initialized:
            self.initialize(run_config)
        
        # 重置并发处理器（确保每个 PDF 独立处理）
        self._concurrent_processor = None
        
        self.logger.info(f"📄 Processing PDF: {pdf_path.name}")
        
        try:
            # ===== Step 1: MinerU处理 =====
            self.logger.info("🚀 Step 1: MinerU PDF extraction")
            pdf_output_dir = output_dir / pdf_path.stem
            pdf_output_dir.mkdir(parents=True, exist_ok=True)
            
            # 判断是否启用公式识别（基于processing_mode）
            mineru_mode = run_config.get('mineru_processing_mode', '🚀 快速模式 (禁用公式识别)')
            formula_enable = '完整模式' in mineru_mode
            
            # 语言检测：MinerU支持 'ch', 'en', 'ja', 'fr', 'ru', 'de', 'es', 'pt'
            # 默认使用'ch'（中文），不支持'auto'
            lang = run_config.get('lang', 'ch')
            if lang == 'auto':
                lang = 'ch'  # 默认中文
            
            # 启用调试模式生成layout.pdf和span.pdf等中间文件
            enable_debug = run_config.get('enable_debug', True)  # 默认启用，用于调试
            
            # 记录使用的 MinerU 版本
            if _USING_V2:
                mineru_version = getattr(self._mineru_handler, 'version', 'unknown')
                configured_backend = run_config.get('mineru_backend', 'auto')
                self.logger.info(f"🔬 Using MinerU {mineru_version} (backend: {configured_backend})")
            
            # 准备调用参数
            process_kwargs = {
                'pdf_path': pdf_path,
                'output_dir': pdf_output_dir,
                'formula_enable': formula_enable,
                'table_enable': run_config.get('table_processing', True),     
                'parse_method': run_config.get('parse_method', 'auto'),
                'enable_debug': enable_debug,
                'lang': lang,
                # 🎯 性能优化参数：用于智能控制 Pipeline 模块
                'vlm_provider': run_config.get('vlm_provider', 'gemini'),
                'formula_processing': run_config.get('formula_processing', False),
                'table_processing': run_config.get('table_processing', False)
            }
            
            # 如果使用 v2，添加 backend 参数
            if _USING_V2:
                process_kwargs['backend'] = run_config.get('mineru_backend', 'auto')
            
            mineru_result = self._mineru_handler.process_pdf(**process_kwargs)
            
            if not mineru_result.success:
                raise Exception(f"MinerU处理失败: {mineru_result.error_message}")
            
            self.logger.info(f"✅ MinerU extraction completed")
            self.logger.info(f"   - middle.json: {mineru_result.middle_json_path}")
            self.logger.info(f"   - markdown: {mineru_result.markdown_path}")
            self.logger.info(f"   - images: {mineru_result.images_dir}")
            
            # ===== Step 2: 加载空间映射 =====
            self.logger.info("🗺️ Step 2: Loading spatial mapping")
            if mineru_result.middle_json_path and mineru_result.middle_json_path.exists():
                self._spatial_mapper.load_from_file(mineru_result.middle_json_path)
                self.logger.info(f"✅ Spatial mapper loaded: {self._spatial_mapper.get_page_count()} pages")
            else:
                self.logger.warning("⚠️ No middle.json found, skipping spatial mapping")
            
            # ===== Step 3: 读取MinerU的基础markdown =====
            base_content = ""
            if mineru_result.markdown_path and mineru_result.markdown_path.exists():
                with open(mineru_result.markdown_path, 'r', encoding='utf-8') as f:
                    base_content = f.read()
                self.logger.info(f"📄 Base content loaded: {len(base_content)} chars")
            
                # ===== Step 4: 从content_list.json提取并处理MinerU切割的图片 =====
                self.logger.info("🔍 Step 4: Extracting images from content_list.json")
                
                # 导入EnhancementExtractor和prompts（使用绝对导入）
                try:
                    from src.processors.enhancement_extractor import EnhancementExtractor
                    from src.config.prompts import FORMULA_ANALYSIS_PROMPT, TABLE_ANALYSIS_PROMPT, IMAGE_CLASSIFICATION_PROMPT
                except ImportError:
                    # 尝试相对导入
                    from .enhancement_extractor import EnhancementExtractor
                    import sys
                    sys.path.insert(0, str(Path(__file__).parent.parent))
                    from config.prompts import FORMULA_ANALYSIS_PROMPT, TABLE_ANALYSIS_PROMPT, IMAGE_CLASSIFICATION_PROMPT
                
                # 提取需要处理的图片（从content_list.json）
                extractor = EnhancementExtractor(self.logger)
                image_elements = extractor.extract_from_content_list(
                    mineru_result.content_list_path,
                    mineru_result.images_dir
                )
            
            # 存储VLM处理结果
            gemini_enhancements = {}
            
            # 检查 VLM 提供商
            vlm_provider = run_config.get('vlm_provider', 'gemini')
            
            # 根据 VLM 提供商决定是否做增强
            if vlm_provider == 'none':
                self.logger.info("⏭️  跳过 VLM 增强")
            elif vlm_provider in ['gemini', 'mineru', 'openai']:
                self.logger.info(f"🤖 使用 {vlm_provider.upper()} VLM 进行增强")
                
                # 初始化并发处理器（使用 VLMDispatcher）
                if self._concurrent_processor is None:
                    from .vlm_dispatcher import VLMDispatcher
                    from .concurrent_image_processor import ConcurrentImageProcessor
                    
                    # 创建 VLMDispatcher
                    dispatcher_config = {
                        'api_key': run_config.get('api_key'),
                        'model': run_config.get('model', 'gemini-2.5-flash'),
                        'base_url': run_config.get('base_url')
                    }
                    
                    if vlm_provider == 'mineru':
                        # MinerU VLM 需要 VLM backend（不是 pipeline）
                        # 混合模式下，Pipeline 负责布局，VLM 负责增强
                        # 正确的 backend 名称：transformers / vllm-engine / http-client
                        import platform
                        vlm_backend = 'transformers' if platform.system() == 'Windows' else 'vllm-engine'
                        
                        dispatcher_config.update({
                            'backend': vlm_backend,  # 使用 VLM backend
                            'batch_size': run_config.get('batch_size', 2)
                        })
                        self.logger.info(f"🤖 MinerU VLM 配置: backend={vlm_backend}, batch_size={run_config.get('batch_size', 2)}")
                    
                    elif vlm_provider == 'openai':
                        # OpenAI VLM 配置（支持官方 API 和本地模型）
                        openai_config = {
                            'model': run_config.get('openai_model', 'gpt-4o-mini'),
                            'base_url': run_config.get('openai_base_url'),
                            'api_key': run_config.get('openai_api_key') or run_config.get('api_key')
                        }
                        dispatcher_config.update(openai_config)
                        
                        if openai_config['base_url']:
                            self.logger.info(f"🌐 OpenAI VLM 配置: {openai_config['model']} @ {openai_config['base_url']}")
                        else:
                            self.logger.info(f"🌐 OpenAI VLM 配置: {openai_config['model']} (官方 API)")
                    
                    vlm_dispatcher = VLMDispatcher(
                        vlm_provider=vlm_provider,
                        logger=self.logger,
                        **dispatcher_config
                    )
                    
                    # 创建并发处理器
                    self._concurrent_processor = ConcurrentImageProcessor(
                        image_processor=vlm_dispatcher,
                        logger=self.logger,
                        max_workers=run_config.get('image_workers', 20)
                    )
                    self.logger.info(f"✅ 并发处理器初始化完成 (VLM: {vlm_provider}, workers: {run_config.get('image_workers', 20)})")
            
            # 定义 VLM 名称映射（在所有 VLM 处理之前）
            vlm_name = {"gemini": "Gemini", "mineru": "MinerU", "openai": "OpenAI", "none": "无"}[vlm_provider]
            
            # 4.1 处理公式图片（并发处理）- 所有 VLM
            if vlm_provider != 'none' and run_config.get('formula_processing', True) and image_elements.get('formulas'):
                formulas = image_elements['formulas']
                self.logger.info(f"🧮 Step 4.1: Processing {len(formulas)} formula images with {vlm_name} VLM (CONCURRENT)")
                
                # 使用并发处理器
                formula_results = self._concurrent_processor.process_images_concurrently(
                    formulas,
                    mineru_result.images_dir,
                    run_config,
                    FORMULA_ANALYSIS_PROMPT,
                    element_type="formula"
                )
                
                # 包装为LaTeX格式并合并到gemini_enhancements
                for img_path, content in formula_results.items():
                    gemini_enhancements[img_path] = f"$${content}$$"
                
                self.logger.info(f"✅ Formula processing: {len(formula_results)}/{len(formulas)} succeeded")
            
            # 4.2 处理表格图片（并发处理）- 所有 VLM
            if vlm_provider != 'none' and run_config.get('table_processing', True) and image_elements.get('tables'):
                tables = image_elements['tables']
                self.logger.info(f"📊 Step 4.2: Processing {len(tables)} table images with {vlm_name} VLM (CONCURRENT)")
                
                # 使用并发处理器
                table_results = self._concurrent_processor.process_images_concurrently(
                    tables,
                    mineru_result.images_dir,
                    run_config,
                    TABLE_ANALYSIS_PROMPT,
                    element_type="table"
                )
                
                # 合并到gemini_enhancements
                gemini_enhancements.update(table_results)
                
                self.logger.info(f"✅ Table processing: {len(table_results)}/{len(tables)} succeeded")
            
            # 4.3 处理普通图片（并发处理）- 所有 VLM
            if vlm_provider != 'none' and run_config.get('image_descriptions', True) and image_elements.get('images'):
                images = image_elements['images']
                self.logger.info(f"🖼️ Step 4.3: Processing {len(images)} regular images with {vlm_name} VLM (CONCURRENT)")
                
                # 使用并发处理器
                image_results = self._concurrent_processor.process_images_concurrently(
                    images,
                    mineru_result.images_dir,
                    run_config,
                    IMAGE_CLASSIFICATION_PROMPT,
                    element_type="image"
                )
                
                # 合并到gemini_enhancements
                gemini_enhancements.update(image_results)
                
                self.logger.info(f"✅ Image processing: {len(image_results)}/{len(images)} succeeded")
            
            # 4.4 整合VLM增强内容到Markdown
            self.logger.info(f"🔗 Step 4.4: Integrating {vlm_name} enhancements into Markdown")
            
            # DEBUG: 显示gemini_enhancements的键
            if gemini_enhancements:
                self.logger.info(f"📊 Enhancement keys: {list(gemini_enhancements.keys())[:5]}...")
                self.logger.info(f"📊 Total enhancements: {len(gemini_enhancements)}")
            else:
                if vlm_provider == 'gemini':
                    self.logger.warning("⚠️ No Gemini enhancements available!")
                else:
                    self.logger.info(f"ℹ️  使用 {vlm_name} 原始结果（无额外增强）")
            
            # 传递content_list用于表格HTML替换
            enhanced_content = self._integrate_enhancements(
                base_content, 
                gemini_enhancements, 
                image_elements,
                mineru_result.content_list_path if mineru_result.content_list_path else None,
                run_config
            )
            self.logger.info(f"✅ Enhancement integration completed: {len(base_content)} → {len(enhanced_content)} chars")
            
            # ===== Step 5: 构建最终文档 =====
            self.logger.info("📖 Step 5: Building final document")
            final_content = enhanced_content
            
            # 5.1 添加页码（如果启用）
            if run_config.get('include_page_numbers', True):
                page_style = run_config.get('page_number_style', '# 第 {page} 页')
                # TODO: 实现智能页码添加
                self.logger.info("✅ Page numbers added")
            
            # ===== Step 6: 保存最终文档 =====
            output_file = pdf_output_dir / f"{pdf_path.stem}.md"
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(final_content)
            self.logger.info(f"✅ Saved final document: {output_file.name}")
            
            # ===== Step 7: 复制图像到主目录 =====
            # MinerU保存图像到auto/images/，但markdown引用images/
            # 所以需要复制到主目录
            main_images_dir = pdf_output_dir / "images"
            auto_images_dir = mineru_result.images_dir  # auto/images
            
            if auto_images_dir and auto_images_dir.exists():
                main_images_dir.mkdir(parents=True, exist_ok=True)
                import shutil
                
                copied_images = 0
                for image_file in auto_images_dir.glob("*"):
                    if image_file.is_file() and image_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                        dest_path = main_images_dir / image_file.name
                        if not dest_path.exists():
                            shutil.copy2(image_file, dest_path)
                            copied_images += 1
                
                if copied_images > 0:
                    self.logger.info(f"📸 Copied {copied_images} images to main images/ directory")
            
            # ===== Step 8: 同步到外部HTTP服务器（如果启用）=====
            ext_http_config = run_config.get('ext_http_config', {})
            if ext_http_config.get("use_external_http_server") and ext_http_config.get("server_directory"):
                try:
                    import shutil
                    from pathlib import Path
                    server_root = Path(ext_http_config["server_directory"])
                    
                    if server_root.is_dir():
                        source_images_dir = pdf_output_dir / "images"
                        if source_images_dir.is_dir():
                            target_images_dir = server_root / pdf_output_dir.name / "images"
                            target_images_dir.mkdir(parents=True, exist_ok=True)
                            
                            synced = 0
                            for img_file in source_images_dir.glob("*"):
                                if img_file.is_file():
                                    dest_path = target_images_dir / img_file.name
                                    if not dest_path.exists() or dest_path.stat().st_size != img_file.stat().st_size:
                                        shutil.copy2(img_file, dest_path)
                                        synced += 1
                            
                            if synced > 0:
                                self.logger.info(f"🌐 Synced {synced} images to HTTP server: {target_images_dir}")
                except Exception as e:
                    self.logger.warning(f"⚠️ Failed to sync to HTTP server: {e}")
            
            processing_time = time.time() - start_time
            
            # ===== Step 9: 创建ZIP压缩包 =====
            zip_file = None
            if run_config.get('create_zip', True):  # 默认创建ZIP
                self.logger.info("📦 Step 9: Creating ZIP archive")
                zip_file = self._create_zip_package(
                    pdf_output_dir,
                    pdf_path,
                    output_file,
                    main_images_dir,
                    mineru_result
                )
                if zip_file:
                    self.logger.info(f"✅ ZIP created: {zip_file.name}")
            
            self.logger.info(f"✅ Processing completed: {pdf_path.name}")
            self.logger.info(f"   ⏱️ Total time: {processing_time:.2f}s")
            self.logger.info(f"   📄 Output: {output_file}")
            if zip_file:
                self.logger.info(f"   📦 ZIP: {zip_file}")
            
            output_files = [str(output_file)]
            if zip_file:
                output_files.append(str(zip_file))
            
            return {
                'success': True,
                'output_file': str(output_file),
                'output_files': output_files,  # Gradio compatibility
                'zip_file': str(zip_file) if zip_file else None,
                'processing_time': processing_time,
                'pipeline': 'MinerU-Primary (Pipeline 1)',
                'stats': {
                    'pages': self._spatial_mapper.get_page_count() if self._spatial_mapper else 0,
                    'images': len(list(main_images_dir.glob("*"))) if main_images_dir.exists() else 0
                }
            }
            
        except Exception as e:
            self.logger.error(f"❌ Error processing {pdf_path.name}: {e}", exc_info=True)
            return {
                'success': False,
                'error': str(e)
            }
    
    def _create_zip_package(
        self,
        pdf_output_dir: Path,
        pdf_path: Path,
        output_md: Path,
        images_dir: Path,
        mineru_result
    ) -> Optional[Path]:
        """
        创建ZIP压缩包，包含所有输出文件
        
        Args:
            pdf_output_dir: PDF输出目录
            pdf_path: 原始PDF路径
            output_md: 最终Markdown文件
            images_dir: 图片目录
            mineru_result: MinerU处理结果
            
        Returns:
            Path: ZIP文件路径，失败返回None
        """
        try:
            import zipfile
            import time
            
            # ZIP文件名
            zip_filename = f"{pdf_path.stem}_{int(time.time())}.zip"
            zip_path = pdf_output_dir / zip_filename
            
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                # 1. 添加最终Markdown
                if output_md.exists():
                    zipf.write(output_md, output_md.name)
                    self.logger.debug(f"  📄 Added: {output_md.name}")
                
                # 2. 添加所有图片
                if images_dir and images_dir.exists():
                    for img_file in images_dir.glob("*"):
                        if img_file.is_file():
                            arcname = f"images/{img_file.name}"
                            zipf.write(img_file, arcname)
                    img_count = len(list(images_dir.glob("*")))
                    self.logger.debug(f"  📸 Added: {img_count} images")
                
                # 3. 添加middle.json
                if mineru_result.middle_json_path and mineru_result.middle_json_path.exists():
                    zipf.write(mineru_result.middle_json_path, mineru_result.middle_json_path.name)
                    self.logger.debug(f"  📊 Added: {mineru_result.middle_json_path.name}")
                
                # 4. 添加content_list.json
                if mineru_result.content_list_path and mineru_result.content_list_path.exists():
                    zipf.write(mineru_result.content_list_path, mineru_result.content_list_path.name)
                    self.logger.debug(f"  📋 Added: {mineru_result.content_list_path.name}")
                
                # 5. 添加MinerU原始Markdown
                if mineru_result.markdown_path and mineru_result.markdown_path.exists():
                    arcname = f"mineru_original_{mineru_result.markdown_path.name}"
                    zipf.write(mineru_result.markdown_path, arcname)
                    self.logger.debug(f"  📝 Added: {arcname}")
                
                # 6. 添加原始PDF（可选）
                if pdf_path.exists() and pdf_path.stat().st_size < 50 * 1024 * 1024:  # 小于50MB
                    zipf.write(pdf_path, pdf_path.name)
                    self.logger.debug(f"  📕 Added: {pdf_path.name}")
            
            file_size = zip_path.stat().st_size / 1024 / 1024  # MB
            self.logger.info(f"📦 ZIP package created: {zip_path.name} ({file_size:.2f} MB)")
            
            return zip_path
            
        except Exception as e:
            self.logger.error(f"❌ Failed to create ZIP: {e}")
            return None
    
    def _integrate_enhancements(
        self, 
        base_content: str, 
        gemini_enhancements: Dict, 
        image_elements: Dict,
        content_list_path: Path = None,
        run_config: Dict = None
    ) -> str:
        """
        将Gemini增强内容整合到Markdown中
        
        ⚠️ 正确方法：直接从content_list.json重新构建markdown，而不是修改base_content！
        
        Args:
            base_content: MinerU生成的基础Markdown（仅用于fallback）
            gemini_enhancements: Gemini识别结果 {image_filename: content}
            image_elements: 图片元素分类（已弃用，直接用content_list）
            content_list_path: content_list.json路径（必需！）
            run_config: 运行配置（包含show_formula_images等设置）
            
        Returns:
            str: 整合后的Markdown
        """
        if not content_list_path or not content_list_path.exists():
            self.logger.warning("⚠️ No content_list.json, falling back to base content")
            return base_content
        
        try:
            # 加载content_list
            import json
            with open(content_list_path, 'r', encoding='utf-8') as f:
                content_list_data = json.load(f)
            
            self.logger.info(f"📖 Rebuilding markdown from {len(content_list_data)} content_list elements")
            
            # 获取配置
            run_config = run_config or {}
            show_formula_images = run_config.get('show_formula_images', False)
            show_table_images = run_config.get('show_table_images', False)
            include_page_numbers = run_config.get('include_page_numbers', True)
            page_number_style = run_config.get('page_number_style', '# 第 {page} 页')
            
            # 用于构建最终内容
            content_parts = []
            processed_elements = 0
            successful_elements = 0
            integrated_images = 0
            integrated_tables = 0
            integrated_formulas = 0
            formula_fallback_count = 0
            
            # 跟踪当前页码（用于插入分页标记）
            current_page = -1
            
            # 遍历content_list构建markdown（正确方法！）
            for item in content_list_data:
                try:
                    element_type = item.get('type', 'unknown')
                    page_idx = item.get('page_idx', 0)
                    processed_elements += 1
                    
                    # 插入页码标记（如果启用且页码变化）
                    if include_page_numbers and page_idx != current_page:
                        if current_page != -1:  # 不在第一页前插入
                            content_parts.append("")  # 空行分隔
                        page_marker = page_number_style.format(page=page_idx + 1)
                        content_parts.append(page_marker)
                        content_parts.append("")
                        current_page = page_idx
                        self.logger.debug(f"📄 Inserted page marker: Page {page_idx + 1}")
                    
                    if element_type == 'text':
                        # 文本直接添加
                        text_content = item.get('text', '').strip()
                        if text_content:
                            content_parts.append(text_content)
                            content_parts.append("")
                            successful_elements += 1
                    
                    elif element_type == 'image':
                        # 图片：始终显示图片引用 + 原标题 + VLM描述（如果有）
                        img_path = item.get('img_path', '')
                        if img_path:
                            # 提取纯文件名（content_list中可能是 images/xxx.jpg）
                            img_filename = Path(img_path).name if '/' in img_path else img_path
                            
                            # 获取原始标题（如 "图1检验外观质量示意图"）
                            img_caption = item.get('img_caption', [])
                            original_title = img_caption[0] if img_caption else ''
                            
                            # 查找VLM增强描述（注意：即使键存在，值也可能为空）
                            enhanced_description = gemini_enhancements.get(img_filename, '').strip()
                            
                            # ===== 始终输出图片引用 =====
                            content_parts.append(f"![](images/{img_filename})")
                            content_parts.append("")
                            
                            # 保留原标题
                            if original_title:
                                content_parts.append(original_title)
                                content_parts.append("")
                            
                            # 如果有VLM描述，添加
                            if enhanced_description:
                                content_parts.append(enhanced_description)
                                content_parts.append("")
                                integrated_images += 1
                                self.logger.debug(f"✅ Image with VLM description: {img_filename}")
                            else:
                                # VLM失败时，fallback到只显示图片（已经添加了）
                                self.logger.debug(f"⚠️ Image without VLM description (showing image only): {img_filename}")
                            
                            successful_elements += 1
                        else:
                            self.logger.warning(f"⚠️ Image element missing img_path: {item}")
                    
                    elif element_type == 'table':
                        # 表格：优先使用Gemini的Markdown表格
                        img_path = item.get('img_path', '')
                        table_body = item.get('table_body', '')  # MinerU的HTML表格（fallback）
                        
                        gemini_table = None
                        img_filename = None
                        if img_path:
                            img_filename = Path(img_path).name if '/' in img_path else img_path
                            gemini_table = gemini_enhancements.get(img_filename, '')
                        
                        if gemini_table and gemini_table.strip():
                            # 使用Gemini的Markdown表格
                            content_parts.append(gemini_table)
                            content_parts.append("")
                            
                            # 如果启用，显示表格图像
                            if show_table_images and img_filename:
                                content_parts.append(f"![Table](images/{img_filename})")
                                content_parts.append("")
                                self.logger.debug(f"✅ Table with Gemini Markdown + Image: {img_filename}")
                            else:
                                self.logger.debug(f"✅ Table with Gemini Markdown: {img_filename if img_filename else 'unknown'}")
                            
                            integrated_tables += 1
                        elif table_body:
                            # Fallback：使用MinerU的原始表格
                            content_parts.append(table_body)
                            content_parts.append("")
                            self.logger.debug("⏭️ Table using MinerU original (no Gemini)")
                        else:
                            # 最后fallback：使用text字段
                            text_content = item.get('text', '').strip()
                            if text_content:
                                content_parts.append(text_content)
                                content_parts.append("")
                        
                        successful_elements += 1
                    
                    elif element_type in ['equation', 'inline_equation', 'interline_equation']:
                        # 公式：优先使用Gemini的LaTeX，失败则显示图片
                        img_path = item.get('img_path', '')
                        equation_text = item.get('text', '').strip()  # MinerU的LaTeX（如果有）
                        
                        gemini_formula = None
                        img_filename = None
                        if img_path:
                            img_filename = Path(img_path).name if '/' in img_path else img_path
                            gemini_formula = gemini_enhancements.get(img_filename, '')
                        
                        if gemini_formula and gemini_formula.strip():
                            # 清理错误的$$$$格式 -> $$
                            import re
                            cleaned_formula = re.sub(r'\$\$\$\$', '$$', gemini_formula)
                            
                            # 使用Gemini的LaTeX
                            content_parts.append(cleaned_formula)
                            content_parts.append("")
                            
                            # 如果启用，显示公式图像
                            if show_formula_images and img_filename:
                                content_parts.append(f"![Formula](images/{img_filename})")
                                content_parts.append("")
                                self.logger.debug(f"✅ Formula with Gemini LaTeX + Image: {img_filename}")
                            else:
                                self.logger.debug(f"✅ Formula with Gemini LaTeX: {img_filename if img_filename else 'unknown'}")
                            
                            integrated_formulas += 1
                        elif equation_text:
                            # Fallback 1：使用MinerU的LaTeX
                            content_parts.append(equation_text)
                            content_parts.append("")
                            formula_fallback_count += 1
                            self.logger.debug("⏭️ Formula using MinerU LaTeX (no Gemini)")
                        elif img_path:
                            # Fallback 2：显示公式图片
                            img_filename = Path(img_path).name if '/' in img_path else img_path
                            content_parts.append(f"![Formula](images/{img_filename})")
                            content_parts.append("")
                            formula_fallback_count += 1
                            self.logger.warning(f"⚠️ Formula using image fallback (both Gemini and MinerU failed): {img_filename}")
                        
                        successful_elements += 1
                    
                    else:
                        # 其他类型：使用text
                        text_content = item.get('text', '').strip()
                        if text_content:
                            content_parts.append(text_content)
                            content_parts.append("")
                            successful_elements += 1
                
                except Exception as e:
                    self.logger.warning(f"⚠️ Error processing element {processed_elements}: {e}")
                    continue
            
            # 构建最终内容
            final_content = '\n'.join(content_parts)
            
            # 统计
            self.logger.info(f"🔗 Integration summary:")
            self.logger.info(f"   - Total elements: {processed_elements}")
            self.logger.info(f"   - Successful: {successful_elements}")
            self.logger.info(f"   - Formulas with Gemini LaTeX: {integrated_formulas}")
            if formula_fallback_count > 0:
                self.logger.warning(f"   - Formulas using fallback: {formula_fallback_count} (image or MinerU LaTeX)")
            self.logger.info(f"   - Images with descriptions: {integrated_images}")
            self.logger.info(f"   - Tables with Gemini Markdown: {integrated_tables}")
            self.logger.info(f"   - Final size: {len(final_content)} chars")
            
            return final_content
            
        except Exception as e:
            self.logger.error(f"❌ Failed to rebuild from content_list: {e}", exc_info=True)
            self.logger.warning("⚠️ Falling back to base content")
            return base_content
    
    def launch_ui(self, host: str = "0.0.0.0", port: int = 8091, share: bool = False):
        """
        启动Gradio WebUI界面
        
        Args:
            host: 监听地址
            port: 监听端口
            share: 是否创建公共链接
        """
        self.logger.info("🌐 Launching Gradio WebUI...")
        
        # 导入Gradio（延迟导入以避免CLI模式不必要的依赖）
        try:
            import gradio as gr
        except ImportError:
            self.logger.error("❌ Gradio not installed. Install with: pip install gradio")
            return
        
        # 导入WebUI模块（使用绝对导入）
        try:
            from webui.gradio_ui_complete import GradioUI
        except ImportError:
            # 尝试添加src路径
            import sys
            from pathlib import Path as P
            src_dir = P(__file__).parent.parent
            if str(src_dir) not in sys.path:
                sys.path.insert(0, str(src_dir))
            from webui.gradio_ui_complete import GradioUI
        
        # 创建BatchProcessor（WebUI使用批处理）
        self._batch_processor = BatchProcessor(pdf_processor=self, logger=self.logger)
        
        # 创建GradioUI
        ui = GradioUI(batch_processor=self._batch_processor, logger=self.logger)
        
        # 启动UI
        app = ui.create_interface()
        
        self.logger.info(f"🚀 Gradio UI launching on http://{host}:{port}")
        
        app.launch(
            server_name=host,
            server_port=port,
            share=share,
            inbrowser=False
        )


def create_pdf_processor(logger: Optional[logging.Logger] = None) -> PDFProcessor:
    """工厂函数：创建PDFProcessor实例"""
    return PDFProcessor(logger)
