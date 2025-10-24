"""
VLMiner V1 移植之前Geminer的Gradio UI

"""

import gradio as gr
import logging
from typing import Optional
from pathlib import Path

# VLMiner v2 核心模块
try:
    from src.processors.pdf_processor_v2 import PDFProcessorV2, ProcessConfig, ProcessResult
    VLMINER_V2_AVAILABLE = True
except ImportError:
    VLMINER_V2_AVAILABLE = False

# 原版模块（向后兼容）
try:
    from ..config.settings import CONFIG
    from ..config.prompts import TEXT_REVISION_PROMPT_DEFAULT
    from ..processors.batch_processor import BatchProcessor
except ImportError:
    import sys
    from pathlib import Path as P
    sys.path.insert(0, str(P(__file__).parent.parent))
    from config.settings import CONFIG
    from config.prompts import TEXT_REVISION_PROMPT_DEFAULT
    from processors.batch_processor import BatchProcessor


class GradioUI:
    """完整的Gradio Web界面"""
    
    def __init__(self, batch_processor: BatchProcessor, logger: Optional[logging.Logger] = None):
        """
        初始化Gradio UI
        
        Args:
            batch_processor: 批处理器实例
            logger: 日志记录器
        """
        self.batch_processor = batch_processor
        self.logger = logger or logging.getLogger(__name__)
        
        # UI组件引用
        self.progress_bar_slider = None
        self.status_markdown = None
        self.output_files_display = None
        self.console_output_textbox = None
        
        # VLMiner v2 处理器（如果可用）
        self.vlminer_processor = None
        if VLMINER_V2_AVAILABLE:
            try:
                self.vlminer_processor = PDFProcessorV2()
                self.logger.info("✅ VLMiner v2 处理器初始化成功")
            except Exception as e:
                self.logger.warning(f"⚠️  VLMiner v2 初始化失败: {e}")
        
        self.logger.info("GradioUI initialized")
    
    def create_interface(self) -> gr.Blocks:
        """创建完整的Gradio界面"""
        self.logger.info("Creating Gradio interface...")
        
        # CSS样式
        custom_css = self._get_custom_css()
        
        with gr.Blocks(title="三鑫科技OCR - AI文档处理系统", theme=gr.themes.Soft(), css=custom_css) as ui:
            # 页面头部
            gr.HTML("""
            <div class="main-header">
                <div class="logo">🚀</div>
                <h1 class="main-title">三鑫科技OCR</h1>
                <p class="main-subtitle">基于MinerU + Gemini的智能PDF处理系统 (模块化版本)</p>
            </div>
            """)
            
            with gr.Row():
                # === 左侧：配置面板 ===
                with gr.Column(scale=1):
                    # VLM 引擎选择（新增）
                    with gr.Group():
                        gr.Markdown("### 🤖 VLM 引擎选择")
                        
                        vlm_provider_radio = gr.Radio(
                            label="VLM 提供商",
                            choices=[
                                ("🆓 MinerU VLM (免费本地)", "mineru"),
                                ("💎 Gemini VLM (付费云端)", "gemini"),
                                ("🌐 OpenAI VLM (GPT-4O/本地模型)", "openai"),
                                ("⏭️  不使用 VLM 增强", "none")
                            ],
                            value="mineru" if VLMINER_V2_AVAILABLE else "gemini",
                            info="MinerU: 免费本地 | Gemini: 付费云端 | OpenAI: 支持 GPT-4O/Ollama/vLLM"
                        )
                        
                        mineru_backend_dropdown = gr.Dropdown(
                            label="MinerU 处理模式",
                            choices=[
                                ("🚀 混合模式 (推荐: Pipeline布局+VLM增强)", "hybrid"),
                                ("⚡ Pipeline Only (最快，无VLM)", "pipeline"),
                                ("🤖 Pure VLM (慢，整页VLM推理)", "pure-vlm")
                            ],
                            value="hybrid",
                            info="混合=快速布局+精准VLM | Pipeline=纯OCR | Pure VLM=全VLM(慢)",
                            visible=True
                        )
                        
                        # 成本预估显示
                        cost_estimate_markdown = gr.Markdown(
                            "**预估成本**: 计算中...",
                            visible=True
                        )
                    
                    # API配置（Gemini / OpenAI VLM）
                    with gr.Group(visible=False) as gemini_api_group:
                        gr.Markdown("### 🔧 Gemini API 配置")
                        gr.Markdown("**⚠️ 当前选择 Gemini VLM，需要提供 API Key**")
                        
                        api_key_input = gr.Textbox(
                            label="🔑 Gemini API Key",
                            type="password",
                            placeholder="输入你的Gemini API密钥",
                            value="",
                            interactive=True
                        )
                    
                    # OpenAI VLM 配置
                    with gr.Group(visible=False) as openai_api_group:
                        gr.Markdown("### 🌐 OpenAI VLM 配置")
                        gr.Markdown("支持 OpenAI 官方 API 或兼容 OpenAI 格式的本地模型（Ollama/vLLM/LM Studio）")
                        
                        openai_api_key_input = gr.Textbox(
                            label="🔑 OpenAI API Key",
                            type="password",
                            placeholder="OpenAI API密钥（本地模型可留空）",
                            value="",
                            interactive=True,
                            info="使用 OpenAI 官方 API 时必填，本地模型可留空"
                        )
                        
                        openai_base_url_input = gr.Textbox(
                            label="🌐 Base URL",
                            placeholder="例如: http://localhost:11434/v1 (Ollama) 或留空使用 OpenAI 官方",
                            value="",
                            interactive=True,
                            info="OpenAI 官方留空，本地模型填入服务地址"
                        )
                        
                        openai_model_input = gr.Textbox(
                            label="🤖 模型名称",
                            placeholder="例如: gpt-4o-mini / llava / llava-llama3 / minicpm-v",
                            value="gpt-4o-mini",
                            interactive=True,
                            info="OpenAI: gpt-4o/gpt-4o-mini | Ollama: llava/llava-llama3/minicpm-v"
                        )
                    
                    # 高级配置
                    with gr.Accordion("⚙️ 高级处理配置", open=False):
                        with gr.Row():
                            with gr.Column(scale=1):
                                cfg_model_name = gr.Dropdown(
                                    label="🤖 Gemini模型",
                                    choices=[
                                        "gemini-2.5-flash",
                                        "gemini-2.5-pro",
                                        "gemini-1.5-flash",
                                        "gemini-1.5-flash-8b",
                                        "gemini-1.5-pro",
                                        "gemini-1.0-pro",
                                        "gemini-pro",
                                    ],
                                    value=CONFIG.get("model", "gemini-2.5-flash"),
                                    info="选择Gemini模型版本"
                                )
                            with gr.Column(scale=1):
                                gemini_ocr_workers_input = gr.Slider(
                                    minimum=1,
                                    maximum=20,
                                    step=1,
                                    value=20,
                                    label="🚀 Gemini OCR 并行处理数量",
                                    info="同时处理的页面数量（1-20）"
                                )
                        
                        cfg_max_tokens = gr.Number(label="最大输出令牌数", value=CONFIG.get("max_tokens", 60000), precision=0)
                        cfg_temperature = gr.Slider(label="生成温度", minimum=0, maximum=1, step=0.1, value=CONFIG.get("temperature", 0.0))
                        cfg_max_workers = gr.Number(label="最大并行页面数", value=CONFIG.get("max_workers", 20), precision=0)
                        cfg_max_retries = gr.Number(label="API调用最大重试次数", value=CONFIG.get("max_retries", 3), precision=0)
                        cfg_retry_delay = gr.Number(label="API重试延迟（秒）", value=CONFIG.get("retry_delay", 1), precision=0)
                        cfg_timeout = gr.Number(label="API调用超时（秒）", value=CONFIG.get("timeout", 120), precision=0)
                        cfg_run_config_overrides = gr.TextArea(
                            label="运行配置覆盖（JSON格式）",
                            info="例如：{\"lang_hint\": \"en\"}",
                            value="",
                            lines=3
                        )
                    
                    # 性能优化设置
                    with gr.Accordion("⚡ 性能优化设置", open=False):
                        mineru_processing_mode = gr.Radio(
                            choices=["🚀 快速模式 (禁用公式识别)", "🔬 完整模式 (启用公式识别)"],
                            value="🚀 快速模式 (禁用公式识别)",
                            label="⚡ MinerU处理模式",
                            info="快速模式跳过公式识别，适合无公式文档"
                        )
                        
                        parallel_pdf_processing_checkbox = gr.Checkbox(
                            label="🚀 并行PDF处理",
                            value=False,
                            info="同时处理多个PDF文件（实验功能）"
                        )
                        max_parallel_pdfs_slider = gr.Slider(
                            minimum=1,
                            maximum=5,
                            step=1,
                            value=2,
                            label="最大并行PDF数量",
                            info="同时处理的PDF文件数量（1-5）"
                        )
                        
                        # VLM 并发数配置
                        vlm_workers_slider = gr.Slider(
                            minimum=1,
                            maximum=50,
                            step=1,
                            value=20,
                            label="🔄 VLM并发Worker数量",
                            info="同时处理图片/公式/表格的并发数（1-50），根据显存/API限制调整"
                        )
                    
                    # 调试设置
                    with gr.Accordion("🔍 调试与日志设置", open=False):
                        detailed_debug_checkbox = gr.Checkbox(
                            label="🔍 详细调试输出",
                            value=True,
                            info="启用详细的控制台调试信息"
                        )
                        enable_debug_outputs_checkbox = gr.Checkbox(
                            label="📋 启用完整调试输出",
                            value=True,
                            info="生成布局PDF、中间JSON等调试文件"
                        )
                        show_terminal_logs_checkbox = gr.Checkbox(
                            label="📟 显示详细Terminal日志",
                            value=False,
                            info="显示完整的后台处理日志（包括MinerU/VLM详细输出）"
                        )
                    
                    # 提示词配置
                    with gr.Accordion("📝 提示词配置（请谨慎修改）", open=False):
                        cfg_text_revision_prompt = gr.TextArea(
                            label="文本修订提示词",
                            value=TEXT_REVISION_PROMPT_DEFAULT,
                            lines=7
                        )
                    
                    # Gemini增强设置
                    with gr.Accordion("🤖 Gemini增强设置", open=True):
                        with gr.Row():
                            with gr.Column():
                                gemini_image_descriptions_checkbox = gr.Checkbox(
                                    label="🖼️ 图像描述生成",
                                    value=True,
                                    info="使用Gemini为图像生成详细描述"
                                )
                                intelligent_image_processing_checkbox = gr.Checkbox(
                                    label="🎯 智能图像分类处理",
                                    value=True,
                                    info="自动识别图像类型并应用相应处理"
                                )
                                gemini_formula_processing_checkbox = gr.Checkbox(
                                    label="🧮 公式处理",
                                    value=True,
                                    info="使用Gemini将公式转换为LaTeX"
                                )
                            with gr.Column():
                                gemini_table_processing_checkbox = gr.Checkbox(
                                    label="📊 表格处理",
                                    value=True,
                                    info="使用Gemini优化表格结构"
                                )
                                show_formula_images_checkbox = gr.Checkbox(
                                    label="🧮 显示公式图像",
                                    value=False,
                                    info="在输出中显示公式图像"
                                )
                                show_table_images_checkbox = gr.Checkbox(
                                    label="📊 显示表格图像",
                                    value=False,
                                    info="在输出中显示表格图像"
                                )
                                include_page_numbers_checkbox = gr.Checkbox(
                                    label="📄 包含页码",
                                    value=True,
                                    info="在Markdown输出中添加页码"
                                )
                                page_number_style_dropdown = gr.Dropdown(
                                    choices=[
                                        "# 第 {page} 页",
                                        "## Page {page}",
                                        "--- Page {page} ---",
                                        "[Page {page}]",
                                        "**第 {page} 页**"
                                    ],
                                    value="# 第 {page} 页",
                                    label="📝 页码样式"
                                )
                                use_gemini_text_ocr_checkbox = gr.Checkbox(
                                    label="🔤 Gemini全页面OCR处理",
                                    value=False,
                                    info="使用Gemini进行完整文本OCR提取"
                                )
                    
                    # 输出设置
                    with gr.Accordion("📤 输出与图像链接", open=True):
                        output_folder_textbox = gr.Textbox(
                            label="输出目录",
                            value="output_pdfs",
                            info="保存处理结果的目录"
                        )
                        create_zip_checkbox = gr.Checkbox(
                            label="为每个PDF创建ZIP压缩包",
                            value=True
                        )
                        use_external_http_server_checkbox = gr.Checkbox(
                            label="使用外部HTTP服务器进行图像链接",
                            value=False
                        )
                    
                    with gr.Group(visible=False) as http_server_settings_group:
                        http_image_url_template_textbox = gr.Textbox(
                            label="图像URL模板",
                            placeholder="例如：http://localhost:8000/",
                            info="HTTP服务器的URL结构"
                        )
                        server_directory_textbox = gr.Textbox(
                            label="HTTP服务器目录",
                            placeholder="例如：C:\\xampp\\htdocs\\",
                            info="图像文件将复制到此目录"
                        )
                    
                    # 文件选择
                    gr.Markdown("### 📁 选择PDF文件")
                    input_method_radio = gr.Radio(
                        choices=["选择文件", "输入文件夹"],
                        label="输入方式",
                        value="选择文件"
                    )
                    
                    with gr.Group() as file_select_group:
                        files_input = gr.File(
                            label="上传PDF文件",
                            file_count="multiple",
                            file_types=[".pdf"]
                        )
                    
                    with gr.Group(visible=False) as folder_select_group:
                        input_folder_textbox = gr.Textbox(
                            label="包含PDF的文件夹路径",
                            placeholder="例如：C:\\Users\\YourName\\Documents\\PDFs"
                        )
                    
                    # 处理按钮
                    with gr.Row():
                        process_btn = gr.Button(
                            "🚀 开始批量处理",
                            variant="primary",
                            scale=2,
                            elem_classes=["primary-btn"]
                        )
                        cancel_btn = gr.Button(
                            "⏹️ 取消处理",
                            variant="stop",
                            scale=1,
                            elem_classes=["secondary-btn"]
                        )
                
                # === 右侧：输出面板 ===
                with gr.Column(scale=2):
                    with gr.Group():
                        gr.Markdown("### 📊 处理状态与输出结果")
                        
                        # 百分比进度条（使用 Progress 组件）
                        with gr.Row():
                            self.progress_bar_slider = gr.Slider(
                                label="整体处理进度",
                                minimum=0,
                                maximum=100,
                                value=0,
                                interactive=False,
                                show_label=True,
                                elem_classes=["progress-bar"]
                            )
                        
                        # 实时滚动状态（类似 LLM 思考过程）
                        self.status_markdown = gr.Markdown(
                            "✅ 准备开始处理...",
                            elem_classes=["status-display"]
                        )
                        
                        # 当前任务状态（实时更新，每条新消息会覆盖旧消息）
                        self.current_task_markdown = gr.Markdown(
                            "💤 等待任务开始...",
                            elem_classes=["current-task-display"]
                        )
                        
                        # 输出文件
                        self.output_files_display = gr.Files(
                            label="已处理的输出文件（ZIP/MD/JSON）",
                            interactive=False
                        )
                        
                        # 详细日志（可折叠，默认隐藏）
                        with gr.Accordion("🖥️ 详细Terminal日志", open=False) as terminal_logs_accordion:
                            gr.Markdown("📡 实时更新 | 自动滚动")
                            self.console_output_textbox = gr.Textbox(
                                label="完整后台日志",
                                lines=20,
                                max_lines=30,
                                autoscroll=True,
                                interactive=False,
                                show_copy_button=True
                            )
                        
                        # 自动刷新定时器
                        console_timer = gr.Timer(value=0.5, active=True)
            
            # === 事件处理 ===
            
            # VLM 提供商切换 - 显示/隐藏相关配置
            def toggle_vlm_provider(provider):
                """切换 VLM 提供商时更新界面"""
                show_gemini = (provider == "gemini")
                show_openai = (provider == "openai")
                
                # 更新成本预估
                if provider == "mineru":
                    cost_text = "**预估成本**: 🆓 免费 (本地 VLM)\n\n💡 使用 MinerU 2.5 的 VLM 模型进行处理"
                elif provider == "gemini":
                    cost_text = "**预估成本**: 💰 使用 Gemini API (按使用量计费)\n\n⚠️ 需要提供有效的 API Key"
                elif provider == "openai":
                    cost_text = "**预估成本**: 💰/🆓 取决于使用的模型\n\n🌐 OpenAI 官方: 按使用量计费\n🆓 本地模型 (Ollama/vLLM): 免费"
                else:
                    cost_text = "**预估成本**: 🆓 免费 (不使用 VLM)\n\n⏭️ 仅使用 MinerU 基础处理，无 VLM 增强"
                
                return {
                    gemini_api_group: gr.update(visible=show_gemini),
                    openai_api_group: gr.update(visible=show_openai),
                    cost_estimate_markdown: gr.update(value=cost_text)
                }
            
            # 初始化时根据默认值设置可见性
            initial_provider = "mineru" if VLMINER_V2_AVAILABLE else "gemini"
            
            vlm_provider_radio.change(
                fn=toggle_vlm_provider,
                inputs=[vlm_provider_radio],
                outputs=[gemini_api_group, openai_api_group, cost_estimate_markdown]
            )
            
            # 页面加载时触发一次
            def init_vlm_ui():
                return toggle_vlm_provider(initial_provider)
            
            ui.load(
                fn=init_vlm_ui,
                outputs=[gemini_api_group, openai_api_group, cost_estimate_markdown]
            )
            
            # 输入方式切换
            def toggle_input_method(choice):
                return {
                    file_select_group: gr.update(visible=choice == "选择文件"),
                    folder_select_group: gr.update(visible=choice == "输入文件夹")
                }
            
            input_method_radio.change(
                fn=toggle_input_method,
                inputs=input_method_radio,
                outputs=[file_select_group, folder_select_group]
            )
            
            # HTTP服务器设置显示
            use_external_http_server_checkbox.change(
                fn=lambda x: gr.update(visible=x),
                inputs=use_external_http_server_checkbox,
                outputs=[http_server_settings_group]
            )
            
            # 页码样式显示
            include_page_numbers_checkbox.change(
                fn=lambda x: gr.update(visible=x),
                inputs=include_page_numbers_checkbox,
                outputs=[page_number_style_dropdown]
            )
            
            # 处理按钮点击
            process_event = process_btn.click(
                fn=self._process_with_vlm_wrapper,
                inputs=[
                    # VLM 配置（新增）
                    vlm_provider_radio, mineru_backend_dropdown,
                    # API 配置
                    api_key_input,  # Gemini API Key
                    openai_api_key_input, openai_base_url_input, openai_model_input,  # OpenAI VLM
                    # 原有参数
                    files_input, input_folder_textbox,
                    use_external_http_server_checkbox, http_image_url_template_textbox,
                    server_directory_textbox,
                    create_zip_checkbox, output_folder_textbox,
                    cfg_model_name, cfg_max_tokens, cfg_temperature, cfg_max_workers,
                    cfg_max_retries, cfg_retry_delay, cfg_timeout,
                    cfg_text_revision_prompt,
                    gemini_image_descriptions_checkbox, intelligent_image_processing_checkbox,
                    gemini_formula_processing_checkbox, gemini_table_processing_checkbox,
                    show_formula_images_checkbox, show_table_images_checkbox,
                    include_page_numbers_checkbox, page_number_style_dropdown,
                    use_gemini_text_ocr_checkbox, gemini_ocr_workers_input,
                    enable_debug_outputs_checkbox,
                    parallel_pdf_processing_checkbox, max_parallel_pdfs_slider,
                    vlm_workers_slider,  # 新增：VLM 并发数
                    show_terminal_logs_checkbox,  # 新增：详细日志开关
                    cfg_run_config_overrides, detailed_debug_checkbox, mineru_processing_mode
                ],
                outputs=[
                    self.progress_bar_slider,
                    self.status_markdown,
                    self.current_task_markdown,  # 新增：当前任务状态
                    self.output_files_display,
                    self.console_output_textbox
                ]
            )
            
            # 取消按钮
            cancel_btn.click(
                fn=self.batch_processor.cancel_processing,
                inputs=None,
                outputs=[self.status_markdown, self.console_output_textbox],
                cancels=[process_event]
            )
            
            # 实时日志刷新
            console_timer.tick(
                fn=self.batch_processor._get_current_logs,
                inputs=None,
                outputs=[self.console_output_textbox]
            )
        
        self.logger.info("✅ Gradio interface created")
        return ui
    
    def _process_with_vlm_wrapper(
        self,
        # VLM 配置
        vlm_provider, mineru_backend,
        # API 配置
        api_key,  # Gemini API Key
        openai_api_key, openai_base_url, openai_model,  # OpenAI VLM 配置
        # 原有参数
        files_input, input_folder,
        use_http_server, http_url_template, server_directory,
        create_zip, output_folder,
        model_name, max_tokens, temperature, max_workers,
        max_retries, retry_delay, timeout,
        text_revision_prompt,
        gemini_image_desc, intelligent_image,
        gemini_formula, gemini_table,
        show_formula_img, show_table_img,
        include_page_numbers, page_number_style,
        use_gemini_text_ocr, gemini_ocr_workers,
        enable_debug,
        parallel_pdf, max_parallel_pdfs,
        vlm_workers,  # 新增：VLM 并发数
        show_terminal_logs,  # 新增：是否显示详细日志
        run_config_overrides, detailed_debug, mineru_mode
    ):
        """处理 wrapper - 根据 VLM 提供商选择处理方式
        
        如果选择 MinerU VLM 且 v2 可用，使用新架构
        否则回退到原有的批处理器
        """
        # 如果选择 MinerU VLM 或不使用 VLM，不需要 Gemini API key
        if vlm_provider in ["mineru", "none"]:
            api_key = api_key or "dummy_key_not_used"  # 提供占位符避免验证错误
            
            if vlm_provider == "mineru":
                self.logger.info("🔬 使用 MinerU VLM 进行增强")
        elif vlm_provider == "openai":
            # OpenAI VLM 可以使用本地模型（不需要 API key）或云端模型（需要 API key）
            if openai_base_url:
                # 本地模型：有 base_url
                self.logger.info(f"🌐 使用 OpenAI 兼容的本地 VLM: {openai_model} @ {openai_base_url}")
                api_key = openai_api_key if openai_api_key else "local-model-no-key-needed"
            else:
                # OpenAI 官方 API：必须有 API key
                if not openai_api_key:
                    self.logger.error("❌ OpenAI 官方 API 需要提供 API Key")
                    yield 0, "❌ Error: OpenAI API key is required for official API", None, "Missing OpenAI API key"
                    return
                self.logger.info(f"🌐 使用 OpenAI 官方 VLM: {openai_model}")
                api_key = openai_api_key
        else:  # none
            self.logger.info("⏭️ 不使用 VLM 增强")
            # 仅在 none 时禁用所有 VLM 功能
            gemini_image_desc = False
            gemini_formula = False
            gemini_table = False
            use_gemini_text_ocr = False
        
        # 根据处理模式决定使用的架构
        if mineru_backend == "hybrid":
            # 混合模式：Pipeline 布局 + VLM 增强
            self.logger.info(f"🚀 使用混合模式 (Pipeline + {vlm_provider} VLM)")
            actual_backend = "pipeline"  # Pipeline 做布局
            use_hybrid = True
        elif mineru_backend == "pipeline":
            # 纯 Pipeline 模式
            self.logger.info("⚡ 使用纯 Pipeline 模式（无 VLM）")
            actual_backend = "pipeline"
            use_hybrid = False
            # 禁用所有 VLM 功能
            vlm_provider = "none"
            gemini_formula = False
            gemini_table = False
            gemini_image_desc = False
        else:  # pure-vlm
            # 纯 VLM 模式（慢）
            self.logger.info(f"🤖 使用纯 VLM 模式 ({vlm_provider})")
            actual_backend = "vlm-transformers"  # Windows 兼容
            use_hybrid = False
        
        # 准备 run_config_overrides (添加 OpenAI 配置)
        import json
        try:
            overrides = json.loads(run_config_overrides) if run_config_overrides else {}
        except:
            overrides = {}
        
        # 如果使用 OpenAI VLM，添加配置
        if vlm_provider == "openai":
            overrides['openai_api_key'] = openai_api_key
            overrides['openai_base_url'] = openai_base_url
            overrides['openai_model'] = openai_model
            self.logger.info(f"🌐 OpenAI VLM: {openai_model} @ {openai_base_url or 'OpenAI官方'}")
        
        final_overrides = json.dumps(overrides) if overrides else ""
        
        # 调用批处理器
        self.logger.info(f"📦 调用批处理器")
        self.logger.info(f"   模式: {mineru_backend}")
        self.logger.info(f"   VLM提供商: {vlm_provider}")
        self.logger.info(f"   Backend: {actual_backend}")
        self.logger.info(f"   公式增强: {gemini_formula}, 表格增强: {gemini_table}, 图片描述: {gemini_image_desc}")
        
        yield from self.batch_processor.process_batch_with_mineru(
            api_key, files_input, input_folder,
            use_http_server, http_url_template, server_directory,
            create_zip, output_folder,
            model_name, max_tokens, temperature, max_workers,
            max_retries, retry_delay, timeout,
            text_revision_prompt,
            gemini_image_desc, intelligent_image,
            gemini_formula, gemini_table,
            show_formula_img, show_table_img,
            include_page_numbers, page_number_style,
            use_gemini_text_ocr, gemini_ocr_workers,
            enable_debug,
            parallel_pdf, max_parallel_pdfs,
            vlm_workers,  # VLM 并发数
            show_terminal_logs,  # 是否显示详细日志
            final_overrides, detailed_debug, mineru_mode,  # 使用更新后的 overrides
            actual_backend,  # MinerU backend
            vlm_provider  # VLM 提供商
        )
    
    def _get_custom_css(self) -> str:
        """获取自定义CSS样式"""
        return """
        @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@300;400;500;700;900&display=swap');
        
        * {
            font-family: 'Noto Sans SC', sans-serif !important;
        }
        
        .gradio-container {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }
        
        .main-header {
            background: linear-gradient(90deg, #4158D0 0%, #C850C0 46%, #FFCC70 100%);
            padding: 20px;
            border-radius: 15px;
            margin-bottom: 20px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.1);
            animation: fadeInDown 1s ease-out;
        }
        
        .main-title {
            color: white;
            font-size: 2.5em;
            font-weight: 900;
            text-align: center;
            margin: 0;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
            animation: glow 2s ease-in-out infinite alternate;
        }
        
        .main-subtitle {
            color: rgba(255,255,255,0.9);
            font-size: 1.2em;
            text-align: center;
            margin: 10px 0 0 0;
            font-weight: 300;
        }
        
        .logo {
            width: 60px;
            height: 60px;
            margin: 0 auto 10px;
            background: linear-gradient(45deg, #FF6B6B, #4ECDC4);
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 2em;
            color: white;
            animation: rotateIn 1s ease-out;
        }
        
        .primary-btn {
            background: linear-gradient(45deg, #FF6B6B, #4ECDC4) !important;
            border: none !important;
            border-radius: 12px !important;
            color: white !important;
            font-weight: 600 !important;
            transition: all 0.3s ease !important;
        }
        
        .primary-btn:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 8px 25px rgba(0,0,0,0.3) !important;
        }
        
        .secondary-btn {
            background: linear-gradient(45deg, #667eea, #764ba2) !important;
            border: none !important;
            border-radius: 12px !important;
            color: white !important;
            font-weight: 600 !important;
        }
        
        .progress-bar input[type="range"] {
            -webkit-appearance: none;
            width: 100%;
            height: 16px;
            border-radius: 8px;
            background: #e6e6e6;
            pointer-events: none;
            overflow: hidden;
        }
        
        .progress-bar input[type="range"]::-webkit-slider-thumb {
            -webkit-appearance: none;
            height: 16px;
            width: 16px;
            background: transparent;
            box-shadow: -100vw 0 0 100vw #4ECDC4;
            border: none;
        }
        
        .progress-bar input[type="range"]::-moz-range-track {
            background: #e6e6e6;
            border-radius: 8px;
        }
        
        /* 当前任务状态样式 - 类似 LLM 思考过程 */
        .current-task-display {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 15px 20px;
            border-radius: 12px;
            margin: 10px 0;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            animation: pulse 2s ease-in-out infinite;
            color: white;
            font-weight: 500;
            font-size: 1.1em;
        }
        
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.8; }
        }
        
        .progress-bar input[type="range"]::-moz-range-progress {
            background: #4ECDC4;
            border-radius: 8px;
        }
        
        @keyframes fadeInDown {
            from { opacity: 0; transform: translateY(-50px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        @keyframes glow {
            from { text-shadow: 2px 2px 4px rgba(0,0,0,0.3), 0 0 10px rgba(255,255,255,0.3); }
            to { text-shadow: 2px 2px 4px rgba(0,0,0,0.3), 0 0 20px rgba(255,255,255,0.6); }
        }
        
        @keyframes rotateIn {
            from { transform: rotate(-200deg); opacity: 0; }
            to { transform: rotate(0); opacity: 1; }
        }
        """


def create_gradio_ui(batch_processor: BatchProcessor, logger: Optional[logging.Logger] = None) -> GradioUI:
    """工厂函数：创建GradioUI实例"""
    return GradioUI(batch_processor, logger)


if __name__ == "__main__":
    """主入口"""
    import logging
    import os
    from pathlib import Path
    
    # 设置 MinerU 2.5 配置路径
    config_path = Path(__file__).parent.parent.parent / "config" / "mineru.json"
    if config_path.exists():
        os.environ['MINERU_TOOLS_CONFIG_JSON'] = str(config_path)
        print(f"✅ 设置 MinerU 配置: {config_path}")
    else:
        print(f"⚠️  未找到 MinerU 配置: {config_path}")
    
    # 强制离线模式，避免下载模型（使用本地模型）
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    print(f"✅ 启用离线模式（使用本地模型）")
    
    # 设置日志
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # 创建处理器
    from src.processors.batch_processor import BatchProcessor
    from src.processors.pdf_processor import PDFProcessor
    
    pdf_processor = PDFProcessor(logger=logger)
    batch_processor = BatchProcessor(pdf_processor=pdf_processor)
    
    # 创建并启动 UI
    logger.info("🚀 启动 VLMiner WebUI (完整版)...")
    gradio_ui = create_gradio_ui(batch_processor, logger)
    app = gradio_ui.create_interface()
    
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_api=True
    )

