#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import gradio as gr
import logging
from pathlib import Path
from typing import Optional
from src.processors.batch_processor import BatchProcessor

try:
    from src.processors.pdf_processor import PDFProcessor
    VLMINER_V2_AVAILABLE = True
except ImportError:
    VLMINER_V2_AVAILABLE = False


class VLMinerUI:
    """VLMiner WebUI v3 - 简洁版"""
    
    def __init__(self, batch_processor: BatchProcessor, logger: Optional[logging.Logger] = None):
        self.batch_processor = batch_processor
        self.logger = logger or logging.getLogger(__name__)
    
    def create_interface(self):
        """创建 Gradio 界面"""
        
        # 自定义 CSS - Flash 游戏风格进度条
        custom_css = """
        @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600;700&family=Source+Code+Pro:wght@400;500&display=swap');
        
        :root {
            --primary: oklch(0.5676 0.2021 283.0838);
            --primary-fg: oklch(1.0000 0 0);
            --accent: oklch(0.6475 0.0642 117.4260);
            --muted: oklch(0.8202 0.0213 91.6163);
            --border: oklch(0.8699 0 0);
        }
        
        * { font-family: 'Montserrat', 'Noto Sans SC', sans-serif !important; }
        code, pre { font-family: 'Source Code Pro', monospace !important; }
        
        .main-header {
            background: linear-gradient(135deg, var(--primary) 0%, var(--accent) 100%);
            padding: 2rem;
            border-radius: 0.5rem;
            margin-bottom: 1.5rem;
            text-align: center;
            box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        }
        
        .main-title {
            color: white;
            font-size: 2rem;
            font-weight: 700;
            margin: 0;
        }
        
        .main-subtitle {
            color: rgba(255,255,255,0.9);
            font-size: 1rem;
            margin: 0.5rem 0 0 0;
        }
        
        /* Flash 游戏风格进度条 */
        .progress-container {
            width: 100%;
            height: 40px;
            background: linear-gradient(to bottom, #2a2a2a, #1a1a1a);
            border: 3px solid #444;
            border-radius: 20px;
            padding: 4px;
            box-shadow: inset 0 2px 5px rgba(0,0,0,0.5), 0 2px 5px rgba(0,0,0,0.3);
            position: relative;
            overflow: hidden;
            margin-bottom: 1rem;
        }
        
        .progress-bar-fill {
            height: 100%;
            background: linear-gradient(to right, #4CAF50, #8BC34A, #CDDC39);
            border-radius: 15px;
            box-shadow: 0 0 10px rgba(76, 175, 80, 0.8), inset 0 2px 5px rgba(255,255,255,0.3);
            transition: width 0.3s ease;
            position: relative;
            overflow: hidden;
        }
        
        .progress-bar-fill::before {
            content: '';
            position: absolute;
            top: 0;
            left: -100%;
            width: 100%;
            height: 100%;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.4), transparent);
            animation: shimmer 2s infinite;
        }
        
        @keyframes shimmer {
            0% { left: -100%; }
            100% { left: 100%; }
        }
        
        .progress-text {
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            color: white;
            font-weight: 700;
            font-size: 16px;
            text-shadow: 1px 1px 2px rgba(0,0,0,0.8);
            z-index: 10;
        }
        
        /* 优化布局 */
        .gr-group {
            margin-bottom: 1rem !important;
        }
        
        .gr-form {
            gap: 0.75rem !important;
        }
        
        label {
            font-weight: 500 !important;
            margin-bottom: 0.25rem !important;
        }
        """
        
        with gr.Blocks(title="VLMiner", theme=gr.themes.Soft(), css=custom_css) as app:
            # 头部
            gr.HTML("""
            <div class="main-header">
                <h1 class="main-title">VLMiner</h1>
                <p class="main-subtitle">Vision Language Model Enhanced PDF Processor</p>
            </div>
            """)
            
            with gr.Row():
                # 左侧：配置
                with gr.Column(scale=1):
                    # VLM 选择
                    with gr.Group():
                        gr.Markdown("### VLM 引擎")
                        vlm_provider = gr.Radio(
                            label="提供商",
                            choices=[
                                ("MinerU_VLM（有点BUG先别选,要用选PURE）", "mineru"),
                                ("Gemini", "gemini"),
                                ("OpenAI", "openai"),
                                ("不使用", "none")
                            ],
                            value="none" if VLMINER_V2_AVAILABLE else "gemini"
                        )
                        
                        backend = gr.Dropdown(
                            label="处理模式",
                            choices=[
                                ("混合模式（图片上云）", "hybrid"),
                                ("Pipeline Only", "pipeline"),
                                ("Pure VLM", "pure-vlm")
                            ],
                            value="hybrid"
                        )
                    
                    # API 配置（动态显示）
                    with gr.Group(visible=False) as gemini_group:
                        gr.Markdown("### Gemini 配置")
                        gemini_key = gr.Textbox(label="API Key", type="password")
                        gemini_model = gr.Dropdown(
                            label="模型",
                            choices=["gemini-2.5-flash", "gemini-2.0-flash-exp", "gemini-1.5-pro"],
                            value="gemini-2.5-flash"
                        )
                    
                    with gr.Group(visible=False) as openai_group:
                        gr.Markdown("### OpenAI 配置")
                        openai_key = gr.Textbox(label="API Key (本地可留空)", type="password")
                        openai_url = gr.Textbox(label="Base URL ", placeholder="http://localhost:11434/v1")
                        openai_model = gr.Textbox(label="模型名称", value="NexaAI/Qwen3-VL-8B-Instruct-GGUF")
                    
                    # 高级设置
                    with gr.Accordion("高级设置", open=False):
                        gr.Markdown("### 性能配置")
                        with gr.Row():
                            max_workers = gr.Slider(1, 50, value=20, step=1, label="VLM 并发数", info="同时处理的图像数量")
                            max_tokens = gr.Slider(256, 8192, value=1024, step=64, label="最大Token数", info="本地模型建议1024，云端模型可用 1024-4096")
                        
                        gr.Markdown("### 模型参数")
                        with gr.Row():
                            temperature = gr.Slider(0, 1, value=0, step=0.1, label="Temperature", info="建议0吧，看情况调")
                            max_retries = gr.Slider(1, 10, value=3, step=1, label="最大重试次数", info="API 失败时的重试次数")
                        
                        gr.Markdown("### 调试选项")
                        with gr.Row():
                            show_terminal_logs = gr.Checkbox(label="显示详细日志", value=False, info="实时显示处理过程")
                            enable_debug = gr.Checkbox(label="启用调试输出", value=False, info="保存中间文件用于调试")
                    
                    # 增强选项
                    with gr.Accordion("增强选项", open=True):
                        with gr.Row():
                            formula_enhance = gr.Checkbox(label="公式识别", value=True)
                            table_enhance = gr.Checkbox(label="表格提取", value=True)
                            image_desc = gr.Checkbox(label="图像描述", value=True)
                        
                        with gr.Row():
                            show_formula_img = gr.Checkbox(label="显示公式图像", value=False)
                            show_table_img = gr.Checkbox(label="显示表格图像", value=False)
                    
                    # 页码设置
                    with gr.Accordion("页码设置", open=False):
                        include_page_numbers = gr.Checkbox(label="包含页码", value=True)
                        page_number_style = gr.Dropdown(
                            label="页码样式",
                            choices=[
                                "# 第 {page} 页",
                                "## Page {page}",
                                "--- Page {page} ---",
                                "[Page {page}]"
                            ],
                            value="# 第 {page} 页"
                        )
                    
                    # HTTP 服务器设置
                    with gr.Accordion("HTTP 服务器设置（这块还没调试）", open=False):
                        use_http_server = gr.Checkbox(label="使用外部HTTP服务器", value=False)
                        http_url_template = gr.Textbox(
                            label="图像URL模板",
                            placeholder="http://localhost:8000/",
                            visible=False
                        )
                        server_directory = gr.Textbox(
                            label="服务器目录",
                            placeholder="C:\\xampp\\htdocs\\",
                            visible=False
                        )
                    
                    # 文件选择
                    with gr.Group():
                        gr.Markdown("### 文件选择")
                        input_mode = gr.Radio(
                            choices=["上传文件", "文件夹路径"],
                            value="上传文件",
                            label="输入方式"
                        )
                        files = gr.File(label="PDF 文件", file_count="multiple", file_types=[".pdf"])
                        folder = gr.Textbox(label="文件夹路径", visible=False)
                    
                    # 输出设置
                    with gr.Accordion("输出设置", open=False):
                        output_dir = gr.Textbox(label="输出目录", value="output_pdfs")
                        create_zip = gr.Checkbox(label="创建ZIP压缩包", value=True)
                        show_logs = gr.Checkbox(label="显示详细日志", value=False)
                    
                    # 处理按钮
                    with gr.Row():
                        process_btn = gr.Button("开始处理", variant="primary", scale=2)
                        cancel_btn = gr.Button("取消", variant="stop", scale=1)
                
                # 右侧：输出
                with gr.Column(scale=2):
                    gr.Markdown("### 处理状态")
                    
                    # Flash 风格进度条
                    progress_html = gr.HTML("""
                    <div class="progress-container">
                        <div class="progress-bar-fill" style="width: 0%"></div>
                        <div class="progress-text">0%</div>
                    </div>
                    """)
                    
                    status = gr.Markdown("准备就绪")
                    current_task = gr.Markdown("等待任务...")
                    
                    # 输出文件
                    output_files = gr.Files(label="输出文件")
                    
                    # 终端风格日志（默认展开）
                    with gr.Accordion("实时日志", open=True):
                        logs = gr.Code(
                            label="",
                            language="shell",
                            lines=25,
                            interactive=False,
                            show_label=False,
                            container=True
                        )
                    
                    # 隐藏的进度值（用于更新 HTML）
                    progress_value = gr.Number(value=0, visible=False)
                    
                    # 处理状态（用于控制定时器）
                    processing_state = gr.State(False)
                    
                    # 定时器用于实时刷新日志（每0.5秒）
                    log_timer = gr.Timer(value=0.5)
            
            # 事件处理
            def toggle_api_config(provider):
                return {
                    gemini_group: gr.update(visible=(provider == "gemini")),
                    openai_group: gr.update(visible=(provider == "openai"))
                }
            
            def toggle_input_mode(mode):
                return {
                    files: gr.update(visible=(mode == "上传文件")),
                    folder: gr.update(visible=(mode == "文件夹路径"))
                }
            
            def toggle_http_server(enabled):
                return {
                    http_url_template: gr.update(visible=enabled),
                    server_directory: gr.update(visible=enabled)
                }
            
            def update_progress_bar(progress_val):
                html = f"""
                <div class="progress-container">
                    <div class="progress-bar-fill" style="width: {progress_val}%"></div>
                    <div class="progress-text">{int(progress_val)}%</div>
                </div>
                """
                return html
            
            vlm_provider.change(toggle_api_config, [vlm_provider], [gemini_group, openai_group])
            input_mode.change(toggle_input_mode, [input_mode], [files, folder])
            use_http_server.change(toggle_http_server, [use_http_server], [http_url_template, server_directory])
            
            # 处理逻辑
            def process_wrapper(
                vlm_prov, backend_mode, gem_key, gem_model, oa_key, oa_url, oa_model,
                workers, tokens, temp, retries, 
                show_term_logs, enable_dbg,  # 新增：高级设置中的调试选项
                formula, table, img_desc,
                show_formula, show_table, inc_page, page_style,
                use_http, http_url, server_dir,
                files_input, folder_input, out_dir, zip_flag, show_log
            ):
                import json
                
                # 根据 VLM 提供商设置 API key（不做强制验证）
                api_key_map = {
                    "gemini": gem_key or "",
                    "openai": oa_key or "",
                    "mineru": "mineru-local",
                    "none": "no-vlm"
                }
                api_key = api_key_map.get(vlm_prov, "")
                
                # 映射处理模式到 backend
                backend_map = {
                    "hybrid": "pipeline",
                    "pipeline": "pipeline",
                    "pure-vlm": "transformers"
                }
                actual_backend = backend_map.get(backend_mode, "pipeline")
                
                # 构建配置覆盖（传递 OpenAI 配置到后端）
                overrides = {}
                if vlm_prov == "openai":
                    overrides.update({
                        'openai_api_key': oa_key or "",
                        'openai_base_url': oa_url or "",
                        'openai_model': oa_model or "gpt-4o-mini"
                    })
                run_config_overrides_json = json.dumps(overrides) if overrides else ""
                
                # 调用处理器，并更新进度条
                for progress_val, status_text, task_text, files_out, log_text in self.batch_processor.process_batch_with_mineru(
                    api_key, files_input, folder_input,
                    use_http, http_url, server_dir,  # HTTP server settings
                    zip_flag, out_dir,
                    gem_model, tokens, temp, workers,
                    retries, 1, 120,  # retry_delay, timeout
                    "",  # text_revision_prompt
                    img_desc, True,  # image_descriptions, intelligent_image
                    formula, table,  # formula_processing, table_processing
                    show_formula, show_table,  # show_formula_images, show_table_images
                    inc_page, page_style,  # include_page_numbers, page_number_style
                    False, 20,  # use_gemini_text_ocr, gemini_ocr_workers
                    enable_dbg,  # enable_debug_outputs (使用高级设置中的值)
                    False, 2,  # parallel_pdf, max_parallel_pdfs
                    workers, show_term_logs or show_log,  # vlm_workers, show_terminal_logs (合并两个日志开关)
                    run_config_overrides_json, False, "fast",  # run_config_overrides, detailed_debug, mineru_mode
                    actual_backend, vlm_prov  # backend, vlm_provider
                ):
                    # 更新 Flash 进度条
                    progress_html_updated = update_progress_bar(progress_val)
                    yield progress_html_updated, progress_val, status_text, task_text, files_out, log_text
            
            # 处理按钮点击事件
            def start_processing(*args):
                """开始处理并启动定时器"""
                # 执行处理，每次 yield 时都设置 processing_state=True
                last_result = None
                for result in process_wrapper(*args):
                    last_result = result
                    yield (*result, True)
                # 处理完成，停止定时器
                if last_result:
                    yield (*last_result, False)
            
            process_event = process_btn.click(
                fn=start_processing,
                inputs=[
                    vlm_provider, backend, gemini_key, gemini_model, openai_key, openai_url, openai_model,
                    max_workers, max_tokens, temperature, max_retries,
                    show_terminal_logs, enable_debug,
                    formula_enhance, table_enhance, image_desc,
                    show_formula_img, show_table_img, include_page_numbers, page_number_style,
                    use_http_server, http_url_template, server_directory,
                    files, folder, output_dir, create_zip, show_logs
                ],
                outputs=[progress_html, progress_value, status, current_task, output_files, logs, processing_state]
            )
            
            # 取消按钮
            cancel_btn.click(
                fn=self.batch_processor.cancel_processing,
                inputs=None,
                outputs=[status, current_task],
                cancels=[process_event]
            )
            
            # 定时器自动刷新日志（每0.5秒）
            def refresh_logs(is_processing):
                """定时刷新日志（仅在处理时）"""
                if is_processing:
                    return self.batch_processor._get_current_logs()
                return gr.update()
            
            log_timer.tick(
                fn=refresh_logs,
                inputs=[processing_state],
                outputs=[logs]
            )
        
        return app


def create_ui(batch_processor, logger=None):
    """工厂函数"""
    ui = VLMinerUI(batch_processor, logger)
    return ui.create_interface()


if __name__ == "__main__":
    import logging
    import os
    
    # 设置环境
    config_path = Path(__file__).parent.parent.parent / "config" / "mineru.json"
    if config_path.exists():
        os.environ['MINERU_TOOLS_CONFIG_JSON'] = str(config_path)
        print(f"[OK] MinerU config: {config_path}")
    
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    print("[OK] Offline mode enabled")
    
    # 创建处理器
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    from src.processors.pdf_processor import PDFProcessor
    pdf_processor = PDFProcessor(logger=logger)
    batch_processor = BatchProcessor(pdf_processor=pdf_processor)
    
    # 启动
    logger.info("Starting VLMiner WebUI v3...")
    app = create_ui(batch_processor, logger)
    app.launch(server_name="0.0.0.0", server_port=7860, share=False) #可以设置为share开启云端访问但就是慢

