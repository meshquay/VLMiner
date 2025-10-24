"""
Gradio UI - Gradio Web界面

提供Gradio Web界面用于PDF处理。废弃了，详见V3版本
"""

import logging
from pathlib import Path
from typing import Optional

try:
    import gradio as gr
except ImportError:
    gr = None
    logging.warning("Gradio not installed. Web UI will not be available.")


def create_gradio_interface(pdf_processor, batch_processor, logger: Optional[logging.Logger] = None):
    """
    创建Gradio界面
    
    Args:
        pdf_processor: PDFProcessor实例
        batch_processor: BatchProcessor实例
        logger: 日志记录器
        
    Returns:
        gr.Blocks: Gradio界面
    """
    if not gr:
        raise RuntimeError("Gradio not installed. Install with: pip install gradio")
    
    logger = logger if logger else logging.getLogger(__name__)
    
    # 创建界面
    with gr.Blocks(title="Geminer - PDF处理工具") as demo:
        gr.Markdown("""
        # 🚀 Geminer - 智能PDF处理工具
        
        **双管道处理**: MinerU + Google Gemini AI
        """)
        
        with gr.Tab("📄 单文件处理"):
            with gr.Row():
                with gr.Column():
                    single_file_input = gr.File(
                        label="上传PDF文件",
                        file_types=[".pdf"]
                    )
                    single_api_key = gr.Textbox(
                        label="Gemini API Key",
                        type="password",
                        placeholder="输入您的API密钥"
                    )
                    single_process_btn = gr.Button("🚀 开始处理", variant="primary")
                
                with gr.Column():
                    single_progress = gr.Textbox(label="处理进度", lines=3)
                    single_output = gr.File(label="下载结果")
            
            # 单文件处理逻辑
            def process_single_file(file, api_key):
                if not file:
                    return "❌ 请上传PDF文件", None
                if not api_key:
                    return "❌ 请输入API密钥", None
                
                try:
                    logger.info(f"Processing single file: {file.name}")
                    # TODO: 实现单文件处理逻辑
                    return "✅ 处理完成（功能待实现）", None
                except Exception as e:
                    logger.error(f"Error: {e}")
                    return f"❌ 处理失败: {e}", None
            
            single_process_btn.click(
                fn=process_single_file,
                inputs=[single_file_input, single_api_key],
                outputs=[single_progress, single_output]
            )
        
        with gr.Tab("📚 批量处理"):
            with gr.Row():
                with gr.Column():
                    batch_files_input = gr.File(
                        label="上传多个PDF文件",
                        file_types=[".pdf"],
                        file_count="multiple"
                    )
                    batch_api_key = gr.Textbox(
                        label="Gemini API Key",
                        type="password",
                        placeholder="输入您的API密钥"
                    )
                    
                    with gr.Accordion("⚙️ 高级选项", open=False):
                        batch_parallel = gr.Checkbox(label="并行处理", value=False)
                        batch_max_workers = gr.Slider(
                            label="最大并行数",
                            minimum=1,
                            maximum=8,
                            value=4,
                            step=1
                        )
                        batch_create_zip = gr.Checkbox(label="创建ZIP压缩包", value=True)
                    
                    batch_process_btn = gr.Button("🚀 批量处理", variant="primary")
                
                with gr.Column():
                    batch_progress = gr.Textbox(label="处理进度", lines=5)
                    batch_output = gr.File(label="下载结果")
            
            # 批量处理逻辑
            def process_batch_files(files, api_key, parallel, max_workers, create_zip):
                if not files:
                    return "❌ 请上传PDF文件", None
                if not api_key:
                    return "❌ 请输入API密钥", None
                
                try:
                    logger.info(f"Processing {len(files)} files in batch")
                    # TODO: 实现批量处理逻辑
                    return f"✅ 批量处理完成（功能待实现）\n处理文件数: {len(files)}", None
                except Exception as e:
                    logger.error(f"Error: {e}")
                    return f"❌ 批量处理失败: {e}", None
            
            batch_process_btn.click(
                fn=process_batch_files,
                inputs=[batch_files_input, batch_api_key, batch_parallel, batch_max_workers, batch_create_zip],
                outputs=[batch_progress, batch_output]
            )
        
        with gr.Tab("⚙️ 配置"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Gemini 配置")
                    cfg_model = gr.Dropdown(
                        label="模型",
                        choices=["gemini-2.5-flash", "gemini-1.5-pro", "gemini-1.5-flash"],
                        value="gemini-2.5-flash"
                    )
                    cfg_temperature = gr.Slider(
                        label="温度",
                        minimum=0.0,
                        maximum=1.0,
                        value=0.0,
                        step=0.1
                    )
                    cfg_max_tokens = gr.Number(
                        label="最大Token数",
                        value=60000
                    )
                
                with gr.Column():
                    gr.Markdown("### 处理选项")
                    cfg_enable_formulas = gr.Checkbox(label="启用公式识别", value=True)
                    cfg_enable_tables = gr.Checkbox(label="启用表格识别", value=True)
                    cfg_enable_images = gr.Checkbox(label="启用图像描述", value=True)
                    cfg_page_numbers = gr.Checkbox(label="包含页码", value=True)
        
        with gr.Tab("ℹ️ 关于"):
            gr.Markdown("""
            ## 关于 Geminer
            
            **版本**: 0.3.0-alpha  
            **开发者**: Geminer Team  
            
            ### 功能特点
            
            - 🔄 **双管道处理**: MinerU + Gemini AI
            - 🤖 **AI增强**: 智能图像、公式、表格识别
            - 📊 **结构保留**: 精确的文档结构还原
            - 🌐 **Web界面**: Gradio + Streamlit双界面
            
            ### 技术栈
            
            - MinerU 2.0.6 (PDF解析)
            - Google Gemini AI (视觉理解)
            - PyMuPDF (PDF处理)
            - Gradio (Web UI)
            
            ### 开源协议
            
            MIT License
            """)
    
    return demo


def launch_gradio(pdf_processor, batch_processor, 
                 host: str = "0.0.0.0", port: int = 8091,
                 share: bool = False,
                 logger: Optional[logging.Logger] = None):
    """
    启动Gradio界面
    
    Args:
        pdf_processor: PDFProcessor实例
        batch_processor: BatchProcessor实例
        host: 主机地址
        port: 端口号
        share: 是否创建公共链接
        logger: 日志记录器
    """
    logger = logger if logger else logging.getLogger(__name__)
    
    try:
        demo = create_gradio_interface(pdf_processor, batch_processor, logger)
        
        logger.info(f"🌐 Starting Gradio UI on {host}:{port}")
        
        demo.launch(
            server_name=host,
            server_port=port,
            share=share,
            show_error=True
        )
        
    except Exception as e:
        logger.error(f"Failed to launch Gradio UI: {e}")
        raise


# 独立测试
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Mock processors
    class MockProcessor:
        pass
    
    if gr:
        mock_pdf_processor = MockProcessor()
        mock_batch_processor = MockProcessor()
        
        demo = create_gradio_interface(mock_pdf_processor, mock_batch_processor, logger)
        logger.info("✅ Gradio interface created successfully")
        
        # 启动测试
        # demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
    else:
        logger.error("❌ Gradio not available")

