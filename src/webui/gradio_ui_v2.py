"""
VLMiner Gradio WebUI v2
废弃了，详见V3版本
"""

import os
import re
import time
import zipfile
import base64
from pathlib import Path
from typing import Optional, Tuple

import gradio as gr
from loguru import logger

# 导入 VLMiner 核心模块
from src.processors.pdf_processor_v2 import (
    PDFProcessorV2,
    ProcessConfig,
    ProcessResult
)


# === 辅助函数（复用自 MinerU25） ===

def safe_stem(file_path: str) -> str:
    """安全的文件名提取"""
    stem = Path(file_path).stem
    # 只保留字母、数字、下划线和点
    return re.sub(r'[^\w.]', '_', stem)


def compress_directory_to_zip(directory_path: str, output_zip_path: str) -> int:
    """压缩目录到 ZIP"""
    try:
        with zipfile.ZipFile(output_zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(directory_path):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, directory_path)
                    zipf.write(file_path, arcname)
        return 0
    except Exception as e:
        logger.exception(e)
        return -1


def image_to_base64(image_path: str) -> str:
    """图像转 base64"""
    with open(image_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


def replace_image_with_base64(markdown_text: str, image_dir_path: str) -> str:
    """替换 Markdown 中的图片为 base64"""
    pattern = r'\!\[(?:[^\]]*)\]\(([^)]+)\)'
    
    def replace(match):
        relative_path = match.group(1)
        if relative_path.endswith('.jpg'):
            full_path = os.path.join(image_dir_path, relative_path)
            if os.path.exists(full_path):
                base64_image = image_to_base64(full_path)
                return f'![{relative_path}](data:image/jpeg;base64,{base64_image})'
        return match.group(0)
    
    return re.sub(pattern, replace, markdown_text)


# === VLMiner 核心处理函数 ===

# 全局处理器实例
processor: Optional[PDFProcessorV2] = None

def initialize_processor():
    """初始化处理器（懒加载）"""
    global processor
    if processor is None:
        processor = PDFProcessorV2()
    return processor


def process_pdf_vlminer(
    file_path: str,
    output_dir: str = './output',
    
    # MinerU 配置
    mineru_backend: str = "auto",
    lang: str = "ch",
    end_page_id: Optional[int] = None,
    
    # VLM 配置
    vlm_provider: str = "mineru",
    formula_enable: bool = True,
    table_enable: bool = True,
    image_desc_enable: bool = False,
    
    # Gemini 配置
    gemini_api_key: str = "",
    gemini_model: str = "gemini-2.5-flash",
) -> Tuple[str, str, str, str, str]:
    """处理 PDF（VLMiner 核心函数）
    
    Returns:
        (md_content, txt_content, zip_path, layout_pdf_path, summary)
    """
    try:
        # 初始化处理器
        proc = initialize_processor()
        
        # 生成文件名
        file_name = f'{safe_stem(Path(file_path).stem)}_{time.strftime("%y%m%d_%H%M%S")}'
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        output_path = Path(output_dir) / file_name
        output_path.mkdir(exist_ok=True)
        
        # 创建处理配置
        config = ProcessConfig(
            pdf_path=Path(file_path),
            output_dir=output_path,
            mineru_backend=mineru_backend,
            lang=lang,
            parse_method="auto",
            vlm_provider=vlm_provider if vlm_provider != "none" else "none",
            formula_enable=formula_enable,
            table_enable=table_enable,
            image_desc_enable=image_desc_enable,
            gemini_api_key=gemini_api_key if gemini_api_key else None,
            gemini_model=gemini_model,
            end_page_id=end_page_id
        )
        
        # 执行处理
        logger.info(f"🚀 开始处理: {file_name}")
        result: ProcessResult = proc.process(config)
        
        if not result.success:
            error_msg = f"❌ 处理失败: {result.error_message}"
            logger.error(error_msg)
            return "", "", "", "", error_msg
        
        # 读取 Markdown 内容
        md_content = ""
        txt_content = ""
        if result.markdown_path and result.markdown_path.exists():
            txt_content = result.markdown_path.read_text(encoding='utf-8')
            # 转换图片为 base64（用于预览）
            md_content = replace_image_with_base64(
                txt_content, 
                str(result.output_dir)
            )
        
        # 压缩输出目录
        zip_path = str(output_path.parent / f"{file_name}.zip")
        zip_success = compress_directory_to_zip(str(output_path), zip_path)
        
        if zip_success != 0:
            logger.warning("⚠️  压缩失败")
        
        # 查找 layout PDF（如果有）
        layout_pdf_path = str(output_path / f"{file_name}_layout.pdf")
        if not os.path.exists(layout_pdf_path):
            layout_pdf_path = ""
        
        # 生成处理摘要
        summary = _generate_summary(result)
        
        logger.success(f"✅ 处理完成: {file_name}")
        
        return md_content, txt_content, zip_path, layout_pdf_path, summary
        
    except Exception as e:
        error_msg = f"❌ 处理异常: {str(e)}"
        logger.exception(error_msg)
        return "", "", "", "", error_msg


def _generate_summary(result: ProcessResult) -> str:
    """生成处理摘要"""
    lines = [
        "## 📊 处理摘要",
        "",
        f"**PDF**: {result.pdf_name}",
        f"**状态**: {'✅ 成功' if result.success else '❌ 失败'}",
        f"**总耗时**: {result.processing_time:.2f}s",
        "",
        "### 配置",
        f"- **MinerU 版本**: {result.mineru_version}",
        f"- **Backend**: {result.mineru_backend}",
        f"- **VLM 提供商**: {result.vlm_provider}",
    ]
    
    if result.vlm_provider != "none":
        lines.extend([
            "",
            "### VLM 增强统计",
            f"- **公式**: {result.formulas_enhanced}",
            f"- **表格**: {result.tables_enhanced}",
            f"- **图像**: {result.images_enhanced}",
        ])
    
    lines.extend([
        "",
        "### 输出文件",
        f"- **Markdown**: {result.markdown_path.name if result.markdown_path else 'N/A'}",
        f"- **内容列表**: {result.content_list_path.name if result.content_list_path else 'N/A'}",
        f"- **中间数据**: {result.middle_json_path.name if result.middle_json_path else 'N/A'}",
    ])
    
    return "\n".join(lines)


def estimate_cost(
    vlm_provider: str,
    total_pages: int,
    formula_enable: bool,
    table_enable: bool,
    image_desc_enable: bool
) -> str:
    """估算处理成本"""
    if vlm_provider == "mineru":
        return "**成本**: 🆓 免费 (本地 VLM)"
    
    elif vlm_provider == "gemini":
        # Gemini 成本估算（示例数据，需根据实际调整）
        base_cost = 0.002  # 每页基础成本
        formula_cost = 0.001 if formula_enable else 0
        table_cost = 0.001 if table_enable else 0
        image_cost = 0.002 if image_desc_enable else 0
        
        total_cost = total_pages * (base_cost + formula_cost + table_cost + image_cost)
        
        return f"**预估成本**: ${total_cost:.4f} USD (~{total_pages} pages)"
    
    else:
        return "**成本**: 🆓 免费 (不使用 VLM)"


# === Gradio 界面 ===

def create_vlminer_ui():
    """创建 VLMiner WebUI"""
    
    # LaTeX 分隔符（用于数学公式渲染）
    latex_delimiters = [
        {'left': '$$', 'right': '$$', 'display': True},
        {'left': '$', 'right': '$', 'display': False},
    ]
    
    with gr.Blocks(
        title="VLMiner - 多 VLM PDF 处理工具",
        theme=gr.themes.Soft()
    ) as app:
        
        gr.Markdown("""
        # 🔬 VLMiner - 多 VLM PDF 处理工具
        
        **Version 2.0** | 支持 MinerU VLM (免费本地) + Gemini VLM (付费云端)
        """)
        
        with gr.Row():
            # === 左侧：输入和配置 ===
            with gr.Column(scale=1):
                gr.Markdown("## 📤 输入")
                
                # 文件上传
                file_input = gr.File(
                    label="上传 PDF 文件",
                    file_types=[".pdf"]
                )
                
                gr.Markdown("## ⚙️ 配置")
                
                # MinerU 配置
                with gr.Accordion("MinerU 配置", open=True):
                    mineru_backend = gr.Dropdown(
                        label="Backend",
                        choices=["auto", "pipeline", "vlm-vllm-engine", "vlm-transformers"],
                        value="auto",
                        info="auto: 自动选择 | pipeline: 传统流程 | vlm-*: VLM 模式"
                    )
                    
                    lang = gr.Dropdown(
                        label="语言",
                        choices=["ch", "en", "auto"],
                        value="ch"
                    )
                    
                    end_page_id = gr.Number(
                        label="结束页码 (可选)",
                        value=None,
                        precision=0,
                        info="留空表示处理全部页面"
                    )
                
                # VLM 配置
                with gr.Accordion("VLM 配置", open=True):
                    vlm_provider = gr.Radio(
                        label="VLM 提供商",
                        choices=[
                            ("🆓 MinerU VLM (免费本地)", "mineru"),
                            ("💎 Gemini VLM (付费云端)", "gemini"),
                            ("⏭️  不使用 VLM", "none")
                        ],
                        value="mineru",
                        info="选择 VLM 引擎"
                    )
                    
                    formula_enable = gr.Checkbox(
                        label="启用公式识别",
                        value=True
                    )
                    
                    table_enable = gr.Checkbox(
                        label="启用表格识别",
                        value=True
                    )
                    
                    image_desc_enable = gr.Checkbox(
                        label="启用图像描述",
                        value=False,
                        info="为图像生成描述（实验性功能）"
                    )
                
                # Gemini 配置（仅在选择 Gemini 时显示）
                with gr.Accordion("Gemini 配置", open=False, visible=False) as gemini_config:
                    gemini_api_key = gr.Textbox(
                        label="Gemini API Key",
                        type="password",
                        placeholder="输入你的 Gemini API Key"
                    )
                    
                    gemini_model = gr.Dropdown(
                        label="Gemini 模型",
                        choices=["gemini-2.5-flash", "gemini-2.0-pro", "gemini-1.5-flash"],
                        value="gemini-2.5-flash"
                    )
                
                # 成本预估
                cost_estimate = gr.Markdown("**成本**: -")
                
                # 处理按钮
                process_btn = gr.Button(
                    "🚀 开始处理",
                    variant="primary",
                    size="lg"
                )
            
            # === 右侧：输出和结果 ===
            with gr.Column(scale=2):
                gr.Markdown("## 📥 输出")
                
                # 处理摘要
                summary_output = gr.Markdown("_等待处理..._")
                
                # Markdown 预览
                with gr.Accordion("Markdown 预览", open=True):
                    md_preview = gr.Markdown(
                        "",
                        latex_delimiters=latex_delimiters,
                        line_breaks=True
                    )
                
                # 下载
                with gr.Accordion("下载", open=True):
                    with gr.Row():
                        txt_download = gr.File(
                            label="Markdown 文件",
                            visible=False
                        )
                        zip_download = gr.File(
                            label="完整输出 (ZIP)",
                            visible=True
                        )
                        layout_pdf = gr.File(
                            label="布局可视化 PDF",
                            visible=False
                        )
        
        # === 事件绑定 ===
        
        # VLM 提供商改变时，更新 Gemini 配置可见性
        def update_gemini_visibility(provider):
            return gr.update(visible=(provider == "gemini"))
        
        vlm_provider.change(
            fn=update_gemini_visibility,
            inputs=[vlm_provider],
            outputs=[gemini_config]
        )
        
        # 更新成本预估
        def update_cost(provider, pages, formula, table, image):
            pages_num = int(pages) if pages else 10
            return estimate_cost(provider, pages_num, formula, table, image)
        
        for inp in [vlm_provider, end_page_id, formula_enable, table_enable, image_desc_enable]:
            inp.change(
                fn=update_cost,
                inputs=[vlm_provider, end_page_id, formula_enable, table_enable, image_desc_enable],
                outputs=[cost_estimate]
            )
        
        # 处理按钮点击
        def process_wrapper(file, backend, lang, end_page, vlm, formula, table, image, api_key, model):
            if file is None:
                return "", "", None, None, "❌ 请先上传 PDF 文件"
            
            md, txt, zip_p, layout_p, summary = process_pdf_vlminer(
                file_path=file.name,
                mineru_backend=backend,
                lang=lang,
                end_page_id=int(end_page) if end_page else None,
                vlm_provider=vlm,
                formula_enable=formula,
                table_enable=table,
                image_desc_enable=image,
                gemini_api_key=api_key,
                gemini_model=model
            )
            
            # 准备下载文件
            txt_file = None
            if txt:
                txt_file = gr.File(value=txt, visible=True)
            
            zip_file = gr.File(value=zip_p, visible=True) if zip_p else None
            layout_file = gr.File(value=layout_p, visible=True) if layout_p else None
            
            return md, summary, txt_file, zip_file, layout_file
        
        process_btn.click(
            fn=process_wrapper,
            inputs=[
                file_input,
                mineru_backend,
                lang,
                end_page_id,
                vlm_provider,
                formula_enable,
                table_enable,
                image_desc_enable,
                gemini_api_key,
                gemini_model
            ],
            outputs=[
                md_preview,
                summary_output,
                txt_download,
                zip_download,
                layout_pdf
            ]
        )
        
        # 页脚
        gr.Markdown("""
        ---
        **VLMiner v2.0** | Powered by MinerU 2.5 + Google Gemini
        """)
    
    return app


def launch_vlminer_ui(
    server_name: str = "0.0.0.0",
    server_port: int = 7860,
    share: bool = False
):
    """启动 VLMiner WebUI
    
    Args:
        server_name: 服务器地址
        server_port: 服务器端口
        share: 是否创建公共链接
    """
    logger.info("🚀 启动 VLMiner WebUI...")
    
    app = create_vlminer_ui()
    
    app.launch(
        server_name=server_name,
        server_port=server_port,
        share=share,
        show_api=True
    )


if __name__ == "__main__":
    # 启动 WebUI
    launch_vlminer_ui(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )

