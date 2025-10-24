#!/usr/bin/env python3
"""
VLMiner 模型下载脚本
自动下载 MinerU 2.5 所需的所有模型文件

使用方法:
    python download_models.py                    # 下载所有模型
    python download_models.py --pipeline-only    # 仅下载 Pipeline 模型
    python download_models.py --vlm-only         # 仅下载 VLM 模型
    python download_models.py --source modelscope  # 使用 ModelScope 源
"""

import os
import sys
import argparse
from pathlib import Path

# 设置项目根目录
PROJECT_ROOT = Path(__file__).parent
MODELS_DIR = PROJECT_ROOT / "models"

# 确保模型目录存在
MODELS_DIR.mkdir(exist_ok=True)

def setup_environment(source: str = "huggingface"):
    """设置环境变量"""
    print(f"📦 设置模型源: {source}")
    
    if source == "modelscope":
        os.environ['USE_MODELSCOPE'] = '1'
        os.environ['MINERU_MODEL_SOURCE'] = 'modelscope'
    else:
        os.environ['USE_MODELSCOPE'] = '0'
        os.environ['MINERU_MODEL_SOURCE'] = 'huggingface'
    
    # 设置模型目录
    os.environ['MINERU_MODELS_DIR'] = str(MODELS_DIR)
    print(f"📂 模型目录: {MODELS_DIR}")

def download_pipeline_models():
    """下载 Pipeline 模式所需的模型"""
    print("\n" + "=" * 70)
    print("📥 下载 Pipeline 模式模型")
    print("=" * 70)
    
    try:
        # 导入 MinerU 的模型下载工具
        sys.path.insert(0, str(PROJECT_ROOT / "MinerU25"))
        from mineru.cli.models_download import download_models as mineru_download
        
        # 下载 Pipeline 模型
        print("\n🔄 开始下载 Pipeline 模型...")
        mineru_download(
            model_dir=str(MODELS_DIR),
            device='cpu',  # 先下载 CPU 版本，后续可以转换
            download_method='auto'
        )
        
        print("\n✅ Pipeline 模型下载完成！")
        return True
        
    except Exception as e:
        print(f"\n❌ Pipeline 模型下载失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def download_vlm_models(source: str = "huggingface"):
    """下载 VLM 模式所需的模型"""
    print("\n" + "=" * 70)
    print("📥 下载 VLM 模式模型")
    print("=" * 70)
    
    try:
        from huggingface_hub import snapshot_download
        
        # MinerU 2.5 VLM 模型
        if source == "modelscope":
            repo_id = "OpenDataLab/MinerU2.5-2509-1.2B"
            print(f"\n🔄 从 ModelScope 下载: {repo_id}")
            from modelscope import snapshot_download as ms_download
            vlm_dir = ms_download(
                model_id=repo_id,
                cache_dir=str(MODELS_DIR / "vlm")
            )
        else:
            repo_id = "opendatalab/MinerU2.5-2509-1.2B"
            print(f"\n🔄 从 HuggingFace 下载: {repo_id}")
            vlm_dir = snapshot_download(
                repo_id=repo_id,
                cache_dir=str(MODELS_DIR / "vlm"),
                resume_download=True
            )
        
        print(f"✅ VLM 模型下载到: {vlm_dir}")
        return True
        
    except Exception as e:
        print(f"\n❌ VLM 模型下载失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def verify_models():
    """验证模型文件是否完整"""
    print("\n" + "=" * 70)
    print("🔍 验证模型文件")
    print("=" * 70)
    
    required_models = {
        "Pipeline 模型": [
            "Layout/YOLO/doclayout_yolo_docstructbench_imgsz1280_2501.pt",
            "MFD/YOLO/yolo_v8_ft.pt",
            "OCR/paddleocr_torch",
            "TabRec/SlanetPlus/slanet-plus.onnx",
            "TabRec/UnetStructure/unet.onnx",
        ],
        "VLM 模型": [
            "vlm",  # VLM 模型目录
        ]
    }
    
    all_ok = True
    for category, models in required_models.items():
        print(f"\n📦 {category}:")
        for model_path in models:
            full_path = MODELS_DIR / model_path
            if full_path.exists():
                if full_path.is_dir():
                    size = sum(f.stat().st_size for f in full_path.rglob('*') if f.is_file())
                    size_mb = size / (1024 * 1024)
                    print(f"  ✅ {model_path} ({size_mb:.1f} MB)")
                else:
                    size_mb = full_path.stat().st_size / (1024 * 1024)
                    print(f"  ✅ {model_path} ({size_mb:.1f} MB)")
            else:
                print(f"  ❌ {model_path} (缺失)")
                all_ok = False
    
    return all_ok

def create_config():
    """创建模型配置文件"""
    config_path = PROJECT_ROOT / "config" / "mineru.json"
    
    if config_path.exists():
        print(f"\n📝 配置文件已存在: {config_path}")
        return
    
    print(f"\n📝 创建配置文件: {config_path}")
    
    config_path.parent.mkdir(exist_ok=True)
    
    import json
    config = {
        "bucket_info": {},
        "latex-delimiter-config": {
            "display": {"left": "$$", "right": "$$"},
            "inline": {"left": "$", "right": "$"}
        },
        "llm-aided-config": {
            "title_aided": {
                "api_key": "",
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "model": "qwen2.5-32b-instruct",
                "enable": False
            }
        },
        "models-dir": {
            "pipeline": str(MODELS_DIR.absolute()),
            "vlm": str(MODELS_DIR.absolute())
        },
        "config_version": "1.3.0"
    }
    
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print("✅ 配置文件创建完成")

def main():
    parser = argparse.ArgumentParser(
        description='VLMiner 模型下载工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python download_models.py                      # 下载所有模型
  python download_models.py --pipeline-only      # 仅下载 Pipeline 模型
  python download_models.py --vlm-only           # 仅下载 VLM 模型
  python download_models.py --source modelscope  # 使用 ModelScope 源
  python download_models.py --verify-only        # 仅验证模型
        """
    )
    
    parser.add_argument('--pipeline-only', action='store_true',
                       help='仅下载 Pipeline 模式模型')
    parser.add_argument('--vlm-only', action='store_true',
                       help='仅下载 VLM 模式模型')
    parser.add_argument('--source', choices=['huggingface', 'modelscope'],
                       default='huggingface',
                       help='模型下载源 (默认: huggingface)')
    parser.add_argument('--verify-only', action='store_true',
                       help='仅验证模型文件，不下载')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("  VLMiner 模型下载工具")
    print("  Version: 2.0.0")
    print("=" * 70)
    
    # 设置环境
    setup_environment(args.source)
    
    # 仅验证模式
    if args.verify_only:
        verify_models()
        return
    
    # 下载模型
    success = True
    
    if args.vlm_only:
        success = download_vlm_models(args.source)
    elif args.pipeline_only:
        success = download_pipeline_models()
    else:
        # 下载所有模型
        pipeline_ok = download_pipeline_models()
        vlm_ok = download_vlm_models(args.source)
        success = pipeline_ok and vlm_ok
    
    # 验证下载结果
    if success:
        verify_models()
        create_config()
        
        print("\n" + "=" * 70)
        print("🎉 模型下载完成！")
        print("=" * 70)
        print("\n下一步:")
        print("  1. 运行 WebUI: python main.py --mode webui")
        print("  2. 运行 CLI: python main.py --mode cli --input your.pdf")
        print("\n配置文件: config/mineru.json")
        print(f"模型目录: {MODELS_DIR}")
    else:
        print("\n" + "=" * 70)
        print("❌ 模型下载失败，请检查网络连接或尝试其他下载源")
        print("=" * 70)
        sys.exit(1)

if __name__ == "__main__":
    main()

