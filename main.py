#!/usr/bin/env python3
"""
VLMiner - Vision Language Model Enhanced PDF Processor
Main Entry Point
"""

import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

if __name__ == "__main__":
    print("=" * 70)
    print("  VLMiner - Vision Language Model Enhanced PDF Processor")
    print("  Version: 2.0.0")
    print("  Multi-VLM Architecture: MinerU 2.5 | Gemini | OpenAI")
    print("=" * 70)
    print()
    
    try:
        # 直接运行 WebUI
        import runpy
        runpy.run_module('src.webui.gradio_ui_v3', run_name='__main__')
    
    except KeyboardInterrupt:
        print("\n[Exit] User interrupted")
        sys.exit(0)
    except Exception as e:
        print(f"\n[Error] Failed to start: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

