#!/usr/bin/env python3
"""
处理单个PDF文件，不过项目升级后没更新了，可能有bug
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Import core patches
from utils import timm_patch  # Auto-applies on import
from utils import parallel_formula_enhancer

# TODO: Import main processor after migration
# from processors.dual_pipeline_processor import DualPipelineProcessor

def main():
    """Main entry point"""
    if len(sys.argv) < 2:
        print("Usage: python scripts/run_processing.py <pdf_file>")
        print("\nExample:")
        print("  python scripts/run_processing.py input.pdf")
        sys.exit(1)
    
    pdf_path = Path(sys.argv[1])
    
    if not pdf_path.exists():
        print(f"❌ Error: File not found: {pdf_path}")
        sys.exit(1)
    
    print(f"📄 Processing: {pdf_path}")
    print("⚠️  Main processor not yet migrated")
    print("   See MIGRATION_TODOLIST.md for migration progress")
    print("")
    print("✅ Core utilities loaded successfully:")
    print("   - timm_patch")
    print("   - parallel_formula_enhancer")
    print("")
    print("Next steps:")
    print("  1. Migrate PDFProcessor class")
    print("  2. Migrate Gemini integration")
    print("  3. Test with sample PDF")

if __name__ == "__main__":
    main()

