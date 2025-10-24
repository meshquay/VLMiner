"""
Formula Processor - 公式处理模块

负责处理文档中的数学公式，包括检测、清理和 LaTeX 转换。
"""

import re
import logging
from typing import Optional, Dict
from pathlib import Path


class FormulaProcessor:
    """公式处理器 - 使用 GeminiClient 进行公式识别和清理"""
    
    def __init__(self, gemini_client, logger: Optional[logging.Logger] = None):
        """
        初始化公式处理器
        
        Args:
            gemini_client: GeminiClient 实例
            logger: 日志记录器
        """
        self.gemini_client = gemini_client
        self.logger = logger if logger else logging.getLogger(__name__)
        
        # 公式检测模式
        self.formula_patterns = [
            # LaTeX 双美元符号公式
            r'(\$\$[^$]{1,200}\$\$)',
            # LaTeX 单美元符号公式
            r'(\$[^$]{1,200}\$)',
            # 工程计算 (σ, τ, F, M 等)
            r'(σ\w{0,5}\s*[=≤≥<>]\s*[\d\.\s]{1,30})',
            r'(τ\w{0,5}\s*[=≤≥<>]\s*[\d\.\s]{1,30})',
            r'(F\w{0,5}\s*[=≤≥<>]\s*[\d\.\s]{1,30})',
            r'(M\w{0,5}\s*[=≤≥<>]\s*[\d\.\s]{1,30})',
            # 验算和公式引用
            r'(验算[:：]\s*.{1,50})',
            r'(公式\s*\([^)]{1,10}\).{0,30})',
            # 数学表达式
            r'([≤≥<>=]\s*[\d\.]{1,10}\s*[a-zA-Z/²³]{0,10})',
        ]
    
    def process_formulas(self, content: str, run_config: Dict) -> str:
        """
        处理内容中的公式
        
        Args:
            content: 文档内容
            run_config: 运行配置
            
        Returns:
            str: 处理后的内容
        """
        if not run_config.get('formula_processing', True):
            self.logger.info("📊 Formula processing disabled in config")
            return content
        
        try:
            self.logger.info("🧮 Processing formulas with Gemini...")
            
            # 安全限制
            if len(content) > 1000000:
                self.logger.warning(f"⚠️ Content too large ({len(content)} chars), skipping formula processing")
                return content
            
            # Step 1: 预处理（修复明显的格式问题）
            cleaned_content = self.fix_corruption_patterns(content)
            
            # Step 2: 检测并处理公式
            enhanced_content = self._detect_and_enhance_formulas(cleaned_content, run_config)
            
            return enhanced_content
            
        except Exception as e:
            self.logger.error(f"❌ Error in formula processing: {e}")
            return content
    
    def _detect_and_enhance_formulas(self, content: str, run_config: Dict) -> str:
        """检测并使用 Gemini 增强公式"""
        enhanced_content = content
        all_formulas = []
        max_formulas = 3  # 限制为3个公式，避免API过度使用和卡顿
        
        self.logger.info(f"🔍 Scanning for formulas (max: {max_formulas})...")
        
        # Step 1: 收集所有匹配的公式
        for pattern in self.formula_patterns:
            if len(all_formulas) >= max_formulas * 3:  # 收集更多候选，但限制总数
                break
            
            try:
                matches = re.findall(pattern, enhanced_content, re.IGNORECASE)
                self.logger.debug(f"Pattern {pattern[:30]}... found {len(matches)} matches")
                
                for match in matches:
                    if len(all_formulas) >= max_formulas * 3:
                        break
                    
                    # 提取公式文本
                    if isinstance(match, tuple):
                        formula_text = next((m for m in match if m), "")
                    else:
                        formula_text = match
                    
                    if formula_text and 3 < len(formula_text) < 300:  # 长度过滤
                        all_formulas.append(formula_text.strip())
                    
            except Exception as e:
                self.logger.warning(f"⚠️ Error in pattern matching: {e}")
                continue
        
        # Step 2: 去重
        unique_formulas = []
        seen = set()
        for formula in all_formulas:
            if formula not in seen and len(formula.strip()) > 3:
                unique_formulas.append(formula.strip())
                seen.add(formula)
        
        if not unique_formulas:
            self.logger.info("✅ No formulas found to process")
            return enhanced_content
        
        # Step 3: 限制处理数量
        formulas_to_process = unique_formulas[:max_formulas]
        self.logger.info(f"🧮 Found {len(unique_formulas)} unique formulas, processing {len(formulas_to_process)}...")
        
        # Step 4: 处理每个公式
        processed_count = 0
        for idx, formula_text in enumerate(formulas_to_process, 1):
            if processed_count >= 5:  # 额外的安全限制
                self.logger.warning("⚠️ Reached processing limit")
                break
            
            try:
                self.logger.info(f"🔄 Processing formula {idx}/{len(formulas_to_process)}: {formula_text[:50]}...")
                
                # 使用 Gemini 处理公式
                if self.gemini_client:
                    response = self.gemini_client.process_formula(
                        formula_content=formula_text,
                        run_config=run_config
                    )
                    
                    if response.success and response.content:
                        # 清理 LaTeX
                        cleaned_latex = self.clean_latex(response.content)
                        
                        # 替换原始公式（只替换第一次出现）
                        if cleaned_latex and cleaned_latex != formula_text:
                            enhanced_content = enhanced_content.replace(
                                formula_text,
                                f"$${cleaned_latex}$$",
                                1
                            )
                            processed_count += 1
                            self.logger.info(f"✅ Enhanced formula {processed_count}: {cleaned_latex[:50]}...")
                        else:
                            self.logger.debug(f"⏭️ Skipped formula (no change or empty)")
                    else:
                        self.logger.warning(f"⚠️ Gemini failed: {response.error_message}")
                    
            except Exception as e:
                self.logger.warning(f"⚠️ Error processing formula: {e}")
                continue
        
        if processed_count > 0:
            self.logger.info(f"✅ Successfully enhanced {processed_count} formulas")
        else:
            self.logger.info("ℹ️ No formulas were enhanced")
        
        return enhanced_content
    
    def fix_corruption_patterns(self, content: str) -> str:
        """
        修复公式中的常见格式问题（保守处理）
        
        Args:
            content: 原始内容
            
        Returns:
            str: 修复后的内容
        """
        if not content or len(content.strip()) == 0:
            return content
        
        try:
            fixed_content = content
            
            # 修复 1: 双美元符号间多余空格 ($ $ text $ $ → $$text$$)
            try:
                fixed_content = re.sub(r'\$\s+\$([^$]+?)\$\s+\$', r'$$\1$$', fixed_content, count=5)
            except Exception as e:
                self.logger.debug(f"⚠️ Error in dollar fix: {e}")
            
            # 修复 2: 过多的反斜杠 (\\\\\\\\\ → \\)
            try:
                fixed_content = re.sub(r'\\{8,}', r'\\\\', fixed_content, count=10)
            except Exception as e:
                self.logger.debug(f"⚠️ Error in backslash fix: {e}")
            
            self.logger.debug("✅ Applied safe formula preprocessing")
            return fixed_content
            
        except Exception as e:
            self.logger.error(f"❌ Error in formula fixing: {e}")
            return content
    
    def clean_latex(self, formula: str) -> str:
        """
        清理 LaTeX 公式（保守处理）
        
        Args:
            formula: 原始 LaTeX 公式
            
        Returns:
            str: 清理后的公式
        """
        if not formula:
            return formula
        
        try:
            # 1. 移除外层美元符号
            cleaned = formula.strip('$').strip()
            
            # 2. 清理运算符周围的多余空格
            try:
                cleaned = re.sub(r'\s{3,}([=+\-*/])\s{3,}', r' \1 ', cleaned, count=10)
            except Exception as e:
                self.logger.debug(f"⚠️ Error in operator spacing: {e}")
            
            # 3. 移除首尾空格
            cleaned = cleaned.strip()
            
            self.logger.debug("✅ Applied safe LaTeX cleanup")
            return cleaned
            
        except Exception as e:
            self.logger.error(f"❌ Error in LaTeX cleanup: {e}")
            return formula


# 工厂函数
def create_formula_processor(gemini_client, logger: Optional[logging.Logger] = None) -> FormulaProcessor:
    """创建 FormulaProcessor 实例"""
    return FormulaProcessor(gemini_client, logger)


# 独立测试
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Mock GeminiClient for testing
    class MockGeminiClient:
        def process_formula(self, formula_content, run_config):
            from dataclasses import dataclass
            @dataclass
            class Response:
                success: bool
                content: str
            return Response(success=True, content=f"\\text{{Processed: }}{formula_content}")
    
    # 创建处理器
    mock_client = MockGeminiClient()
    processor = FormulaProcessor(mock_client, logger)
    
    # 测试内容
    test_content = """
    这是一个测试文档。
    
    公式1: $$E = mc^2$$
    
    公式2: $F = ma$
    
    验算：σ = 100 MPa
    
    结束。
    """
    
    # 测试处理
    result = processor.process_formulas(test_content, {'formula_processing': True, 'max_formulas': 10})
    print("=" * 60)
    print("Original:")
    print(test_content)
    print("=" * 60)
    print("Processed:")
    print(result)
    print("=" * 60)
    
    # 测试清理
    dirty_formula = "  E = m c ^ 2  "
    clean_formula = processor.clean_latex(dirty_formula)
    print(f"Clean: '{dirty_formula}' → '{clean_formula}'")

