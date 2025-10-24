"""parallel_formula_enhancer.py
--------------------------------------------------------------------
Utility helper to post-process text content and enhance engineering
formulas with Gemini in parallel.  It does *not* touch the original
PDF-processing pipeline – you can import and use it wherever you want
(inside MinerU, a notebook, or a quick CLI wrapper).

Example
-------
from parallel_formula_enhancer import FormulaParallelEnhancer

# pdf_proc is an existing PDFProcessor instance – we only need its
# `call_gemini()` and optional `_clean_latex_formula()` helpers.
cleaner = FormulaParallelEnhancer(call_gemini_func=pdf_proc.call_gemini,
                                  clean_latex_func=pdf_proc._clean_latex_formula)

new_text = cleaner.enhance_content(old_text, run_config)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Dict, List, Tuple
import re
import threading
import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------
# Helper class
# ---------------------------------------------------------------------
class FormulaParallelEnhancer:
    """Enhance engineering formulas in a piece of text using Gemini.

    The class is agnostic of the surrounding MinerU codebase – it only
    needs two callables:
      • *call_gemini_func(model_name, messages, run_config)* → str | None
      • *clean_latex_func(str) -> str*  (optional)

    Both are available on MinerU's PDFProcessor instance, so you can pass
    them directly.  Any other object with the same signature works too.
    """

    # Regex patterns copied (lightly simplified) from the original single-
    # threaded implementation.  They look for common formula shapes in
    # Chinese engineering documents.
    _FORMULA_PATTERNS: List[str] = [
        r"\$([^$]{1,200})\$",  # Inline LaTeX delimited with $ … $
        r"(σ\w{0,5}\s*[=≤≥<>]\s*[\d\.\s]{1,30})",
        r"(τ\w{0,5}\s*[=≤≥<>]\s*[\d\.\s]{1,30})",
        r"(F\w{0,5}\s*[=≤≥<>]\s*[\d\.\s]{1,30})",
        r"(M\w{0,5}\s*[=≤≥<>]\s*[\d\.\s]{1,30})",
        r"(验算[:：]\s*.{1,50})",
        r"(公式\s*\([^)]{1,10}\).{0,30})",
        r"([≤≥<>=]\s*[\d\.]{1,10}\s*[a-zA-Z/²³]{0,10})",
    ]

    _PROMPT_TEMPLATE: str = (
        "请将以下工程公式转换为标准的LaTeX格式。要求：\n\n"
        "1. **标准符号**: 使用标准的工程符号\n"
        "   - σ (应力) 用 \\sigma\n"
        "   - τ (剪应力) 用 \\tau\n"
        "   - ≤ 用 \\leq\n"
        "   - ≥ 用 \\geq\n"
        "   - ² 用 ^{2}\n\n"
        "2. **单位处理**: 单位用 \\mathrm{} 包围，如 MPa→\\mathrm{MPa}\n\n"
        "3. **定义符号**: 使用 := 或 = 而不是带引号的符号\n\n"
        "4. **数值格式**: 确保数字格式正确，去除多余符号\n\n"
        "原始公式: {formula}\n\n"
        "请只输出清理后的LaTeX格式公式，不要包含解释。"
    )

    def __init__(
        self,
        call_gemini_func: Callable[[str, List[Dict], Dict], str | None],
        clean_latex_func: Callable[[str], str] | None = None,
        model_name: str = "gemini-2.5-flash",
        max_workers: int = 20,
        max_formulas_global: int = 3,
        logger_: logging.Logger | None = None,
    ) -> None:
        self.call_gemini = call_gemini_func
        self.clean_latex = clean_latex_func or (lambda x: x)
        self.model_name = model_name
        self.max_workers = max_workers
        self.max_formulas_global = max_formulas_global
        self.logger = logger_ or logger

    # ------------------------------------------------------------------
    def enhance_content(self, content: str, run_config: Dict) -> str:
        """Find formulas inside *content* and enhance them using Gemini."""
        # 1. Collect unique candidate formulas (keep order)
        formulas: List[str] = []
        seen: set[str] = set()
        for pattern in self._FORMULA_PATTERNS:
            try:
                matches = re.findall(pattern, content, re.IGNORECASE)
            except re.error as regex_err:
                self.logger.warning("Invalid regex pattern %s – %s", pattern, regex_err)
                continue
            for m in matches:
                f_txt = m if isinstance(m, str) else (m[0] if m else "")
                if (
                    f_txt
                    and 3 < len(f_txt) < 300  # sanity bounds
                    and f_txt not in seen
                ):
                    formulas.append(f_txt.strip())
                    seen.add(f_txt)
            if len(formulas) >= self.max_formulas_global:
                break

        if not formulas:
            self.logger.debug("No formulas found – skipping enhancement")
            return content

        formulas = formulas[: self.max_formulas_global]
        self.logger.info("Enhancing %d formulas in parallel …", len(formulas))

        # 2. Fire off Gemini calls in parallel
        lock = threading.Lock()
        replacements: List[Tuple[str, str]] = []

        def worker(orig_formula: str) -> None:
            prompt = self._PROMPT_TEMPLATE.format(formula=orig_formula)
            messages = [{"role": "user", "content": prompt}]
            try:
                reply = self.call_gemini(self.model_name, messages, run_config) or ""
                cleaned = self.clean_latex(reply.strip()) if reply.strip() else None
            except Exception as exc:
                self.logger.warning("Gemini call failed for formula '%s…': %s", orig_formula[:40], exc)
                cleaned = None
            if cleaned:
                with lock:
                    replacements.append((orig_formula, cleaned))

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            list(pool.map(worker, formulas))  # wait for all

        # 3. Apply replacements one-by-one to *content*
        for orig, cleaned in replacements:
            # Preserve inline vs display math by seeing how the original was wrapped
            is_inline = orig.startswith("$") and orig.endswith("$")
            new_tex = f"${cleaned}$" if is_inline else f"${cleaned}$"
            content = content.replace(orig, new_tex, 1)

        self.logger.info("Enhanced %d/%d formulas", len(replacements), len(formulas))
        return content 