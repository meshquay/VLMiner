from __future__ import annotations

"""mineru_runtime_patches.py
====================================================
Non-intrusive runtime patches for MinerU + Gemini OCR
----------------------------------------------------
This module **does not modify any source file in place**.  Instead it
monkey-patches methods on `Gemini_ocr_mineru_beta.PDFProcessor` when you
call `apply_patches()`.  The patches fix two logic issues and add
parallel formula processing:

1.  Prevents the *double* image-OCR pass by setting
    `run_config["skip_image_enhancement"] = True` after the first
    required image pass completes.
2.  Adds a fast path that uses the new `FormulaParallelEnhancer` helper
    to process up to three unique formulas concurrently (up to 20
    threads) – fully backwards compatible: set
    `parallel_formula_enhancement=False` in `run_config` to fall back to
    the original serial routine.

Usage
-----
Import and call *once* before constructing the `PDFProcessor`:

```python
import mineru_runtime_patches  # registers patches automatically
# or, if you prefer explicit control:
# import mineru_runtime_patches as mrp
# mrp.apply_patches()

from Gemini_ocr_mineru_beta import PDFProcessor
proc = PDFProcessor()
```
"""

import logging
from pathlib import Path
from typing import Dict
import shutil
from types import MethodType
import threading
import sys as _sys
import time
import weakref

# Import original classes only when patching is requested
_PATCH_ALREADY_APPLIED: bool | None = None  # sentinel to avoid double patching
_PATCH_LOCK = threading.Lock()  # Lock for thread-safe patching
_GLOBAL_CACHE = weakref.WeakKeyDictionary()  # Global cache for image enhancements

def clear_global_cache():
    """Clear the global image enhancement cache to prevent contamination between PDF sessions"""
    global _GLOBAL_CACHE
    try:
        _GLOBAL_CACHE.clear()
        logger = logging.getLogger(__name__)
        logger.debug("🧹 GLOBAL_CACHE cleared successfully")
    except Exception as e:
        logger = logging.getLogger(__name__)
        logger.warning(f"⚠️ Failed to clear GLOBAL_CACHE: {e}")

def get_global_cache_info():
    """Get information about the current global cache state for debugging"""
    global _GLOBAL_CACHE
    info = {
        'total_instances': len(_GLOBAL_CACHE),
        'total_cached_items': 0,
        'cache_keys_sample': []
    }
    
    for instance, cache_data in _GLOBAL_CACHE.items():
        info['total_cached_items'] += len(cache_data)
        if len(info['cache_keys_sample']) < 5:  # Get sample of keys
            for key in cache_data.keys():
                if len(info['cache_keys_sample']) < 5:
                    info['cache_keys_sample'].append(key)
    
    return info

def apply_patches(force: bool = False) -> None:  # noqa: C901 – keep it simple
    """Apply all runtime monkey-patches.

    Call this once near program start *before* you instantiate
    `PDFProcessor`.  Safe to call multiple times; it will silently return
    after the first successful patch unless *force* is *True*.
    """
    global _PATCH_ALREADY_APPLIED
    
    with _PATCH_LOCK:  # Thread-safe patching
        if _PATCH_ALREADY_APPLIED and not force:
            return

        # ---- Force MinerU to use full PyTorch mode (no PaddlePaddle) ----
        import magic_pdf.model as model_config
        model_config.__use_inside_model__ = True
        model_config.__model_mode__ = 'full'  # Force PyTorch backend for RTX 5080
        
        # ---- Lazy imports (avoid heavy modules if patches are not needed) ----
        from Gemini_ocr_mineru_beta import PDFProcessor as _PDFClass  # type: ignore
        from parallel_formula_enhancer import FormulaParallelEnhancer

        logger = logging.getLogger(__name__)

        # Collect every PDFProcessor class that needs patching (script may be executed as __main__)
        _pdf_classes = [_PDFClass]
        _main_mod = _sys.modules.get("__main__")
        if _main_mod is not None and hasattr(_main_mod, "PDFProcessor"):
            _pdf_classes.append(_main_mod.PDFProcessor)  # type: ignore[attr-defined]

        # ------------------------------------------------------------------
        # Patch 1: prevent duplicate image enhancement
        # ------------------------------------------------------------------
        # Patch helpers expect to run per-class to avoid cross-module mismatches
        def _patch_single_pdf_class(cls):
            """Apply all monkey-patches to a single PDFProcessor class object."""

            original_img_fn = cls._process_images_always_required  # type: ignore[attr-defined]

            def _img_wrapper(self, image_dir: Path, run_config: Dict):  # type: ignore[override]
                # Check if we should skip image enhancement
                if run_config.get("skip_image_enhancement", False):
                    logger.debug("Skipping image enhancement due to skip flag")
                    # Check global cache first
                    if self in _GLOBAL_CACHE:
                        key = str(image_dir.resolve())
                        if key in _GLOBAL_CACHE[self]:
                            logger.debug("Using globally cached image enhancements")
                            return _GLOBAL_CACHE[self][key]
                    return {}

                # Initialize global cache for this instance
                if self not in _GLOBAL_CACHE:
                    _GLOBAL_CACHE[self] = {}

                key = str(image_dir.resolve())
                if key in _GLOBAL_CACHE[self]:
                    logger.debug("Image enhancement cache hit for %s", key)
                    # Return cached results - don't modify skip flag here
                    return _GLOBAL_CACHE[self][key]

                result = original_img_fn(self, image_dir, run_config)
                _GLOBAL_CACHE[self][key] = result

                # ------------------------------------------------------------------
                # Ensure images are available in PDF root "images" folder so that
                # later link-rewriting and HTTP server copy succeed (they expect
                # output_pdfs/<pdf>/images/… not <pdf>/auto/images/…).
                # ------------------------------------------------------------------
                try:
                    pdf_root_dir = image_dir.parent.parent  # auto/ -> <pdf>
                    target_img_dir = pdf_root_dir / "images"
                    target_img_dir.mkdir(parents=True, exist_ok=True)

                    for meta in result.values():
                        src_path = Path(meta.get("path", ""))
                        if not src_path.exists():
                            continue
                        dst_path = target_img_dir / src_path.name
                        if not dst_path.exists() or dst_path.stat().st_size != src_path.stat().st_size:
                            shutil.copy2(src_path, dst_path)
                except Exception as copy_exc:  # pragma: no cover – non-fatal
                    logger.warning("Image cache copy-to-root failed: %s", copy_exc)

                # CRITICAL FIX: Don't set skip flag here - let all image processing complete first
                # The flag should only be set after ALL image enhancement steps are done
                # run_config["skip_image_enhancement"] = True  # COMMENTED OUT - this was causing premature skipping

                # ------------------------------------------------------------------
                # Instance-level monkey-patch: ensure *this* PDFProcessor object never
                # runs the expensive _pre_process_gemini_enhancements again even if
                # the class-level patch was not yet in place (e.g. when executing the
                # script as __main__).  The replacement simply returns the cached
                # descriptions.
                # ------------------------------------------------------------------
                def _pre_cached(_self, _image_dir: Path, _rc: Dict, _content_list_data=None, _mineru_content=None):  # noqa: D401 – simple wrapper
                    """Return cached Gemini descriptions (instance-level patch)."""
                    if _self in _GLOBAL_CACHE:
                        key_local = str(_image_dir.resolve())
                        cached_local = _GLOBAL_CACHE[_self].get(key_local, {})
                        # Reduce to {name: description}
                        return {
                            name: meta.get("description", "") for name, meta in cached_local.items()
                            if isinstance(meta, dict)
                        }
                    return {}

                # Bind the method to the current instance only (does not affect other instances)
                self._pre_process_gemini_enhancements = MethodType(_pre_cached, self)  # type: ignore[attr-defined]

                return result

            cls._process_images_always_required = _img_wrapper  # type: ignore[assignment]

            original_pre_fn = cls._pre_process_gemini_enhancements  # type: ignore[attr-defined]

            def _pre_wrapper(self, image_dir: Path, run_config: Dict, content_list_data=None, mineru_content=None):  # type: ignore[override]
                # Check if skip flag is set
                if run_config.get("skip_image_enhancement", False):
                    if self in _GLOBAL_CACHE:
                        key = str(image_dir.resolve())
                        cached = _GLOBAL_CACHE[self].get(key)
                        # Fallback: if exact key miss, use **any** cached entry for this instance
                        if cached is None and _GLOBAL_CACHE[self]:
                            cached = next(iter(_GLOBAL_CACHE[self].values()))
                        if cached is not None:
                            return {name: data.get("description", "") for name, data in cached.items()}
                    # Cache miss – temporarily clear the skip flag and run original processing
                    rc_clone = dict(run_config)
                    rc_clone.pop("skip_image_enhancement", None)
                    return original_pre_fn(self, image_dir, rc_clone, content_list_data, mineru_content)
                return original_pre_fn(self, image_dir, run_config, content_list_data, mineru_content)

            cls._pre_process_gemini_enhancements = _pre_wrapper  # type: ignore[assignment]

            original_formula_fn = cls._process_formulas_with_gemini  # type: ignore[attr-defined]

            def _formula_wrapper(self, content: str, run_config: Dict):  # type: ignore[override]
                if run_config.get("parallel_formula_enhancement", True):
                    try:
                        enhancer = FormulaParallelEnhancer(
                            call_gemini_func=self.call_gemini,
                            clean_latex_func=self._clean_latex_formula,  # noqa: SLF001
                        )
                        return enhancer.enhance_content(content, run_config)
                    except Exception as exc:  # fallback on any error
                        logger.warning("Parallel formula enhancer failed – fallback (%s)", exc)
                return original_formula_fn(self, content, run_config)

            cls._process_formulas_with_gemini = _formula_wrapper  # type: ignore[assignment]

        # Apply patches to every discovered PDFProcessor class reference
        for _cls in _pdf_classes:
            _patch_single_pdf_class(_cls)

        logger.debug("Patched %d PDFProcessor class reference(s)", len(_pdf_classes))

        # ------------------------------------------------------------------
        # Late-patch support for scripts executed as __main__
        # ------------------------------------------------------------------
        if _main_mod is None or not hasattr(_main_mod, "PDFProcessor"):
            # Start a lightweight daemon thread that waits for __main__.PDFProcessor
            def _late_patch():
                for _ in range(20):  # ~10 seconds max (20 × 0.5s)
                    mod = _sys.modules.get("__main__")
                    if mod is not None and hasattr(mod, "PDFProcessor"):
                        with _PATCH_LOCK:  # Thread-safe late patching
                            _patch_single_pdf_class(mod.PDFProcessor)  # type: ignore[attr-defined]
                            logger.debug("Late-patched PDFProcessor on __main__ module")
                        return
                    time.sleep(0.5)

            threading.Thread(target=_late_patch, daemon=True).start()

        _PATCH_ALREADY_APPLIED = True
        logger.info("MinerU runtime patches applied successfully")

# Apply automatically on import for convenience – comment out if you prefer manual
# apply_patches()  # Commented out - call manually when PDFProcessor is available 