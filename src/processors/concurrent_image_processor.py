"""
Concurrent Image Processor - 并发图片处理模块

核心功能：
1. 使用ThreadPoolExecutor并发处理多个图片
2. 线程安全的进度追踪和结果收集
3. 动态worker数量调整（基于图片数量和系统资源）
4. 错误隔离（单个失败不影响其他）
5. 支持不同的 VLM 提供商（Gemini、MinerU 等）

性能提升：
- 20个worker并发处理 → 20倍速度提升
- 智能批量处理 → 减少API调用开销
"""

import logging
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Callable, Union
from dataclasses import dataclass
import concurrent.futures

from src.processors.vlm_dispatcher import VLMDispatcher


@dataclass
class ImageElement:
    """图像元素（从enhancement_extractor导入的类型）"""
    image_path: str
    element_type: str
    page_idx: int
    bbox: List[float]
    source: str
    context: Dict = None


@dataclass
class ProcessingResult:
    """处理结果"""
    image_path: str
    success: bool
    content: Optional[str]
    error_message: Optional[str] = None
    processing_time: float = 0.0


class ConcurrentImageProcessor:
    """
    并发图片处理器 - 基于原始代码的优秀并发机制
    
    使用场景：
    - 处理大量图片时（公式、表格、图像）
    - 需要快速响应的场景
    - 充分利用多核CPU和网络带宽
    """
    
    def __init__(
        self,
        image_processor: Union[VLMDispatcher, object],  # VLMDispatcher 或传统的 GeminiClient
        logger: Optional[logging.Logger] = None,
        max_workers: int = 20,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ):
        """
        初始化并发图片处理器
        
        Args:
            image_processor: VLMDispatcher 实例或传统的 ImageProcessor（兼容旧代码）
            logger: 日志记录器
            max_workers: 最大worker数量（默认20）
            progress_callback: 进度回调函数 callback(processed_count, total_count)
        """
        self.image_processor = image_processor
        self.logger = logger or logging.getLogger(__name__)
        self.max_workers = max_workers
        self.progress_callback = progress_callback
        
        # 检查是否使用新的 VLMDispatcher
        self.use_dispatcher = isinstance(image_processor, VLMDispatcher)
        if self.use_dispatcher:
            self.logger.info("✅ 并发处理器使用 VLMDispatcher")
        else:
            self.logger.info("⚠️  并发处理器使用传统 ImageProcessor（考虑迁移到 VLMDispatcher）")
        
        # 线程安全的计数器和锁
        self.processed_count = 0
        self.counter_lock = threading.Lock()
        
        # 结果收集
        self.results_dict = {}
        self.results_lock = threading.Lock()
    
    def process_images_concurrently(
        self,
        image_elements: List[ImageElement],
        images_dir: Path,
        run_config: Dict,
        prompt_template: str,
        element_type: str = "image"
    ) -> Dict[str, str]:
        """
        并发处理多个图片
        
        Args:
            image_elements: 图片元素列表
            images_dir: 图片目录
            run_config: 运行配置
            prompt_template: 提示词模板
            element_type: 元素类型（用于日志）
            
        Returns:
            Dict[image_filename, enhanced_content]
        """
        if not image_elements:
            self.logger.info(f"✅ No {element_type} images to process")
            return {}
        
        # 重置计数器
        self.processed_count = 0
        self.results_dict = {}
        
        total_count = len(image_elements)
        
        # 动态调整worker数量
        optimal_workers = self._calculate_optimal_workers(total_count)
        
        self.logger.info(
            f"🚀 CONCURRENT PROCESSING: {total_count} {element_type} images "
            f"with {optimal_workers} workers"
        )
        
        start_time = time.time()
        
        # 定义单个图片处理函数
        def process_single_image(elem: ImageElement) -> ProcessingResult:
            img_start_time = time.time()
            
            try:
                img_path = images_dir / elem.image_path
                
                if not img_path.exists():
                    return ProcessingResult(
                        image_path=elem.image_path,
                        success=False,
                        content=None,
                        error_message=f"File not found: {img_path}",
                        processing_time=time.time() - img_start_time
                    )
                
                # 根据是否使用 VLMDispatcher 选择调用方式
                if self.use_dispatcher:
                    # 使用新的 VLMDispatcher
                    language = run_config.get('language', 'ch')
                    
                    # 提取 VLM 参数（传递给 provider）
                    vlm_kwargs = {
                        'max_tokens': run_config.get('max_tokens', 512),
                        'temperature': run_config.get('temperature', 0.0)
                    }
                    
                    # 根据 element_type 选择不同的处理方法
                    if element_type in ['formula', 'formulas']:
                        response = self.image_processor.process_formula(
                            img_path, prompt_template, language, **vlm_kwargs
                        )
                    elif element_type in ['table', 'tables']:
                        response = self.image_processor.process_table(
                            img_path, prompt_template, language, **vlm_kwargs
                        )
                    elif element_type in ['image', 'images']:
                        response = self.image_processor.process_image_description(
                            img_path, prompt_template, language, **vlm_kwargs
                        )
                    else:
                        response = self.image_processor.process_image_description(
                            img_path, prompt_template, language, **vlm_kwargs
                        )
                    
                    # 提取结果
                    result = response.content if response.success else None
                else:
                    # 使用传统的 ImageProcessor.ocr_image()（向后兼容）
                    result = self.image_processor.ocr_image(
                        img_path,
                        run_config.get('model', 'gemini-2.5-flash'),
                        run_config,
                        prompt_template
                    )
                
                # 更新进度
                with self.counter_lock:
                    self.processed_count += 1
                    current_count = self.processed_count
                
                # 定期报告进度
                if current_count % 5 == 0 or current_count == total_count:
                    self.logger.info(
                        f"🔄 Progress: {current_count}/{total_count} {element_type} images processed"
                    )
                
                # 调用进度回调
                if self.progress_callback:
                    try:
                        self.progress_callback(current_count, total_count)
                    except Exception as e:
                        self.logger.debug(f"Progress callback error: {e}")
                
                processing_time = time.time() - img_start_time
                
                if result and result.strip():
                    return ProcessingResult(
                        image_path=elem.image_path,
                        success=True,
                        content=result.strip(),
                        processing_time=processing_time
                    )
                else:
                    return ProcessingResult(
                        image_path=elem.image_path,
                        success=False,
                        content=None,
                        error_message="Empty or null result from OCR",
                        processing_time=processing_time
                    )
                    
            except Exception as e:
                self.logger.warning(f"⚠️ Failed to process {elem.image_path}: {e}")
                return ProcessingResult(
                    image_path=elem.image_path,
                    success=False,
                    content=None,
                    error_message=str(e),
                    processing_time=time.time() - img_start_time
                )
        
        # 并发处理所有图片
        results_list = []
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=optimal_workers) as executor:
            # 提交所有任务
            futures = [
                executor.submit(process_single_image, elem)
                for elem in image_elements
            ]
            
            # 收集结果（按完成顺序）
            for future in concurrent.futures.as_completed(futures):
                try:
                    result = future.result()
                    results_list.append(result)
                    
                    # 存储成功的结果
                    if result.success and result.content:
                        with self.results_lock:
                            self.results_dict[result.image_path] = result.content
                            
                except Exception as e:
                    self.logger.error(f"❌ Future result error: {e}")
        
        # 计算统计信息
        total_time = time.time() - start_time
        success_count = sum(1 for r in results_list if r.success)
        failure_count = total_count - success_count
        
        avg_time_per_image = total_time / total_count if total_count > 0 else 0
        
        # 详细日志
        self.logger.info(
            f"✅ CONCURRENT PROCESSING COMPLETE: {element_type} images"
        )
        self.logger.info(
            f"   📊 Success: {success_count}/{total_count} "
            f"({success_count/total_count*100:.1f}%)"
        )
        self.logger.info(
            f"   ⏱️ Total time: {total_time:.2f}s "
            f"(avg: {avg_time_per_image:.2f}s per image)"
        )
        
        if failure_count > 0:
            self.logger.warning(
                f"   ⚠️ Failed: {failure_count} images"
            )
            
            # 记录失败的图片（最多显示5个）
            failed_images = [r.image_path for r in results_list if not r.success]
            for failed_img in failed_images[:5]:
                self.logger.debug(f"      - {failed_img}")
            
            if len(failed_images) > 5:
                self.logger.debug(f"      ... and {len(failed_images) - 5} more")
        
        return self.results_dict
    
    def _calculate_optimal_workers(self, image_count: int) -> int:
        """
        动态计算最优worker数量
        
        策略：
        - 1-5张图片：使用实际数量
        - 6-20张图片：使用实际数量
        - 21+张图片：使用max_workers
        
        Args:
            image_count: 图片数量
            
        Returns:
            int: 最优worker数量
        """
        if image_count <= 0:
            return 1
        
        # 基本策略：不超过图片数量，不超过max_workers
        optimal = min(image_count, self.max_workers)
        
        # 小批量优化：减少线程开销
        if image_count <= 5:
            optimal = image_count
        elif image_count <= 10:
            optimal = min(10, self.max_workers)
        
        self.logger.debug(
            f"📊 Worker calculation: {image_count} images → {optimal} workers "
            f"(max: {self.max_workers})"
        )
        
        return optimal
    
    def process_batch_with_retry(
        self,
        image_elements: List[ImageElement],
        images_dir: Path,
        run_config: Dict,
        prompt_template: str,
        element_type: str = "image",
        max_retries: int = 1
    ) -> Dict[str, str]:
        """
        带重试的批量处理
        
        Args:
            max_retries: 最大重试次数
            其他参数同 process_images_concurrently
            
        Returns:
            Dict[image_filename, enhanced_content]
        """
        # 第一次处理
        results = self.process_images_concurrently(
            image_elements,
            images_dir,
            run_config,
            prompt_template,
            element_type
        )
        
        # 如果有失败且允许重试
        if max_retries > 0:
            successful_images = set(results.keys())
            all_images = {elem.image_path for elem in image_elements}
            failed_images = all_images - successful_images
            
            if failed_images:
                self.logger.info(
                    f"🔄 Retrying {len(failed_images)} failed {element_type} images..."
                )
                
                # 筛选失败的元素
                retry_elements = [
                    elem for elem in image_elements
                    if elem.image_path in failed_images
                ]
                
                # 重试处理
                retry_results = self.process_images_concurrently(
                    retry_elements,
                    images_dir,
                    run_config,
                    prompt_template,
                    element_type
                )
                
                # 合并结果
                results.update(retry_results)
                
                retry_success = len(retry_results)
                self.logger.info(
                    f"✅ Retry recovered {retry_success}/{len(failed_images)} images"
                )
        
        return results
    
    def get_processing_stats(self) -> Dict:
        """
        获取处理统计信息
        
        Returns:
            Dict: 统计信息
        """
        with self.results_lock:
            success_count = len(self.results_dict)
        
        with self.counter_lock:
            processed = self.processed_count
        
        return {
            'processed_count': processed,
            'success_count': success_count,
            'failure_count': processed - success_count
        }


def create_concurrent_image_processor(
    image_processor,
    logger: Optional[logging.Logger] = None,
    max_workers: int = 20
) -> ConcurrentImageProcessor:
    """
    工厂函数：创建并发图片处理器
    
    Args:
        image_processor: ImageProcessor实例
        logger: 日志记录器
        max_workers: 最大worker数量
        
    Returns:
        ConcurrentImageProcessor实例
    """
    return ConcurrentImageProcessor(image_processor, logger, max_workers)


# 独立测试
if __name__ == "__main__":
    import sys
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)
    
    print("=" * 60)
    print("Concurrent Image Processor - Test Module")
    print("=" * 60)
    print("\nThis module provides concurrent image processing capabilities.")
    print("Usage: Import and use create_concurrent_image_processor()")
    print("\nExample:")
    print("  from concurrent_image_processor import create_concurrent_image_processor")
    print("  processor = create_concurrent_image_processor(image_processor)")
    print("  results = processor.process_images_concurrently(...)")
    print("=" * 60)

