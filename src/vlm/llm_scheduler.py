"""
本地 LLM 并发调度器

根据显存自动调整并发量，避免 OOM
适用于 MinerU VLM、Qwen-VL 等本地视觉语言模型
"""

import threading
import torch
from typing import Optional, Callable, Any
from loguru import logger
import time


class LLMScheduler:
    """
    本地 LLM 并发调度器
    
    功能：
    1. 单例模式：确保整个进程只加载一个模型实例
    2. 线程安全：使用锁保护模型访问
    3. 队列管理：限制同时推理的请求数量
    4. 显存监控：动态调整并发量
    
    使用示例:
        scheduler = LLMScheduler.get_instance()
        result = scheduler.infer(image, task_type='formula')
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(
        self,
        model_loader: Optional[Callable] = None,
        max_concurrent: Optional[int] = None,
        vram_threshold: float = 0.85,
        **model_kwargs
    ):
        """
        初始化 LLM 调度器
        
        Args:
            model_loader: 模型加载函数（返回 predictor）
            max_concurrent: 最大并发数（None=自动根据显存计算）
            vram_threshold: 显存使用阈值（0-1）
            **model_kwargs: 传递给 model_loader 的参数
        """
        # 避免重复初始化
        if hasattr(self, '_initialized') and self._initialized:
            return
        
        self.model_loader = model_loader
        self.model_kwargs = model_kwargs
        self.vram_threshold = vram_threshold
        
        # 模型实例（延迟加载）
        self._predictor = None
        self._model_lock = threading.Lock()
        
        # 并发控制
        self._semaphore = None
        self._max_concurrent = max_concurrent
        
        # 显存信息
        self._vram_gb = self._get_vram_gb()
        
        # 自动计算并发数
        if self._max_concurrent is None:
            self._max_concurrent = self._calculate_optimal_concurrent()
        
        self._semaphore = threading.Semaphore(self._max_concurrent)
        
        # 统计信息
        self._total_requests = 0
        self._active_requests = 0
        self._active_lock = threading.Lock()
        
        self._initialized = True
        
        logger.info(f"🚀 LLM 调度器初始化完成")
        logger.info(f"   显存: {self._vram_gb:.1f} GB")
        logger.info(f"   最大并发: {self._max_concurrent}")
    
    @classmethod
    def get_instance(cls, **kwargs):
        """获取单例实例"""
        if cls._instance is None:
            cls._instance = cls(**kwargs)
        return cls._instance
    
    def _get_vram_gb(self) -> float:
        """获取显存大小（GB）"""
        try:
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                vram_bytes = props.total_memory
                vram_gb = vram_bytes / (1024 ** 3)
                return vram_gb
            else:
                logger.warning("CUDA 不可用，使用默认值")
                return 8.0
        except Exception as e:
            logger.warning(f"无法获取显存信息: {e}，使用默认值")
            return 8.0
    
    def _calculate_optimal_concurrent(self) -> int:
        """
        根据显存计算最优并发数
        
        规则：
        - MinerU VLM (1.2B, fp16): ~2.4GB/instance
        - 预留 2GB 给 CUDA context
        - 每个推理请求额外 ~0.5GB（激活值、KV cache）
        
        公式：max_concurrent = (VRAM * threshold - base_memory - model_memory) / per_request_memory
        """
        base_memory = 2.0  # CUDA context + 其他
        model_memory = 2.4  # MinerU VLM 模型本身
        per_request_memory = 0.5  # 每个推理请求的额外显存
        
        available = self._vram_gb * self.vram_threshold - base_memory - model_memory
        
        if available <= 0:
            logger.warning(f"显存不足以加载模型！建议至少 6GB 显存")
            return 1
        
        max_concurrent = int(available / per_request_memory)
        max_concurrent = max(1, min(max_concurrent, 8))  # 限制在 1-8
        
        logger.debug(
            f"显存计算: {self._vram_gb:.1f}GB * {self.vram_threshold} "
            f"- {base_memory}GB - {model_memory}GB = {available:.1f}GB 可用"
        )
        logger.debug(f"最优并发: {max_concurrent} ({available:.1f}GB / {per_request_memory}GB)")
        
        return max_concurrent
    
    def _load_model(self):
        """延迟加载模型（线程安全）"""
        if self._predictor is not None:
            return
        
        with self._model_lock:
            # 双重检查
            if self._predictor is not None:
                return
            
            logger.info("⏳ 加载 MinerU VLM 模型...")
            start_time = time.time()
            
            try:
                if self.model_loader is None:
                    # 默认加载器
                    from mineru.backend.vlm.vlm_analyze import ModelSingleton
                    self._predictor = ModelSingleton().get_model(
                        backend='transformers',
                        model_path=None,
                        server_url=None,
                        **self.model_kwargs
                    )
                else:
                    self._predictor = self.model_loader(**self.model_kwargs)
                
                elapsed = time.time() - start_time
                logger.success(f"✅ 模型加载完成 ({elapsed:.2f}s)")
                
                # 记录实际显存使用
                if torch.cuda.is_available():
                    allocated = torch.cuda.memory_allocated(0) / (1024 ** 3)
                    reserved = torch.cuda.memory_reserved(0) / (1024 ** 3)
                    logger.info(f"   显存占用: {allocated:.2f}GB (保留: {reserved:.2f}GB)")
                
            except Exception as e:
                logger.error(f"❌ 模型加载失败: {e}")
                raise
    
    def infer(self, *args, **kwargs) -> Any:
        """
        执行推理（并发安全）
        
        Args:
            *args, **kwargs: 传递给 predictor 的参数
            
        Returns:
            推理结果
        """
        # 确保模型已加载
        if self._predictor is None:
            self._load_model()
        
        # 获取信号量（限制并发）
        with self._semaphore:
            with self._active_lock:
                self._active_requests += 1
                self._total_requests += 1
                active = self._active_requests
                total = self._total_requests
            
            logger.debug(f"🔄 推理请求 #{total} (活跃: {active}/{self._max_concurrent})")
            
            try:
                start_time = time.time()
                
                # 调用模型推理
                result = self._predictor.batch_two_step_extract(*args, **kwargs)
                
                elapsed = time.time() - start_time
                logger.debug(f"✅ 推理完成 #{total} ({elapsed:.2f}s)")
                
                return result
                
            except Exception as e:
                logger.error(f"❌ 推理失败 #{total}: {e}")
                raise
                
            finally:
                with self._active_lock:
                    self._active_requests -= 1
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        with self._active_lock:
            return {
                'total_requests': self._total_requests,
                'active_requests': self._active_requests,
                'max_concurrent': self._max_concurrent,
                'vram_gb': self._vram_gb,
                'model_loaded': self._predictor is not None
            }
    
    def reset(self):
        """重置调度器（清除模型）"""
        with self._model_lock:
            if self._predictor is not None:
                logger.info("🧹 清理模型资源")
                del self._predictor
                self._predictor = None
                
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    logger.info("✅ 显存已释放")

