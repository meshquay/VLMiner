"""Asynchronous processing utilities for failed elements"""

import time
import queue
import threading
import logging
from typing import Dict, Optional, Set
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

try:
    from ..models.results import RetryableTask
    from .error_handling import CircuitBreaker
except ImportError:
    # Fallback for direct execution
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from models.results import RetryableTask
    from utils.error_handling import CircuitBreaker


class AsyncFallbackProcessor:
    """
    Non-blocking background processor for failed elements.
    Prevents main processing interruption by handling failures asynchronously.
    """
    
    def __init__(self, processor_instance, logger, max_workers: int = 10):
        """
        Initialize async fallback processor.
        
        Args:
            processor_instance: Main processor instance
            logger: Logger for output
            max_workers: Maximum background workers
        """
        self.processor = processor_instance
        self.logger = logger
        self.max_workers = max_workers
        self.completed_tasks = {}      # task_id -> enhanced_content
        self.failed_tasks = {}         # task_id -> error_message
        self.pending_tasks = set()     # task_ids currently being processed
        self.executor = None
        self.is_running = False
        self.completion_events = {}    # task_id -> threading.Event
        self.fallback_start_time = {}  # task_id -> start_time for performance tracking
    
    def start(self):
        """Start the background fallback processor pool"""
        if not self.is_running:
            self.is_running = True
            self.executor = ThreadPoolExecutor(
                max_workers=self.max_workers, 
                thread_name_prefix="FallbackWorker"
            )
            self.logger.info(f"[OK] NON-BLOCKING FALLBACK: Started with {self.max_workers} workers")
    
    def stop(self):
        """Stop the background fallback processor"""
        self.is_running = False
        if self.executor:
            try:
                self.executor.shutdown(wait=True)
            except TypeError:
                # Fallback for older Python versions
                self.executor.shutdown()
        self.logger.info("[OK] AsyncFallbackProcessor stopped")
    
    def submit_failed_element(self, element_id: str, element_type: str, 
                            element_data: Dict, run_config: Dict) -> str:
        """
        Submit failed element to background processing without blocking.
        
        Args:
            element_id: Unique element identifier
            element_type: Type of element (image, formula, table, text)
            element_data: Element data dictionary
            run_config: Processing configuration
            
        Returns:
            task_id for tracking completion
        """
        task_id = f"{element_type}_{element_id}_{int(time.time() * 1000)}"
        
        # Create completion event for this task
        completion_event = threading.Event()
        self.completion_events[task_id] = completion_event
        self.pending_tasks.add(task_id)
        self.fallback_start_time[task_id] = time.time()
        
        # Submit to background executor immediately - NO BLOCKING
        if self.executor and self.is_running:
            future = self.executor.submit(
                self._process_fallback_element, 
                task_id, element_type, element_data, run_config
            )
            future.add_done_callback(lambda f: self._handle_completion(task_id, f))
            
            self.logger.info(
                f"[Fallback] {element_type} element {element_id} -> background (task: {task_id})"
            )
        else:
            # Fallback not available, mark as failed immediately
            self.failed_tasks[task_id] = "Fallback processor not running"
            completion_event.set()
            self.pending_tasks.discard(task_id)
        
        return task_id
    
    def _process_fallback_element(self, task_id: str, element_type: str, 
                                  element_data: Dict, run_config: Dict) -> Optional[str]:
        """Process a single element in background thread pool"""
        try:
            self.logger.info(f"[Background] Starting {element_type} task {task_id}")
            
            if element_type == 'image':
                return self._fallback_process_image(element_data, run_config)
            elif element_type in ['formula', 'inline_equation', 'interline_equation', 'equation']:
                return self._fallback_process_formula(element_data, run_config)
            elif element_type == 'table':
                return self._fallback_process_table(element_data, run_config)
            elif element_type == 'text':
                return self._fallback_process_text(element_data, run_config)
            else:
                self.logger.warning(f"Unknown element type for fallback: {element_type}")
                return None
                
        except Exception as e:
            self.logger.error(f"[Background Error] Task {task_id} failed: {e}")
            return None
    
    def _fallback_process_image(self, element_data: Dict, run_config: Dict) -> Optional[str]:
        """Simple image processing using only MinerU data"""
        try:
            element_id = element_data.get('element_id', 'unknown')
            img_path = element_data.get('img_path', element_data.get('image_path', ''))
            
            if img_path and Path(img_path).exists():
                img_name = Path(img_path).name
                return f"![Image_{element_id}]({img_name})"
            
            return f"![Image_{element_id}]"
            
        except Exception as e:
            self.logger.error(f"Image processing failed: {e}")
            element_id = element_data.get('element_id', 'unknown')
            return f"![Image_{element_id}_ERROR]"
    
    def _fallback_process_formula(self, element_data: Dict, run_config: Dict) -> Optional[str]:
        """Simple formula processing using only MinerU data"""
        try:
            element_id = element_data.get('element_id', 'unknown')
            
            # Get basic formula content from MinerU
            formula_text = element_data.get('latex', element_data.get('text', ''))
            
            if formula_text and formula_text.strip():
                cleaned = self._clean_formula_locally(formula_text)
                return f"${cleaned}$"
            
            return f"$[Formula_{element_id}]$"
                    
        except Exception as e:
            self.logger.error(f"Formula processing failed: {e}")
            element_id = element_data.get('element_id', 'unknown')
            return f"$[Formula_{element_id}_ERROR]$"
    
    def _fallback_process_table(self, element_data: Dict, run_config: Dict) -> Optional[str]:
        """Simple table processing using only MinerU data"""
        try:
            element_id = element_data.get('element_id', 'unknown')
            
            # Get basic table content from MinerU
            table_content = element_data.get('html', element_data.get('text', ''))
            
            if table_content and table_content.strip():
                formatted = self._format_text_table_locally(table_content)
                return formatted
            
            return f"[Table_{element_id}]"
                    
        except Exception as e:
            self.logger.error(f"Table processing failed: {e}")
            element_id = element_data.get('element_id', 'unknown')
            return f"[Table_{element_id}_ERROR]"
    
    def _fallback_process_text(self, element_data: Dict, run_config: Dict) -> Optional[str]:
        """Simple text processing"""
        try:
            return element_data.get('text', element_data.get('content', ''))
        except Exception as e:
            self.logger.error(f"Text processing failed: {e}")
            return ""
    
    def _clean_formula_locally(self, formula_text: str) -> str:
        """Fast local formula cleaning - NO API CALLS"""
        if not formula_text:
            return formula_text
        
        # Basic LaTeX cleaning
        cleaned = formula_text.strip()
        cleaned = cleaned.replace('$', '')  # Remove existing dollar signs
        cleaned = cleaned.strip()
        
        return cleaned
    
    def _format_text_table_locally(self, table_content: str) -> str:
        """Fast local table formatting"""
        if not table_content:
            return table_content
        
        # Basic table formatting
        lines = table_content.strip().split('\n')
        if lines:
            return '\n'.join(f"| {line} |" for line in lines)
        return table_content
    
    def _handle_completion(self, task_id: str, future):
        """Handle task completion callback"""
        try:
            result = future.result()
            if result:
                self.completed_tasks[task_id] = result
                elapsed = time.time() - self.fallback_start_time.get(task_id, 0)
                self.logger.info(f"[OK] Fallback completed {task_id} in {elapsed:.2f}s")
            else:
                self.failed_tasks[task_id] = "Processing returned None"
                self.logger.warning(f"[Failed] Fallback task {task_id} returned None")
        except Exception as e:
            self.failed_tasks[task_id] = str(e)
            self.logger.error(f"[Error] Fallback task {task_id} failed: {e}")
        finally:
            # Signal completion
            if task_id in self.completion_events:
                self.completion_events[task_id].set()
            self.pending_tasks.discard(task_id)
    
    def is_task_complete(self, task_id: str) -> bool:
        """Check if task is complete"""
        return task_id in self.completed_tasks or task_id in self.failed_tasks
    
    def get_task_result(self, task_id: str) -> Optional[str]:
        """Get result of completed task"""
        return self.completed_tasks.get(task_id)


class AsyncRetryQueue:
    """Background retry system for failed elements"""
    
    def __init__(self, processor_instance, logger):
        """
        Initialize async retry queue.
        
        Args:
            processor_instance: Main processor instance
            logger: Logger for output
        """
        self.processor = processor_instance
        self.logger = logger
        self.retry_queue = queue.Queue()
        self.running = False
        self.worker_thread = None
        self.circuit_breaker = CircuitBreaker()
        self.retry_results = {}
        
        # Initialize the non-blocking fallback processor
        self.fallback_processor = AsyncFallbackProcessor(processor_instance, logger)
        
    def start(self):
        """Start the background retry worker and fallback processor"""
        if not self.running:
            self.running = True
            self.worker_thread = threading.Thread(target=self._retry_worker, daemon=True)
            self.worker_thread.start()
            
            # Start the non-blocking fallback processor
            self.fallback_processor.start()
            
            self.logger.info("[OK] Async retry queue + non-blocking fallback started")
    
    def stop(self):
        """Stop the background retry worker and fallback processor"""
        self.running = False
        if self.worker_thread:
            self.worker_thread.join(timeout=5)
        
        # Stop the fallback processor
        self.fallback_processor.stop()
    
    def add_retry_task(self, task: RetryableTask):
        """Add a failed task to the retry queue"""
        if not self.circuit_breaker.is_failed_element(task.task_id):
            task.calculate_next_retry()
            self.retry_queue.put(task)
            self.logger.info(
                f"[Retry] Added {task.task_type} task {task.task_id} "
                f"(attempt {task.attempt_count}/{task.max_attempts})"
            )
    
    def _retry_worker(self):
        """Background worker that processes retry queue"""
        while self.running:
            try:
                # Get task with timeout to allow for graceful shutdown
                try:
                    task = self.retry_queue.get(timeout=1)
                except queue.Empty:
                    continue
                
                # Check if it's time to retry
                if not task.should_retry():
                    # Put it back if not ready yet
                    self.retry_queue.put(task)
                    time.sleep(1)
                    continue
                
                # Attempt retry through circuit breaker
                try:
                    success = self.circuit_breaker.call(
                        task.task_id,
                        self._execute_retry_task,
                        task
                    )
                    
                    if success:
                        self.retry_results[task.task_id] = {
                            'status': 'success',
                            'attempts': task.attempt_count,
                            'task_type': task.task_type
                        }
                        self.logger.info(
                            f"[OK] Retry successful for {task.task_type} task {task.task_id} "
                            f"after {task.attempt_count} attempts"
                        )
                    else:
                        # Retry failed, check if we should try again
                        if task.attempt_count < task.max_attempts:
                            self.add_retry_task(task)
                        else:
                            self.retry_results[task.task_id] = {
                                'status': 'failed_max_attempts',
                                'attempts': task.attempt_count,
                                'task_type': task.task_type
                            }
                            self.logger.warning(
                                f"[Failed] Max retry attempts reached for {task.task_type} "
                                f"task {task.task_id}"
                            )
                
                except Exception as e:
                    self.retry_results[task.task_id] = {
                        'status': 'circuit_breaker_open',
                        'attempts': task.attempt_count,
                        'task_type': task.task_type,
                        'error': str(e)
                    }
                    self.logger.warning(
                        f"[Blocked] Circuit breaker blocked retry for {task.task_type} "
                        f"task {task.task_id}: {e}"
                    )
                    
            except Exception as e:
                self.logger.error(f"[Error] in retry worker: {e}")
                time.sleep(1)
    
    def _execute_retry_task(self, task: RetryableTask) -> bool:
        """
        Execute the actual retry operation.
        
        Note: This is a placeholder. Real implementation would call
        processor methods based on task_type.
        """
        # TODO: Implement actual retry logic when processor is migrated
        self.logger.warning(f"Retry execution not yet implemented for {task.task_type}")
        return False
    
    def get_retry_statistics(self) -> Dict:
        """Get statistics about retry operations"""
        total = len(self.retry_results)
        successful = sum(1 for r in self.retry_results.values() if r['status'] == 'success')
        failed = sum(1 for r in self.retry_results.values() if r['status'] == 'failed_max_attempts')
        blocked = sum(1 for r in self.retry_results.values() if r['status'] == 'circuit_breaker_open')
        
        return {
            'total_retries': total,
            'successful': successful,
            'failed': failed,
            'blocked': blocked,
            'success_rate': (successful / total * 100) if total > 0 else 0
        }

