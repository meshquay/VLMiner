"""Error handling utilities including circuit breaker pattern"""

import time
from typing import Set, Dict, Callable, Any


class CircuitBreaker:
    """
    Circuit breaker pattern for failing operations.
    
    States:
    - CLOSED: Normal operation, requests pass through
    - OPEN: Too many failures, requests fail immediately
    - HALF_OPEN: Testing recovery, limited requests pass through
    """
    
    def __init__(self, failure_threshold: int = 5, recovery_timeout: int = 300):
        """
        Initialize circuit breaker.
        
        Args:
            failure_threshold: Number of failures before opening circuit
            recovery_timeout: Seconds to wait before attempting recovery
        """
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failure_count = 0
        self.last_failure_time = 0
        self.state = "CLOSED"  # CLOSED, OPEN, HALF_OPEN
        self.failed_elements: Set[str] = set()
        self.element_failure_counts: Dict[str, int] = {}  # Track per-element failures
    
    def call(self, operation_key: str, operation_func: Callable, *args, **kwargs) -> Any:
        """
        Execute operation through circuit breaker.
        
        Args:
            operation_key: Unique identifier for operation
            operation_func: Function to execute
            *args, **kwargs: Arguments for operation_func
            
        Returns:
            Result from operation_func
            
        Raises:
            Exception: If circuit is OPEN or operation fails
        """
        if self.state == "OPEN":
            if time.time() - self.last_failure_time > self.recovery_timeout:
                self.state = "HALF_OPEN"
            else:
                raise Exception(f"Circuit breaker OPEN for {operation_key}")
        
        try:
            result = operation_func(*args, **kwargs)
            if self.state == "HALF_OPEN":
                self.state = "CLOSED"
                self.failure_count = 0
            return result
        except Exception as e:
            self.record_failure(operation_key)
            raise e
    
    def record_failure(self, element_key: str):
        """
        Record failure for specific element.
        
        Args:
            element_key: Identifier for failed element
        """
        self.failure_count += 1
        self.last_failure_time = time.time()
        self.failed_elements.add(element_key)
        
        # Track per-element failure count
        self.element_failure_counts[element_key] = self.element_failure_counts.get(element_key, 0) + 1
        
        # Open circuit if threshold exceeded
        if self.failure_count >= self.failure_threshold:
            self.state = "OPEN"
    
    def is_failed_element(self, element_key: str) -> bool:
        """Check if element has failed before"""
        return element_key in self.failed_elements
    
    def get_element_failure_count(self, element_key: str) -> int:
        """Get failure count for specific element"""
        return self.element_failure_counts.get(element_key, 0)
    
    def reset(self):
        """Reset circuit breaker to initial state"""
        self.failure_count = 0
        self.last_failure_time = 0
        self.state = "CLOSED"
        self.failed_elements.clear()
        self.element_failure_counts.clear()

