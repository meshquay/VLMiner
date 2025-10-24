"""Crash monitoring and process health monitoring utilities"""

import sys
import signal
import atexit
import logging
import time
import threading
import traceback
from datetime import datetime
from typing import Optional

# Try to import psutil for system monitoring (optional)
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    print("[Warning] psutil not available - system monitoring limited")
    PSUTIL_AVAILABLE = False


class CrashMonitor:
    """Comprehensive crash monitoring and recovery system"""
    
    def __init__(self, log_file_path="pdf_processor_crash.log"):
        """
        Initialize crash monitor.
        
        Args:
            log_file_path: Path to crash log file
        """
        self.log_file_path = log_file_path
        self.crash_count = 0
        self.start_time = datetime.now()
        self.last_heartbeat = datetime.now()
        self.monitoring_active = True
        self.logger = logging.getLogger("CrashMonitor")
        
        # Setup crash log file
        self._setup_crash_logging()
        
        # Register signal handlers
        self._register_signal_handlers()
        
        # Register exit handler
        atexit.register(self._on_exit)
        
        # Start monitoring thread if psutil is available
        if PSUTIL_AVAILABLE:
            self.monitor_thread = threading.Thread(target=self._monitor_process, daemon=True)
            self.monitor_thread.start()
        
        self.log_info("[OK] Crash monitor initialized")
    
    def _setup_crash_logging(self):
        """Setup dedicated crash logging"""
        try:
            # Create crash log handler
            crash_handler = logging.FileHandler(self.log_file_path, mode='a', encoding='utf-8')
            crash_formatter = logging.Formatter(
                '%(asctime)s | CRASH_MONITOR | %(levelname)s | %(message)s'
            )
            crash_handler.setFormatter(crash_formatter)
            self.logger.addHandler(crash_handler)
            self.logger.setLevel(logging.INFO)
            
            # Also add console output for immediate visibility
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(crash_formatter)
            self.logger.addHandler(console_handler)
            
        except Exception as e:
            print(f"[Warning] Failed to setup crash logging: {e}")
    
    def _register_signal_handlers(self):
        """Register handlers for common crash signals"""
        def signal_handler(signum, frame):
            try:
                signal_name = (
                    signal.Signals(signum).name 
                    if hasattr(signal, 'Signals') 
                    else f"SIG_{signum}"
                )
                self.log_crash(f"[SIGNAL] RECEIVED: {signal_name} ({signum})")
                self._dump_stack_trace(frame)
                self._emergency_cleanup()
                sys.exit(1)
            except:
                print(f"[CRITICAL] Signal {signum} received, emergency exit")
                sys.exit(1)
        
        # Register for common crash signals (platform-specific)
        signals_to_handle = []
        if hasattr(signal, 'SIGTERM'):
            signals_to_handle.append(signal.SIGTERM)
        if hasattr(signal, 'SIGINT'):
            signals_to_handle.append(signal.SIGINT)
        
        for sig in signals_to_handle:
            try:
                signal.signal(sig, signal_handler)
            except (OSError, ValueError):
                # Some signals might not be available on all platforms
                pass
    
    def _monitor_process(self):
        """Monitor process health in background thread"""
        while self.monitoring_active:
            try:
                # Update heartbeat
                self.last_heartbeat = datetime.now()
                
                if PSUTIL_AVAILABLE:
                    # Check memory usage
                    process = psutil.Process()
                    memory_info = process.memory_info()
                    memory_mb = memory_info.rss / 1024 / 1024
                    
                    # Log warning if memory usage is very high (>4GB)
                    if memory_mb > 4096:
                        self.log_warning(f"[HIGH MEMORY] {memory_mb:.1f} MB")
                    
                    # Check CPU usage
                    cpu_percent = process.cpu_percent()
                    if cpu_percent > 90:
                        self.log_warning(f"[HIGH CPU] {cpu_percent:.1f}%")
                    
                    # Log heartbeat every 5 minutes
                    uptime = datetime.now() - self.start_time
                    if uptime.total_seconds() % 300 < 5:  # Every 5 minutes
                        self.log_info(
                            f"[Heartbeat] Uptime {uptime}, "
                            f"Memory {memory_mb:.1f}MB, CPU {cpu_percent:.1f}%"
                        )
                
                time.sleep(5)  # Check every 5 seconds
                
            except Exception as e:
                self.log_error(f"[Monitor Error] {e}")
                time.sleep(10)  # Wait longer on error
    
    def _dump_stack_trace(self, frame=None):
        """Dump detailed stack trace for crash analysis"""
        try:
            self.log_crash("[STACK TRACE]")
            if frame:
                stack_trace = traceback.format_stack(frame)
            else:
                stack_trace = traceback.format_stack()
            
            for line in stack_trace:
                self.log_crash(f"  {line.strip()}")
                
        except Exception as e:
            self.log_error(f"[Failed to dump stack trace] {e}")
    
    def _emergency_cleanup(self):
        """Emergency cleanup before crash"""
        try:
            self.log_crash("[EMERGENCY CLEANUP] Attempting to save state...")
            
            # Try to save any critical state here
            # Add specific cleanup code based on your application needs
            
            self.log_crash("[OK] Emergency cleanup completed")
            
        except Exception as e:
            self.log_error(f"[Emergency cleanup failed] {e}")
    
    def _on_exit(self):
        """Called when program exits normally"""
        self.monitoring_active = False
        uptime = datetime.now() - self.start_time
        self.log_info(f"[EXIT] Total uptime {uptime}, Crashes: {self.crash_count}")
    
    def log_crash(self, message):
        """Log crash-level messages"""
        self.crash_count += 1
        self.logger.error(f"[CRASH #{self.crash_count}] {message}")
    
    def log_error(self, message):
        """Log error messages"""
        self.logger.error(message)
    
    def log_warning(self, message):
        """Log warning messages"""
        self.logger.warning(message)
    
    def log_info(self, message):
        """Log info messages"""
        self.logger.info(message)
    
    def handle_exception(self, exc_type, exc_value, exc_traceback):
        """Handle uncaught exceptions"""
        if issubclass(exc_type, KeyboardInterrupt):
            # Handle Ctrl+C gracefully
            self.log_info("[KEYBOARD INTERRUPT] User requested exit")
            return
        
        # Log the crash
        self.log_crash(f"UNCAUGHT EXCEPTION: {exc_type.__name__}: {exc_value}")
        
        # Dump full traceback
        self.log_crash("[FULL TRACEBACK]")
        tb_lines = traceback.format_exception(exc_type, exc_value, exc_traceback)
        for line in tb_lines:
            self.log_crash(f"  {line.strip()}")
        
        # Emergency cleanup
        self._emergency_cleanup()


# Global crash monitor instance
_crash_monitor: Optional[CrashMonitor] = None


def setup_crash_monitoring(log_file_path="pdf_processor_crash.log") -> CrashMonitor:
    """
    Setup global crash monitoring.
    
    Args:
        log_file_path: Path to crash log file
        
    Returns:
        CrashMonitor instance
    """
    global _crash_monitor
    
    if _crash_monitor is None:
        _crash_monitor = CrashMonitor(log_file_path)
        
        # Install exception handler
        sys.excepthook = _crash_monitor.handle_exception
        
        _crash_monitor.log_info("[OK] Crash monitoring setup complete")
    
    return _crash_monitor


def get_crash_monitor() -> Optional[CrashMonitor]:
    """Get the global crash monitor instance"""
    return _crash_monitor


def monitored_function_wrapper(func):
    """
    Decorator to wrap functions with crash monitoring.
    
    Usage:
        @monitored_function_wrapper
        def my_function():
            ...
    """
    def wrapper(*args, **kwargs):
        monitor = get_crash_monitor()
        if monitor:
            monitor.log_info(f"[Function Start] {func.__name__}")
        
        try:
            result = func(*args, **kwargs)
            
            if monitor:
                monitor.log_info(f"[Function Complete] {func.__name__}")
            
            return result
            
        except Exception as e:
            if monitor:
                monitor.log_error(f"[Function Error] {func.__name__}: {e}")
                monitor._dump_stack_trace()
            raise
    
    return wrapper

