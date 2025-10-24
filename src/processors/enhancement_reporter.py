"""Enhancement reporter for processing statistics"""

import json
import time
import logging
from pathlib import Path
from typing import Dict, Optional


class EnhancementReporter:
    """Generate detailed enhancement reports for PDF processing"""
    
    def __init__(self, output_dir: Path, logger: Optional[logging.Logger] = None):
        """
        Initialize enhancement reporter.
        
        Args:
            output_dir: Directory to save reports
            logger: Logger for output
        """
        self.output_dir = output_dir
        self.logger = logger or logging.getLogger(__name__)
        self.report_data = {
            'processing_summary': {},
            'element_details': [],
            'performance_metrics': {},
            'retry_statistics': {},
            'circuit_breaker_events': []
        }
        
    def add_element_result(self, element_type: str, element_id: str, status: str, 
                          processing_time: float = 0, error_message: str = None):
        """
        Add individual element processing result.
        
        Args:
            element_type: Type of element (image, table, formula, etc.)
            element_id: Unique element identifier
            status: Processing status ('success', 'failed', 'skipped', etc.)
            processing_time: Time taken to process (seconds)
            error_message: Error message if failed
        """
        self.report_data['element_details'].append({
            'element_type': element_type,
            'element_id': element_id,
            'status': status,  # 'success', 'failed', 'skipped', 'retried_success', 'circuit_breaker_blocked'
            'processing_time': processing_time,
            'error_message': error_message,
            'timestamp': time.time()
        })
    
    def add_performance_metric(self, metric_name: str, value: float):
        """
        Add performance metric.
        
        Args:
            metric_name: Name of metric
            value: Metric value
        """
        self.report_data['performance_metrics'][metric_name] = value
    
    def add_retry_statistics(self, retry_results: Dict):
        """
        Add retry queue statistics.
        
        Args:
            retry_results: Dictionary of retry results
        """
        self.report_data['retry_statistics'] = retry_results
    
    def add_circuit_breaker_event(self, event_type: str, details: Dict):
        """
        Add circuit breaker event.
        
        Args:
            event_type: Type of event
            details: Event details
        """
        self.report_data['circuit_breaker_events'].append({
            'event_type': event_type,
            'details': details,
            'timestamp': time.time()
        })
    
    def generate_summary(self):
        """Generate processing summary statistics"""
        elements = self.report_data['element_details']
        
        summary = {
            'total_elements': len(elements),
            'successful_elements': len([e for e in elements if e['status'] == 'success']),
            'failed_elements': len([e for e in elements if e['status'] == 'failed']),
            'retried_successful': len([e for e in elements if e['status'] == 'retried_success']),
            'circuit_breaker_blocked': len([e for e in elements if e['status'] == 'circuit_breaker_blocked']),
            'total_processing_time': sum(e['processing_time'] for e in elements),
            'average_processing_time': sum(e['processing_time'] for e in elements) / len(elements) if elements else 0
        }
        
        # Calculate success rate
        successful = summary['successful_elements'] + summary['retried_successful']
        summary['success_rate'] = (
            (successful / summary['total_elements']) * 100 
            if summary['total_elements'] > 0 
            else 0
        )
        
        self.report_data['processing_summary'] = summary
    
    def save_report(self, pdf_name: str):
        """
        Save detailed JSON report.
        
        Args:
            pdf_name: Name of PDF being processed
        """
        self.generate_summary()
        
        report_file = self.output_dir / f"{pdf_name}_enhancement_report.json"
        
        try:
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(self.report_data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"[Report] Enhancement report saved to {report_file}")
            
            # Also log summary to console
            summary = self.report_data['processing_summary']
            self.logger.info(
                f"[Summary] {summary['successful_elements']}/{summary['total_elements']} "
                f"elements successful ({summary['success_rate']:.1f}% success rate)"
            )
            
        except Exception as e:
            self.logger.error(f"[Error] Failed to save enhancement report: {e}")
    
    def get_summary(self) -> Dict:
        """
        Get processing summary.
        
        Returns:
            Dictionary containing processing summary
        """
        if not self.report_data['processing_summary']:
            self.generate_summary()
        return self.report_data['processing_summary']
    
    def get_failed_elements(self) -> list:
        """
        Get list of failed elements.
        
        Returns:
            List of failed element details
        """
        return [
            e for e in self.report_data['element_details'] 
            if e['status'] in ['failed', 'circuit_breaker_blocked']
        ]
    
    def get_retry_count(self) -> int:
        """
        Get count of retried elements.
        
        Returns:
            Number of elements that required retry
        """
        return len([
            e for e in self.report_data['element_details'] 
            if e['status'] == 'retried_success'
        ])

