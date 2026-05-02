"""
STEP 6: Integration wrapper to tie all testing, logging, and monitoring together
"""

from test_comprehensive_suite import run_all_tests
from logging_system import StructuredLogger, LogAnalyzer, PipelineLogger
from monitoring_system import MetricsCollector, Dashboard, AlertSystem
from analysis_tools import InsightsReport


class Step6Manager:
    """Integrated testing, logging, and monitoring system"""
    
    def __init__(self, log_dir: str = "logs"):
        """Initialize all Step 6 components"""
        
        # Logging
        self.structured_logger = StructuredLogger(log_dir)
        self.pipeline_logger = PipelineLogger(self.structured_logger)
        self.log_analyzer = LogAnalyzer(log_dir)
        
        # Monitoring
        self.metrics_collector = MetricsCollector()
        self.dashboard = Dashboard(self.metrics_collector)
        self.alert_system = AlertSystem()
        
        # Analysis
        self.insights = InsightsReport(log_dir)
    
    def run_tests(self):
        """Run comprehensive test suite"""
        print("\n" + "="*80)
        print("STEP 6: RUNNING COMPREHENSIVE TESTS")
        print("="*80)
        return run_all_tests()
    
    def log_pipeline_execution(self, session_id: str, result):
        """Log a pipeline execution"""
        self.pipeline_logger.log_pipeline_execution(session_id, result)
        
        # Record in metrics
        self.metrics_collector.record_query(
            session_id=session_id,
            processing_time_ms=result.total_processing_time_ms,
            success=result.should_generate_answer,
            confidence=result.confidence_level
        )
        
        # Check for alerts
        alerts = self.alert_system.evaluate_metric(
            'processing_time_ms',
            result.total_processing_time_ms
        )
    
    def display_dashboard(self):
        """Display monitoring dashboard"""
        self.dashboard.display()
    
    def generate_reports(self):
        """Generate all reports"""
        print("\n" + "="*80)
        print("GENERATING REPORTS")
        print("="*80)
        
        # Log analysis
        print("\nQuery Analysis:")
        queries = self.log_analyzer.analyze_queries()
        print(f"  Total queries: {queries.get('total_queries', 0)}")
        print(f"  Success rate: {queries.get('successful', 0)}/{queries.get('total_queries', 0)}")
        
        # Performance analysis
        print("\nPerformance Analysis:")
        perf = self.log_analyzer.analyze_performance()
        print(f"  Avg time: {perf.get('avg_time_ms', 0):.0f}ms")
        print(f"  P95 time: {perf.get('p95_time_ms', 0):.0f}ms")
        
        # Error analysis
        print("\nError Analysis:")
        errors = self.log_analyzer.analyze_errors()
        print(f"  Total errors: {errors.get('total_errors', 0)}")
        
        # Generate insights reports
        print("\nGenerating Insights Reports...")
        json_file = self.insights.generate_full_report()
        text_file = self.insights.generate_text_report()
        print(f"  JSON report: {json_file}")
        print(f"  Text report: {text_file}")


if __name__ == "__main__":
    print("Step 6 Manager - Integrated Testing, Logging, and Monitoring System")
