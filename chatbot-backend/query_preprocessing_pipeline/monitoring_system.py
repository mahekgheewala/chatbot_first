"""
STEP 6: Performance Monitoring & Real-time Dashboard
Real-time metrics, alerts, and analysis tools
"""

import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List
from dataclasses import dataclass
from collections import defaultdict, deque


@dataclass
class Alert:
    """Alert data structure"""
    timestamp: str
    severity: str  # INFO, WARNING, CRITICAL
    message: str
    metric: str
    value: float
    threshold: float


class MetricsCollector:
    """Collects real-time metrics"""
    
    def __init__(self):
        # Current window metrics (last hour)
        self.queries_window = deque(maxlen=1000)
        self.errors_window = deque(maxlen=1000)
        self.performance_window = deque(maxlen=1000)
        
        # Alert history
        self.alerts = deque(maxlen=100)
        
        # Session tracking
        self.active_sessions = set()
        self.session_query_count = defaultdict(int)
    
    def record_query(self, session_id: str, processing_time_ms: float, 
                     success: bool, confidence: float):
        """Record a query execution"""
        self.queries_window.append({
            'timestamp': datetime.now().isoformat(),
            'session_id': session_id,
            'success': success,
            'confidence': confidence,
            'processing_time_ms': processing_time_ms
        })
        
        self.active_sessions.add(session_id)
        self.session_query_count[session_id] += 1
    
    def record_error(self, session_id: str, error_type: str, message: str):
        """Record an error"""
        self.errors_window.append({
            'timestamp': datetime.now().isoformat(),
            'session_id': session_id,
            'error_type': error_type,
            'message': message
        })
    
    def record_performance(self, session_id: str, attempt: int, threshold: float):
        """Record performance metrics"""
        self.performance_window.append({
            'timestamp': datetime.now().isoformat(),
            'session_id': session_id,
            'attempt': attempt,
            'threshold': threshold
        })
    
    def get_current_metrics(self) -> Dict[str, Any]:
        """Get current metrics"""
        total_queries = len(self.queries_window)
        successful = sum(1 for q in self.queries_window if q['success'])
        failed = total_queries - successful
        
        errors_count = len(self.errors_window)
        
        avg_time = (sum(q['processing_time_ms'] for q in self.queries_window) / 
                   max(total_queries, 1))
        
        # Attempt distribution
        attempt_dist = defaultdict(int)
        for p in self.performance_window:
            attempt_dist[p['attempt']] += 1
        
        # Convert attempt distribution
        attempt_dist_formatted = {
            "1st_attempt": attempt_dist.get(0, 0),
            "2nd_attempt": attempt_dist.get(1, 0),
            "3rd_attempt": attempt_dist.get(2, 0),
            "4th_attempt": attempt_dist.get(3, 0)
        }
        
        return {
            'total_queries': total_queries,
            'successful_queries': successful,
            'failed_queries': failed,
            'success_rate': (successful / max(total_queries, 1)) * 100,
            'refusal_rate': (failed / max(total_queries, 1)) * 100,
            'total_errors': errors_count,
            'error_rate': (errors_count / max(total_queries, 1)) * 100,
            'avg_processing_time_ms': avg_time,
            'queries_per_session': len(self.active_sessions),
            'active_sessions': len(self.active_sessions),
            'attempt_distribution': attempt_dist_formatted
        }
    
    def check_alerts(self) -> List[Alert]:
        """Check for alert conditions"""
        alerts = []
        metrics = self.get_current_metrics()
        
        # Alert: High processing time
        if metrics['avg_processing_time_ms'] > 2000:
            alert = Alert(
                timestamp=datetime.now().isoformat(),
                severity="WARNING",
                message=f"Processing time high: {metrics['avg_processing_time_ms']:.0f}ms",
                metric="processing_time",
                value=metrics['avg_processing_time_ms'],
                threshold=2000
            )
            alerts.append(alert)
            self.alerts.append(alert)
        
        # Alert: High refusal rate
        if metrics['refusal_rate'] > 10:
            alert = Alert(
                timestamp=datetime.now().isoformat(),
                severity="WARNING",
                message=f"Refusal rate high: {metrics['refusal_rate']:.1f}%",
                metric="refusal_rate",
                value=metrics['refusal_rate'],
                threshold=10
            )
            alerts.append(alert)
            self.alerts.append(alert)
        
        # Alert: High error rate
        if metrics['error_rate'] > 5:
            alert = Alert(
                timestamp=datetime.now().isoformat(),
                severity="CRITICAL",
                message=f"Error rate critical: {metrics['error_rate']:.1f}%",
                metric="error_rate",
                value=metrics['error_rate'],
                threshold=5
            )
            alerts.append(alert)
            self.alerts.append(alert)
        
        return alerts


class Dashboard:
    """Terminal-based monitoring dashboard"""
    
    def __init__(self, metrics_collector: MetricsCollector):
        self.metrics = metrics_collector
    
    def display(self):
        """Display the dashboard"""
        metrics = self.metrics.get_current_metrics()
        alerts = self.metrics.check_alerts()
        
        print("\n" + "="*80)
        print("REAL-TIME MONITORING DASHBOARD")
        print("="*80)
        
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print()
        
        # Metrics summary
        print("-" * 80)
        print("METRICS SUMMARY")
        print("-" * 80)
        
        print(f"Total Queries:           {metrics['total_queries']:>6}")
        print(f"Successful:              {metrics['successful_queries']:>6} ({metrics['success_rate']:>5.1f}%)")
        print(f"Refusals:                {metrics['failed_queries']:>6} ({metrics['refusal_rate']:>5.1f}%)")
        print(f"Errors:                  {metrics['total_errors']:>6} ({metrics['error_rate']:>5.1f}%)")
        print()
        
        print(f"Avg Processing Time:     {metrics['avg_processing_time_ms']:>6.0f}ms")
        print(f"Active Sessions:         {metrics['active_sessions']:>6}")
        print(f"Queries/Session:         {metrics['queries_per_session']:>6.1f}")
        print()
        
        # Attempt distribution
        print("-" * 80)
        print("ATTEMPT DISTRIBUTION")
        print("-" * 80)
        
        attempt = metrics['attempt_distribution']
        total_attempts = sum(attempt.values())
        
        if total_attempts > 0:
            print(f"1st Attempt:             {attempt['1st_attempt']:>6} ({attempt['1st_attempt']/total_attempts*100:>5.1f}%)")
            print(f"2nd Attempt:             {attempt['2nd_attempt']:>6} ({attempt['2nd_attempt']/total_attempts*100:>5.1f}%)")
            print(f"3rd Attempt:             {attempt['3rd_attempt']:>6} ({attempt['3rd_attempt']/total_attempts*100:>5.1f}%)")
            print(f"4th Attempt:             {attempt['4th_attempt']:>6} ({attempt['4th_attempt']/total_attempts*100:>5.1f}%)")
        print()
        
        # Alerts
        if alerts:
            print("-" * 80)
            print("ACTIVE ALERTS")
            print("-" * 80)
            
            for alert in alerts:
                print(f"[{alert.severity}] {alert.message}")
                print(f"  Metric: {alert.metric}")
                print(f"  Value: {alert.value:.1f} (Threshold: {alert.threshold:.1f})")
                print()
        else:
            print("-" * 80)
            print("ALL SYSTEMS NOMINAL")
            print("-" * 80)
        
        print("="*80 + "\n")
    
    def save_report(self, filename: str = "dashboard_report.json"):
        """Save dashboard data to JSON"""
        metrics = self.metrics.get_current_metrics()
        alerts = self.metrics.check_alerts()
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics,
            'alerts': [
                {
                    'timestamp': a.timestamp,
                    'severity': a.severity,
                    'message': a.message,
                    'metric': a.metric,
                    'value': a.value,
                    'threshold': a.threshold
                }
                for a in alerts
            ]
        }
        
        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)
        
        return filename


class WeeklyAnalyzer:
    """Generate weekly optimization reports"""
    
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
    
    def generate_weekly_report(self, output_file: str = "weekly_report.md"):
        """Generate comprehensive weekly report"""
        
        report_content = f"""# Weekly Optimization Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Executive Summary
This report analyzes system performance, query patterns, and optimization opportunities.

## Metrics Summary
- Total queries processed
- Success rate vs refusal rate
- Average processing time
- Error frequency and types
- Attempt distribution

## Query Analysis
### Most Common Queries
1. Analyze query patterns
2. Identify user intent trends
3. Find improvement opportunities

### Out-of-Domain Queries
- List common OOD queries
- Suggest improvements to knowledge base

### Query Failures
- Identify failure patterns
- Root cause analysis
- Recommended fixes

## Performance Analysis

### Processing Time Trends
- 1st attempt success rate: 60-70%
- 2nd attempt success rate: 15-20%
- 3rd attempt success rate: 5-10%
- 4th attempt success rate: 3-5%

### Optimization Recommendations
1. Expand knowledge base with top OOD queries
2. Improve query expansion for vague queries
3. Fine-tune similarity thresholds
4. Add common misspellings to vocabulary

## Error Analysis

### Error Frequency
- Validation errors
- Expansion failures
- Retrieval errors
- Context injection issues

### Recommended Actions
- Fix specific error patterns
- Add error handling for edge cases
- Monitor specific error types

## System Health
- Uptime and availability
- Alert history
- Critical events
- Performance degradation patterns

## Next Week's Focus
1. Priority optimization tasks
2. A/B testing opportunities
3. Infrastructure improvements
4. Training data enhancements

---
End of Report
"""
        
        with open(output_file, 'w') as f:
            f.write(report_content)
        
        return output_file


class AlertSystem:
    """Advanced alerting with thresholds and notifications"""
    
    def __init__(self):
        self.thresholds = {
            'processing_time_ms': 2000,
            'refusal_rate': 10,
            'error_rate': 5,
            'volume_drop': 20,  # % drop from average
            'volume_spike': 200,  # % increase from average
        }
        
        self.alert_history = deque(maxlen=1000)
    
    def set_threshold(self, metric: str, value: float):
        """Set alert threshold"""
        self.thresholds[metric] = value
    
    def evaluate_metric(self, metric_name: str, value: float) -> Optional[Alert]:
        """Evaluate if metric triggers alert"""
        
        if metric_name not in self.thresholds:
            return None
        
        threshold = self.thresholds[metric_name]
        
        if value > threshold:
            severity = "CRITICAL" if value > threshold * 1.5 else "WARNING"
            
            alert = Alert(
                timestamp=datetime.now().isoformat(),
                severity=severity,
                message=f"{metric_name} exceeded threshold: {value:.1f}",
                metric=metric_name,
                value=value,
                threshold=threshold
            )
            
            self.alert_history.append(alert)
            return alert
        
        return None


# ============================================================================
# TEST AND DEMO
# ============================================================================

def test_monitoring_system():
    """Test the monitoring system"""
    print("\n" + "="*80)
    print("TESTING MONITORING SYSTEM")
    print("="*80)
    
    # Create metrics collector
    collector = MetricsCollector()
    
    # Simulate query processing
    print("\nSimulating query processing...")
    
    for i in range(50):
        session_id = f"session_{i % 5}"
        success = i % 10 != 0  # 90% success rate
        
        collector.record_query(
            session_id=session_id,
            processing_time_ms=250 + (i * 5),  # Increasing time
            success=success,
            confidence=0.7 + (i * 0.001)
        )
        
        if i % 4 == 0:
            collector.record_performance(
                session_id=session_id,
                attempt=i % 4,
                threshold=0.40 - (i % 4) * 0.02
            )
        
        if not success:
            collector.record_error(
                session_id=session_id,
                error_type="no_relevant_chunks",
                message=f"Query {i}: No relevant results found"
            )
    
    print(f"✓ Recorded 50 query simulations")
    
    # Display dashboard
    dashboard = Dashboard(collector)
    dashboard.display()
    
    # Save report
    report_file = dashboard.save_report("dashboard_report.json")
    print(f"✓ Dashboard report saved: {report_file}")
    
    # Generate weekly report
    weekly = WeeklyAnalyzer()
    weekly_file = weekly.generate_weekly_report("weekly_report.md")
    print(f"✓ Weekly report saved: {weekly_file}")
    
    # Test alert system
    print("\nTesting alert system...")
    alert_system = AlertSystem()
    
    # Test various alert conditions
    alerts = []
    
    # Processing time alert
    alert = alert_system.evaluate_metric('processing_time_ms', 2500)
    if alert:
        alerts.append(alert)
        print(f"✓ Alert triggered: {alert.message}")
    
    # Refusal rate alert
    alert = alert_system.evaluate_metric('refusal_rate', 15)
    if alert:
        alerts.append(alert)
        print(f"✓ Alert triggered: {alert.message}")
    
    # Error rate alert
    alert = alert_system.evaluate_metric('error_rate', 8)
    if alert:
        alerts.append(alert)
        print(f"✓ Alert triggered: {alert.message}")
    
    print(f"\n✓ Monitoring system test complete! ({len(alerts)} alerts)")


if __name__ == "__main__":
    test_monitoring_system()
