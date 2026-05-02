"""
STEP 6: Advanced Logging Infrastructure
Structured logging with 4 log files, JSON format, and log rotation
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import gzip
import shutil


class StructuredLogger:
    """Advanced logging system with multiple log files and structured JSON format"""
    
    def __init__(self, log_dir: str = "logs"):
        """Initialize logging system"""
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # Create loggers for each category
        self.query_logger = self._create_logger(
            "queries",
            self.log_dir / "queries.log"
        )
        self.error_logger = self._create_logger(
            "errors",
            self.log_dir / "errors.log"
        )
        self.performance_logger = self._create_logger(
            "performance",
            self.log_dir / "performance.log"
        )
        self.failure_logger = self._create_logger(
            "failures",
            self.log_dir / "failures.log"
        )
    
    def _create_logger(self, name: str, log_file: Path) -> logging.Logger:
        """Create a structured logger"""
        logger = logging.getLogger(name)
        logger.setLevel(logging.DEBUG)
        
        # Remove existing handlers
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        
        # File handler
        handler = logging.FileHandler(log_file)
        handler.setLevel(logging.DEBUG)
        
        # Formatter (will output JSON)
        formatter = logging.Formatter('%(message)s')
        handler.setFormatter(formatter)
        
        logger.addHandler(handler)
        return logger
    
    def log_query(self, session_id: str, query_data: Dict[str, Any]):
        """Log a query with all processing details"""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "session_id": session_id,
            "type": "query_processing",
            **query_data
        }
        self.query_logger.info(json.dumps(entry))
    
    def log_error(self, session_id: str, error_data: Dict[str, Any]):
        """Log an error"""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "session_id": session_id,
            "type": "error",
            **error_data
        }
        self.error_logger.error(json.dumps(entry))
    
    def log_performance(self, session_id: str, perf_data: Dict[str, Any]):
        """Log performance metrics"""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "session_id": session_id,
            "type": "performance",
            **perf_data
        }
        self.performance_logger.info(json.dumps(entry))
    
    def log_failure(self, session_id: str, failure_data: Dict[str, Any]):
        """Log a complete failure"""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "session_id": session_id,
            "type": "failure",
            **failure_data
        }
        self.failure_logger.error(json.dumps(entry))
    
    def rotate_logs(self):
        """Rotate logs: compress and archive old entries"""
        for log_file in self.log_dir.glob("*.log"):
            self._rotate_single_log(log_file)
    
    def _rotate_single_log(self, log_file: Path, max_size_mb: float = 100):
        """Rotate a single log file if it exceeds max size"""
        if log_file.stat().st_size > max_size_mb * 1024 * 1024:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_file = log_file.parent / f"{log_file.stem}_{timestamp}.log.gz"
            
            # Compress and move
            with open(log_file, 'rb') as f_in:
                with gzip.open(backup_file, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            
            # Clear original file
            log_file.write_text("")
    
    def clean_old_logs(self, days: int = 30):
        """Remove logs older than N days"""
        import time
        cutoff_time = time.time() - (days * 24 * 60 * 60)
        
        for log_file in self.log_dir.glob("*.log.gz"):
            if log_file.stat().st_mtime < cutoff_time:
                log_file.unlink()


class LogAnalyzer:
    """Analyze logs for patterns and insights"""
    
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
    
    def analyze_queries(self, limit: int = 100) -> Dict[str, Any]:
        """Analyze query log entries"""
        query_file = self.log_dir / "queries.log"
        if not query_file.exists():
            return {}
        
        entries = self._read_json_log(query_file, limit)
        
        return {
            "total_queries": len(entries),
            "successful": sum(1 for e in entries if e.get("is_success")),
            "failed": sum(1 for e in entries if not e.get("is_success")),
            "avg_confidence": sum(e.get("confidence_level", 0) for e in entries) / max(len(entries), 1),
            "expansion_success_rate": sum(1 for e in entries if e.get("expansion_worked")) / max(len(entries), 1),
            "unique_sessions": len(set(e.get("session_id") for e in entries))
        }
    
    def analyze_errors(self, limit: int = 50) -> Dict[str, Any]:
        """Analyze error patterns"""
        error_file = self.log_dir / "errors.log"
        if not error_file.exists():
            return {}
        
        entries = self._read_json_log(error_file, limit)
        
        error_types = {}
        for entry in entries:
            error_type = entry.get("error_type", "unknown")
            error_types[error_type] = error_types.get(error_type, 0) + 1
        
        return {
            "total_errors": len(entries),
            "error_types": error_types,
            "most_common": max(error_types.items(), key=lambda x: x[1])[0] if error_types else None
        }
    
    def analyze_performance(self, limit: int = 100) -> Dict[str, Any]:
        """Analyze performance metrics"""
        perf_file = self.log_dir / "performance.log"
        if not perf_file.exists():
            return {}
        
        entries = self._read_json_log(perf_file, limit)
        
        if not entries:
            return {}
        
        times = [e.get("total_processing_time_ms", 0) for e in entries]
        
        return {
            "total_entries": len(entries),
            "avg_time_ms": sum(times) / len(times),
            "min_time_ms": min(times),
            "max_time_ms": max(times),
            "p95_time_ms": sorted(times)[int(len(times) * 0.95)] if times else 0
        }
    
    def analyze_failures(self, limit: int = 50) -> Dict[str, Any]:
        """Analyze complete failures"""
        failure_file = self.log_dir / "failures.log"
        if not failure_file.exists():
            return {}
        
        entries = self._read_json_log(failure_file, limit)
        
        return {
            "total_failures": len(entries),
            "failure_reasons": list(set(e.get("reason") for e in entries if e.get("reason")))
        }
    
    def _read_json_log(self, log_file: Path, limit: int = None) -> list:
        """Read JSON log file"""
        entries = []
        try:
            with open(log_file, 'r') as f:
                for line in f:
                    if line.strip():
                        try:
                            entry = json.loads(line)
                            entries.append(entry)
                        except json.JSONDecodeError:
                            continue
        except FileNotFoundError:
            pass
        
        return entries[-limit:] if limit else entries


# ============================================================================
# LOGGING INTEGRATION WITH PIPELINE
# ============================================================================

class PipelineLogger:
    """Wrapper to integrate logging with pipeline"""
    
    def __init__(self, structured_logger: StructuredLogger):
        self.logger = structured_logger
    
    def log_pipeline_execution(self, session_id: str, result):
        """Log a complete pipeline execution"""
        
        # Query log entry
        self.logger.log_query(
            session_id,
            {
                "original_query": result.original_query,
                "expanded_query": result.expanded_query,
                "context_enriched_query": result.context_enriched_query,
                "expansion_worked": result.expansion_worked,
                "context_injection_worked": result.context_injection_worked,
                "successful_attempt": result.successful_attempt,
                "confidence_level": result.confidence_level,
                "similarity_threshold_used": result.similarity_threshold_used,
                "chunks_count": len(result.retrieved_chunks) if result.retrieved_chunks else 0,
                "is_success": result.should_generate_answer
            }
        )
        
        # Performance log entry
        self.logger.log_performance(
            session_id,
            {
                "total_processing_time_ms": result.total_processing_time_ms,
                "stage_times": result.stage_times,
                "successful_attempt": result.successful_attempt,
                "confidence_level": result.confidence_level
            }
        )
        
        # If error occurred
        if result.error_occurred:
            self.logger.log_error(
                session_id,
                {
                    "error_message": result.error_message,
                    "error_stage": result.fallback_reason,
                    "query": result.original_query
                }
            )
        
        # If complete failure
        if result.error_occurred and not result.should_generate_answer:
            self.logger.log_failure(
                session_id,
                {
                    "reason": result.fallback_reason,
                    "error": result.error_message,
                    "query": result.original_query
                }
            )


# ============================================================================
# TEST LOGGING
# ============================================================================

def test_logging_system():
    """Test the logging system"""
    print("\nTesting Logging Infrastructure...")
    
    # Create logger
    logger = StructuredLogger("logs")
    
    # Log a query
    logger.log_query("test_session", {
        "original_query": "What services?",
        "expanded_query": "What services do you offer?",
        "is_success": True,
        "confidence_level": 0.85
    })
    print("✓ Query logged")
    
    # Log performance
    logger.log_performance("test_session", {
        "total_processing_time_ms": 250,
        "expansion_time_ms": 50,
        "retrieval_time_ms": 150
    })
    print("✓ Performance logged")
    
    # Log error
    logger.log_error("test_session", {
        "error_type": "validation_error",
        "message": "Empty query provided"
    })
    print("✓ Error logged")
    
    # Log failure
    logger.log_failure("test_session", {
        "reason": "no_relevant_chunks",
        "query": "random topic"
    })
    print("✓ Failure logged")
    
    # Analyze logs
    analyzer = LogAnalyzer("logs")
    
    queries = analyzer.analyze_queries(limit=10)
    print(f"✓ Analyzed queries: {queries}")
    
    errors = analyzer.analyze_errors(limit=10)
    print(f"✓ Analyzed errors: {errors}")
    
    print("\nLogging infrastructure test complete!")


if __name__ == "__main__":
    test_logging_system()
