"""
Pipeline Orchestrator - Step 5
Coordinates all 4 modules into a complete preprocessing pipeline
Manages conversation history, error handling, and unified logging
"""

import logging
import time
import re
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum

from .query_expander import QueryExpander, ExpansionResult
from .context_injector import ContextInjector, ContextInjectionResult
from .retrieval_manager import RetrievalManager, RetrievalResult


class PipelinePhase(Enum):
    """Stages of pipeline execution"""
    INPUT_VALIDATION = "input_validation"
    EXPANSION = "query_expansion"
    CONTEXT_INJECTION = "context_injection"
    RETRIEVAL = "retrieval"
    RESULT_FORMATTING = "result_formatting"
    COMPLETE = "complete"


@dataclass
class ConversationEntry:
    """Single entry in conversation history"""
    timestamp: datetime
    original_query: str
    expanded_query: str
    context_enriched_query: str
    successful_attempt: int
    chunks_found: int
    confidence_level: str
    is_success: bool


@dataclass
class StageMetrics:
    """Timing metrics for each pipeline stage"""
    phase: PipelinePhase
    start_time: float
    end_time: float = 0.0
    
    @property
    def elapsed_ms(self) -> float:
        """Get elapsed time in milliseconds"""
        if self.end_time == 0:
            return time.time() * 1000 - self.start_time * 1000
        return (self.end_time - self.start_time) * 1000


@dataclass
class PipelineResult:
    """
    Complete pipeline result for chatbot consumption
    
    When retrieval succeeds:
    - should_generate_answer: True
    - retrieved_chunks: List of relevant chunks
    - response_prefix: Disclaimer text if MEDIUM/LOW confidence, None if HIGH
    - refusal_message: None
    
    When retrieval fails:
    - should_generate_answer: False
    - retrieved_chunks: Empty list
    - response_prefix: None
    - refusal_message: Appropriate fallback message
    """
    # Core result
    should_generate_answer: bool
    retrieved_chunks: List[Dict[str, Any]] = field(default_factory=list)
    response_prefix: Optional[str] = None  # Disclaimer for MEDIUM/LOW confidence
    refusal_message: Optional[str] = None  # Message when retrieval fails
    
    # Metadata - Original input
    original_query: str = ""
    
    # Metadata - Pipeline execution
    expanded_query: str = ""
    context_enriched_query: str = ""
    successful_attempt: int = 0  # 0-4 (0 = failed)
    confidence_level: str = "NONE"
    similarity_threshold_used: float = 0.0
    
    # Metadata - Performance
    total_processing_time_ms: float = 0.0
    stage_times: Dict[str, float] = field(default_factory=dict)
    
    # Metadata - Pipeline details
    expansion_worked: bool = True
    context_injection_worked: bool = True
    retrieval_all_attempts_made: int = 0
    
    # Error handling
    error_occurred: bool = False
    error_message: Optional[str] = None
    fallback_reason: str = ""


class ConversationSession:
    """
    Manages conversation history for a single user session
    Maintains last N queries and allows history-aware context injection
    """
    
    MAX_HISTORY_ENTRIES = 5
    SESSION_TIMEOUT_SECONDS = 30 * 60  # 30 minutes
    
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.created_at = datetime.now()
        self.last_activity = datetime.now()
        self.history: List[ConversationEntry] = []
        self.logger = logging.getLogger(f"ConversationSession[{session_id}]")
    
    def is_active(self) -> bool:
        """Check if session is still active (not timed out)"""
        elapsed = (datetime.now() - self.last_activity).total_seconds()
        return elapsed < self.SESSION_TIMEOUT_SECONDS
    
    def add_entry(self, entry: ConversationEntry) -> None:
        """Add an entry to conversation history"""
        self.history.append(entry)
        self.last_activity = datetime.now()
        
        # Maintain max history size
        if len(self.history) > self.MAX_HISTORY_ENTRIES:
            self.history.pop(0)
        
        self.logger.info(
            f"Added history entry. History size: {len(self.history)}"
        )
    
    def get_history_context(self) -> str:
        """
        Get conversation history as context string for context injector
        Format: "Previous queries: [Q1], [Q2], [Q3]"
        """
        if not self.history:
            return "No previous queries in this conversation."
        
        prev_queries = [entry.original_query for entry in self.history[-3:]]
        return f"Previous queries in conversation: {', '.join(prev_queries)}"
    
    def get_last_entity_context(self) -> str:
        """Get context from recently mentioned topics"""
        if not self.history:
            return ""
        
        # Extract topics from recent successful queries
        successful_entries = [e for e in self.history[-3:] if e.is_success]
        if not successful_entries:
            return ""
        
        # Get expanded queries which contain key terms
        topics = [entry.expanded_query for entry in successful_entries]
        return f"User has been asking about: {', '.join(topics)}"
    
    def clear(self) -> None:
        """Clear conversation history"""
        self.history.clear()
        self.logger.info(f"Cleared conversation history for session {self.session_id}")


class PipelineOrchestrator:
    """
    Main orchestrator that coordinates all 4 preprocessing modules
    
    Execution flow:
    1. Input validation and cleaning
    2. Query expansion (Module 2)
    3. Context injection (Module 3)
    4. Multi-attempt retrieval (Module 4)
    5. Result formatting
    6. Conversation history update
    """
    
    # Performance targets
    EXPANSION_BUDGET_MS = 500
    CONTEXT_INJECTION_BUDGET_MS = 200
    RETRIEVAL_BUDGET_MS = 300
    TOTAL_PIPELINE_BUDGET_MS = 1500
    
    # Input validation constraints
    MIN_QUERY_LENGTH = 1
    MAX_QUERY_LENGTH = 500
    
    def __init__(
        self,
        query_expander: Optional[QueryExpander] = None,
        context_injector: Optional[ContextInjector] = None,
        retrieval_manager: Optional[RetrievalManager] = None,
        enable_history: bool = True,
        enable_logging: bool = True
    ):
        """
        Initialize Pipeline Orchestrator with modules
        
        Args:
            query_expander: Module to expand queries (Step 2)
            context_injector: Module to inject context (Step 3)
            retrieval_manager: Module for multi-attempt retrieval (Step 4)
            enable_history: Enable conversation history tracking
            enable_logging: Enable detailed logging
        """
        self.query_expander = query_expander
        self.context_injector = context_injector
        self.retrieval_manager = retrieval_manager
        self.enable_history = enable_history
        self.enable_logging = enable_logging
        
        # Conversation session management
        self.sessions: Dict[str, ConversationSession] = {}
        
        # Setup logging
        self.logger = logging.getLogger("PipelineOrchestrator")
        if enable_logging:
            if not self.logger.handlers:
                handler = logging.StreamHandler()
                formatter = logging.Formatter(
                    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                )
                handler.setFormatter(formatter)
                self.logger.addHandler(handler)
                self.logger.setLevel(logging.DEBUG)
    
    # ============================================================================
    # INPUT VALIDATION & CLEANING
    # ============================================================================
    
    def _validate_and_clean_query(self, query: str) -> Tuple[bool, str]:
        """
        Validate and clean user query
        
        Returns:
            (is_valid, cleaned_query)
        """
        # Check for None
        if query is None:
            return False, "Query is None"
        
        # Convert to string and strip whitespace
        query_str = str(query).strip()
        
        # Check for empty
        if len(query_str) == 0:
            return False, "Query is empty"
        
        # Check min length
        if len(query_str) < self.MIN_QUERY_LENGTH:
            return False, f"Query too short (minimum {self.MIN_QUERY_LENGTH} character)"
        
        # Check max length
        if len(query_str) > self.MAX_QUERY_LENGTH:
            return False, f"Query too long (maximum {self.MAX_QUERY_LENGTH} characters)"
        
        # Additional cleaning: remove extra whitespace
        cleaned = re.sub(r'\s+', ' ', query_str)
        
        # Remove special control characters (but keep normal punctuation)
        cleaned = ''.join(c for c in cleaned if ord(c) >= 32 or c == '\n')
        
        return True, cleaned
    
    # ============================================================================
    # CONVERSATION HISTORY MANAGEMENT
    # ============================================================================
    
    def create_session(self, session_id: str) -> ConversationSession:
        """Create a new conversation session"""
        session = ConversationSession(session_id)
        self.sessions[session_id] = session
        self.logger.info(f"Created conversation session: {session_id}")
        return session
    
    def get_session(self, session_id: str) -> ConversationSession:
        """Get or create conversation session"""
        if session_id not in self.sessions:
            return self.create_session(session_id)
        
        session = self.sessions[session_id]
        
        # Check if session is expired
        if not session.is_active():
            self.logger.warning(f"Session {session_id} expired, creating new one")
            session.clear()
        
        return session
    
    def clear_session(self, session_id: str) -> None:
        """Clear conversation history for a session"""
        if session_id in self.sessions:
            self.sessions[session_id].clear()
            self.logger.info(f"Cleared session: {session_id}")
    
    # ============================================================================
    # MAIN PIPELINE ORCHESTRATION
    # ============================================================================
    
    def execute(
        self,
        user_query: str,
        session_id: str = "default"
    ) -> PipelineResult:
        """
        Execute complete preprocessing pipeline
        
        Args:
            user_query: Raw user query
            session_id: Conversation session ID for history tracking
        
        Returns:
            PipelineResult with chunks or refusal message
        """
        pipeline_start = time.time()
        stage_metrics: List[StageMetrics] = []
        
        result = PipelineResult(
            should_generate_answer=False,
            original_query=user_query
        )
        
        try:
            # ================================================================
            # PHASE 1: INPUT VALIDATION & CLEANING
            # ================================================================
            phase_start = time.time()
            is_valid, cleaned_query = self._validate_and_clean_query(user_query)
            
            if not is_valid:
                self.logger.warning(f"Input validation failed: {cleaned_query}")
                result.error_occurred = True
                result.error_message = cleaned_query
                result.refusal_message = f"I didn't understand that. {cleaned_query} Please try again."
                return result
            
            result.original_query = cleaned_query
            stage_metrics.append(self._create_stage_metric(
                PipelinePhase.INPUT_VALIDATION, phase_start
            ))
            
            # Get conversation session
            session = self.get_session(session_id)
            
            # ================================================================
            # PHASE 2: QUERY EXPANSION (Module 2)
            # ================================================================
            phase_start = time.time()
            expanded_query = cleaned_query  # Fallback
            
            if self.query_expander:
                try:
                    expansion_result: ExpansionResult = self.query_expander.expand(
                        cleaned_query
                    )
                    expanded_query = expansion_result.expanded_query
                    result.expansion_worked = True
                    
                    self.logger.debug(
                        f"Query expansion: '{cleaned_query}' → "
                        f"'{expanded_query}'"
                    )
                except Exception as e:
                    self.logger.warning(
                        f"Query expansion failed, using original query: {str(e)}"
                    )
                    result.expansion_worked = False
            
            result.expanded_query = expanded_query
            stage_metrics.append(self._create_stage_metric(
                PipelinePhase.EXPANSION, phase_start
            ))
            
            # ================================================================
            # PHASE 3: CONTEXT INJECTION (Module 3)
            # ================================================================
            phase_start = time.time()
            context_enriched_query = expanded_query  # Fallback
            
            if self.context_injector:
                try:
                    # Build context from conversation history
                    history_context = session.get_history_context()
                    entity_context = session.get_last_entity_context()
                    full_context = f"{history_context}. {entity_context}".strip()
                    
                    injection_result: ContextInjectionResult = (
                        self.context_injector.inject_context(
                            expanded_query,
                            full_context
                        )
                    )
                    context_enriched_query = injection_result.contextualized_query
                    result.context_injection_worked = True
                    
                    self.logger.debug(
                        f"Context injection: '{expanded_query}' → "
                        f"'{context_enriched_query}'"
                    )
                except Exception as e:
                    self.logger.warning(
                        f"Context injection failed, using expanded query: {str(e)}"
                    )
                    result.context_injection_worked = False
            
            result.context_enriched_query = context_enriched_query
            stage_metrics.append(self._create_stage_metric(
                PipelinePhase.CONTEXT_INJECTION, phase_start
            ))
            
            # ================================================================
            # PHASE 4: MULTI-ATTEMPT RETRIEVAL (Module 4)
            # ================================================================
            phase_start = time.time()
            
            if self.retrieval_manager:
                try:
                    retrieval_result: RetrievalResult = (
                        self.retrieval_manager.retrieve(
                            context_enriched_query,
                            cleaned_query
                        )
                    )
                    
                    # Transfer retrieval results to pipeline result
                    result.should_generate_answer = len(retrieval_result.chunks) > 0
                    result.retrieved_chunks = retrieval_result.chunks
                    result.successful_attempt = retrieval_result.successful_attempt
                    result.confidence_level = retrieval_result.confidence_level.name
                    result.similarity_threshold_used = (
                        retrieval_result.similarity_threshold_used
                    )
                    result.retrieval_all_attempts_made = len(
                        retrieval_result.all_attempts
                    )
                    
                    # Handle refusal message if needed
                    if not result.should_generate_answer:
                        result.refusal_message = retrieval_result.refusal_message
                        result.fallback_reason = "No chunks found after all attempts"
                    
                    # Add response prefix (disclaimer) if needed
                    if result.should_generate_answer and retrieval_result.should_add_disclaimer:
                        result.response_prefix = retrieval_result.disclaimer_text
                    
                    self.logger.debug(
                        f"Retrieval result: Attempt {result.successful_attempt}, "
                        f"Confidence: {result.confidence_level}, "
                        f"Chunks: {len(result.retrieved_chunks)}"
                    )
                    
                except Exception as e:
                    self.logger.error(
                        f"Retrieval manager failed: {str(e)}"
                    )
                    result.error_occurred = True
                    result.error_message = f"Retrieval system error: {str(e)}"
                    result.refusal_message = (
                        "I encountered an error while searching for information. "
                        "Please try again in a moment."
                    )
                    result.fallback_reason = "System error"
            
            stage_metrics.append(self._create_stage_metric(
                PipelinePhase.RETRIEVAL, phase_start
            ))
            
            # ================================================================
            # PHASE 5: CONVERSATION HISTORY UPDATE
            # ================================================================
            if self.enable_history:
                try:
                    entry = ConversationEntry(
                        timestamp=datetime.now(),
                        original_query=cleaned_query,
                        expanded_query=expanded_query,
                        context_enriched_query=context_enriched_query,
                        successful_attempt=result.successful_attempt,
                        chunks_found=len(result.retrieved_chunks),
                        confidence_level=result.confidence_level,
                        is_success=result.should_generate_answer
                    )
                    session.add_entry(entry)
                except Exception as e:
                    self.logger.warning(f"Failed to update history: {str(e)}")
            
            stage_metrics.append(self._create_stage_metric(
                PipelinePhase.RESULT_FORMATTING, phase_start
            ))
            
        except Exception as e:
            self.logger.error(f"Pipeline execution failed: {str(e)}", exc_info=True)
            result.error_occurred = True
            result.error_message = str(e)
            result.refusal_message = (
                "An unexpected error occurred. Please try again."
            )
            result.fallback_reason = "Unhandled exception"
        
        finally:
            # ================================================================
            # PHASE 6: COLLECT METRICS
            # ================================================================
            pipeline_end = time.time()
            result.total_processing_time_ms = (pipeline_end - pipeline_start) * 1000
            
            # Build stage timing breakdown
            for metric in stage_metrics:
                result.stage_times[metric.phase.value] = metric.elapsed_ms
            
            # Log performance
            self._log_performance(result)
        
        return result
    
    # ============================================================================
    # LOGGING & METRICS
    # ============================================================================
    
    def _create_stage_metric(self, phase: PipelinePhase, start_time: float) -> StageMetrics:
        """Create stage metric"""
        metric = StageMetrics(phase=phase, start_time=start_time)
        metric.end_time = time.time()
        return metric
    
    def _log_performance(self, result: PipelineResult) -> None:
        """Log pipeline performance metrics"""
        if not self.enable_logging:
            return
        
        # Determine performance level
        if result.total_processing_time_ms > self.TOTAL_PIPELINE_BUDGET_MS:
            level = logging.WARNING
        else:
            level = logging.INFO
        
        log_msg = (
            f"Pipeline complete in {result.total_processing_time_ms:.1f}ms | "
            f"Result: {'SUCCESS' if result.should_generate_answer else 'REFUSAL'} | "
            f"Attempt: {result.successful_attempt} | "
            f"Confidence: {result.confidence_level} | "
            f"Chunks: {len(result.retrieved_chunks)}"
        )
        
        self.logger.log(level, log_msg)
        
        # Log stage breakdown if available
        if result.stage_times:
            stage_msg = " → ".join(
                f"{k}:{v:.1f}ms"
                for k, v in result.stage_times.items()
                if v > 0
            )
            self.logger.debug(f"Stage breakdown: {stage_msg}")


# ============================================================================
# MODULE INITIALIZATION HELPER
# ============================================================================

def create_default_pipeline() -> PipelineOrchestrator:
    """
    Create a fully initialized pipeline with all modules
    
    This is the recommended way to initialize the pipeline for production use.
    """
    # Initialize modules
    expander = QueryExpander()
    injector = ContextInjector()
    retriever = RetrievalManager()
    
    # Create orchestrator
    orchestrator = PipelineOrchestrator(
        query_expander=expander,
        context_injector=injector,
        retrieval_manager=retriever,
        enable_history=True,
        enable_logging=True
    )
    
    return orchestrator
