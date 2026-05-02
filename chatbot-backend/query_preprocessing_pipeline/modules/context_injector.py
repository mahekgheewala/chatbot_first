"""
Context Injection Module (Step 3)

Enriches expanded queries with context from three sources:
1. Conversation history (what was discussed earlier)
2. Domain knowledge (what info typically goes together)
3. Implicit patterns (common question meanings)

Pipeline Integration:
    expanded query → [INJECT CONTEXT HERE] → contextualized query → retrieve
"""

import time
import logging
import difflib
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime, timedelta
import yaml
from pathlib import Path
from collections import deque

logger = logging.getLogger(__name__)


@dataclass
class ConversationMessage:
    """A message in the conversation history"""
    query: str
    timestamp: datetime
    topics: List[str] = field(default_factory=list)  # Extracted topics
    entities: List[str] = field(default_factory=list)  # Extracted entities


@dataclass
class ContextInjectionResult:
    """Result from context injection"""
    original_query: str          # Input from Step 2
    contextualized_query: str    # Output with context injected
    context_sources: List[str]   # Which sources contributed ("conversation", "domain", "implicit")
    conversation_context_used: Optional[str]  # Conversation history text (if used)
    domain_context_added: Optional[str]       # Domain context text (if used)
    implicit_pattern_matched: Optional[str]   # Implicit pattern (if used)
    processing_time_ms: float
    validation_passed: bool
    warnings: List[str] = field(default_factory=list)


class ConversationHistoryManager:
    """Manages conversation history per session"""
    
    def __init__(self, session_id: str, max_messages: int = 5, retention_minutes: int = 10):
        """
        Initialize conversation history manager.
        
        Args:
            session_id: Unique session identifier
            max_messages: Maximum messages to keep in history
            retention_minutes: Drop messages older than this
        """
        self.session_id = session_id
        self.max_messages = max_messages
        self.retention_minutes = retention_minutes
        self.messages: deque = deque(maxlen=max_messages)
        logger.debug(f"ConversationHistoryManager initialized for session {session_id}")
    
    def add_message(self, query: str, topics: Optional[List[str]] = None):
        """Add a message to conversation history"""
        msg = ConversationMessage(
            query=query,
            timestamp=datetime.now(),
            topics=topics or []
        )
        self.messages.append(msg)
        logger.debug(f"Added message to history: {query[:50]}... (topics: {topics})")
    
    def get_recent_context(self, max_messages: int = 3) -> List[ConversationMessage]:
        """Get recent messages within retention period"""
        now = datetime.now()
        cutoff_time = now - timedelta(minutes=self.retention_minutes)
        
        recent = [
            msg for msg in self.messages 
            if msg.timestamp >= cutoff_time
        ]
        
        return list(recent)[-max_messages:]  # Last N messages
    
    def get_main_topic(self) -> Optional[str]:
        """Detect the main topic from conversation history"""
        if not self.messages:
            return None
        
        # Extract all topics from messages
        all_topics = []
        for msg in list(self.messages)[-3:]:  # Last 3 messages
            all_topics.extend(msg.topics)
        
        if not all_topics:
            return None
        
        # Return most common topic
        return max(set(all_topics), key=all_topics.count)
    
    def clear(self):
        """Clear conversation history"""
        self.messages.clear()
        logger.debug(f"Cleared conversation history for session {self.session_id}")


class ContextInjector:
    """
    Injects contextual information into queries.
    
    Sources:
    - Conversation history (what was discussed)
    - Domain knowledge (what info typically goes together)
    - Implicit patterns (common question meanings)
    """
    
    def __init__(self):
        """Initialize Context Injector"""
        self.context_rules = self._load_context_rules()
        self.conversation_managers: Dict[str, ConversationHistoryManager] = {}
        logger.info("ContextInjector initialized")
    
    def _load_context_rules(self) -> Dict[str, Any]:
        """Load context injection rules from YAML"""
        try:
            config_path = Path(__file__).parent.parent / "config" / "context_injection_rules.yaml"
            with open(config_path, 'r', encoding='utf-8') as f:
                rules = yaml.safe_load(f)
            logger.debug(f"Loaded context rules from {config_path}")
            return rules
        except Exception as e:
            logger.error(f"Failed to load context rules: {str(e)}")
            return {}
    
    def inject_context(
        self,
        expanded_query: str,
        session_id: str,
        conversation_history: Optional[List[str]] = None
    ) -> ContextInjectionResult:
        """
        Inject contextual information into an expanded query.
        
        Args:
            expanded_query: Query from Step 2 (Query Expansion)
            session_id: Session identifier for conversation tracking
            conversation_history: Optional list of previous queries
            
        Returns:
            ContextInjectionResult with contextualized query and metadata
        """
        start_time = time.time()
        warnings = []
        context_sources = []
        
        try:
            # Get or create conversation manager for this session
            if session_id not in self.conversation_managers:
                manager = ConversationHistoryManager(session_id)
                self.conversation_managers[session_id] = manager
            else:
                manager = self.conversation_managers[session_id]
            
            # Add conversation history if provided
            if conversation_history:
                for msg in conversation_history:
                    topics = self._extract_topics(msg)
                    manager.add_message(msg, topics)
            
            contextualized_query = expanded_query
            conversation_context = None
            domain_context = None
            implicit_pattern = None
            
            # Try to inject context from conversation history
            conv_context, topics = self._get_conversation_context(expanded_query, manager)
            if conv_context:
                contextualized_query = self._merge_context(
                    contextualized_query,
                    conv_context,
                    "conversation"
                )
                conversation_context = conv_context
                context_sources.append("conversation")
            
            # Try to inject implicit pattern context
            implicit_pattern = self._detect_implicit_pattern(expanded_query)
            if implicit_pattern:
                pattern_context = implicit_pattern.get('context_to_add', '')
                contextualized_query = self._merge_context(
                    contextualized_query,
                    pattern_context,
                    "implicit"
                )
                context_sources.append("implicit")
            
            # Try to inject domain context
            domain_context = self._get_domain_context(expanded_query)
            if domain_context and "conversation" not in context_sources:
                # Only add domain context if conversation context wasn't sufficient
                contextualized_query = self._merge_context(
                    contextualized_query,
                    domain_context,
                    "domain"
                )
                context_sources.append("domain")
            
            # Validate the contextualized query
            is_valid, validation_warnings = self._validate_contextualized_query(
                expanded_query,
                contextualized_query
            )
            
            if validation_warnings:
                warnings.extend(validation_warnings)
            
            elapsed_ms = (time.time() - start_time) * 1000
            
            logger.info(
                f"[{session_id}] Context injection complete "
                f"({elapsed_ms:.1f}ms, sources={context_sources})"
            )
            
            return ContextInjectionResult(
                original_query=expanded_query,
                contextualized_query=contextualized_query,
                context_sources=context_sources,
                conversation_context_used=conversation_context,
                domain_context_added=domain_context,
                implicit_pattern_matched=implicit_pattern.get('triggers', []) if implicit_pattern else None,
                processing_time_ms=elapsed_ms,
                validation_passed=is_valid,
                warnings=warnings
            )
        
        except Exception as e:
            elapsed_ms = (time.time() - start_time) * 1000
            error_msg = f"Exception in inject_context(): {str(e)}"
            logger.error(f"[{session_id}] {error_msg}")
            
            return ContextInjectionResult(
                original_query=expanded_query,
                contextualized_query=expanded_query,  # Return original on error
                context_sources=[],
                conversation_context_used=None,
                domain_context_added=None,
                implicit_pattern_matched=None,
                processing_time_ms=elapsed_ms,
                validation_passed=False,
                warnings=[error_msg]
            )
    
    def _extract_topics(self, query: str) -> List[str]:
        """Extract topic keywords from a query"""
        query_lower = query.lower()
        topics = []
        
        try:
            topic_keywords = self.context_rules.get('conversation_context', {}).get('topic_keywords', {})
            
            for category, keywords in topic_keywords.items():
                for keyword in keywords:
                    if keyword in query_lower:
                        topics.append(category)
                        break  # Only add category once
            
            return topics
        except Exception as e:
            logger.debug(f"Error in topic extraction: {str(e)}")
            return []
    
    def _get_conversation_context(
        self,
        current_query: str,
        manager: ConversationHistoryManager
    ) -> Tuple[Optional[str], List[str]]:
        """Extract relevant context from conversation history"""
        try:
            recent_messages = manager.get_recent_context(max_messages=3)
            
            if not recent_messages:
                return None, []
            
            # Get the main topic from conversation
            main_topic = manager.get_main_topic()
            
            if not main_topic:
                return None, []
            
            # Check if current query is about same topic
            current_topics = self._extract_topics(current_query)
            
            if main_topic in current_topics:
                # Topic matches, no need to inject
                return None, current_topics
            
            # If current query is vague or follow-up-like, inject context
            if len(current_query.split()) < 10 or any(
                phrase in current_query.lower() 
                for phrase in ["what about", "and", "also", "?"]
            ):
                # Return the main topic as context
                return main_topic, current_topics + [main_topic]
            
            return None, current_topics
        
        except Exception as e:
            logger.debug(f"Error in conversation context extraction: {str(e)}")
            return None, []
    
    def _detect_implicit_pattern(self, query: str) -> Optional[Dict[str, Any]]:
        """Detect if query matches an implicit pattern"""
        try:
            patterns = self.context_rules.get('context_injection_rules', {}).get('implicit_patterns', {})
            query_lower = query.lower()
            
            for pattern_name, pattern_data in patterns.items():
                triggers = pattern_data.get('triggers', [])
                
                for trigger in triggers:
                    # Exact or fuzzy match
                    if trigger in query_lower or self._fuzzy_match(query_lower, trigger, 0.7):
                        logger.debug(f"Implicit pattern matched: {pattern_name}")
                        return pattern_data
            
            return None
        
        except Exception as e:
            logger.debug(f"Error in implicit pattern detection: {str(e)}")
            return None
    
    def _get_domain_context(self, query: str) -> Optional[str]:
        """Get appropriate domain context based on query type"""
        try:
            domain_rules = self.context_rules.get('context_injection_rules', {}).get('domain_context', {})
            query_lower = query.lower()
            
            # Find matching domain context
            for domain_type, domain_data in domain_rules.items():
                keywords = domain_data.get('keywords', [])
                
                # Check if any keyword matches
                if any(kw in query_lower for kw in keywords):
                    context = domain_data.get('context_enhancement', '')
                    logger.debug(f"Domain context matched: {domain_type}")
                    return context
            
            return None
        
        except Exception as e:
            logger.debug(f"Error in domain context detection: {str(e)}")
            return None
    
    def _merge_context(self, query: str, context_to_add: str, source: str) -> str:
        """Merge context into the query naturally"""
        try:
            # Prevent redundancy
            if not context_to_add:
                return query
            
            if context_to_add.lower() in query.lower():
                logger.debug(f"Context already present, skipping merge from {source}")
                return query
            
            # For domain context, extract key terms only (not full phrases)
            if source == "domain":
                # Take only the first 2-3 important keywords from domain context
                context_words = context_to_add.split()
                # Filter for important words (not articles, prepositions)
                important = [w for w in context_words if len(w) > 3 and w.lower() not in 
                           ['the', 'and', 'for', 'with', 'from', 'what', 'how', 'including']]
                if important:
                    context_to_add = ' and '.join(important[:2])  # Just top 2 keywords
            
            # Check length limit (stricter for domain context)
            max_length = self.context_rules.get('context_merging', {}).get('max_query_length_chars', 200)
            merged = f"{query} {context_to_add}"
            
            if len(merged) > max_length:
                logger.debug(f"Merged query would exceed length limit, keeping original")
                return query
            
            # Clean up redundant words
            if self.context_rules.get('context_merging', {}).get('remove_duplicate_phrases', True):
                merged = self._remove_duplicates(merged)
            
            logger.debug(f"Context merged from {source}: {merged[:80]}...")
            return merged
        
        except Exception as e:
            logger.warning(f"Error in context merging: {str(e)}")
            return query
    
    def _remove_duplicates(self, text: str) -> str:
        """Remove duplicate words/phrases from text"""
        words = text.split()
        seen = set()
        result = []
        
        for word in words:
            word_lower = word.lower().strip('?,.')
            if word_lower not in seen or word_lower in ['the', 'and', 'a', 'an', 'or']:
                result.append(word)
                seen.add(word_lower)
        
        return ' '.join(result)
    
    def _validate_contextualized_query(
        self,
        original: str,
        contextualized: str
    ) -> Tuple[bool, List[str]]:
        """Validate that context injection was appropriate"""
        issues = []
        validation_config = self.context_rules.get('validation', {})
        
        try:
            # Check 1: Length validation
            max_chars = validation_config.get('max_chars_with_context', 200)
            if len(contextualized) > max_chars:
                issues.append(f"Query too long after context ({len(contextualized)} chars, max {max_chars})")
            
            max_words = validation_config.get('max_words_with_context', 30)
            if len(contextualized.split()) > max_words:
                issues.append(f"Query too many words ({len(contextualized.split())}, max {max_words})")
            
            # Check 2: Minimum quality
            min_words = validation_config.get('min_words_with_context', 5)
            if len(contextualized.split()) < min_words:
                issues.append(f"Query too short after context ({len(contextualized.split())} words, min {min_words})")
            
            # Check 3: REMOVED - Don't enforce CSU context (original query might not have it)
            # If CSU context was in original, should be preserved
            if 'csu' in original.lower() and 'csu' not in contextualized.lower():
                issues.append("CSU context lost after injection")
            
            # Check 4: No extreme over-contexting
            # Use adaptive threshold: short queries can grow more than long queries
            # Ultra-short query (< 6 chars): allow up to 6x growth (e.g., "pricing?" + context)
            # Very short query (6-20 chars): allow up to 5x growth (e.g., "What is X?" + context)
            # Short query (20-40 chars): allow up to 3.5x growth  
            # Medium query (40-80 chars): allow up to 2.5x growth
            # Long query (> 80 chars): allow up to 2x growth
            if self.context_rules.get('validation', {}).get('check_no_over_contexting', True):
                original_length = len(original)
                contextualized_length = len(contextualized)
                
                if original_length < 6:
                    max_ratio = 6.0  # Ultra-short can grow 6x
                elif original_length < 20:
                    max_ratio = 5.0  # Very short can grow 5x
                elif original_length < 40:
                    max_ratio = 3.5  # Short can grow 3.5x
                elif original_length < 80:
                    max_ratio = 2.5  # Medium stays closer
                else:
                    max_ratio = 2.0  # Long queries stay close to original
                
                length_ratio = contextualized_length / (original_length + 1)
                if length_ratio > max_ratio:
                    issues.append(f"Over-contexting detected (query length ratio {length_ratio:.1f}, max {max_ratio})")
            
            is_valid = len(issues) == 0
            return (is_valid, issues)
        
        except Exception as e:
            logger.warning(f"Error in validation: {str(e)}")
            return (False, [str(e)])
    
    def _fuzzy_match(self, text: str, pattern: str, threshold: float = 0.7) -> bool:
        """Fuzzy match using sequence matcher"""
        ratio = difflib.SequenceMatcher(None, text, pattern).ratio()
        return ratio >= threshold
    
    def clear_session(self, session_id: str):
        """Clear conversation history for a session"""
        if session_id in self.conversation_managers:
            self.conversation_managers[session_id].clear()
            logger.debug(f"Cleared session {session_id}")
