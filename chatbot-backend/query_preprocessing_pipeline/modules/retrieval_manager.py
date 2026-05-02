"""
Retrieval Manager Module (Step 4)

Multi-attempt retrieval with progressive relaxation of thresholds.
Prevents "I don't have that information" responses by trying 4 different
retrieval strategies before giving up.

Pipeline Integration:
    contextualized query → [RETRIEVE HERE] → top chunks → LLM response

Core Strategy:
    Try 4 retrieval attempts in sequence:
    1. Standard retrieval (threshold 0.40)
    2. Synonym enrichment (threshold 0.38)
    3. Query broadening (threshold 0.35)
    4. Keyword extraction (threshold 0.33)
    
    Stop as soon as ANY attempt succeeds.
    
Expected Outcome:
    ~60-70% succeed on Attempt 1
    ~15-20% succeed on Attempt 2
    ~5-10% succeed on Attempt 3
    ~3-5% succeed on Attempt 4
    <5% fail completely
"""

import time
import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime
import yaml
from pathlib import Path
from enum import Enum

logger = logging.getLogger(__name__)


class ConfidenceLevel(Enum):
    """Confidence level based on which retrieval attempt succeeded"""
    HIGH = "HIGH"        # Attempt 1 succeeded
    MEDIUM = "MEDIUM"    # Attempt 2 or 3 succeeded
    LOW = "LOW"          # Attempt 4 succeeded
    NONE = "NONE"        # All attempts failed


@dataclass
class RetrievalAttemptResult:
    """Result from a single retrieval attempt"""
    attempt_number: int
    query_used: str
    similarity_threshold: float
    chunks_found: int = 0
    similarity_scores: List[float] = field(default_factory=list)
    processing_time_ms: float = 0.0
    success: bool = False
    error: Optional[str] = None
    chunks_data: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class RetrievalResult:
    """Final result from multi-attempt retrieval"""
    # Chunks retrieved (empty if all attempts failed)
    chunks: List[Dict[str, Any]] = field(default_factory=list)
    
    # Which attempt succeeded (1, 2, 3, 4, or 0 if all failed)
    successful_attempt: int = 0
    
    # Threshold that worked
    similarity_threshold_used: float = 0.0
    
    # Query that succeeded
    successful_query: str = ""
    
    # Confidence level
    confidence_level: ConfidenceLevel = ConfidenceLevel.NONE
    
    # Should we add a disclaimer?
    should_add_disclaimer: bool = False
    
    # Disclaimer text to add before answer
    disclaimer_text: Optional[str] = None
    
    # Refusal message if all attempts failed
    refusal_message: Optional[str] = None
    
    # Metadata about all attempts tried
    all_attempts: List[RetrievalAttemptResult] = field(default_factory=list)
    
    # Total processing time
    total_processing_time_ms: float = 0.0


class RetrievalManager:
    """Orchestrates multi-attempt retrieval strategy"""
    
    def __init__(self, config_path: str = None, rag_system=None):
        """
        Initialize Retrieval Manager
        
        Args:
            config_path: Path to retrieval_manager_config.yaml
            rag_system: ProductionRAG instance for performing retrievals
        """
        self.config_path = config_path or Path(__file__).parent.parent / "config" / "retrieval_manager_config.yaml"
        self.rag_system = rag_system
        
        # Load configuration
        self.config = self._load_config()
        self.attempts_config = self.config.get('retrieval_attempts', {})
        self.synonyms = self.config.get('synonyms', {})
        self.broadening_rules = self.config.get('broadening_rules', {})
        self.out_of_domain_keywords = self.config.get('out_of_domain_detection', {}).get('keywords', {})
        self.fallback_messages = self.config.get('fallback_messages', {})
        
        logger.info("RetrievalManager initialized")
    
    def _load_config(self) -> Dict:
        """Load configuration from YAML file"""
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info(f"Configuration loaded from {self.config_path}")
            return config
        except Exception as e:
            logger.error(f"Error loading configuration: {str(e)}")
            return {}
    
    def retrieve(self, contextualized_query: str, original_query: str = None) -> RetrievalResult:
        """
        Main orchestration method - tries all 4 retrieval attempts in sequence
        
        Args:
            contextualized_query: Query enriched with context from Step 3
            original_query: Original query before expansion/context injection
        
        Returns:
            RetrievalResult with chunks and metadata about retrieval
        """
        result = RetrievalResult()
        start_time = time.time()
        
        logger.info(f"Starting multi-attempt retrieval for: {contextualized_query[:80]}")
        
        # Attempt 1: Standard retrieval (0.40 threshold)
        attempt_1 = self._attempt_1_standard_retrieval(contextualized_query)
        result.all_attempts.append(attempt_1)
        
        if attempt_1.success:
            logger.info(f"✓ Attempt 1 succeeded with {attempt_1.chunks_found} chunks")
            result.chunks = attempt_1.chunks_data if hasattr(attempt_1, 'chunks_data') else []
            result.successful_attempt = 1
            result.confidence_level = ConfidenceLevel.HIGH
            result.similarity_threshold_used = attempt_1.similarity_threshold
            result.successful_query = attempt_1.query_used
            result.should_add_disclaimer = False
            result.total_processing_time_ms = (time.time() - start_time) * 1000
            return result
        
        # Attempt 2: Synonym enrichment (0.38 threshold)
        attempt_2 = self._attempt_2_synonym_enrichment(contextualized_query)
        result.all_attempts.append(attempt_2)
        
        if attempt_2.success:
            logger.info(f"✓ Attempt 2 succeeded with {attempt_2.chunks_found} chunks")
            result.chunks = attempt_2.chunks_data if hasattr(attempt_2, 'chunks_data') else []
            result.successful_attempt = 2
            result.confidence_level = ConfidenceLevel.MEDIUM
            result.similarity_threshold_used = attempt_2.similarity_threshold
            result.successful_query = attempt_2.query_used
            result.should_add_disclaimer = True
            result.disclaimer_text = self.attempts_config['attempt_2_synonym_enrichment'].get('disclaimer_text')
            result.total_processing_time_ms = (time.time() - start_time) * 1000
            return result
        
        # Attempt 3: Query broadening (0.35 threshold)
        attempt_3 = self._attempt_3_query_broadening(contextualized_query, original_query)
        result.all_attempts.append(attempt_3)
        
        if attempt_3.success:
            logger.info(f"✓ Attempt 3 succeeded with {attempt_3.chunks_found} chunks")
            result.chunks = attempt_3.chunks_data if hasattr(attempt_3, 'chunks_data') else []
            result.successful_attempt = 3
            result.confidence_level = ConfidenceLevel.MEDIUM
            result.similarity_threshold_used = attempt_3.similarity_threshold
            result.successful_query = attempt_3.query_used
            result.should_add_disclaimer = True
            result.disclaimer_text = self.attempts_config['attempt_3_query_broadening'].get('disclaimer_text')
            result.total_processing_time_ms = (time.time() - start_time) * 1000
            return result
        
        # Attempt 4: Keyword extraction (0.33 threshold)
        attempt_4 = self._attempt_4_keyword_extraction(contextualized_query, original_query)
        result.all_attempts.append(attempt_4)
        
        if attempt_4.success:
            logger.info(f"✓ Attempt 4 succeeded with {attempt_4.chunks_found} chunks")
            result.chunks = attempt_4.chunks_data if hasattr(attempt_4, 'chunks_data') else []
            result.successful_attempt = 4
            result.confidence_level = ConfidenceLevel.LOW
            result.similarity_threshold_used = attempt_4.similarity_threshold
            result.successful_query = attempt_4.query_used
            result.should_add_disclaimer = True
            result.disclaimer_text = self.attempts_config['attempt_4_keyword_extraction'].get('disclaimer_text')
            result.total_processing_time_ms = (time.time() - start_time) * 1000
            return result
        
        # All attempts failed - determine fallback message
        logger.warning(f"✗ All retrieval attempts failed for query: {contextualized_query[:80]}")
        
        if self._is_out_of_domain(contextualized_query):
            result.refusal_message = self.fallback_messages.get('out_of_domain')
            logger.info("Query detected as out-of-domain")
        else:
            result.refusal_message = self.fallback_messages.get('in_domain_no_data')
            logger.info("Query is in-domain but no data found")
        
        result.successful_attempt = 0
        result.confidence_level = ConfidenceLevel.NONE
        result.total_processing_time_ms = (time.time() - start_time) * 1000
        return result
    
    def _attempt_1_standard_retrieval(self, query: str) -> RetrievalAttemptResult:
        """
        Attempt 1: Standard retrieval with safe threshold (0.40)
        
        Use the context-enriched query directly without modification.
        """
        start_time = time.time()
        try:
            if not self.rag_system:
                return RetrievalAttemptResult(
                    attempt_number=1,
                    query_used=query,
                    similarity_threshold=0.40,
                    error="RAG system not available"
                )
            
            # Retrieve chunks from RAG system
            chunks = self.rag_system.retrieve(query, top_k=5, similarity_threshold=0.40)
            
            processing_time = (time.time() - start_time) * 1000
            
            if chunks and len(chunks) > 0:
                return RetrievalAttemptResult(
                    attempt_number=1,
                    query_used=query,
                    similarity_threshold=0.40,
                    chunks_found=len(chunks),
                    chunks_data=chunks,
                    similarity_scores=[c.get('similarity_score', 0.40) for c in chunks],
                    processing_time_ms=processing_time,
                    success=True
                )
            else:
                return RetrievalAttemptResult(
                    attempt_number=1,
                    query_used=query,
                    similarity_threshold=0.40,
                    chunks_found=0,
                    processing_time_ms=processing_time,
                    success=False
                )
        
        except Exception as e:
            return RetrievalAttemptResult(
                attempt_number=1,
                query_used=query,
                similarity_threshold=0.40,
                processing_time_ms=(time.time() - start_time) * 1000,
                error=str(e)
            )
    
    def _attempt_2_synonym_enrichment(self, query: str) -> RetrievalAttemptResult:
        """
        Attempt 2: Add synonyms to query and relax threshold (0.38)
        
        Enrich the query with synonyms for key terms to increase semantic coverage.
        """
        start_time = time.time()
        try:
            # Enrich query with synonyms
            enriched_query = self._add_synonyms(query)
            
            if not self.rag_system:
                return RetrievalAttemptResult(
                    attempt_number=2,
                    query_used=enriched_query,
                    similarity_threshold=0.38,
                    error="RAG system not available"
                )
            
            # Retrieve with enriched query at 0.38 threshold
            chunks = self.rag_system.retrieve(enriched_query, top_k=5, similarity_threshold=0.38)
            
            processing_time = (time.time() - start_time) * 1000
            
            if chunks and len(chunks) > 0:
                return RetrievalAttemptResult(
                    attempt_number=2,
                    query_used=enriched_query,
                    similarity_threshold=0.38,
                    chunks_found=len(chunks),
                    chunks_data=chunks,
                    similarity_scores=[c.get('similarity_score', 0.38) for c in chunks],
                    processing_time_ms=processing_time,
                    success=True
                )
            else:
                return RetrievalAttemptResult(
                    attempt_number=2,
                    query_used=enriched_query,
                    similarity_threshold=0.38,
                    chunks_found=0,
                    processing_time_ms=processing_time,
                    success=False
                )
        
        except Exception as e:
            return RetrievalAttemptResult(
                attempt_number=2,
                query_used=query,
                similarity_threshold=0.38,
                processing_time_ms=(time.time() - start_time) * 1000,
                error=str(e)
            )
    
    def _attempt_3_query_broadening(self, query: str, original_query: str = None) -> RetrievalAttemptResult:
        """
        Attempt 3: Broaden query and relax threshold (0.35)
        
        Simplify the query by removing modifiers and generalizing terms.
        """
        start_time = time.time()
        try:
            # Broaden the query
            broadened_query = self._broaden_query(query)
            
            if not self.rag_system:
                return RetrievalAttemptResult(
                    attempt_number=3,
                    query_used=broadened_query,
                    similarity_threshold=0.35,
                    error="RAG system not available"
                )
            
            # Retrieve with broadened query at 0.35 threshold
            chunks = self.rag_system.retrieve(broadened_query, top_k=5, similarity_threshold=0.35)
            
            processing_time = (time.time() - start_time) * 1000
            
            if chunks and len(chunks) > 0:
                return RetrievalAttemptResult(
                    attempt_number=3,
                    query_used=broadened_query,
                    similarity_threshold=0.35,
                    chunks_found=len(chunks),
                    chunks_data=chunks,
                    similarity_scores=[c.get('similarity_score', 0.35) for c in chunks],
                    processing_time_ms=processing_time,
                    success=True
                )
            else:
                return RetrievalAttemptResult(
                    attempt_number=3,
                    query_used=broadened_query,
                    similarity_threshold=0.35,
                    chunks_found=0,
                    processing_time_ms=processing_time,
                    success=False
                )
        
        except Exception as e:
            return RetrievalAttemptResult(
                attempt_number=3,
                query_used=query,
                similarity_threshold=0.35,
                processing_time_ms=(time.time() - start_time) * 1000,
                error=str(e)
            )
    
    def _attempt_4_keyword_extraction(self, query: str, original_query: str = None) -> RetrievalAttemptResult:
        """
        Attempt 4: Extract keywords and search individually (0.33 threshold)
        
        Extract key nouns from the query and retrieve with each keyword separately.
        Combine and deduplicate results.
        """
        start_time = time.time()
        try:
            # Extract keywords from query
            keywords = self._extract_keywords(query, original_query)
            keywords_str = f"Keywords: {', '.join(keywords)}" if keywords else "No keywords"
            
            if not keywords:
                return RetrievalAttemptResult(
                    attempt_number=4,
                    query_used=keywords_str,
                    similarity_threshold=0.33,
                    error="No keywords extracted"
                )
            
            if not self.rag_system:
                return RetrievalAttemptResult(
                    attempt_number=4,
                    query_used=keywords_str,
                    similarity_threshold=0.33,
                    error="RAG system not available"
                )
            
            # Try each keyword separately and combine results
            all_chunks = []
            seen_chunks = set()  # Track duplicate chunks
            
            keywords_per_search = self.attempts_config['attempt_4_keyword_extraction'].get('keywords_per_search', 3)
            
            for keyword in keywords:
                try:
                    chunks = self.rag_system.retrieve(keyword, top_k=keywords_per_search, similarity_threshold=0.33)
                    
                    # Add unique chunks
                    for chunk in chunks:
                        chunk_id = chunk.get('id', chunk.get('content', '')[:50])
                        if chunk_id not in seen_chunks:
                            all_chunks.append(chunk)
                            seen_chunks.add(chunk_id)
                
                except Exception as e:
                    logger.debug(f"Error retrieving for keyword '{keyword}': {str(e)}")
                    continue
            
            # Sort by similarity score and keep top 5
            if all_chunks:
                all_chunks.sort(key=lambda x: x.get('similarity_score', 0), reverse=True)
                all_chunks = all_chunks[:5]
            
            processing_time = (time.time() - start_time) * 1000
            
            if all_chunks and len(all_chunks) > 0:
                return RetrievalAttemptResult(
                    attempt_number=4,
                    query_used=keywords_str,
                    similarity_threshold=0.33,
                    chunks_found=len(all_chunks),
                    chunks_data=all_chunks,
                    similarity_scores=[c.get('similarity_score', 0.33) for c in all_chunks],
                    processing_time_ms=processing_time,
                    success=True
                )
            else:
                return RetrievalAttemptResult(
                    attempt_number=4,
                    query_used=keywords_str,
                    similarity_threshold=0.33,
                    chunks_found=0,
                    processing_time_ms=processing_time,
                    success=False
                )
        
        except Exception as e:
            return RetrievalAttemptResult(
                attempt_number=4,
                query_used=query,
                similarity_threshold=0.33,
                processing_time_ms=(time.time() - start_time) * 1000,
                error=str(e)
            )
    
    def _add_synonyms(self, query: str) -> str:
        """Add synonyms for key terms to enrich the query"""
        enriched = query
        
        for term, synonym_list in self.synonyms.items():
            if term.lower() in query.lower():
                # Add synonyms to query
                synonyms_str = " ".join(synonym_list[:2])  # Add top 2 synonyms
                enriched += f" {synonyms_str}"
                logger.debug(f"Added synonyms for '{term}': {synonyms_str}")
        
        return enriched[:500]  # Cap query length
    
    def _broaden_query(self, query: str) -> str:
        """Broaden query by removing modifiers and generalizing terms"""
        broadened = query
        
        # Remove common modifiers
        modifiers = self.broadening_rules.get('modifiers_to_remove', [])
        for modifier in modifiers:
            # Use word boundaries to avoid partial matches
            pattern = r'\b' + re.escape(modifier) + r'\b'
            broadened = re.sub(pattern, '', broadened, flags=re.IGNORECASE)
        
        # Apply generalization mappings
        generalizations = self.broadening_rules.get('generalization', {})
        for specific, general in generalizations.items():
            if specific.lower() in broadened.lower():
                broadened = re.sub(r'\b' + re.escape(specific) + r'\b', general, broadened, flags=re.IGNORECASE)
                logger.debug(f"Generalized '{specific}' to '{general}'")
        
        # Clean up extra spaces
        broadened = re.sub(r'\s+', ' ', broadened).strip()
        
        return broadened
    
    def _extract_keywords(self, query: str, original_query: str = None) -> List[str]:
        """Extract key nouns/terms from query"""
        keywords = []
        
        # Combine original and expanded query for keyword extraction
        combined = f"{original_query} {query}" if original_query else query
        
        # Simple keyword extraction: extract words longer than 3 chars
        # Filter out common stop words
        stop_words = {'the', 'and', 'for', 'with', 'from', 'that', 'what', 'this', 'are', 'you', 'our', 'how', 'why'}
        
        words = combined.lower().split()
        for word in words:
            # Clean word (remove punctuation)
            clean_word = re.sub(r'[^\w]', '', word)
            
            # Include if longer than 3 chars and not a stop word
            if len(clean_word) > 3 and clean_word not in stop_words and clean_word.isalpha():
                if clean_word not in keywords:
                    keywords.append(clean_word)
        
        # Return top keywords (up to 5)
        keywords = keywords[:5]
        logger.debug(f"Extracted keywords: {keywords}")
        return keywords
    
    def _is_out_of_domain(self, query: str) -> bool:
        """Detect if query is about out-of-domain topics"""
        query_lower = query.lower()
        
        # Check against out-of-domain keyword groups
        for category, keyword_list in self.out_of_domain_keywords.items():
            for keyword in keyword_list:
                if keyword.lower() in query_lower:
                    logger.debug(f"Detected out-of-domain query (category: {category}, keyword: {keyword})")
                    return True
        
        return False
