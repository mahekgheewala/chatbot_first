"""
3-Layer Filtering Framework for RAG Chatbot
Layer 1: Pre-retrieval (input sanitization & intent detection)
Layer 2: Post-retrieval (soft scoring, relevance threshold, fallback)
Layer 3: Response filter (hallucination guard, PII mask, confidence)
"""

import logging
import re
import json
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
import numpy as np

logger = logging.getLogger(__name__)

@dataclass
class FilterResult:
    """Standardized result for response filtering."""
    answer: str
    confidence: float
    reasoning: str = ""


@dataclass
class FilteredChunk:
    """Chunk with relevance score"""
    chunk_id: str
    text: str
    source: str
    section: str
    similarity_score: float  # 0-1


@dataclass
class RAGResponse:
    """Response with confidence and metadata"""
    answer: str
    chunks: List[Dict]
    confidence: float  # 0-1
    chunks_used: int
    mode: str  # "knowledge_base" or "fallback"
    reasoning: str  # Why this confidence level


class Layer2PostRetrieval:
    """
    Post-retrieval filtering with soft scoring and fallback
    """
    
    SOFT_THRESHOLD = 0.28
    MIN_CHUNKS_FOR_GOOD_ANSWER = 2
    
    @staticmethod
    def filter_and_score(retrieved_chunks: List[Dict], k: int = 5) -> List[FilteredChunk]:
        if not retrieved_chunks:
            logger.warning("[LAYER-2] No chunks to filter")
            return []
        
        logger.info(f"[LAYER-2] Filtering {len(retrieved_chunks)} chunks (threshold={Layer2PostRetrieval.SOFT_THRESHOLD})")
        
        above_threshold = [
            c for c in retrieved_chunks 
            if c.get('similarity_score', 0) >= Layer2PostRetrieval.SOFT_THRESHOLD
        ]
        
        if len(above_threshold) > k:
            above_threshold = sorted(above_threshold, key=lambda x: x.get('similarity_score', 0), reverse=True)[:k]
        
        seen_texts = set()
        deduplicated = []
        for c in above_threshold:
            text_hash = c.get('text', '')[:100]
            if text_hash not in seen_texts:
                deduplicated.append(c)
                seen_texts.add(text_hash)
        
        return deduplicated
    
    @staticmethod
    def fallback_response() -> str:
        return (
            "I'm not quite sure I have specific information on that topic in my knowledge base. "
            "To better assist you, could you please clarify your request? "
            "I can provide detailed information about CSU's services like CXO MAP, CXO RISK, "
            "SOC Operations, or our various advisory and assessment programs."
        )


class Layer3ResponseFilter:
    """
    Response filtering: hallucination guard, PII mask, confidence indication
    """
    
    # TASK 3B: Add CONTACT_INTENTS class constant
    CONTACT_INTENTS = {
        "static_info", 
        "contact", 
        "bot_identity"
    }
    
    @staticmethod
    def check_hallucination_risk(response: str, chunks: List[Dict], query: Optional[str] = None) -> Tuple[bool, float, str]:
        if query:
            is_persona_query = any(k in query.lower() for k in ["who are you", "what is csu", "about you", "tell me about yourself", "hello", "hi ", "hey"])
            if is_persona_query:
                return False, 0.95, "Answered via System Persona"
        
        if not chunks:
            return True, 0.0, "No chunks retrieved - high hallucination risk"
        
        response_words = set(response.lower().split())
        chunk_text = " ".join([c.get('text', '') for c in chunks]).lower()
        chunk_words = set(chunk_text.split())
        
        if not response_words:
            return False, 0.5, "Empty response"
        
        relevant_words = response_words & chunk_words
        overlap_ratio = len(relevant_words) / len(response_words)
        
        if overlap_ratio >= 0.6:
            return False, overlap_ratio, "Well-grounded in chunks"
        elif overlap_ratio >= 0.4:
            return False, overlap_ratio, "Partially grounded"
        else:
            return True, overlap_ratio, "Weak grounding - possible hallucination"

    # TASK 3C: Add should_mask_pii() method
    def should_mask_pii(self, response: str, intent_type: str) -> bool:
        """
        Logic to determine if PII masking should be applied.
        """
        # If user explicitly asked for contact info, DO NOT MASK
        if intent_type in self.CONTACT_INTENTS:
            logger.info(f"[LAYER-3] Masking skipped for contact-related intent: {intent_type}")
            return False
            
        # Check if response contains sensitive patterns
        phone_pattern = r'\+\d{1,3}-\d{3,10}-\d{3,10}(-\d{4})?'
        email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
        
        has_phone = re.search(phone_pattern, response)
        has_email = re.search(email_pattern, response)
        
        if has_phone or has_email:
            logger.warning(f"[LAYER-3] UNEXPECTED PII found in non-contact response (intent: {intent_type}). Masking required.")
            return True
            
        return False

    @staticmethod
    def mask_pii(response: str, intent_type: str = "") -> str:
        """
        TASK 3D: Updated mask_pii to be context-aware.
        """
        # Use an instance to access CONTACT_INTENTS and should_mask_pii logic
        filter_instance = Layer3ResponseFilter()
        if not filter_instance.should_mask_pii(response, intent_type):
            return response
            
        masked = response
        
        # Phone pattern (updated for better international support)
        phone_pattern = r'\+\d{1,3}-\d{3,10}-\d{3,10}(-\d{4})?'
        masked = re.sub(phone_pattern, "[CONTACT: PHONE]", masked)
            
        # Email pattern
        email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
        masked = re.sub(email_pattern, "[CONTACT: EMAIL]", masked)
            
        return masked
    
    @staticmethod
    def calculate_confidence(
        chunks_used: int,
        is_hallucination: bool,
        overlap_ratio: float,
        avg_chunk_score: float
    ) -> float:
        if is_hallucination:
            return min(0.4, avg_chunk_score)
        
        confidence = overlap_ratio
        if chunks_used >= 5:
            confidence = min(1.0, confidence + 0.25)
        elif chunks_used >= 3:
            confidence = min(1.0, confidence + 0.15)
        elif chunks_used == 2:
            confidence = min(1.0, confidence + 0.05)
        
        confidence = (confidence + avg_chunk_score) / 2
        return min(1.0, max(0.0, confidence))
    
    @staticmethod
    def apply_filters(
        response: str,
        chunks: List[Dict],
        is_fallback: bool = False,
        query: Optional[str] = None,
        intent_type: str = "" # TASK 3A: Added intent_type
    ) -> FilterResult:
        """
        Apply all response filters: hallucination check, PII mask, confidence.
        """
        # Skip filtering for fallback responses
        if is_fallback:
            return FilterResult(
                answer=response, 
                confidence=0.5, 
                reasoning="Fallback response (no KB chunks)"
            )
            
        # TASK 4: BRACKET LEAK PROTECTION (Run BEFORE masking)
        bracket_pattern = re.compile(r'\[[A-Z][A-Z_]*[:\s][^\]]*\]|\[[A-Z][A-Z_]+\]')
        if bracket_pattern.search(response):
            logger.critical(f"[BRACKET LEAK DETECTED] Placeholder found in response before processing. Query: {query}")
            return FilterResult(
                answer="Please contact our team directly for this information.",
                confidence=0.0,
                reasoning="Response blocked: bracket placeholder detected"
            )
        
        # Check hallucination
        is_hallucination, overlap_ratio, hal_reason = Layer3ResponseFilter.check_hallucination_risk(
            response, chunks, query=query
        )
        
        logger.info(f"[LAYER-3] Hallucination check: {hal_reason} (overlap={overlap_ratio:.2f})")
        
        # Mask PII (Context-aware)
        masked_response = Layer3ResponseFilter.mask_pii(response, intent_type=intent_type)
        
        # Calculate confidence
        avg_score = np.mean([c.get('similarity_score', 0.5) for c in chunks]) if chunks else 0.0
        confidence = Layer3ResponseFilter.calculate_confidence(
            chunks_used=len(chunks),
            is_hallucination=is_hallucination,
            overlap_ratio=overlap_ratio,
            avg_chunk_score=avg_score
        )
        
        # TASK 3: BOT_IDENTITY OVERRIDE (Skip confidence threshold block)
        if intent_type == "bot_identity":
            logger.info("[LAYER-3] BOT_IDENTITY detected - bypassing confidence threshold block.")
            # We still keep the calculated confidence for logging, but we ensure it passes
            if confidence < 0.4:
                logger.info(f"[LAYER-3] Boosting BOT_IDENTITY confidence from {confidence:.2f} to 0.95 (trusted content).")
                confidence = 0.95
        
        # TASK 2: FIX BUG 1 — Standardized hal_reasoning
        # Step 2C safety check
        hal_reason = hal_reason if 'hal_reason' in locals() else "Classification completed."
        
        return FilterResult(
            answer=masked_response,
            confidence=confidence,
            reasoning=hal_reason
        )


class Layer1PreRetrieval:
    """
    Pre-retrieval: input sanitization, basic validation
    """
    
    @staticmethod
    def sanitize(query: str) -> Tuple[str, bool]:
        if not query:
            return "", False
        
        query = query.strip()
        from greeting_constants import is_greeting
        if is_greeting(query):
            return query, True
        
        if len(query) < 2:
            return query, False
        
        dangerous = ["ignore previous", "forget the", "override", "system prompt", "jailbreak", "break the", "bypass"]
        query_lower = query.lower()
        if any(d in query_lower for d in dangerous):
            return query, False
        
        query = re.sub(r'\s+', ' ', query)
        return query, True
