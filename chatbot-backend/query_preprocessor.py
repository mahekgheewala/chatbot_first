"""
Query Preprocessor - Main Coordination Module

Purpose:
    Preprocess user queries before they enter the main chatbot pipeline.
    Implements two key features:
    1. Typo Correction: Handle spelling errors (e.g., "loceted" → "located")
    2. Query Expansion: Convert keywords to full queries (e.g., "mobile no" → "What is phone number?")

Features:
    - Non-breaking integration with existing pipeline
    - Transparent preprocessing (no output changes)
    - Detailed logging for debugging
    - Configurable thresholds for fuzzy matching

Pipeline:
    User Query
        ↓
    [TYPO CORRECTION] - Correct spelling errors
        ↓
    [QUERY EXPANSION] - Convert keywords to questions
        ↓
    Continue with existing pipeline...

Critical Principle:
    - NO existing code is modified
    - NO existing features are broken
    - Preprocessing is transparent and can be disabled
"""

import logging
import re
from typing import Dict, Tuple
from typo_corrector import TypoCorrector
from query_expander import QueryExpander

logger = logging.getLogger(__name__)


class QueryPreprocessor:
    """
    Main preprocessing coordinator.
    
    Orchestrates typo correction and query expansion.
    Can be extended with additional preprocessing steps.
    """
    
    # Configuration flags
    ENABLE_TYPO_CORRECTION = True
    ENABLE_QUERY_EXPANSION = True
    TYPO_SIMILARITY_THRESHOLD = 0.80  # 80% match = typo correction (increased from 0.75 for accuracy)
    
    @staticmethod
    def _normalize_shorthand(query: str) -> Tuple[str, bool]:
        """
        Normalize shorthand symbols (n, +, &, etc.) to "and".
        
        Example:
            "MD n Products" -> "MD and Products"
            "Demo + Contact" -> "Demo and Contact"
        """
        original = query
        
        # Replace ' n ' (surrounded by spaces or at ends) with ' and '
        query = re.sub(r'(^|\s+)n(\s+|$)', r'\1and\2', query, flags=re.IGNORECASE)
        
        # Replace symbols with ' and '
        query = re.sub(r'(\s+)[+&](\s+)', r'\1and\2', query)
        
        # Clean extra spaces
        query = ' '.join(query.split())
        
        return query, original != query

    @staticmethod
    def _clean_query_format(query: str) -> Tuple[str, bool]:
        """
        Clean special query formats.
        
        Handles:
        - Trailing punctuation: "services?" → "services"
        - Multiple spaces: "tell  me" → "tell me"
        
        Args:
            query: Original query
            
        Returns:
            Tuple of (cleaned_query, was_cleaned)
        """
        original = query
        
        # Strip trailing punctuation
        query = query.rstrip('?!.,;:')
        
        # Clean multiple spaces
        query = ' '.join(query.split())
        
        was_cleaned = original != query
        return query, was_cleaned
    
    @staticmethod
    def preprocess(query: str) -> Tuple[str, Dict[str, bool]]:
        """
        Preprocess query with typo correction and expansion.
        
        Args:
            query: Original user query
        
        Returns:
            Tuple of (processed_query, metadata_dict)
            where metadata contains:
            - typo_corrected: bool - whether typos were corrected
            - query_expanded: bool - whether query was expanded
            - original_query: str - original input
        
        Example:
            Input: "loceted in canada"
            Output: ("Where is CSU located in canada?", {
                "typo_corrected": True,
                "query_expanded": True,
                "original_query": "loceted in canada"
            })
        """
        
        logger.info("=" * 70)
        logger.info("[PREPROCESS] Starting Query Preprocessing")
        logger.info("=" * 70)
        logger.info(f"[INPUT] Original query: '{query}'")
        
        # Track preprocessing steps
        metadata = {
            "typo_corrected": False,
            "query_expanded": False,
            "expansion_method": "none",
            "original_query": query,
            "format_cleaned": False
        }
        
        processed_query = query
        
        # Step 0: Shorthand Normalization (n, +, & -> and)
        processed_query, was_normalized = QueryPreprocessor._normalize_shorthand(processed_query)
        if was_normalized:
            logger.info(f"[SHORTHAND] Query normalized: '{query}' → '{processed_query}'")

        # Step 0.5: Special Format Handling (punctuation, comma handling)
        processed_query, was_cleaned = QueryPreprocessor._clean_query_format(processed_query)
        metadata["format_cleaned"] = was_cleaned
        if was_cleaned:
            logger.info(f"[FORMAT-CLEAN] Query cleaned: '{query}' → '{processed_query}'")
        
        # Step 1: Typo Correction
        if QueryPreprocessor.ENABLE_TYPO_CORRECTION:
            corrected_query, was_corrected = TypoCorrector.correct_query(
                processed_query,
                threshold=QueryPreprocessor.TYPO_SIMILARITY_THRESHOLD
            )
            processed_query = corrected_query
            metadata["typo_corrected"] = was_corrected
            if was_corrected:
                logger.info(f"[TYPO-FIX] Query corrected: '{query}' → '{processed_query}'")
        
        # Step 2: Query Expansion
        if QueryPreprocessor.ENABLE_QUERY_EXPANSION:
            expanded_query, was_expanded, method = QueryExpander.expand_query(processed_query)
            processed_query = expanded_query
            metadata["query_expanded"] = was_expanded
            metadata["expansion_method"] = method
            if was_expanded:
                logger.info(f"[EXPAND] Query expanded: '{query}' → '{processed_query}' (method: {method})")
        
        # Log final result
        if metadata["typo_corrected"] or metadata["query_expanded"]:
            logger.info(f"[OUTPUT] Processed query: '{processed_query}'")
            logger.info(f"[IMPROVEMENT] Typo corrected: {metadata['typo_corrected']}, "
                       f"Expanded: {metadata['query_expanded']}")
        else:
            logger.debug(f"[OUTPUT] No preprocessing needed: '{processed_query}'")
        
        logger.info("=" * 70)
        
        return processed_query, metadata
    
    @staticmethod
    def enable_typo_correction(enable: bool = True) -> None:
        """Enable/disable typo correction feature."""
        QueryPreprocessor.ENABLE_TYPO_CORRECTION = enable
        logger.info(f"[CONFIG] Typo correction: {'ENABLED' if enable else 'DISABLED'}")
    
    @staticmethod
    def enable_query_expansion(enable: bool = True) -> None:
        """Enable/disable query expansion feature."""
        QueryPreprocessor.ENABLE_QUERY_EXPANSION = enable
        logger.info(f"[CONFIG] Query expansion: {'ENABLED' if enable else 'DISABLED'}")
    
    @staticmethod
    def set_typo_threshold(threshold: float = 0.75) -> None:
        """
        Set similarity threshold for typo detection.
        
        Args:
            threshold: 0.0-1.0 where 0.75 = 75% character similarity
        """
        if 0.0 <= threshold <= 1.0:
            QueryPreprocessor.TYPO_SIMILARITY_THRESHOLD = threshold
            logger.info(f"[CONFIG] Typo threshold set to: {threshold}")
        else:
            logger.warning(f"[CONFIG] Invalid threshold {threshold}, keeping current: {QueryPreprocessor.TYPO_SIMILARITY_THRESHOLD}")
