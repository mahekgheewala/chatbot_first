"""
Query Expansion Module (Step 2)

Transforms short, vague user queries into rich, contextual queries that match
the style and completeness of knowledge base chunks.

Two expansion strategies:
1. Primary (LLM-based): Uses Llama 3.1 with temperature=0 for deterministic expansion
2. Fallback (Rule-based): Predefined expansion rules from expansion_rules.yaml

Pipeline Integration:
    user query → normalize → [EXPAND HERE] → contextualize → retrieve
"""

import time
import logging
import requests
import difflib
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any
from datetime import datetime
import yaml
import os
from pathlib import Path

# Configure module logger
logger = logging.getLogger(__name__)


@dataclass
class ExpansionResult:
    """Structured result from query expansion"""
    original_query: str
    expanded_query: str
    expansion_method: str           # "llm", "rule_based", or "original"
    confidence_score: float         # 0.0 to 1.0
    processing_time_ms: float       # milliseconds taken
    errors: list                    # List of errors (if any)
    validation_passed: bool         # True if expansion validation passed
    typo_detected: bool             # True if typo was corrected
    typo_correction: Optional[str]  # Original typo → corrected term


class QueryExpander:
    """
    Expands short user queries into rich, contextual queries using LLM or rules.
    
    Features:
    - LLM-based expansion (primary) with temperature=0 for determinism
    - Rule-based expansion (fallback) with predefined rules
    - Automatic typo detection and correction
    - Expansion validation to ensure quality
    - Comprehensive error handling and logging
    - Performance monitoring (target: <600ms total)
    """
    
    def __init__(self):
        """
        Initialize Query Expander.
        """
        self.llm_model = "gpt-4o"
        self.llm_temperature = 0.0      # CRITICAL: Must be 0 for determinism
        self.llm_max_tokens = 100
        self.llm_timeout = 2.0          # seconds
        
        # Load expansion rules
        self.expansion_rules = self._load_expansion_rules()
        
        logger.info(f"QueryExpander initialized")
        logger.info(f"  Ollama endpoint: {self.ollama_endpoint}")
        logger.info(f"  LLM model: {self.llm_model}")
        logger.info(f"  Temperature: {self.llm_temperature} (deterministic)")
        logger.info(f"  Timeout: {self.llm_timeout}s")
    
    def _load_expansion_rules(self) -> Dict[str, Any]:
        """Load expansion rules from YAML configuration."""
        try:
            config_path = Path(__file__).parent.parent / "config" / "expansion_rules.yaml"
            with open(config_path, 'r', encoding='utf-8') as f:
                rules = yaml.safe_load(f)
            logger.debug(f"Loaded expansion rules from {config_path}")
            return rules
        except Exception as e:
            logger.error(f"Failed to load expansion rules: {str(e)}")
            return {}
    
    def expand(self, query: str, session_id: str = "unknown") -> ExpansionResult:
        """
        Expand a short user query into a rich, contextual query.
        
        Strategy:
        1. Try LLM expansion first (primary)
        2. Fall back to rule-based expansion if LLM fails
        3. If both fail, return original query with minimal enhancement
        
        Args:
            query: Original user query
            session_id: Session identifier for logging
            
        Returns:
            ExpansionResult with expanded query, method, confidence, and metadata
        """
        start_time = time.time()
        errors = []
        
        try:
            # Normalize input
            original_query = query.strip()
            
            if not original_query:
                logger.warning(f"[{session_id}] Empty query received")
                return ExpansionResult(
                    original_query="",
                    expanded_query="",
                    expansion_method="original",
                    confidence_score=0.0,
                    processing_time_ms=0,
                    errors=["Empty query"],
                    validation_passed=False,
                    typo_detected=False,
                    typo_correction=None
                )
            
            # Check for typos first
            typo_correction = self._detect_typo(original_query)
            query_after_typo_fix = typo_correction if typo_correction else original_query
            
            # Try LLM expansion first
            llm_result = self._try_llm_expansion(query_after_typo_fix, session_id)
            
            if llm_result is not None:
                expanded_query, llm_errors = llm_result
                if llm_errors:
                    errors.extend(llm_errors)
                
                # Validate LLM expansion
                is_valid, validation_issues = self._validate_expansion(
                    original_query, expanded_query
                )
                
                if validation_issues:
                    errors.extend(validation_issues)
                
                if is_valid:
                    elapsed_ms = (time.time() - start_time) * 1000
                    confidence = self.expansion_rules.get(
                        'confidence_adjustments', {}
                    ).get('llm_expansion', 0.85)
                    
                    logger.info(
                        f"[{session_id}] LLM expansion SUCCESS "
                        f"({elapsed_ms:.1f}ms, conf={confidence:.2f})"
                    )
                    
                    return ExpansionResult(
                        original_query=original_query,
                        expanded_query=expanded_query,
                        expansion_method="llm",
                        confidence_score=confidence,
                        processing_time_ms=elapsed_ms,
                        errors=errors,
                        validation_passed=True,
                        typo_detected=typo_correction is not None,
                        typo_correction=typo_correction
                    )
            else:
                logger.debug(f"[{session_id}] LLM expansion failed/timed out")
            
            # Fall back to rule-based expansion
            rule_result = self._try_rule_based_expansion(
                query_after_typo_fix, session_id, typo_correction is not None
            )
            
            if rule_result is not None:
                expanded_query, method, confidence, rule_errors = rule_result
                if rule_errors:
                    errors.extend(rule_errors)
                
                elapsed_ms = (time.time() - start_time) * 1000
                
                logger.info(
                    f"[{session_id}] Rule-based expansion SUCCESS "
                    f"({elapsed_ms:.1f}ms, method={method}, conf={confidence:.2f})"
                )
                
                return ExpansionResult(
                    original_query=original_query,
                    expanded_query=expanded_query,
                    expansion_method=f"rule_based_{method}",
                    confidence_score=confidence,
                    processing_time_ms=elapsed_ms,
                    errors=errors,
                    validation_passed=True,
                    typo_detected=typo_correction is not None,
                    typo_correction=typo_correction
                )
            
            # All methods failed, return original with minimal enhancement
            logger.warning(f"[{session_id}] All expansion methods failed, returning original query")
            errors.append("All expansion methods failed (LLM timeout, no rule match)")
            
            elapsed_ms = (time.time() - start_time) * 1000
            enhanced = self._add_minimal_context(query_after_typo_fix)
            
            return ExpansionResult(
                original_query=original_query,
                expanded_query=enhanced,
                expansion_method="original",
                confidence_score=0.2,
                processing_time_ms=elapsed_ms,
                errors=errors,
                validation_passed=False,
                typo_detected=typo_correction is not None,
                typo_correction=typo_correction
            )
            
        except Exception as e:
            elapsed_ms = (time.time() - start_time) * 1000
            error_msg = f"Exception in expand(): {str(e)}"
            logger.error(f"[{session_id}] {error_msg}")
            errors.append(error_msg)
            
            # Last resort: return original query
            return ExpansionResult(
                original_query=query.strip(),
                expanded_query=query.strip(),
                expansion_method="original",
                confidence_score=0.0,
                processing_time_ms=elapsed_ms,
                errors=errors,
                validation_passed=False,
                typo_detected=False,
                typo_correction=None
            )
    
    def _try_llm_expansion(self, query: str, session_id: str) -> Optional[Tuple[str, list]]:
        """
        Attempt to expand query using GitHub Models API.
        
        Returns:
            Tuple of (expanded_query, errors) or None if failed/timed out
        """
        try:
            # Construct the expansion prompt
            prompt = self._construct_expansion_prompt(query)
            
            logger.debug(f"[{session_id}] Calling GitHub LLM for LLM expansion")
            
            import sys
            import os
            sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
            from github_llm_client import get_default_client
            
            client = get_default_client()
            expanded_query = client.generate(
                system_prompt="You are a query expansion assistant. Follow instructions precisely.",
                user_prompt=prompt,
                temperature=self.llm_temperature,
                max_tokens=self.llm_max_tokens
            )
            
            if not expanded_query:
                logger.warning(f"[{session_id}] LLM returned empty response or error")
                return None
                
            expanded_query = expanded_query.strip()
            
            if len(expanded_query.split()) < 3:
                logger.warning(f"[{session_id}] LLM response too short: '{expanded_query}'")
                return None
            
            logger.debug(f"[{session_id}] LLM expansion result: '{expanded_query}'")
            return (expanded_query, [])
            
        except Exception as e:
            logger.error(f"[{session_id}] Exception in LLM expansion: {str(e)}")
            return None
    
    def _construct_expansion_prompt(self, query: str) -> str:
        """
        Construct the prompt for LLM query expansion.
        
        Temperature is 0.0 to ensure deterministic, consistent output.
        """
        return f"""You are a query expansion expert for a cybersecurity company (CSU).
Your task: Expand short user queries into longer, more specific queries that include relevant context.

RULES:
1. Preserve the user's original intent - NEVER change what they're asking about
2. Add relevant synonyms and related terms
3. Add "CSU" context when appropriate (most queries are about the company)
4. Expand abbreviations
5. Fix obvious typos
6. Convert fragments into complete questions
7. Output ONLY the expanded query with no explanation or commentary

EXAMPLES:
- Input: "services" → Output: "What are CSU's services, offerings, products, and solutions?"
- Input: "email id?" → Output: "What is CSU's contact email address and how can I reach CSU?"
- Input: "what about cloud?" → Output: "What are CSU's cloud computing services, cloud security solutions?"
- Input: "servces" → Output: "What are CSU's services, offerings, products, and solutions?"

User query to expand: "{query}"

Expanded query:"""
    
    def _detect_typo(self, query: str) -> Optional[str]:
        """
        Detect and correct common typos in query.
        
        Returns:
            Corrected query if typo found and corrected, None otherwise
        """
        try:
            typos_map = self.expansion_rules.get('expansion_rules', {}).get('typos', {})
            typo_config = self.expansion_rules.get('typo_detection', {})
            
            if not typo_config.get('enabled', True):
                return None
            
            # Direct typo lookup
            query_lower = query.lower().strip()
            if query_lower in typos_map:
                corrected = typos_map[query_lower]
                logger.debug(f"Typo detected: '{query}' → '{corrected}'")
                return corrected
            
            # Edit distance-based typo detection
            max_distance = typo_config.get('max_edit_distance', 2)
            min_length = typo_config.get('min_query_length', 3)
            
            if len(query_lower) >= min_length:
                for typo, correction in typos_map.items():
                    distance = self._edit_distance(query_lower, typo)
                    if distance <= max_distance and distance > 0:
                        logger.debug(f"Typo detected (edit distance {distance}): '{query}' → '{correction}'")
                        return correction
            
            return None
            
        except Exception as e:
            logger.error(f"Exception in typo detection: {str(e)}")
            return None
    
    def _edit_distance(self, s1: str, s2: str) -> int:
        """Calculate Levenshtein distance between two strings."""
        if len(s1) < len(s2):
            return self._edit_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    def _try_rule_based_expansion(
        self, query: str, session_id: str, typo_was_corrected: bool
    ) -> Optional[Tuple[str, str, float, list]]:
        """
        Attempt rule-based expansion using predefined rules.
        
        Returns:
            Tuple of (expanded_query, match_type, confidence, errors) or None if no match
        """
        try:
            expansion_rules = self.expansion_rules.get('expansion_rules', {})
            confidence_base = self.expansion_rules.get('confidence_adjustments', {})
            
            query_lower = query.lower().strip()
            
            # Try exact match in ultra_short
            ultra_short = expansion_rules.get('ultra_short', {})
            if query_lower in ultra_short:
                expanded = ultra_short[query_lower].get('expanded_query', query)
                confidence = confidence_base.get('rule_based_exact_match', 0.80)
                if typo_was_corrected:
                    confidence = confidence_base.get('rule_based_typo_fix', 0.75)
                logger.debug(f"[{session_id}] Rule match (ultra_short exact): confidence={confidence:.2f}")
                return (expanded, "exact_match", confidence, [])
            
            # Try exact match in fragments
            fragments = expansion_rules.get('fragments', {})
            if query_lower in fragments:
                expanded = fragments[query_lower].get('expanded_query', query)
                confidence = confidence_base.get('rule_based_exact_match', 0.80)
                logger.debug(f"[{session_id}] Rule match (fragment exact): confidence={confidence:.2f}")
                return (expanded, "fragment_match", confidence, [])
            
            # Try exact match in domain_context
            domain_context = expansion_rules.get('domain_context', {})
            if query_lower in domain_context:
                expanded = domain_context[query_lower].get('expanded_query', query)
                confidence = confidence_base.get('rule_based_exact_match', 0.80)
                logger.debug(f"[{session_id}] Rule match (domain_context exact): confidence={confidence:.2f}")
                return (expanded, "domain_match", confidence, [])
            
            # Try exact match in compound_queries
            compound_queries = expansion_rules.get('compound_queries', {})
            if query_lower in compound_queries:
                expanded = compound_queries[query_lower].get('expanded_query', query)
                confidence = confidence_base.get('rule_based_exact_match', 0.80)
                logger.debug(f"[{session_id}] Rule match (compound_queries exact): confidence={confidence:.2f}")
                return (expanded, "compound_match", confidence, [])
            
            # Try fuzzy match in ultra_short (similarity > 0.6)
            for rule_query, rule_data in ultra_short.items():
                similarity = difflib.SequenceMatcher(None, query_lower, rule_query).ratio()
                if similarity > 0.6:
                    expanded = rule_data.get('expanded_query', query)
                    confidence = confidence_base.get('rule_based_partial', 0.65)
                    logger.debug(
                        f"[{session_id}] Rule match (ultra_short fuzzy, sim={similarity:.2f}): "
                        f"confidence={confidence:.2f}"
                    )
                    return (expanded, "fuzzy_match", confidence, [])
            
            logger.debug(f"[{session_id}] No rule-based match found for query")
            return None
            
        except Exception as e:
            logger.error(f"[{session_id}] Exception in rule-based expansion: {str(e)}")
            return None
    
    def _validate_expansion(self, original: str, expanded: str) -> Tuple[bool, list]:
        """
        Validate that expansion is good quality.
        
        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []
        validation_config = self.expansion_rules.get('validation', {})
        
        # Check 1: Expansion must be longer (otherwise expansion didn't help)
        original_words = len(original.split())
        expanded_words = len(expanded.split())
        min_expansion = validation_config.get('min_words_expanded', 5)
        
        if expanded_words < min_expansion:
            issues.append(
                f"Expanded query too short ({expanded_words} words, min {min_expansion})"
            )
        
        # Check 2: Expanded must be actual expansion (not just original)
        min_increase = validation_config.get('min_length_increase', 2)
        if expanded_words - original_words < min_increase:
            issues.append(
                f"Expansion too minimal ({expanded_words - original_words} word increase, "
                f"min {min_increase})"
            )
        
        # Check 3: Length sanity check
        max_chars = validation_config.get('max_chars_expanded', 200)
        if len(expanded) > max_chars:
            issues.append(f"Expanded query too long ({len(expanded)} chars, max {max_chars})")
        
        # Check 4: Grammatical check (should contain question mark or be statement)
        if not any(expanded.endswith(c) for c in ['?', '.']):
            issues.append("Expanded query not grammatically complete (missing ? or .)")
        
        # Check 5: Contains CSU context
        if 'csu' not in expanded.lower():
            # This is not a hard error, but it's worth noting
            logger.debug("Validation note: Expanded query doesn't contain CSU context")
        
        is_valid = len(issues) == 0
        return (is_valid, issues)
    
    def _add_minimal_context(self, query: str) -> str:
        """
        Add minimal context when expansion fails.
        Just adds CSU context if not already present.
        """
        if 'csu' not in query.lower():
            return f"CSU: {query}"
        return query
