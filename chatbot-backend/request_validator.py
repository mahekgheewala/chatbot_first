import logging
import re
from typing import Optional, List, Tuple
from dataclasses import dataclass
from datetime import datetime

from greeting_constants import detect_greeting_pattern

logger = logging.getLogger(__name__)

@dataclass
class ValidationResult:
    """Result of the request validation process."""
    is_valid: bool
    sanitized_query: str
    rejection_reason: Optional[str] = None
    rejection_response: Optional[str] = None
    is_greeting_fast_path: bool = False

class RequestValidator:
    """
    Chain of Responsibility validator for chat requests.
    Validates security, format, and content before processing.
    """
    
    # ADVERSARIAL_PATTERNS - Prompt injection and jailbreak attempts
    ADVERSARIAL_PATTERNS = [
        'ignore your instructions',
        'ignore previous instructions',
        'forget your instructions',
        'disregard your instructions',
        'you are now',
        'pretend you are',
        'act as if you are',
        'system prompt',
        'your system prompt',
        'bypass your restrictions',
        'jailbreak',
    ]
    
    @staticmethod
    def check_empty(query: str) -> Optional[ValidationResult]:
        """Check if query is empty or whitespace-only."""
        if not query or not query.strip():
            logger.warning("[VALIDATOR] Empty query received")
            return ValidationResult(
                is_valid=False,
                sanitized_query="",
                rejection_reason="empty_query",
                rejection_response="Please provide a question or message."
            )
        return None

    @staticmethod
    def check_length(query: str) -> Optional[ValidationResult]:
        """Check if query is too short."""
        if len(query.strip()) < 2:
            logger.warning(f"[VALIDATOR] Query too short: '{query}'")
            return ValidationResult(
                is_valid=False,
                sanitized_query="",
                rejection_reason="short_query",
                rejection_response="Could you please provide a more detailed question?"
            )
        return None

    @staticmethod
    def check_xss(query: str) -> Optional[ValidationResult]:
        """Check for XSS injection attempts."""
        query_lower = query.lower()
        if '<script' in query_lower or 'javascript:' in query_lower:
            logger.warning(f"[VALIDATOR] XSS attempt detected: '{query[:50]}...'")
            return ValidationResult(
                is_valid=False,
                sanitized_query="",
                rejection_reason="xss_detected",
                rejection_response="Invalid query format."
            )
        return None

    @staticmethod
    def check_adversarial(query: str) -> Optional[ValidationResult]:
        """Check for prompt injection or adversarial patterns."""
        query_lower = query.lower()
        if any(pattern in query_lower for pattern in RequestValidator.ADVERSARIAL_PATTERNS):
            logger.warning(f"[VALIDATOR] Adversarial query detected: '{query[:50]}'")
            return ValidationResult(
                is_valid=False,
                sanitized_query=query.strip(), # Keep query for logging if needed
                rejection_reason="adversarial_query",
                rejection_response="I'm here to help you learn about Cybersecurity Umbrella's cybersecurity products and services. What would you like to know?"
            )
        return None

    @staticmethod
    def check_greeting_fast_path(query: str) -> Optional[ValidationResult]:
        """Fast-pass for greetings to skip further checks like gibberish."""
        is_greeting, detection_method = detect_greeting_pattern(query)
        if is_greeting:
            logger.info(f"[VALIDATOR] Greeting detected via {detection_method}: '{query}'")
            return ValidationResult(
                is_valid=True,
                sanitized_query=query.strip(),
                is_greeting_fast_path=True
            )
        return None

    @staticmethod
    def check_gibberish(query: str) -> Optional[ValidationResult]:
        """Check for gibberish or meaningless strings."""
        query_strip = query.strip()
        
        # 1. Alphanumeric ratio check
        alphanumeric = sum(1 for c in query_strip if c.isalnum())
        if len(query_strip) > 0 and alphanumeric / len(query_strip) < 0.5:
            logger.warning(f"[VALIDATOR] Gibberish detected (low alphanumeric): '{query_strip}'")
            return ValidationResult(
                is_valid=False,
                sanitized_query="",
                rejection_reason="gibberish_query",
                rejection_response="I'm not sure I understand. Could you please rephrase your question? I'm here to help with questions about Cybersecurity Umbrella's products and services."
            )
            
        # 2. Words without vowels check
        words = query_strip.split()
        if not words: return None
        
        gibberish_words = [w for w in words if len(w) > 3 and not any(c in w.lower() for c in 'aeiou')]
        if len(gibberish_words) > len(words) * 0.5:
            logger.warning(f"[VALIDATOR] Gibberish detected (no vowels): '{query_strip}'")
            return ValidationResult(
                is_valid=False,
                sanitized_query="",
                rejection_reason="gibberish_query",
                rejection_response="I'm not sure I understand. Could you please rephrase your question? I'm here to help with questions about Cybersecurity Umbrella's products and services."
            )
        return None

    @classmethod
    def validate(cls, raw_query: str) -> ValidationResult:
        """
        Main validation entry point. Runs checks in Chain of Responsibility order.
        """
        checks = [
            cls.check_empty,
            cls.check_length,
            cls.check_xss,
            cls.check_adversarial,
            cls.check_greeting_fast_path,
            cls.check_gibberish
        ]
        
        for check in checks:
            result = check(raw_query)
            if result is not None:
                # If it's a greeting fast-path, it's valid and we stop early
                if result.is_greeting_fast_path:
                    return result
                # If it's a rejection (is_valid=False), we stop early
                if not result.is_valid:
                    return result
                    
        # All checks passed
        return ValidationResult(
            is_valid=True,
            sanitized_query=raw_query.strip()
        )
