"""
Follow-Up Query Detection

Purpose:
    Identify when a user query is a follow-up or referential question.
    Detect pronouns, short queries, region-only mentions, continuations.

Examples of Follow-Ups (should be DETECTED):
    - "what about India?" (region-only query)
    - "contact info" (short, likely follow-up to location question)
    - "is it open on weekends?" (pronoun reference)
    - "what about that?" (pronoun reference)
    - "and internships?" (continuation marker)

Examples of NEW TOPICS (should NOT be detected as follow-ups):
    - "what are your products?" (full new question)
    - "how does your training work?" (specific service question)
    - "tell me about CSU" (new topic)
"""

import logging
import re
from typing import Tuple

logger = logging.getLogger(__name__)


class FollowUpDetector:
    """
    Detect if a query is likely a follow-up or referential question.
    """

    # Pronouns that indicate reference to previous context
    PRONOUNS = {
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "there",
        "they",
        "them",
        "what about it",
    }

    # Region keywords (when mentioned alone, likely follow-up)
    REGION_MENTIONS = {"india", "canada", "india?", "canada?", "surat", "toronto", "what about india"}

    # Continuation markers
    CONTINUATION_MARKERS = {
        "what about",
        "also",
        "how about",
        "what else",
        "any",
        "any more",
        "tell me more about",
        "tell me about",
    }

    # Short question patterns (likely follow-ups)
    SHORT_PATTERNS = [
        r"^(contact|address|location|hours|phone|email|website|office)\s*\??$",
        r"^(where|what|how|when)\s*\??$",
        r"^(is\s+it|are\s+they|do\s+you)\s*\??$",
    ]

    @staticmethod
    def is_followup(query: str, context_exists: bool) -> Tuple[bool, str]:
        """
        Determine if query is a follow-up.

        Args:
            query: User query text
            context_exists: Whether conversation state has active topic/entity

        Returns:
            Tuple of (is_followup: bool, reason: str)
        """
        query_lower = query.lower().strip()

        # If no context, can't be a follow-up
        if not context_exists:
            logger.debug("[FOLLOWUP] No context exists, not a follow-up")
            return False, "no_context"

        # Check 1: Pronoun reference
        pronouns_found = [p for p in FollowUpDetector.PRONOUNS if p in query_lower]
        if pronouns_found:
            logger.debug(f"[FOLLOWUP] Pronouns detected: {pronouns_found}")
            return True, f"pronoun_reference ({pronouns_found[0]})"

        # Check 2: Region-only mention
        if query_lower in FollowUpDetector.REGION_MENTIONS:
            logger.debug(f"[FOLLOWUP] Region mention: {query_lower}")
            return True, "region_mention"

        # Check 3: Short query patterns
        for pattern in FollowUpDetector.SHORT_PATTERNS:
            if re.match(pattern, query_lower):
                logger.debug(f"[FOLLOWUP] Short pattern matched: {pattern}")
                return True, "short_query"

        # Check 4: Continuation markers
        for marker in FollowUpDetector.CONTINUATION_MARKERS:
            if marker in query_lower:
                logger.debug(f"[FOLLOWUP] Continuation marker: {marker}")
                return True, f"continuation ({marker})"

        # Check 5: Very short query (1-3 words)
        words = query_lower.split()
        if len(words) <= 2 and len(query_lower) < 25:
            logger.debug(f"[FOLLOWUP] Very short query: {len(words)} words")
            return True, "very_short"

        logger.debug("[FOLLOWUP] No follow-up signals detected")
        return False, "new_query"

    @staticmethod
    def extract_region_mention(query: str) -> str:
        """
        Extract region mention from query if present.

        Args:
            query: User query text

        Returns:
            Region name (india/canada) or empty string
        """
        query_lower = query.lower()

        if "india" in query_lower or "surat" in query_lower:
            return "india"
        elif "canada" in query_lower or "toronto" in query_lower:
            return "canada"

        return ""

    @staticmethod
    def extract_entity_mention(query: str) -> str:
        """
        Extract specific entity mention from query if present.

        Args:
            query: User query text

        Returns:
            Entity name or empty string
        """
        query_lower = query.lower()

        # Check for specific product names
        products = ["cxo map", "cxo risk", "cxo training", "soc central"]
        for product in products:
            if product in query_lower:
                return product.upper()

        # Check for service/topic mentions
        services = ["internship", "career", "office", "hour", "support"]
        for service in services:
            if service in query_lower:
                return service.capitalize()

        return ""
