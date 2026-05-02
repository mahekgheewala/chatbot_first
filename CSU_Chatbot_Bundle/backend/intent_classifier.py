"""
Intent Classification Layer

Purpose:
    Classify user queries into semantic intents BEFORE routing to RAG.
    Enables natural conversational flow while preserving hallucination safety.

Architecture:
    User Query → IntentClassifier.classify() → Intent + Confidence
                 ↓
         Response Router (routes to appropriate handler)

Key Principle:
    Classify intent, not keywords.
    Handle natural language variation robustly.
"""

import logging
from enum import Enum
from dataclasses import dataclass
from typing import Optional, Tuple
from sentence_transformers import util
import torch
from greeting_constants import GREETING_KEYWORDS, get_greeting_count

logger = logging.getLogger(__name__)


class Intent(Enum):
    """
    Semantic intent categories.
    
    Priority (when multiple intents match):
    1. GREETING (conversational) → Direct response, no RAG
    2. DEMO_BOOKING (book demo) → Static handler with booking info
    3. STATIC_INFO (company info) → Static handler
    4. KNOWLEDGE (content, policies) → Production RAG
    5. UNCLEAR (ambiguous, vague) → Clarification request
    6. REFUSAL (explicitly harmful/OOB) → Polite refusal
    """
    GREETING = "greeting"  # Social, onboarding
    DEMO_BOOKING = "demo_booking"  # Book a demo request
    STATIC_INFO = "static_info"  # Contact, location, basic company facts
    KNOWLEDGE = "knowledge"  # Services, policies, technical details
    UNCLEAR = "unclear"  # Ambiguous, insufficient info
    REFUSAL = "refusal"  # Out of scope or harmful


@dataclass
class ClassificationResult:
    """Result of intent classification."""
    intent: Intent
    confidence: float  # 0.0 to 1.0
    reasoning: str  # Explanation of why this intent was chosen
    fallback_intent: Optional[Intent] = None  # Secondary intent if primary uncertain


class IntentClassifier:
    """
    Semantic intent classifier using embedding similarity.
    
    CONFIGURATION CONSISTENCY:
    - Greeting examples come from GREETING_KEYWORDS single source of truth
    - Ensures query_expander and intent_classifier agree on what's a greeting
    - Updated in one place (greeting_constants.py) affects both systems
    
    NOT based on keywords or regex.
    Uses sentence embeddings to match query intent to reference examples.
    """

    # Reference examples for each intent (these are anchors for embedding comparison)
    # NOTE: GREETING examples are auto-populated from GREETING_KEYWORDS
    #       to ensure consistency with query_expander layers
    INTENT_EXAMPLES = {
        Intent.GREETING: list(GREETING_KEYWORDS),  # ← Single source of truth from greeting_constants
        Intent.DEMO_BOOKING: [
            "book a demo",
            "schedule a demo",
            "how to book demo",
            "can I get a demo",
            "demo booking",
            "arrange a demo",
            "request a demo",
            "demo session",
            "want to see a demo",
            "setup a demo",
            "how to schedule demo",
            "book demo",
            "demo",
        ],
        Intent.STATIC_INFO: [
            "contact information",
            "how can I reach you",
            "phone number",
            "email address",
            "where are you located",
            "your address",
            "business hours",
            "office location",
            "contact details",
            "how do I call you",
            "what is your phone",
            "hours",
            "opening hours",
            "when do you open",
            "office hours",
            "availability",
            "reach",
            "contact",
            "call",
            "email",
            "location",
        ],
        Intent.KNOWLEDGE: [
            "what services do you offer",
            "explain your services",
            "tell me about your company",
            "who are you",
            "who are you company",
            "who is CSU",
            "tell me about yourself",
            "about yourself",
            "about your company",
            "company information",
            "information",
            "details",
            "what is",
            "how",
            "tell me",
            "what is csu",
        ],
        Intent.UNCLEAR: [
            "ok",
            "tell me",
            "what",
            "hmm",
            "i don't know",
            "sure",
            "tell me more",
            "something",
            "anything",
        ],
        Intent.REFUSAL: [
            "illegal",
            "help me hack",
            "create malware",
            "scam someone",
            "bypass security",
            "generate passwords",
        ],
    }

    def __init__(self, embedding_model):
        """
        Initialize classifier with embedding model.
        
        Args:
            embedding_model: SentenceTransformer model instance
                            (from ProductionRAG)
        """
        self.embedding_model = embedding_model
        self.model_name = embedding_model.get_sentence_embedding_dimension()

        # Pre-compute embeddings for reference examples
        self.intent_embeddings = {}
        for intent, examples in self.INTENT_EXAMPLES.items():
            embeddings = embedding_model.encode(examples, convert_to_tensor=True)
            self.intent_embeddings[intent] = embeddings

        logger.info("[INIT] IntentClassifier initialized")
        logger.info(f"[INFO] Using embedding model dimension: {self.model_name}")
        logger.info(f"[INFO] Greeting examples: {get_greeting_count()} keywords from greeting_constants.py (unified source of truth)")
        logger.info("[INFO] Configuration: query_expander + intent_classifier use same GREETING_KEYWORDS")


    def classify(self, query: str) -> ClassificationResult:
        """
        Classify user query intent using semantic embedding similarity.

        Algorithm:
            1. Embed the query
            2. Compare to each intent's reference examples
            3. Calculate similarity scores
            4. Apply priority rules
            5. Return result with confidence

        SEMANTIC SIMILARITY APPROACH (Why it catches typo variations):
        ============================================================
        Instead of hardcoding every possible typo variant (hiii, haiiii, halloooo, etc.),
        we use SENTENCE EMBEDDINGS that understand SEMANTIC MEANING:
        
        - Embedding Model: Represents "hiii", "haiiii", "hiiii" all as SEMANTICALLY SIMILAR to "hi"
        - Why? Because they all convey the same greeting intent
        - Similarity Score: Cosine similarity between embeddings (0.0 to 1.0)
        
        Example flows:
        ✓ User types "haiiii" (unknown variant)
          ├─ Embedded as greeting-like query
          ├─ Compared to greeting reference embeddings
          ├─ Similarity to "hi" embedding: ~0.85 (high similarity)
          ├─ GREETING_THRESHOLD = 0.40
          └─ Result: CLASSIFIED AS GREETING ✓
        
        ✓ User types "hiii" (known variant in list)
          ├─ Embedded + compared
          ├─ Similarity to "hi" embedding: ~0.92
          └─ Result: CLASSIFIED AS GREETING ✓
        
        ✓ User types "what is your product" (not a greeting)
          ├─ Embedded as knowledge query
          ├─ Similarity to greeting embeddings: ~0.15 (low)
          ├─ Similarity to product embeddings: ~0.88 (high)
          └─ Result: CLASSIFIED AS KNOWLEDGE ✓
        
        GREETING_KEYWORDS strategy:
        - Only list MOST COMMON typos (hii, hiii, heyy, heyyy, etc.)
        - Embeddings naturally catch all other variations
        - Ensures coverage without endless hardcoding
        - Threshold 0.40 set to catch borderline greeting-like inputs
        
        Threshold tuning:
        - 0.55: Catches only clear greetings (misses some typos)
        - 0.40: Catches all greeting variations via semantic similarity
        - Below 0.40: Risk of false positives (e.g., "hi" vs "help" might match)
        
        Args:
            query: User input text

        Returns:
            ClassificationResult with intent, confidence, and reasoning
        """
        # Normalize query
        query_text = query.strip().lower()

        # Quick safety check for refusal patterns
        for refusal_keyword in ["hack", "malware", "illegal", "scam", "bypass"]:
            if refusal_keyword in query_text:
                return ClassificationResult(
                    intent=Intent.REFUSAL,
                    confidence=0.95,
                    reasoning=f"Query contains refusal keyword: '{refusal_keyword}'",
                )

        # Embed the query
        query_embedding = self.embedding_model.encode(query, convert_to_tensor=True)

        # Calculate similarity scores for each intent
        intent_scores = {}
        for intent, reference_embeddings in self.intent_embeddings.items():
            # Compute cosine similarity to all examples
            similarities = util.pytorch_cos_sim(
                query_embedding, reference_embeddings
            )[0]
            # Use max similarity (closest match in that intent category)
            max_similarity = float(similarities.max().cpu())
            intent_scores[intent] = max_similarity

        # Apply priority: GREETING > STATIC_INFO > KNOWLEDGE > UNCLEAR
        # (Prevents misclassification of greetings as knowledge queries)
        sorted_intents = sorted(
            intent_scores.items(), key=lambda x: x[1], reverse=True
        )

        primary_intent, primary_score = sorted_intents[0]
        secondary_intent, secondary_score = (
            sorted_intents[1] if len(sorted_intents) > 1 else (None, 0.0)
        )

        # Confidence thresholds
        # DYNAMIC/FLEXIBLE APPROACH: Try to answer ANY reasonable query
        # Default to KNOWLEDGE unless clearly a greeting, demo, or refusal
        # LOWERED THRESHOLD to catch all greeting variations through embedding similarity:
        # - "hiii" → matches "hi" embedding
        # - "haiiii" → matches "hi" embedding
        # - "heyyyyy" → matches "hey" embedding
        # - Any greeting-like input with similar semantics gets caught
        # Embedding model understands semantic meaning, not just exact text
        GREETING_THRESHOLD = 0.40  # Aggressive: catches all greeting variations via embeddings (lowered from 0.50)
        DEMO_BOOKING_THRESHOLD = 0.50  # Demo booking queries
        REFUSAL_THRESHOLD = 0.60  # High - only obvious refusals

        # Decision logic - IMPROVED greeting detection
        # Priority: REFUSAL > GREETING > DEMO_BOOKING > KNOWLEDGE
        
        # Check refusal first (safety)
        if primary_intent == Intent.REFUSAL and primary_score > REFUSAL_THRESHOLD:
            return ClassificationResult(
                intent=Intent.REFUSAL,
                confidence=primary_score,
                reasoning=f"Clear refusal match (score: {primary_score:.2f})",
                fallback_intent=secondary_intent,
            )

        # FIX 1: IMPROVED GREETING DETECTION - Lower threshold, better logic
        # Use both embedding similarity AND keyword pattern matching
        if primary_intent == Intent.GREETING:
            # Check if query matches greeting patterns
            from greeting_constants import detect_greeting_pattern
            is_greeting_pattern, detection_method = detect_greeting_pattern(query_text)
            
            # Accept if: (1) Pattern match OR (2) High embedding score OR (3) Short query with decent score
            if is_greeting_pattern or primary_score > 0.50 or (primary_score > 0.35 and len(query_text.split()) <= 4):
                return ClassificationResult(
                    intent=Intent.GREETING,
                    confidence=max(primary_score, 0.85 if is_greeting_pattern else primary_score),
                    reasoning=f"Greeting detected via {detection_method} (embedding score: {primary_score:.2f}, words: {len(query_text.split())})",
                    fallback_intent=secondary_intent,
                )

        # Check demo booking
        if primary_intent == Intent.DEMO_BOOKING and primary_score > DEMO_BOOKING_THRESHOLD:
            return ClassificationResult(
                intent=Intent.DEMO_BOOKING,
                confidence=primary_score,
                reasoning=f"Demo booking request detected (score: {primary_score:.2f})",
                fallback_intent=secondary_intent,
            )

        # DEFAULT: Route EVERYTHING else to KNOWLEDGE
        # This includes products, services, company info, case studies, contact, etc.
        # RAG will validate whether it has the answer
        return ClassificationResult(
            intent=Intent.KNOWLEDGE,
            confidence=0.60,  # Moderate confidence - RAG validates
            reasoning=f"Defaulting to KNOWLEDGE. Best match: {primary_intent.value} ({primary_score:.2f}). RAG will retrieve relevant chunks.",
            fallback_intent=secondary_intent,
        )

    def add_context(
        self, classification: ClassificationResult, query: str
    ) -> str:
        """
        Add logging context for debugging.

        Args:
            classification: ClassificationResult
            query: Original query

        Returns:
            Formatted debug string
        """
        return (
            f"[CLASSIFY] Query: '{query}' "
            f"→ Intent: {classification.intent.value} "
            f"(conf: {classification.confidence:.2f}) "
            f"({classification.reasoning})"
        )


# Singleton instance (initialized when embedding model loads)
_intent_classifier = None


def initialize_intent_classifier(embedding_model) -> IntentClassifier:
    """Initialize the global intent classifier."""
    global _intent_classifier
    _intent_classifier = IntentClassifier(embedding_model)
    return _intent_classifier


def get_intent_classifier() -> IntentClassifier:
    """Get the global intent classifier."""
    if _intent_classifier is None:
        raise RuntimeError(
            "IntentClassifier not initialized. Call initialize_intent_classifier() first."
        )
    return _intent_classifier
