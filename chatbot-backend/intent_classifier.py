"""
Intent Classification Layer

Purpose:
    Classify user queries into semantic intents BEFORE routing to RAG.
    Enables natural conversational flow while preserving hallucination safety.

Architecture (4-Layer):
    Layer 1: Keyword Overrides
    Layer 2: Semantic Anchor Sentences
    Layer 3: Similarity Scoring & Decision
    Layer 4: Confidence Logging
"""

import logging
from enum import Enum
from dataclasses import dataclass
from typing import Optional, Tuple, Dict
from sentence_transformers import util
import torch

logger = logging.getLogger(__name__)


class Intent(Enum):
    """Semantic intent categories."""
    GREETING = "greeting"
    STATIC_INFO = "static_info"
    KNOWLEDGE = "knowledge"
    DEMO_BOOKING = "demo_booking"
    BOT_IDENTITY = "bot_identity"
    UNCLEAR = "unclear"
    REFUSAL = "refusal"


@dataclass
class ClassificationResult:
    """Result of intent classification."""
    intent: Intent
    confidence: float
    reasoning: str
    method: str  # "keyword_override" or "embedding_similarity"
    second_intent: Optional[Intent] = None
    second_score: float = 0.0


class IntentClassifier:
    """
    4-Layer Semantic Intent Classifier.
    """

    # LAYER 1: KEYWORD OVERRIDES
    # These fire before any embedding calculation.
    KEYWORD_OVERRIDE_MAP = {
        "who are you": Intent.BOT_IDENTITY,
        "what are you": Intent.BOT_IDENTITY,
        "are you a bot": Intent.BOT_IDENTITY,
        "are you ai": Intent.BOT_IDENTITY,
        "are you an ai": Intent.BOT_IDENTITY,
        "who am i talking to": Intent.BOT_IDENTITY,
        "introduce yourself": Intent.BOT_IDENTITY,
        "what can you do": Intent.BOT_IDENTITY,
        "what do you do": Intent.BOT_IDENTITY,
        "tell me about yourself": Intent.BOT_IDENTITY,
        "book a demo": Intent.DEMO_BOOKING,
        "schedule a demo": Intent.DEMO_BOOKING,
        "connect": Intent.STATIC_INFO,
        "get in touch": Intent.STATIC_INFO,
        "reach out": Intent.STATIC_INFO,
        "talk to someone": Intent.STATIC_INFO,
        "speak with": Intent.STATIC_INFO,
        "contact you": Intent.STATIC_INFO,
    }

    # LAYER 2: SEMANTIC ANCHOR SENTENCES
    ANCHOR_SENTENCES = {
        Intent.GREETING: "I am saying hello or greeting the assistant",
        Intent.STATIC_INFO: "I want to contact or reach the company for information or to speak with someone",
        Intent.KNOWLEDGE: "I want to learn about the company's products, services, or capabilities",
        Intent.DEMO_BOOKING: "I want to schedule or book a demonstration of a product",
        Intent.BOT_IDENTITY: "I want to know what this assistant is and who I am talking to",
    }

    # LAYER 3: CONFIGURATION
    SIMILARITY_THRESHOLD = 0.35

    def __init__(self, embedding_model):
        """Initialize with cached anchor vectors."""
        self.embedding_model = embedding_model
        
        # Pre-compute and cache anchor embeddings
        self.anchor_embeddings = {}
        for intent, sentence in self.ANCHOR_SENTENCES.items():
            embedding = embedding_model.encode(sentence, convert_to_tensor=True)
            self.anchor_embeddings[intent] = embedding

        logger.info("[INIT] IntentClassifier (4-Layer) initialized")

    def classify(self, query: str) -> ClassificationResult:
        """Execute the 4-layer classification pipeline."""
        query_text = query.strip().lower()

        # LAYER 1: KEYWORD OVERRIDES
        for phrase, intent in self.KEYWORD_OVERRIDE_MAP.items():
            if phrase in query_text:
                return ClassificationResult(
                    intent=intent,
                    confidence=1.0,
                    reasoning=f"Matched keyword override: '{phrase}'",
                    method="keyword_override"
                )

        # LAYER 2 & 3: SEMANTIC SIMILARITY
        query_vector = self.embedding_model.encode(query, convert_to_tensor=True)
        
        scores = {}
        for intent, anchor_vector in self.anchor_embeddings.items():
            # Use max similarity if we had multiple examples, but here we use single anchor
            similarity = util.pytorch_cos_sim(query_vector, anchor_vector)[0][0]
            scores[intent] = float(similarity)

        # Sort results
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        primary_intent, primary_score = sorted_scores[0]
        secondary_intent, secondary_score = sorted_scores[1]

        # Decision
        final_intent = primary_intent if primary_score >= self.SIMILARITY_THRESHOLD else Intent.UNCLEAR
        
        # Build result
        result = ClassificationResult(
            intent=final_intent,
            confidence=primary_score,
            reasoning=f"Semantic match ({primary_score:.2f}) vs anchor",
            method="embedding_similarity",
            second_intent=secondary_intent,
            second_score=secondary_score
        )

        # LAYER 4: CONFIDENCE LOGGING
        self._log_classification(query, result)
        
        return result

    def _log_classification(self, query: str, res: ClassificationResult):
        """Detailed telemetry for classification decisions."""
        log_msg = (
            f"[INTENT] Query: '{query}' | "
            f"Result: {res.intent.name} ({res.confidence:.2f}) | "
            f"Method: {res.method} | "
            f"2nd: {res.second_intent.name if res.second_intent else 'None'} ({res.second_score:.2f})"
        )
        
        if res.method == "embedding_similarity":
            if res.confidence < 0.50:
                log_msg += " | ⚠️ LOW_CONFIDENCE"
            if (res.confidence - res.second_score) < 0.10:
                log_msg += " | ⚠️ LOW_MARGIN"
        
        logger.info(log_msg)

    def add_context(self, classification: ClassificationResult, query: str) -> str:
        """Backwards compatibility for logging utility."""
        return f"[CLASSIFY] {classification.intent.name} (conf: {classification.confidence:.2f})"


# Singleton instance
_intent_classifier = None

def initialize_intent_classifier(embedding_model) -> IntentClassifier:
    global _intent_classifier
    _intent_classifier = IntentClassifier(embedding_model)
    return _intent_classifier

def get_intent_classifier() -> IntentClassifier:
    if _intent_classifier is None:
        raise RuntimeError("IntentClassifier not initialized.")
    return _intent_classifier
