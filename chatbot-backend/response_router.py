"""
Response Router - Intent-Based Routing with Conversation Context
"""

import logging
from typing import Tuple, Optional, List, Dict, Any
from dataclasses import dataclass
from intent_classifier import Intent, ClassificationResult, get_intent_classifier
from static_responses import get_static_handler
from production_rag import ProductionRAG
from conversation_state import (
    get_state_manager,
    ConversationState,
)
from followup_detector import FollowUpDetector
from query_enricher import QueryEnricher
from query_preprocessor import QueryPreprocessor
from greeting_constants import detect_greeting_pattern

logger = logging.getLogger(__name__)


@dataclass
class RoutingDecision:
    """Result of routing decision."""
    intent: Intent
    handler_type: str  # "greeting", "static", "rag", "clarification", "refusal", "bot_identity"
    should_use_rag: bool
    should_respond_directly: bool
    reasoning: str


class ResponseRouter:
    """
    Routes queries to appropriate handlers based on intent.
    """

    # Response messages
    CLARITY_MESSAGES = {
        "default": "I'm not quite sure what you're asking. Could you please provide more details?",
    }

    REFUSAL_MESSAGES = {
        "default": "I'm sorry, I cannot help with that request as it is outside my scope.",
    }

    # STEP 4A: DISPATCH TABLE FOR ROUTING
    INTENT_ROUTING_TABLE = {
        Intent.GREETING: RoutingDecision(
            intent=Intent.GREETING, handler_type="greeting", should_use_rag=False,
            should_respond_directly=True, reasoning="Greeting - instant response."
        ),
        Intent.BOT_IDENTITY: RoutingDecision(
            intent=Intent.BOT_IDENTITY, handler_type="bot_identity", should_use_rag=True,
            should_respond_directly=False, reasoning="Bot identity question — retrieve from identity chunk."
        ),
        Intent.DEMO_BOOKING: RoutingDecision(
            intent=Intent.DEMO_BOOKING, handler_type="rag", should_use_rag=True,
            should_respond_directly=False, reasoning="Demo booking routed to RAG."
        ),
        Intent.STATIC_INFO: RoutingDecision(
            intent=Intent.STATIC_INFO, handler_type="rag", should_use_rag=True,
            should_respond_directly=False, reasoning="Contact/Static info retrieved via RAG."
        ),
        Intent.KNOWLEDGE: RoutingDecision(
            intent=Intent.KNOWLEDGE, handler_type="rag", should_use_rag=True,
            should_respond_directly=False, reasoning="General knowledge query."
        ),
        Intent.UNCLEAR: RoutingDecision(
            intent=Intent.UNCLEAR, handler_type="clarification", should_use_rag=False,
            should_respond_directly=True, reasoning="Insufficient info."
        ),
        Intent.REFUSAL: RoutingDecision(
            intent=Intent.REFUSAL, handler_type="refusal", should_use_rag=False,
            should_respond_directly=True, reasoning="Out of scope."
        )
    }

    def __init__(self, production_rag: ProductionRAG):
        self.rag = production_rag
        self.static_handler = get_static_handler()
        self.intent_classifier = get_intent_classifier()
        self.state_manager = get_state_manager()

        # STEP 4C: DISPATCH TABLE FOR HANDLERS
        self.HANDLER_MAP = {
            "greeting": self._handle_greeting,
            "bot_identity": self._handle_bot_identity,
            "rag": self._handle_knowledge_wrapper,
            "clarification": self._handle_clarification,
            "refusal": self._handle_refusal
        }

        logger.info("[INIT] ResponseRouter with Dispatch Table initialized")

    def route(self, query: str, classification: ClassificationResult) -> RoutingDecision:
        """Step 4A: Clean route() function under 10 lines."""
        decision = self.INTENT_ROUTING_TABLE.get(classification.intent)
        if decision is None:
            logger.warning(f"Unknown intent: {classification.intent}")
            return self.INTENT_ROUTING_TABLE[Intent.UNCLEAR]
        logger.info(f"[ROUTE] {classification.intent.name} → {decision.handler_type}")
        return decision

    def execute(self, query: str, session_id: Optional[str] = None) -> Tuple[str, str, Dict]:
        """Execute full pipeline."""
        if session_id is None: session_id = "default_session"
        
        # Preprocessing
        processed_query, preprocessing_metadata = QueryPreprocessor.preprocess(query)
        
        # Greeting Fast-path
        is_greeting_fast, _ = detect_greeting_pattern(processed_query)
        if is_greeting_fast:
            res, cit = self._handle_greeting()
            return res, "greeting", cit

        # State & Enrichment
        state = self.state_manager.get_or_create_state(session_id)
        is_followup, _ = FollowUpDetector.is_followup(processed_query, state.is_followup_likely())
        enriched_query = QueryEnricher.enrich_query(processed_query, state if is_followup else None)

        # Classification & Routing
        classification = self.intent_classifier.classify(enriched_query)
        decision = self.route(enriched_query, classification)

        # Execution via Dispatch Table
        handler = self.HANDLER_MAP.get(decision.handler_type)
        if not handler:
            return "I'm not sure how to help with that.", "unclear", {}

        # Handle specific arguments for knowledge wrapper
        if decision.handler_type == "rag":
            response, citation_map = handler(enriched_query, session_id, original_query=query)
        else:
            response, citation_map = handler()

        # State Update
        self._update_state_after_response(enriched_query, decision, state, session_id)

        return response, decision.handler_type, citation_map

    # ===== HANDLERS =====

    def _handle_greeting(self) -> Tuple[str, Dict]:
        res = self.static_handler.get_greeting_response()
        return res if res else "Hello! How can I help you today?", {}

    def _handle_bot_identity(self) -> Tuple[str, Dict]:
        """Step 4C: Standardized query to retrieve BOT_IDENTITY chunk."""
        result = self.rag.answer_query(
            "What is the CSU virtual assistant and what can it help with?",
            intent_type="bot_identity"
        )
        answer = result.get("answer")
        if not answer:
            return "I am the CSU Virtual Assistant. I can help you learn about our products, services, and contact information. What would you like to know?", {}
        return answer, {}

    def _handle_knowledge_wrapper(self, query: str, session_id: str, original_query: str) -> Tuple[str, Dict]:
        """Wrapper for RAG handler to match dispatch signature."""
        result = self.rag.answer_query(query, original_query=original_query)
        return result.get("answer", ""), result.get("citation_map", {})

    def _handle_clarification(self) -> Tuple[str, Dict]:
        return self.CLARITY_MESSAGES["default"], {}

    def _handle_refusal(self) -> Tuple[str, Dict]:
        return self.REFUSAL_MESSAGES["default"], {}

    def _update_state_after_response(self, query: str, decision: RoutingDecision, state: ConversationState, session_id: str):
        inferred_topic = QueryEnricher.extract_topic_from_query(query)
        self.state_manager.update_state_after_response(
            session_id, topic=inferred_topic, intent=decision.intent.value
        )


# Singleton
_response_router = None

def initialize_response_router(production_rag: ProductionRAG) -> ResponseRouter:
    global _response_router
    _response_router = ResponseRouter(production_rag)
    return _response_router

def get_response_router() -> ResponseRouter:
    if _response_router is None:
        raise RuntimeError("ResponseRouter not initialized.")
    return _response_router
