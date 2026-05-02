"""
Response Router - Intent-Based Routing with Conversation Context

Purpose:
    Route classified queries to the appropriate handler.
    Enriches queries with conversation context for follow-up understanding.
    Ensures correct response path based on intent.

Pipeline:
    User Query
        ↓
    [CONVERSATION STATE ENRICHMENT]
        ↓
    Intent Classification (on enriched query)
        ↓
    Routing Decision
        ↓
    Execute Handler (RAG, static, clarification, etc)
        ↓
    Update Conversation State

Critical Invariant:
    Every query has exactly ONE response path.
    All factual company information comes from RAG dataset.
    Conversation context is lightweight and resettable.
"""

import logging
from typing import Tuple, Optional, List, Dict
from dataclasses import dataclass
from intent_classifier import Intent, ClassificationResult, get_intent_classifier
from static_responses import get_static_handler
from production_rag import ProductionRAG
from conversation_state import (
    get_state_manager,
    ConversationState,
    Topic,
    Region,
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
    handler_type: str  # "greeting", "static", "rag", "clarification", "refusal"
    should_use_rag: bool
    should_respond_directly: bool
    reasoning: str


class ResponseRouter:
    """
    Routes queries to appropriate handlers based on intent.
    
    CRITICAL RULES:
    1. Exactly one handler per query
    2. Greetings never trigger RAG
    3. Static info never hallucinates
    4. Knowledge always goes to RAG
    5. Unclear queries get clarification, not guesses
    """

    # Response messages (pre-approved)
    CLARITY_MESSAGES = {
        "unclear": "Could you please clarify what information you're looking for?",
        "vague": "I'd like to help, but I need a bit more detail. Could you be more specific?",
        "generic": "That's a bit vague. What specifically would you like to know about CSU?",
    }

    REFUSAL_MESSAGES = {
        "out_of_scope": "I'm not able to help with that. I'm specifically designed to answer questions about CSU and our services.",
        "harmful": "I can't assist with that request. Is there something about CSU I can help with instead?",
    }

    def __init__(self, production_rag: ProductionRAG):
        """
        Initialize router with conversation state support.
        
        Args:
            production_rag: ProductionRAG instance for knowledge and factual queries
        """
        self.rag = production_rag
        self.static_handler = get_static_handler()  # Only used for greetings now
        self.intent_classifier = get_intent_classifier()
        self.state_manager = get_state_manager()

        logger.info("[INIT] ResponseRouter initialized with RAG-first architecture + conversation context")
        logger.info("[INIT] Conversation state manager active for follow-up understanding")

    def route(
        self, query: str, classification: ClassificationResult
    ) -> RoutingDecision:
        """
        Route query to appropriate handler.

        Args:
            query: Original user query
            classification: Intent classification result

        Returns:
            RoutingDecision with handler type and reasoning
        """

        intent = classification.intent

        # ===== GREETING ROUTE - ROUTE TO LLM PERSONA =====
        # FIX: Greetings now go through RAG to allow the LLM Persona to handle them
        if intent == Intent.GREETING:
            logger.info("[ROUTE] GREETING → StaticResponseHandler (greeting handler)")
            return RoutingDecision(
                intent=intent,
                handler_type="greeting",
                should_use_rag=False,
                should_respond_directly=True,
                reasoning="Greetings handled by static handler for instant warm response.",
            )

        # ===== DEMO BOOKING ROUTE =====
        if intent == Intent.DEMO_BOOKING:
            logger.info("[ROUTE] DEMO_BOOKING → ProductionRAG")
            return RoutingDecision(
                intent=intent,
                handler_type="rag",
                should_use_rag=True,
                should_respond_directly=False,
                reasoning="Demo booking request routed to RAG for consistent handling via intelligent dataset.",
            )

        # ===== STATIC INFO ROUTE - NOW ROUTES TO RAG =====
        # IMPORTANT: Static info queries (contact, location, office, hours)
        # are now answered from RAG dataset, NOT hardcoded constants.
        # This ensures all factual company information comes from a single source.
        if intent == Intent.STATIC_INFO:
            logger.info("[ROUTE] STATIC_INFO → ProductionRAG (from intelligent dataset)")
            return RoutingDecision(
                intent=intent,
                handler_type="rag",
                should_use_rag=True,
                should_respond_directly=False,
                reasoning="Company factual information now retrieved from RAG dataset for consistency and accuracy.",
            )

        # ===== KNOWLEDGE ROUTE =====
        if intent == Intent.KNOWLEDGE:
            logger.info("[ROUTE] KNOWLEDGE → ProductionRAG")
            return RoutingDecision(
                intent=intent,
                handler_type="rag",
                should_use_rag=True,
                should_respond_directly=False,
                reasoning="Knowledge query requires RAG with strict safety enforced.",
            )

        # ===== UNCLEAR ROUTE =====
        if intent == Intent.UNCLEAR:
            logger.info("[ROUTE] UNCLEAR → Clarification")
            return RoutingDecision(
                intent=intent,
                handler_type="clarification",
                should_use_rag=False,
                should_respond_directly=True,
                reasoning="Insufficient information. Ask for clarification.",
            )

        # ===== REFUSAL ROUTE =====
        if intent == Intent.REFUSAL:
            logger.info("[ROUTE] REFUSAL → PoliteRefusal")
            return RoutingDecision(
                intent=intent,
                handler_type="refusal",
                should_use_rag=False,
                should_respond_directly=True,
                reasoning="Out of scope or harmful request. Polite refusal.",
            )

        # Fallback (should not happen)
        logger.warning(f"[ROUTE] Unknown intent: {intent}. Defaulting to clarification.")
        return RoutingDecision(
            intent=Intent.UNCLEAR,
            handler_type="clarification",
            should_use_rag=False,
            should_respond_directly=True,
            reasoning="Unknown intent. Asking for clarification.",
        )

    def execute(
        self, query: str, session_id: Optional[str] = None
    ) -> Tuple[str, str]:
        """
        Execute full pipeline with conversation context enrichment.
        ...
        """
        # STEP 0: PRESERVE TRUE ORIGINAL
        true_original_query = query
        # PREPROCESSING: Typo correction and query expansion (NEW FEATURE)
        # OPTIMIZATION: Skip expansion if query is already descriptive (detected in QueryPreprocessor)
        # or if it's a simple greeting that doesn't need RAG
        processed_query, preprocessing_metadata = QueryPreprocessor.preprocess(query)
        
        # Use processed query for rest of pipeline
        if preprocessing_metadata["typo_corrected"] or preprocessing_metadata["query_expanded"]:
            if preprocessing_metadata["expansion_method"] == "fast_path_skip":
                 logger.info(f"[ROUTE] FAST-PATH: Using original query for '{query}'")
            else:
                 logger.info(f"[PREPROCESS] Applied enhancements: '{query}' → '{processed_query}'")
            query = processed_query  # Update query for rest of pipeline
        

        # Step 0.5: HYBRID GREETING DETECTION - Fast path for pure greetings
        # Greetings like 'hi', 'heyy', 'hello' go directly to greeting handler (no RAG needed)
        is_greeting_fast, detection_method = detect_greeting_pattern(query)
        if is_greeting_fast:
            logger.info(f"[ROUTE] GREETING fast-path → StaticResponseHandler (detected via {detection_method})")
            response = self._handle_greeting()
            return response, "greeting"

        # Step 0: Ensure session exists
        if session_id is None:
            session_id = "default_session"

        conversation_state = self.state_manager.get_or_create_state(session_id)

        # Step 1: Detect if this is a follow-up question
        is_followup, reason = FollowUpDetector.is_followup(
            query, conversation_state.is_followup_likely()
        )

        logger.info(f"[FOLLOWUP] Query '{query}' - Follow-up: {is_followup} ({reason})")
        logger.info(f"[STATE] Current state: {conversation_state.to_dict()}")

        # Step 2: Enrich query with conversation context
        # IMPORTANT: Only enrich true follow-ups (short queries needing context)
        # Don't enrich complete topic changes (e.g., "what is SOC Central" - 5+ words = new topic)
        # Also skip enrichment if query is already well-formed (has proper question structure)
        is_wellformed = query.endswith('?') or any(q_word in query.lower() for q_word in ['what ', 'where ', 'how ', 'is ', 'are ', 'does ', 'do '])
        should_enrich = is_followup and len(query.split()) <= 5 and not is_wellformed
        enriched_query = QueryEnricher.enrich_query(query, conversation_state if should_enrich else None)

        if enriched_query != query:
            logger.info(f"[ENRICH] Query enriched: '{query}' → '{enriched_query}'")
        else:
            logger.info(f"[ENRICH] No enrichment needed, using original query")

        # Step 3: Classify intent on enriched query
        classification = self.intent_classifier.classify(enriched_query)
        logger.info(self.intent_classifier.add_context(classification, enriched_query))

        # Step 4: Route to handler
        decision = self.route(enriched_query, classification)
        logger.info(f"[DECISION] Handler: {decision.handler_type} ({decision.reasoning})")

        # Step 5: Execute appropriate handler
        if decision.handler_type == "greeting":
            response = self._handle_greeting()
            # DEBUG: Trace greeting response
            logger.info(f"[DEBUG-GREETING] _handle_greeting returned: {repr(response)} (len={len(response) if response else 0})")

        elif decision.handler_type == "demo_booking":
            response = self._handle_demo_booking()

        elif decision.handler_type == "rag":
            # FIX: Pass TRUE original query (before expansion) to RAG for identity/compound detection
            # RAG needs original query to avoid splitting on enrichment artifacts
            response = self._handle_knowledge(enriched_query, session_id, original_query=true_original_query)

        elif decision.handler_type == "clarification":
            response = self._handle_clarification()

        elif decision.handler_type == "refusal":
            response = self._handle_refusal()

        else:
            response = "I'm not sure how to help with that. Could you clarify?"
            logger.error(f"[ERROR] Unknown handler type: {decision.handler_type}")

        logger.info(f"[RESPONSE] Type: {decision.handler_type} | Length: {len(response)} chars")

        # Step 6: Update conversation state after successful response
        self._update_state_after_response(enriched_query, decision, conversation_state, session_id)

        return response, decision.handler_type

    # ===== HANDLER IMPLEMENTATIONS =====

    def _handle_greeting(self) -> str:
        """Handle conversational greeting."""
        response = self.static_handler.get_greeting_response()
        
        # Fallback if static handler returns None or empty
        if not response or len(response.strip()) == 0:
            logger.warning("[GREETING] Static handler returned empty response, using fallback")
            return "Hello! I'm the Cybersecurity Umbrella assistant. How can I help you today?"
        
        return response

    def _handle_demo_booking(self) -> str:
        """Handle demo booking request."""
        return self.static_handler.get_demo_booking_response()

    def _handle_knowledge(self, query: str, session_id: Optional[str], original_query: str = None) -> str:
        """Handle knowledge query through RAG."""
        # FIX: Pass original query to RAG for compound detection
        # This prevents splitting on enrichment artifacts like "products and services offerings"
        if original_query is None:
            original_query = query
        
        # Enforce RAG's strict behavior
        result = self.rag.answer_query(query, original_query=original_query)
        
        # Extract answer from result dict
        answer = result.get("answer", "I'm not quite sure about that. Could you please clarify your question regarding CSU's products or services? [LOC:ROUTER]")
        
        # ISSUE 3 FIX: Ensure response is substantive (not too short)
        # Minimum response length check (removed enrichment to avoid duplicates)
        MIN_RESPONSE_LENGTH = 80
        
        
        # ISSUES 5, 7-10: Apply response-level filtering based on detected topic/query
        # This is a secondary safety net against unwanted content
        chunks = result.get("chunks", [])
        answer = self._apply_response_filters(answer, query, chunks)
        
        # Log RAG decision
        if result.get("refused", False):
            logger.info("[RAG-REFUSAL] Knowledge query out of context")
        else:
            logger.info(f"[RAG-SUCCESS] Knowledge query answered ({len(answer)} chars)")

        return answer

    def _apply_response_filters(self, answer: str, query: str, chunks: List[Dict]) -> str:
        """
        FIX Issue #7: DISABLED aggressive response filtering.
        
        Previously filtered out valid content based on keyword matching.
        Now only removes boilerplate (footer, copyright, navigation).
        
        Args:
            answer: Generated response from RAG
            query: Original query
            chunks: Retrieved chunks that were used
            
        Returns:
            Filtered response with boilerplate removed
        """
        import re
        
        # FIX Issue #7: Only remove boilerplate, not content
        boilerplate_patterns = [
            r'follow us on.*',
            r'subscribe to our newsletter.*',
            r'©\s*\d{4}.*',
            r'all rights reserved.*',
            r'newsletter signup.*',
        ]
        
        filtered_answer = answer
        for pattern in boilerplate_patterns:
            filtered_answer = re.sub(pattern, '', filtered_answer, flags=re.IGNORECASE)
            
        # Topic-specific strict filtering (Issue #8, #9)
        query_lower = query.lower()
        if "product" in query_lower and "service" not in query_lower:
            filtered_answer = self._filter_products_response(filtered_answer)
        elif "service" in query_lower and "product" not in query_lower:
            filtered_answer = self._filter_services_response(filtered_answer)
        
        # Clean up extra whitespace
        filtered_answer = re.sub(r'\n\s*\n\s*\n+', '\n\n', filtered_answer).strip()
        
        return filtered_answer

    def _filter_contact_response(self, answer: str) -> str:
        """
        Filter contact response to include only essential contact info.
        Issue #7 fix: Remove extra fields, keep only phone/email/address.
        """
        lines = answer.split('\n')
        filtered_lines = []
        
        keep_keywords = [
            'phone', 'email', 'address', 'canada', 'india', 
            'surat', 'toronto', 'dundas', 'support@', '+1-', '+91-'
        ]
        
        reject_keywords = [
            'product', 'service', 'solution', 'offering', 'help with',
            'follow us', 'subscribe', 'copyright', 'office hours'
        ]
        
        for line in lines:
            line_lower = line.lower()
            # Reject lines with service/product keywords
            if any(kw in line_lower for kw in reject_keywords):
                continue
            # Keep contact-related lines
            if any(kw in line_lower for kw in keep_keywords) or len(line.strip()) == 0:
                filtered_lines.append(line)
        
        # If filtered lines too few, keep original (don't filter too aggressively)
        if len(filtered_lines) < 1:
            filtered_lines = lines
        
        return '\n'.join(filtered_lines).strip()

    def _filter_demo_response(self, answer: str) -> str:
        """
        Filter demo response to focus on booking/contact information.
        Issue #5 fix: Remove company background, product details.
        """
        lines = answer.split('\n')
        filtered_lines = []
        
        # Keywords that indicate booking/contact info to KEEP
        keep_keywords = [
            'demo', 'book', 'schedule', 'email', 'phone', 'contact', 
            'support@', '+1-', '+91-', 'arrange', 'request', 'session', 
            'walkthrough'
        ]
        
        # Keywords that indicate company/product info to REJECT
        reject_keywords = [
            'mission', 'vision', 'founded', 'history', 'team', 'about us',
            'our story', 'datafortress', 'cxo', 'soc central', 'dlp', 
            'threatwatch', 'product:', 'service:'
        ]
        
        for line in lines:
            line_lower = line.lower()
            
            # Skip lines with rejection keywords
            if any(kw in line_lower for kw in reject_keywords):
                continue
            
            # Keep lines with booking keywords, or empty lines, or short headers (len < 5)
            if any(kw in line_lower for kw in keep_keywords) or len(line.strip()) == 0 or len(line.strip()) < 5:
                filtered_lines.append(line)
        
        # If filtering removed too much, return original
        if len(filtered_lines) < 2:
            return answer
        
        return '\n'.join(filtered_lines).strip()

    def _filter_products_response(self, answer: str) -> str:
        """
        Filter products response to exclude service-related content.
        Issue #8 fix: Remove services, advisory, training mentions.
        Keep actual product names.
        """
        lines = answer.split('\n')
        filtered_lines = []
        
        # Service-only keywords to reject (these are services, not products)
        service_only_keywords = [
            'advisory', 'assessment', 'training', 'managed service',
            'cyber-soc', 'consulting', 'awareness program', 'phishing simulation'
        ]
        
        # Product names to KEEP (these are products, not services)
        product_names = [
            'cxo map', 'cxo risk', 'cxo training', 'soc central', 
            'dlp', 'gap analysis', 'phishsh', 'datafortress'
        ]
        
        for line in lines:
            line_lower = line.lower()
            
            # If line has actual product names, KEEP it
            if any(prod in line_lower for prod in product_names):
                filtered_lines.append(line)
                continue
            
            # If line has service-only keywords, SKIP it
            if any(service in line_lower for service in service_only_keywords):
                continue
            
            # Keep empty lines and header lines (short lines)
            if len(line.strip()) == 0 or len(line.strip()) < 5:
                filtered_lines.append(line)
                continue
            
            # Keep the line if it doesn't match rejection patterns
            filtered_lines.append(line)
        
        # If filtering removed too much, return original
        if len(filtered_lines) < 2:
            return answer
        
        return '\n'.join(filtered_lines).strip()

    def _filter_services_response(self, answer: str) -> str:
        """
        Filter services response to exclude product-related content.
        Issue #9 fix: Remove products, solutions, tools.
        Keep actual service names.
        """
        lines = answer.split('\n')
        filtered_lines = []
        
        # Product-specific names to REJECT (these are products, not services)
        product_names = [
            'cxo map', 'cxo risk', 'cxo training', 'soc central',
            'gap analysis', 'phishshield', 'datafortress'
        ]
        
        # Service keywords to KEEP (these indicate services)
        service_keywords = [
            'advisory', 'assessment', 'training', 'consulting', 'managed',
            'cyber-soc', 'awareness', 'penetration', 'audit', 'implementation',
            'monitoring'
        ]
        
        for line in lines:
            line_lower = line.lower()
            
            # If line has product names, SKIP it
            if any(prod in line_lower for prod in product_names):
                continue
            
            # If line has service keywords, KEEP it
            if any(service in line_lower for service in service_keywords):
                filtered_lines.append(line)
                continue
            
            # Keep empty lines and header lines (short lines)
            if len(line.strip()) == 0 or len(line.strip()) < 5:
                filtered_lines.append(line)
                continue
            
            # Keep the line if it doesn't match rejection patterns
            filtered_lines.append(line)
        
        # If filtering removed too much, return original
        if len(filtered_lines) < 2:
            return answer
        
        return '\n'.join(filtered_lines).strip()

    def _filter_company_info_response(self, answer: str) -> str:
        """
        Filter company info response to include only background/mission/vision.
        Issue #10 fix: Remove products, services, contact details from company-info responses.
        """
        lines = answer.split('\n')
        filtered_lines = []
        
        # Keywords to REJECT (contact, product, service info)
        reject_keywords = [
            'phone:', '+1-', '+91-', 'email:', 'support@', 'address:',
            'contact us', 'follow us', 'subscribe', 'pricing', 'cost', 'plan'
        ]
        
        # Keywords to KEEP (company background info)
        keep_keywords = [
            'mission', 'vision', 'founded', 'history', 'team', 'about',
            'global', 'enterprise', 'leader', 'cybersecurity umbrella', 
            'iso', 'certification', 'managed'
        ]
        
        for line in lines:
            line_lower = line.lower()
            
            # Skip lines with rejection keywords
            if any(kw in line_lower for kw in reject_keywords):
                continue
            
            # Keep lines with company background keywords, or empty lines, or short headers
            if any(kw in line_lower for kw in keep_keywords) or len(line.strip()) == 0 or len(line.strip()) < 5:
                filtered_lines.append(line)
        
        # If filtering removed too much, return original
        if len(filtered_lines) < 2:
            return answer
        
        return '\n'.join(filtered_lines).strip()

    def _handle_clarification(self) -> str:
        """Handle unclear/ambiguous query."""
        # Pick a clarification message
        messages = list(self.CLARITY_MESSAGES.values())
        # In production, could rotate or use context-aware selection
        return messages[0]

    def _handle_refusal(self) -> str:
        """Handle out-of-scope or harmful request."""
        messages = list(self.REFUSAL_MESSAGES.values())
        # In production, could use context-aware selection
        return messages[0]

    def _update_state_after_response(
        self,
        enriched_query: str,
        decision: RoutingDecision,
        state: ConversationState,
        session_id: str,
    ) -> None:
        """
        Update conversation state after generating response.

        This captures semantic context for next turn's follow-ups.

        Args:
            enriched_query: Enriched query that was answered
            decision: Routing decision
            state: Current conversation state
            session_id: Session identifier
        """
        # Infer topic from enriched query
        inferred_topic = QueryEnricher.extract_topic_from_query(enriched_query)
        inferred_region = QueryEnricher.extract_region_from_query(enriched_query)
        inferred_entity = QueryEnricher.extract_entity_from_query(enriched_query)

        # Update state based on what we answered
        if inferred_topic is not None:
            self.state_manager.update_state_after_response(
                session_id,
                topic=inferred_topic,
                entity=inferred_entity,
                region=inferred_region,  # Only set if explicitly mentioned, don't carry over
                intent=decision.intent.value,
            )

            logger.info(
                f"[STATE-UPDATE] Session {session_id}: "
                f"topic={inferred_topic.value}, "
                f"entity={inferred_entity}, "
                f"region={inferred_region if inferred_region else 'unknown'}"  # Don't carry over region
            )
        else:
            # Just update intent and turn count
            self.state_manager.update_state_after_response(
                session_id, intent=decision.intent.value
            )



# Singleton instance (initialized in main.py after RAG is ready)
_response_router = None


def initialize_response_router(production_rag: ProductionRAG) -> ResponseRouter:
    """Initialize the global response router."""
    global _response_router
    _response_router = ResponseRouter(production_rag)
    return _response_router


def get_response_router() -> ResponseRouter:
    """Get the global response router."""
    if _response_router is None:
        raise RuntimeError(
            "ResponseRouter not initialized. Call initialize_response_router(rag) first."
        )
    return _response_router
