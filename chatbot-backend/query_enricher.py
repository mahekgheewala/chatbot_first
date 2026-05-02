"""
Query Enrichment with Conversation Context

Purpose:
    Combine user query with conversation state to create enriched query.
    This enriched query is sent to intent classifier and RAG.

Examples:

Input:
    User query: "what about India?"
    Active context: Topic=OFFICES, Region=CANADA
Enriched query:
    "CSU India office location and address"

Input:
    User query: "contact info"
    Active context: Topic=OFFICES
Enriched query:
    "CSU contact information"

Input:
    User query: "is it open on weekends?"
    Active context: Topic=OFFICES, Entity=Toronto Office, Region=CANADA
Enriched query:
    "Toronto Office Canada business hours weekends"

Core Principle:
    NEVER INVENT MISSING INFORMATION.
    Only combine user input with ESTABLISHED context.
    If context is unclear, ask for clarification.
"""

import logging
import re
from typing import Optional
from conversation_state import ConversationState, Topic, Region

logger = logging.getLogger(__name__)


class QueryEnricher:
    """
    Enrich user queries with conversation context.
    
    Rules:
    1. Start with user's actual query
    2. Add established context (topic, entity, region)
    3. Don't invent new information
    4. Maintain query intent
    """

    @staticmethod
    def enrich_query(
        user_query: str, conversation_state: Optional[ConversationState]
    ) -> str:
        """
        Enrich query using conversation state.
        
        FIX Issue #11: Add pronoun resolution before context enrichment.

        Args:
            user_query: Original user query
            conversation_state: Current conversation state (optional)

        Returns:
            Enriched query to send to intent classifier and RAG
        """
        # MANDATORY PRONOUN RESOLUTION: If a pronoun exists, resolve it even if not a clear followup
        if conversation_state:
            user_query = QueryEnricher._resolve_pronouns(user_query, conversation_state)

        # If no context or not a followup, return the (possibly resolved) query
        if conversation_state is None or not conversation_state.is_followup_likely():
            return user_query

        # FIX Issue #11: Resolve pronouns first
        enriched = QueryEnricher._resolve_pronouns(user_query, conversation_state)

        # Extract and add established context
        topic_context = QueryEnricher._get_topic_context(conversation_state)
        entity_context = QueryEnricher._get_entity_context(conversation_state)
        region_context = QueryEnricher._get_region_context(conversation_state)

        # Combine contexts
        contexts = [c for c in [topic_context, entity_context, region_context] if c]

        if contexts:
            enriched = f"{enriched} {' '.join(contexts)}"
            logger.info(f"[ENRICH] Original: '{user_query}'")
            logger.info(f"[ENRICH] Enriched: '{enriched}'")

        return enriched
    
    @staticmethod
    def _resolve_pronouns(query: str, state: ConversationState) -> str:
        """
        FIX Issue #11: Replace pronouns with established entities.
        
        Examples:
        - "what are its features?" + entity="CXO MAP" → "what are CXO MAP features?"
        - "tell me about them" + entity="Toronto Office" → "tell me about Toronto Office"
        
        Args:
            query: User query with pronouns
            state: Conversation state with active entity
            
        Returns:
            Query with pronouns replaced by entities
        """
        if not state.active_entity:
            return query  # No entity to substitute
        
        entity = str(state.active_entity)
        resolved = query
        
        # Pronoun patterns to replace
        pronoun_patterns = [
            (r'\bits\b', entity),           # "its" → entity
            (r'\btheir\b', entity),         # "their" → entity
            (r'\bthem\b', entity),          # "them" → entity
            (r'\bit\b', entity),            # "it" → entity
            (r'\bthat\b', entity),          # "that" → entity
            (r'\bthose\b', entity),         # "those" → entity
            (r'\bhim\b', entity),           # "him" → entity
            (r'\bher\b', entity),           # "her" → entity
            (r'\bhe\b', entity),            # "he" → entity
            (r'\bshe\b', entity),           # "she" → entity
        ]
        
        for pattern, replacement in pronoun_patterns:
            if re.search(pattern, resolved, re.IGNORECASE):
                resolved = re.sub(pattern, replacement, resolved, flags=re.IGNORECASE)
                logger.info(f"[PRONOUN-RESOLVE] Replaced pronoun with '{entity}': '{query}' → '{resolved}'")
                break  # Only replace first pronoun match
        
        return resolved

    @staticmethod
    def _get_topic_context(state: ConversationState) -> str:
        """
        Convert topic to context string.

        Args:
            state: Conversation state

        Returns:
            Context string or empty
        """
        if state.active_topic == Topic.UNKNOWN:
            return ""

        topic_map = {
            Topic.OFFICES: "office location",
            Topic.CONTACT: "contact information",
            Topic.PRODUCTS: "",  # FIX: Don't add "products and services offerings" - it confuses retrieval
            Topic.CAREERS: "careers internships employment",
            Topic.HOURS: "business hours support availability",
            Topic.THREATS: "security threats",
            Topic.FAQS: "frequently asked questions",
            Topic.GENERAL: "CSU company",
        }

        return topic_map.get(state.active_topic, "")

    @staticmethod
    def _get_entity_context(state: ConversationState) -> str:
        """
        Convert entity to context string.

        Args:
            state: Conversation state

        Returns:
            Context string or empty
        """
        if state.active_entity is None:
            return ""

        # Return entity as-is, it's already semantic
        return str(state.active_entity)

    @staticmethod
    def _get_region_context(state: ConversationState) -> str:
        """
        Convert region to context string.

        Args:
            state: Conversation state

        Returns:
            Context string or empty
        """
        if state.active_region == Region.UNKNOWN:
            return ""

        region_map = {
            Region.INDIA: "India Surat",
            Region.CANADA: "Canada Toronto",
            Region.GLOBAL: "global international",
        }

        return region_map.get(state.active_region, "")

    @staticmethod
    def extract_topic_from_query(user_query: str) -> Optional[Topic]:
        """
        Infer topic from user query.

        Args:
            user_query: User query text

        Returns:
            Topic enum or None
        """
        query_lower = user_query.lower()

        topic_keywords = {
            Topic.OFFICES: ["office", "location", "address", "where", "surat", "toronto", "canada", "india"],
            Topic.CONTACT: ["contact", "reach", "phone", "email", "website", "address"],
            Topic.PRODUCTS: ["product", "service", "cxo", "soc central", "training", "map", "risk"],
            Topic.CAREERS: ["career", "internship", "job", "employment", "hire", "join"],
            Topic.HOURS: ["hour", "open", "close", "weekend", "available", "availability"],
            Topic.THREATS: ["threat", "security", "risk", "insider", "effective"],
            Topic.FAQS: ["faq", "question", "assessment", "compliance"],
            Topic.GENERAL: ["csu", "company", "about", "who"],
        }

        for topic, keywords in topic_keywords.items():
            for keyword in keywords:
                if keyword in query_lower:
                    logger.debug(f"[INFER-TOPIC] Query '{user_query}' → {topic.value}")
                    return topic

        return None

    @staticmethod
    def extract_region_from_query(user_query: str) -> Optional[Region]:
        """
        Infer region from user query.

        Args:
            user_query: User query text

        Returns:
            Region enum or None
        """
        query_lower = user_query.lower()

        if any(word in query_lower for word in ["india", "surat"]):
            return Region.INDIA
        elif any(word in query_lower for word in ["canada", "toronto"]):
            return Region.CANADA

        return None

    @staticmethod
    def extract_entity_from_query(user_query: str) -> Optional[str]:
        """
        Infer entity from user query.

        Args:
            user_query: User query text

        Returns:
            Entity name or None
        """
        query_lower = user_query.lower()

        # Check for specific products
        products = ["cxo map", "cxo risk", "cxo training", "soc central"]
        for product in products:
            if product in query_lower:
                return product.upper()

        # Check for offices
        if "toronto" in query_lower:
            return "Toronto Office"
        elif "surat" in query_lower:
            return "Surat Office"

        # Check for leadership
        leadership = ["sajid", "saiyed", "managing director", "md", "director"]
        for person in leadership:
            if person in query_lower:
                return "Sajid Saiyed"
                
        # Check for specific services/topics
        entities = ["Careers", "Business Hours", "Support"]
        for entity in entities:
            if entity.lower() in query_lower:
                return entity

        return None
