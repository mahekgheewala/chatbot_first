"""
Conversation State Management

Purpose:
    Maintain lightweight, structured conversation context across turns.
    Store MEANING (topic, entity, region), not raw text.
    Enable follow-up understanding without hallucination risk.

Design Principles:
    1. Explicit: Every field has clear purpose
    2. Small: Minimal memory footprint
    3. Resettable: Can clear state anytime
    4. Inspectable: Can dump state for debugging
"""

import logging
import json
from dataclasses import dataclass, asdict, field
from typing import Optional, Dict, Any
from enum import Enum
from datetime import datetime

logger = logging.getLogger(__name__)


class Topic(Enum):
    """Semantic topics for conversation state."""
    OFFICES = "offices"  # Office locations, addresses
    CONTACT = "contact"  # Contact information, how to reach
    PRODUCTS = "products"  # Products and services
    CAREERS = "careers"  # Careers, internships
    HOURS = "hours"  # Business hours, support availability
    THREATS = "threats"  # Security threats
    FAQS = "faqs"  # FAQs
    GENERAL = "general"  # General company info
    UNKNOWN = "unknown"  # No topic established


class Region(Enum):
    """Geographic regions for context."""
    INDIA = "india"
    CANADA = "canada"
    GLOBAL = "global"
    UNKNOWN = "unknown"


@dataclass
class ConversationState:
    """
    Lightweight conversation state for a session.
    
    Fields:
        active_topic: Current topic of conversation (e.g., OFFICES, CONTACT)
        active_entity: Current entity being discussed (e.g., "Toronto Office", "CSU Career Program")
        active_region: Current region (INDIA, CANADA, GLOBAL)
        last_intent: Previous intent (GREETING, STATIC_INFO, KNOWLEDGE)
        turn_count: Number of turns in this conversation
        last_updated: Timestamp of last update
        session_id: Optional session identifier
    """
    active_topic: Topic = Topic.UNKNOWN
    active_entity: Optional[str] = None
    active_region: Region = Region.UNKNOWN
    last_intent: Optional[str] = None
    turn_count: int = 0
    last_updated: Optional[str] = None
    session_id: Optional[str] = None

    def update_topic(self, topic: Topic) -> None:
        """Update active topic."""
        self.active_topic = topic
        self.last_updated = datetime.now().isoformat()
        logger.debug(f"[STATE] Topic updated to: {topic.value}")

    def update_entity(self, entity: Optional[str]) -> None:
        """Update active entity."""
        self.active_entity = entity
        self.last_updated = datetime.now().isoformat()
        logger.debug(f"[STATE] Entity updated to: {entity}")

    def update_region(self, region: Region) -> None:
        """Update active region."""
        self.active_region = region
        self.last_updated = datetime.now().isoformat()
        logger.debug(f"[STATE] Region updated to: {region.value}")

    def update_intent(self, intent: str) -> None:
        """Update last intent."""
        self.last_intent = intent
        self.last_updated = datetime.now().isoformat()
        logger.debug(f"[STATE] Intent updated to: {intent}")

    def increment_turn(self) -> None:
        """Increment turn counter."""
        self.turn_count += 1
        self.last_updated = datetime.now().isoformat()

    def reset(self) -> None:
        """Reset state to defaults (keep session_id)."""
        session_id = self.session_id
        self.__init__(session_id=session_id)
        logger.debug("[STATE] Conversation state reset")

    def is_followup_likely(self) -> bool:
        """Check if state indicates follow-up is likely."""
        has_topic = self.active_topic != Topic.UNKNOWN
        has_entity = self.active_entity is not None
        has_intent = self.last_intent is not None
        return (has_topic or has_entity) and has_intent

    def to_dict(self) -> Dict[str, Any]:
        """Export state as dictionary for inspection/logging."""
        return {
            "active_topic": self.active_topic.value,
            "active_entity": self.active_entity,
            "active_region": self.active_region.value,
            "last_intent": self.last_intent,
            "turn_count": self.turn_count,
            "last_updated": self.last_updated,
            "session_id": self.session_id,
        }

    def to_json(self) -> str:
        """Export state as JSON string."""
        return json.dumps(self.to_dict(), indent=2)


class ConversationStateManager:
    """
    Manages conversation state per session.
    
    Responsible for:
    - Creating and maintaining session states
    - Updating state after each turn
    - Resetting state when needed
    - Providing state for context enrichment
    """

    def __init__(self):
        """Initialize state manager."""
        self.sessions: Dict[str, ConversationState] = {}
        logger.info("[STATE-MGR] ConversationStateManager initialized")

    def get_or_create_state(self, session_id: str) -> ConversationState:
        """
        Get existing state or create new one.
        
        Args:
            session_id: Session identifier
            
        Returns:
            ConversationState for this session
        """
        if session_id not in self.sessions:
            self.sessions[session_id] = ConversationState(session_id=session_id)
            logger.info(f"[STATE-MGR] New session created: {session_id}")

        return self.sessions[session_id]

    def update_state_after_response(
        self,
        session_id: str,
        topic: Optional[Topic] = None,
        entity: Optional[str] = None,
        region: Optional[Region] = None,
        intent: Optional[str] = None,
    ) -> ConversationState:
        """
        Update state after generating a response.
        
        This captures the semantic context for next turn's follow-ups.
        
        Args:
            session_id: Session identifier
            topic: Topic to set (optional)
            entity: Entity to set (optional)
            region: Region to set (optional)
            intent: Intent to set (optional)
            
        Returns:
            Updated ConversationState
        """
        state = self.get_or_create_state(session_id)

        if topic is not None:
            state.update_topic(topic)
        if entity is not None:
            state.update_entity(entity)
        if region is not None:
            state.update_region(region)
        if intent is not None:
            state.update_intent(intent)

        state.increment_turn()

        logger.info(f"[STATE-MGR] State updated for session {session_id}: {state.to_dict()}")

        return state

    def reset_state(self, session_id: str) -> None:
        """Reset state for a session (keep session_id)."""
        state = self.get_or_create_state(session_id)
        state.reset()
        logger.info(f"[STATE-MGR] State reset for session {session_id}")

    def clear_session(self, session_id: str) -> None:
        """Remove session entirely."""
        if session_id in self.sessions:
            del self.sessions[session_id]
            logger.info(f"[STATE-MGR] Session cleared: {session_id}")

    def get_state_snapshot(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get state as dictionary (for inspection/logging)."""
        if session_id not in self.sessions:
            return None
        return self.sessions[session_id].to_dict()


# Global singleton
_state_manager: Optional[ConversationStateManager] = None


def initialize_state_manager() -> ConversationStateManager:
    """Initialize global state manager."""
    global _state_manager
    _state_manager = ConversationStateManager()
    return _state_manager


def get_state_manager() -> ConversationStateManager:
    """Get global state manager."""
    global _state_manager
    if _state_manager is None:
        _state_manager = initialize_state_manager()
    return _state_manager
