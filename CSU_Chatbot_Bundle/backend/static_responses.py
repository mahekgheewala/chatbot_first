"""
Static Company Information Handler

Purpose:
    Provide pre-approved, controlled responses for company contact info
    and basic facts. NO hallucination possible.

Content Management:
    All responses are hardcoded and reviewed.
    No LLM generation for company facts.
"""

import logging
from typing import Dict, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class StaticResponse:
    """Pre-approved static response."""
    category: str  # e.g., "contact", "location", "hours"
    content: str  # The actual response text
    source: str  # "static" (no hallucination risk)


class StaticInfoHandler:
    """
    Provides pre-approved company information.
    
    CRITICAL: All responses are hardcoded.
    If information changes, update the constants below.
    No LLM is used here.
    """

    # ===== DEPRECATED: COMPANY INFORMATION NOW IN RAG DATASET =====
    # REMOVED: All business facts (contact info, locations, hours) are now in chunks.json
    # These constants are kept only as reference documentation.
    # DO NOT USE IN RESPONSES - Use RAG dataset instead
    
    # OLD STRUCTURE (DEPRECATED):
    # COMPANY_CONTACT_INFO = {"phone": "...", "email": "...", "website": "..."}
    # COMPANY_LOCATION = {"headquarters": "...", "timezone": "..."}
    # COMPANY_HOURS = {"business_hours": "...", "support_hours": "..."}
    # COMPANY_BASICS = {"name": "CSU", ...}
    
    # NEW APPROACH: All this data is in the RAG dataset (chunks.json)
    # - Chunk #0010: Toronto office with full address
    # - Chunk #0011: Surat office with full address
    # - Chunk #0013: Contact information (phone, email, addresses)
    # - Chunk #0014: Business hours (Canada and India times)

    # ===== RESPONSE TEMPLATES (DEPRECATED - USE RAG ONLY) =====
    # These templates are kept for reference only.
    # DO NOT USE - Static company data is now sourced from RAG dataset
    RESPONSE_TEMPLATES = {
        # DEPRECATED: Contact info should come from RAG chunk #0013
        # DEPRECATED: Location info should come from RAG chunks #0010, #0011
        # DEPRECATED: Business hours should come from RAG chunk #0014
        "greeting_response": "Hello! 👋 Welcome to {company_name}. I'm here to help. What would you like to know?"
    }

    def __init__(self):
        """Initialize handler."""
        logger.info("[INIT] StaticInfoHandler initialized (DEPRECATED: Company facts now in RAG)")
        # No verification needed - all business data moved to RAG

    def _verify_content(self):
        """Verify all content is properly configured (DEPRECATED)."""
        # DEPRECATED: All verification now happens via RAG dataset
        logger.info("[INFO] Content verification skipped - using RAG dataset")

    def get_contact_info(self) -> str:
        """DEPRECATED: Get comprehensive contact information from RAG instead."""
        return "Please contact us through the information in our knowledge base."

    def get_phone(self) -> str:
        """DEPRECATED: Get phone number only from RAG instead."""
        return "Please see our contact information in the knowledge base."

    def get_email(self) -> str:
        """DEPRECATED: Get email only from RAG instead."""
        return "Please see our contact information in the knowledge base."

    def get_location(self) -> str:
        """DEPRECATED: Get office location from RAG instead."""
        return "Please see our office locations in the knowledge base."

    def get_business_hours(self) -> str:
        """DEPRECATED: Get business hours from RAG instead."""
        return "Please see our business hours in the knowledge base."

    def get_greeting_response(self) -> str:
        """Get greeting response - warm, engaging, and informative."""
        greetings = [
            "Hello! 👋 Welcome to Cybersecurity Umbrella (CSU)! I'm your AI-powered assistant, here to help you explore our enterprise cybersecurity solutions — from vCISO advisory and compliance automation to 24/7 SOC operations. What can I help you with today?",
            "Hi there! 👋 Great to have you here! I'm the CSU virtual assistant. Whether you're curious about our products like CXO MAP or SOC Central, our services, or just want to get in touch — I've got you covered. How can I assist?",
            "Hey! 👋 Welcome to CSU — your trusted partner in enterprise cybersecurity. I can help you learn about our services, products, case studies, and more. What would you like to know?",
            "Hello! 👋 I'm your CSU assistant, powered by AI. CSU specializes in cybersecurity solutions trusted by enterprises like Rogers, TD Bank, and IBM. Ask me anything — I'm happy to help!",
        ]
        import random
        return random.choice(greetings)

    def get_greeting_with_context(self, context: Optional[str] = None) -> str:
        """
        Get greeting response with optional context.
        
        Args:
            context: Optional context from the query (e.g., "I need help")
            
        Returns:
            Personalized greeting response
        """
        base = self.get_greeting_response()
        if context and "help" in context.lower():
            return base
        return base

    def get_demo_booking_response(self) -> str:
        """
        Get demo booking response with booking instructions.
        
        Returns:
            Demo booking instructions with email and contact details
        """
        return """[DEMO BOOKING] Schedule Your Demo

Thank you for your interest in Cybersecurity Umbrella! We'd be happy to show you how our solutions can enhance your organization's security posture.

How to Book a Demo:
-------------------

** Email:** support@cybersecurityumbrella.com

** Phone: 
- Canada: +1-437-500-4194 or +1-437-782-3696
- India: +91-7096022911

What to Include in Your Email:
- Your name and organization
- Preferred date and time for the demo
- Specific areas of interest (e.g., threat detection, data protection, compliance)
- Any questions you'd like us to address during the demo

Our team will get back to you within 24 business hours to confirm your demo session.

Demo Details:
- Duration: Typically 30-45 minutes
- What You'll See: Product overview, live walkthrough, Q&A session
- Format: Online or in-person (based on your preference)

We're excited to connect with you and show you what CSU can do!"""

    def classify_info_request(self, query: str) -> Optional[str]:
        """
        Identify what info the user is asking for.
        
        Args:
            query: User query text
            
        Returns:
            Response if matched, None if unclear
        """
        query_lower = query.lower()

        # Contact info matching
        if any(
            word in query_lower
            for word in ["contact", "reach", "how do i call", "how can i reach"]
        ):
            return self.get_contact_info()

        # Phone matching
        if any(
            word in query_lower
            for word in ["phone", "phone number", "call", "call you"]
        ):
            return self.get_phone()

        # Email matching
        if any(
            word in query_lower
            for word in ["email", "e-mail", "email address", "email you"]
        ):
            return self.get_email()

        # Location matching
        if any(
            word in query_lower
            for word in ["address", "location", "located", "office", "headquarters"]
        ):
            return self.get_location()

        # Hours matching
        if any(
            word in query_lower
            for word in ["hours", "available", "when are you open", "business hours"]
        ):
            return self.get_business_hours()

        return None

    def get_response(self, info_type: str) -> str:
        """
        Get response by type.
        
        Args:
            info_type: Type of info ("contact", "phone", "email", "location", "hours", "greeting")
            
        Returns:
            Pre-approved response text
        """
        handlers = {
            "contact": self.get_contact_info,
            "phone": self.get_phone,
            "email": self.get_email,
            "location": self.get_location,
            "hours": self.get_business_hours,
            "greeting": self.get_greeting_response,
        }

        handler = handlers.get(info_type.lower())
        if not handler:
            logger.warning(f"[WARNING] Unknown static info type: {info_type}")
            return "I'm not sure which information you're looking for. Could you please clarify?"

        return handler()


# Singleton instance
_static_handler = None


def initialize_static_handler() -> StaticInfoHandler:
    """Initialize the global static info handler."""
    global _static_handler
    _static_handler = StaticInfoHandler()
    return _static_handler


def get_static_handler() -> StaticInfoHandler:
    """Get the global static info handler."""
    if _static_handler is None:
        raise RuntimeError(
            "StaticInfoHandler not initialized. Call initialize_static_handler() first."
        )
    return _static_handler
