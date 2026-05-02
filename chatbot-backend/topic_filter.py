"""
Topic-Aware Chunk Filter

Purpose:
    After FAISS retrieves chunks, intelligently filter them based on query topic.
    Ensures only RELEVANT chunk types are used for generating the answer.

Example:
    Query: "contact" → Only use Contact/Location/Phone/Email chunks
    Query: "products" → Only use Product/Solution chunks
    Query: "services" → Only use Service/Solution chunks
"""

import logging
from typing import List, Dict, Tuple
from enum import Enum

logger = logging.getLogger(__name__)


class QueryTopic(Enum):
    """Query topic categories."""
    CONTACT = "contact"           # Phone, email, address, office
    LOCATION = "location"         # Office addresses, global presence
    PRODUCTS = "products"         # Product offerings, solutions
    SERVICES = "services"         # Services, capabilities
    PRICING = "pricing"           # Cost, pricing, plans
    DEMO = "demo"                 # Demo booking and information
    COMPANY_INFO = "company_info" # Company background, who we are, mission
    COMPLIANCE = "compliance"     # Compliance frameworks, certifications
    TRAINING = "training"         # Training services, awareness programs
    GENERAL = "general"           # Everything else


class TopicFilter:
    """
    Intelligent chunk filtering based on query topic.
    
    After FAISS retrieves top-K chunks, this filter ensures only RELEVANT
    chunk types are used, eliminating noise from unrelated sections.
    """
    
    @staticmethod
    def detect_topic(query: str) -> QueryTopic:
        """
        Detect the topic/intent of the query.
        
        Args:
            query: User's question
            
        Returns:
            QueryTopic enum
        """
        query_lower = query.lower()
        
        # Service detection (HIGH PRIORITY)
        if any(kw in query_lower for kw in [
            "service", "provide", "capability", "managed",
            "advisory", "assessment", "what services", "consulting",
            "industr", "sector", "serve", "customer", "client"
        ]):
            logger.info(f"[TOPIC] Detected: SERVICES")
            return QueryTopic.SERVICES
        
        # Product detection (HIGH PRIORITY)
        if any(kw in query_lower for kw in [
            "product", "offer", "solution", "cxo", "soc", "dlp",
            "platform", "tool", "what do you offer"
        ]):
            logger.info(f"[TOPIC] Detected: PRODUCTS")
            return QueryTopic.PRODUCTS

        # Demo detection (highest priority for demo booking)
        if any(kw in query_lower for kw in [
            "demo", "book demo", "schedule demo", "demo booking",
            "how to book", "request demo", "arrange demo"
        ]):
            logger.info(f"[TOPIC] Detected: DEMO")
            return QueryTopic.DEMO
        
        # COMPLIANCE detection
        if any(kw in query_lower for kw in [
            "compliance", "framework", "iso", "nist", "pci",
            "gdpr", "hipaa", "soc 2", "certification", "regulatory",
            "standard", "audit", "compliant"
        ]):
            logger.info(f"[TOPIC] Detected: COMPLIANCE")
            return QueryTopic.COMPLIANCE
        
        # TRAINING detection
        if any(kw in query_lower for kw in [
            "training", "awareness", "phishing simulation",
            "employee training", "security training", "cxo training",
            "education", "workshop", "simulation"
        ]):
            logger.info(f"[TOPIC] Detected: TRAINING")
            return QueryTopic.TRAINING
        
        # Contact detection (strict - must have contact keywords)
        if any(kw in query_lower for kw in [
            "contact", "reach", "phone", "call", "email", "mail",
            "how to reach", "get in touch", "connect"
        ]):
            logger.info(f"[TOPIC] Detected: CONTACT")
            return QueryTopic.CONTACT
        
        # Location detection
        if any(kw in query_lower for kw in [
            "location", "located", "where", "office", "address",
            "headquarters", "region", "based", "global presence"
        ]):
            logger.info(f"[TOPIC] Detected: LOCATION")
            return QueryTopic.LOCATION
        
        # Pricing detection
        if any(kw in query_lower for kw in [
            "price", "cost", "plan", "pricing", "pay", "charges",
            "subscription", "how much"
        ]):
            logger.info(f"[TOPIC] Detected: PRICING")
            return QueryTopic.PRICING
        
        # Company info detection (BEFORE General - Issue #10 fix)
        if any(kw in query_lower for kw in [
            "about you", "about yourself", "about csu", "who are you",
            "your company", "mission", "vision", "company overview",
            "what is csu", "csu background", "founded", "history",
            "team", "tell me about", "company information", "corporate"
        ]):
            logger.info(f"[TOPIC] Detected: COMPANY_INFO")
            return QueryTopic.COMPANY_INFO
        
        # Default: general
        logger.info(f"[TOPIC] Detected: GENERAL (no specific topic)")
        return QueryTopic.GENERAL
    
    @staticmethod
    def should_keep_chunk(chunk: Dict, topic: QueryTopic) -> Tuple[bool, str]:
        """
        Determine if a chunk should be kept for the given topic.
        
        Args:
            chunk: Retrieved chunk with metadata
            topic: Detected query topic
            
        Returns:
            (should_keep: bool, reason: str)
        """
        section = chunk.get("section_heading", "").lower()
        text = chunk.get("text", "").lower()
        url = chunk.get("page_url", "").lower()
        
        # ===== CONTACT QUERIES =====
        if topic == QueryTopic.CONTACT:
            # Keep contact-specific sections
            if any(kw in section for kw in [
                "contact", "phone", "email", "office", "address",
                "location", "global presence", "get in touch"
            ]):
                return True, "Has contact keywords in section"
            
            # Keep if URL is /contact
            if "/contact" in url:
                return True, "From /contact page"
            
            # Keep if text has phone/email patterns
            if any(pattern in text for pattern in [
                "+1-", "+91-", "phone:", "email:", "address:",
                "support@", "dundas", "manthan"
            ]):
                return True, "Has phone/email/address patterns"
            
            # REJECT: Footer, newsletter, products, services
            reject_keywords = [
                "follow us", "copyright", "subscribe", "newsletter",
                "datafortress", "dlp", "backup", "threat watch",
                "advisory", "assessment", "cyber-soc"
            ]
            for kw in reject_keywords:
                if kw in section or kw in text[:100]:
                    return False, f"Rejected: contains '{kw}' (not contact info)"
            
            # Default: keep if there's any potential contact reference
            if "contact" in text:
                return True, "Contains 'contact' keyword"
            
            return False, "No contact-relevant content"
        
        # ===== LOCATION QUERIES =====
        elif topic == QueryTopic.LOCATION:
            # Keep location/office sections
            if any(kw in section for kw in [
                "location", "office", "global presence", "address",
                "headquarters", "regions"
            ]):
                return True, "Has location keywords in section"
            
            # Keep if has address patterns
            if any(pattern in text for pattern in [
                "canada", "india", "surat", "toronto", "dundas",
                "manthan", "apartment", "street", "suite"
            ]):
                return True, "Has address patterns"
            
            # REJECT: Non-location content
            reject_keywords = [
                "follow us", "copyright", "products:", "services:",
                "datafortress", "threat watch", "dlp", "advisory"
            ]
            for kw in reject_keywords:
                if kw in section or kw in text[:100]:
                    return False, f"Rejected: contains '{kw}' (not location)"
            
            return False, "No location content"
        
        # ===== PRODUCT QUERIES =====
        elif topic == QueryTopic.PRODUCTS:
            # Keep ALL product page chunks
            if "/product" in url:
                return True, "From /products page"
                
            # Keep product sections
            if any(kw in section for kw in [
                "product", "solution", "cxo", "soc central", "dlp",
                "threatwatch", "datafortress", "offering"
            ]):
                return True, "Has product keywords in section"
            
            # Keep /product or /products page content
            if "/product" in url:
                return True, "From /products page"
            
            # REJECT: Services, contact, location, footer
            reject_keywords = [
                "service", "training", "advisory", "assessment",
                "contact us", "follow us", "copyright", "newsletter",
                "office", "address", "phone", "email"
            ]
            for kw in reject_keywords:
                if kw in section or kw in text[:100]:
                    return False, f"Rejected: contains '{kw}' (not product)"
            
            return False, "No product content"
        
        # ===== SERVICE QUERIES =====
        elif topic == QueryTopic.SERVICES:
            # Keep ALL service page chunks
            if "/services" in url:
                return True, "From /services page"
                
            # Keep service sections
            if any(kw in section for kw in [
                "service", "advisory", "assessment", "training",
                "cyber-soc", "capability", "offering", "managed",
                "portfolio", "industr", "case stud", "client"
            ]):
                return True, "Has service keywords in section"
            
            # Keep /services page
            if "/services" in url:
                return True, "From /services page"
            
            # REJECT: Products, contact, location, footer
            reject_keywords = [
                "product", "datafortress", "cxo risk", "soc central",
                "contact us", "follow us", "copyright",
                "office", "address", "phone"
            ]
            for kw in reject_keywords:
                if kw in section or kw in text[:100]:
                    return False, f"Rejected: contains '{kw}' (not service)"
            
            return False, "No service content"
        
        # ===== DEMO QUERIES =====
        elif topic == QueryTopic.DEMO:
            # For demo queries, keep contact information for booking
            if any(kw in section for kw in [
                "contact", "email", "phone", "reach", "get in touch"
            ]):
                return True, "Has contact info for demo booking"
            
            # Keep contact page content
            if "/contact" in url:
                return True, "From contact page (for demo booking)"
            
            # Keep if has contact patterns
            if any(pattern in text for pattern in [
                "email", "phone", "support@", "+1-", "+91-"
            ]):
                return True, "Has contact patterns for demo booking"
            
            # Reject non-contact content
            reject_keywords = [
                "follow us", "subscribe", "copyright", "products:",
                "datafortress", "threat watch", "pricing"
            ]
            for kw in reject_keywords:
                if kw in section or kw in text[:100]:
                    return False, f"Rejected: contains '{kw}' (not contact)"
            
            return False, "No contact content for demo booking"
        
        # ===== COMPANY_INFO QUERIES (Issue #10) =====
        elif topic == QueryTopic.COMPANY_INFO:
            # Keep company background, mission, vision, team info
            if any(kw in section for kw in [
                "mission", "vision", "about", "company", "team",
                "who we are", "our story", "founded", "history"
            ]):
                return True, "Has company info keywords in section"
            
            # Keep /about page content
            if "/about" in url or "about" in url:
                return True, "From company about page"
            
            # REJECT: Products, services, contact, demo, pricing
            reject_keywords = [
                "product", "service", "contact", "phone", "email",
                "price", "cost", "demo", "follow us", "copyright",
                "newsletter", "datafortress", "threat watch", "dlp",
                "advisory", "assessment", "cxo", "soc"
            ]
            for kw in reject_keywords:
                if kw in section or kw in text[:100]:
                    return False, f"Rejected: contains '{kw}' (not company info)"
            
            # Default: keep company background
            return True, "Potential company information"
        
        # ===== FIX: COMPLIANCE QUERIES =====
        elif topic == QueryTopic.COMPLIANCE:
            # Keep compliance, certification, framework sections
            if any(kw in section for kw in [
                "compliance", "certification", "iso", "framework",
                "regulatory", "standard", "audit", "gdpr", "hipaa",
                "pci-dss", "nist", "soc 2"
            ]):
                return True, "Has compliance keywords in section"
            
            # Keep if text mentions compliance frameworks
            if any(kw in text for kw in [
                "iso 27001", "iso 9001", "gdpr", "hipaa", "pci-dss",
                "nist", "soc 2", "compliance framework", "certified",
                "regulatory compliance", "audit ready"
            ]):
                return True, "Mentions compliance frameworks"
            
            # REJECT: Unrelated content
            reject_keywords = [
                "follow us", "copyright", "newsletter",
                "phone:", "email:", "address:"
            ]
            for kw in reject_keywords:
                if kw in section or kw in text[:100]:
                    return False, f"Rejected: contains '{kw}' (not compliance)"
            
            return False, "No compliance content"
        
        # ===== FIX: TRAINING QUERIES =====
        elif topic == QueryTopic.TRAINING:
            # Keep training, awareness, education sections
            if any(kw in section for kw in [
                "training", "awareness", "education", "workshop",
                "phishing simulation", "security awareness", "cxo training",
                "employee training", "security education"
            ]):
                return True, "Has training keywords in section"
            
            # Keep if text mentions training services
            if any(kw in text for kw in [
                "training services", "awareness training", "phishing simulation",
                "security awareness", "employee education", "workshop",
                "cxo training", "training programs"
            ]):
                return True, "Mentions training services"
            
            # REJECT: Unrelated content
            reject_keywords = [
                "follow us", "copyright", "newsletter",
                "phone:", "email:", "address:"
            ]
            for kw in reject_keywords:
                if kw in section or kw in text[:100]:
                    return False, f"Rejected: contains '{kw}' (not training)"
            
            return False, "No training content"
        
        # ===== GENERAL QUERIES =====
        else:  # QueryTopic.GENERAL or PRICING
            # For general queries, keep most chunks
            # Reject only obvious spam/navigation
            reject_keywords = ["follow us", "subscribe", "copyright"]
            for kw in reject_keywords:
                if kw in section and len(text) < 100:
                    return False, f"Rejected: navigation or footer ('{kw}')"
            
            return True, "General query - keeping chunk"
    
    @staticmethod
    def filter_chunks(chunks: List[Dict], topic: QueryTopic) -> List[Dict]:
        """
        Filter retrieved chunks based on query topic.
        
        FIX Issue #4: Add relaxed fallback to prevent empty results.
        
        Args:
            chunks: Chunks retrieved by FAISS
            topic: Detected query topic
            
        Returns:
            Filtered list of relevant chunks
        """
        if not chunks:
            logger.warning(f"[FILTER] No chunks to filter")
            return chunks
        
        logger.info(f"[FILTER] Filtering {len(chunks)} chunks for topic: {topic.value}")
        
        filtered = []
        for chunk in chunks:
            should_keep, reason = TopicFilter.should_keep_chunk(chunk, topic)
            
            if should_keep:
                filtered.append(chunk)
                logger.debug(f"  ✓ KEEP {chunk.get('chunk_id')}: {reason}")
            else:
                logger.debug(f"  ✗ DROP {chunk.get('chunk_id')}: {reason}")
        
        logger.info(f"[FILTER] Result: {len(filtered)}/{len(chunks)} chunks kept")
        
        # FIX Issue #4: Relaxed fallback if strict filtering removes everything
        if not filtered and chunks:
            logger.warning(f"[FILTER] All chunks filtered! Applying relaxed filter...")
            filtered = TopicFilter._relaxed_filter(chunks, topic)
            
            # If still empty, return empty list (don't use irrelevant chunks)
            if not filtered:
                logger.warning(f"[FILTER] Relaxed filter also failed. Returning empty.")
                return []
        
        return filtered
    
    @staticmethod
    def _relaxed_filter(chunks: List[Dict], topic: QueryTopic) -> List[Dict]:
        """
        FIX Issue #4: Relaxed fallback filter.
        
        Only rejects clearly irrelevant content (footer, navigation).
        Keeps most chunks to ensure LLM has context.
        """
        logger.info(f"[FILTER-RELAXED] Applying relaxed filter for {topic.value}")
        
        relaxed = []
        for chunk in chunks:
            text = chunk.get("text", "").lower()
            section = chunk.get("section_heading", "").lower()
            
            # Only reject obvious footer/navigation
            if any(kw in text[:100] for kw in ["follow us", "subscribe", "copyright", "newsletter"]):
                continue
            
            relaxed.append(chunk)
        
        logger.info(f"[FILTER-RELAXED] Kept {len(relaxed)}/{len(chunks)} chunks")
        return relaxed[:5]  # Return top 5
