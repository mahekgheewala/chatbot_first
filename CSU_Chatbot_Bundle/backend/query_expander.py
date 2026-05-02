"""
Query Expander Module
Expands abbreviated/keyword queries into full natural language questions.

Purpose:
    Users might write just keywords (e.g., "mobile no", "cxo risk")
    This module converts them into proper questions the system can answer.

Features:
    - Keyword detection for common CSU-related queries
    - Smart expansion with question formation
    - Context preservation for follow-ups
    - Maintains user intent while improving clarity

Examples:
    "mobile no" → "What is the CSU mobile number?"
    "location" → "Where is CSU located?"
    "cxo risk" → "What is CXO risk?"
    "services" → "What services does CSU provide?"
"""

import logging
import re
from typing import Tuple
from universal_term_extractor import get_universal_extractor
from greeting_constants import GREETING_KEYWORDS, is_greeting, log_greeting_detection

logger = logging.getLogger(__name__)


class QueryExpander:
    """
    Expand abbreviated/keyword queries into full questions.
    """
    
    # Query expansion rules: patterns → expansions
    # Format: (pattern_keywords, question_template)
    EXPANSION_RULES = {
        # Location queries
        r"(location|where|address|situated|based|headquarters)": {
            "template": "What are the office addresses and locations of CSU?",
            "keywords": ["location", "where", "address", "situated", "based", "headquarters"]
        },
        
        # Contact queries - SPECIFIC for contact info (general) - SINGLE QUESTION
        r"^contact$|contact\s+(us|info|information|details)|how\s+to\s+reach": {
            "template": "What are CSU's contact details and how can I reach you?",
            "keywords": ["contact", "us", "reach", "get in touch"]
        },
        
        # Phone/Mobile queries - Handle single word AND phrases
        r"^phone$|^mobile$|^ph$|phone\s+number|mobile\s+number": {
            "template": "What is the CSU phone number and contact information?",
            "keywords": ["mobile", "phone", "number", "telephone", "fone", "ph"]
        },
        
        # Email queries - Handle single word AND phrases
        r"^email$|email\s+address|email\s+contact": {
            "template": "What is the CSU email address and contact information?",
            "keywords": ["email", "mail", "electronic mail"]
        },
        
        # Address queries - Handle single word
        r"^address$|postal\s+address": {
            "template": "What is the CSU office address and location?",
            "keywords": ["address", "postal", "location"]
        },
        
        # Company info - IMPROVED: More specific keywords to avoid catching "about pricing" etc.
        r"^(who|about|tell.*about)\s+csu$|^who\s+are\s+you$|^about\s+your\s+company$": {
            "template": "What is CSU and what does it do?",
            "keywords": ["csu", "who is", "who are", "company info", "about your company"]
        },
        
        # Trust / Credibility / Differentiation
        r"(trust|trusted|reliable|credib|certif)": {
            "template": "Why should I choose CSU? What certifications, credentials and differentiators make CSU reliable and trustworthy?",
            "keywords": ["trust", "trusted", "reliable", "credib", "certif"]
        },
        
        # Testimonials / Client Reviews
        r"(testimonial|review|feedback|what people say|clients say)": {
            "template": "What do clients say about CSU? Client testimonials reviews feedback success stories",
            "keywords": ["testimonial", "review", "feedback", "clients say"]
        },
        
        # Case studies / success stories / clients served
        r"(case stud|case\-stud|success stor|client|customer|who do you work|rogers|allstate|ibm|td bank|flipp)": {
            "template": "What are CSU's case studies and success stories? Who are CSU's clients? Rogers Allstate IBM TD Bank Flipp enterprise clients served.",
            "keywords": ["case stud", "success stor", "client", "customer", "rogers", "allstate", "ibm", "td bank", "flipp"]
        },
        r"(product|prodect|offering|solution|tool|platform|framework)": {
            "template": "What products and platforms does CSU offer?",
            "keywords": ["product", "prodect", "offering", "solution", "tool", "platform", "framework"]
        },
        r"(service|what do|offer|provide|help|solve)": {
            "template": "What services does CSU provide?",
            "keywords": ["service", "offer", "provide", "help", "solve"]
        },
        
        # Security related
        r"(security|cyber|threat|protection|defense|attack)": {
            "template": "What is CSU's security solution?",
            "keywords": ["security", "cyber", "threat", "protection", "defense", "attack"]
        },
        
        # SOC Central
        r"(soc|central|monitoring|operational|center|24\-7)": {
            "template": "What is SOC Central?",
            "keywords": ["soc", "central", "monitoring", "operational", "center"]
        },
        
        # CXO Risk
        r"(cxo|risk|executive|c\-level|c\-suite|management)": {
            "template": "What is CXO risk?",
            "keywords": ["cxo", "risk", "executive", "c-level", "c-suite"]
        },
        
        # Hours/Timing
        r"(hours|open|weekend|time|availability|schedule)": {
            "template": "What are CSU's office hours?",
            "keywords": ["hours", "open", "weekend", "time", "availability", "schedule"]
        },
        
        # Pricing/Cost
        r"(price|cost|fee|payment|plan|rate)": {
            "template": "What are CSU's pricing and plans?",
            "keywords": ["price", "cost", "fee", "payment", "plan", "rate"]
        },
        
        # Process/How
        r"(process|how|way|method|steps|procedure)": {
            "template": "How does CSU's service work?",
            "keywords": ["process", "how", "way", "method", "steps", "procedure"]
        },
        
        # Products queries - natural language variations
        r"(what.*products|main.*products|products.*offer|products.*provide|tell.*products)": {
            "template": "What products does CSU offer?",
            "keywords": ["products", "main", "offer", "provide"]
        },
        
        # Services queries - natural language variations
        r"(what.*services|services.*provide|services.*offer|tell.*services|end.*services)": {
            "template": "What services does CSU provide?",
            "keywords": ["services", "provide", "offer"]
        },
        
        # Platforms query
        r"(platforms.*offer|what.*platforms|platforms.*provide)": {
            "template": "What platforms does CSU offer?",
            "keywords": ["platforms", "offer", "provide"]
        },
        
        # Get started query
        r"(get.*started|start.*cyber|how.*begin|begin.*security)": {
            "template": "How do I get started with CSU cybersecurity services? Assessment Training SOC Advisory",
            "keywords": ["start", "started", "begin", "get"]
        },
    }
    
    @staticmethod
    def detect_keyword_only_query(query: str) -> bool:
        """
        Detect if query is just keywords without proper question structure.
        
        ╔════════════════════════════════════════════════════════════════╗
        ║  LAYER 1: GREETING DETECTION (Defense-in-Depth)              ║
        ║  Quick check: if query is a greeting, it's well-formed,      ║
        ║  don't expand it. Returns False = "not keyword-only"          ║
        ╚════════════════════════════════════════════════════════════════╝
        
        Heuristics:
            - Very short queries (2-3 words)
            - No question mark
            - No question words (what, where, how, is, are)
            - Only nouns/keywords
        
        Args:
            query: User query
        
        Returns:
            True if query appears to be keywords only
            False if query is well-formed (greeting or has proper structure)
        """
        query_lower = query.lower().strip()
        
        # ========== LAYER 1: GREETING CHECK (PRIORITY) ==========
        # If it's a greeting, it's NOT keyword-only, don't expand
        # This is a single source of truth using GREETING_KEYWORDS
        if is_greeting(query):
            log_greeting_detection(query, layer=1, action="greeting_detected")
            logger.debug(f"[LAYER1] '{query}' is a greeting - not keyword-only, skip expansion")
            return False  # ← Return False = "not keyword-only, it's well-formed"
        
        # ========== EXISTING CHECKS ==========
        # If it has proper question indicators, it's not keyword-only
        question_indicators = [
            r'\?$',  # Question mark at end
            r'^(what|where|how|why|when|who|which)\s',  # Question word at start
            r'\s(is|are|can|will|do|does)\s',  # Verb forms
        ]
        
        for pattern in question_indicators:
            if re.search(pattern, query_lower):
                return False
        
        # If it's very short and no verbs, likely keyword-only
        word_count = len(query_lower.split())
        if word_count <= 3:
            verb_pattern = r'\b(is|are|do|does|can|will|have|has|am)\b'
            if not re.search(verb_pattern, query_lower):
                return True
        
        return False
    
    @staticmethod
    def expand_query(query: str) -> Tuple[str, bool, str]:
        """
        Expand keyword-only queries into full questions.
        
        Now includes a 'Fast Path' bypass for descriptive queries (>5 words)
        to reduce LLM latency and avoid redundant expansion.
        
        Args:
            query: User's query
        
        Returns:
            Tuple of (expanded_query, was_expanded, expansion_method)
        """
        original_query = query
        query_lower = query.lower().strip()
        word_count = len(query_lower.split())

        # FAST PATH: Skip expansion for long/descriptive queries (> 5 words)
        if word_count > 5:
            logger.info(f"[EXPAND-FAST] Query is already descriptive ({word_count} words), skipping expansion.")
            return query, True, "fast_path_skip"

        # Step 1: Check if expansion is needed (Layer 1)
        if not QueryExpander.detect_keyword_only_query(query):
            logger.debug(f"[EXPAND] Query already well-formed (Layer 1): '{query}'")
            return query, False, "none"
        
        # ========== LAYER 2: GREETING SAFETY CHECK (BACKUP) ==========
        if is_greeting(query):
            log_greeting_detection(query, layer=2, action="caught_backup_safety")
            logger.info(f"[LAYER2-BACKUP] CAUGHT greeting at expansion layer: '{query}' - returning original")
            return query, False, "none"
        
        # Step 1.5: UNIVERSAL CHECK - Look for any product/service from knowledge base
        try:
            extractor = get_universal_extractor()
            
            # Check if query contains recognized products
            for product_name in extractor.get_all_products().keys():
                if product_name in query_lower:
                    expansion = f"What is {product_name}?"
                    logger.info(f"[UNIVERSAL-PRODUCT-EXPANSION] '{original_query}' → '{expansion}'")
                    return expansion, True, "universal_product"
            
            # Check if query contains recognized services
            for service_name in extractor.get_all_services().keys():
                if service_name in query_lower:
                    expansion = f"Tell me about the {service_name} service?"
                    logger.info(f"[UNIVERSAL-SERVICE-EXPANSION] '{original_query}' → '{expansion}'")
                    return expansion, True, "universal_service"
        
        except Exception as e:
            logger.warning(f"[WARNING] Universal product/service check failed: {str(e)}")
        
        # Step 3: Find matching expansion rule with priority
        # Priority order for keyword matching (lower number = higher priority)
        priority_map = {
            "location": 1,
            "address": 1,
            "where": 1,
            "contact": 2,
            "phone": 2,
            "mobile": 2,
            "email": 2,
            "product": 3,
            "service": 4,
            "security": 5,
            "cxo": 6,
            "price": 7,
        }
        
        best_expansion = None
        best_match_count = 0
        best_priority = 999
        
        for pattern, expansion_info in QueryExpander.EXPANSION_RULES.items():
            keywords = expansion_info["keywords"]
            match_count = sum(1 for kw in keywords if kw in query_lower)
            
            if match_count > 0:
                # Find the highest priority (lowest priority value) match
                max_priority = min(
                    (priority_map.get(kw, 999) for kw in keywords if kw in query_lower),
                    default=999
                )
                
                # Prefer higher match count, but respect priority when count is equal
                if (match_count > best_match_count) or (match_count == best_match_count and max_priority < best_priority):
                    best_match_count = match_count
                    best_expansion = expansion_info["template"]
                    best_priority = max_priority
        
        # Step 4: Return expansion or original query
        if best_expansion:
            logger.info(f"[QUERY-EXPANSION] '{original_query}' → '{best_expansion}'")
            return best_expansion, True, "rules"
        
        # If no specific expansion found, try generic question formation
        generic_expansion = QueryExpander._form_generic_question(query)
        if generic_expansion != query:
            logger.info(f"[QUERY-EXPANSION] '{original_query}' → '{generic_expansion}'")
            return generic_expansion, True, "generic"
        
        logger.debug(f"[EXPAND] No expansion needed: '{query}'")
        return query, False, "none"
    
    @staticmethod
    def _form_generic_question(query: str) -> str:
        """
        Form a generic question from keywords if no specific pattern matches.
        
        Args:
            query: Keywords or short phrase
        
        Returns:
            Formatted question
        
        Example:
            "assessment report" → "What is an assessment report?"
        """
        query_clean = query.strip().lower()
        
        # Handle empty queries - don't expand them
        if not query_clean or query_clean.replace(' ', '') == '':
            return query
        
        # If it's only punctuation, return as-is
        if not any(c.isalnum() for c in query_clean):
            return query
        
        # If it's a single word, ask "What is X?"
        if len(query_clean.split()) == 1:
            word = query_clean.split()[0]
            return f"What is CSU {word}?" if word != "csu" else "What is CSU?"
        
        # If multiple words, check what type of entity
        if "csu" not in query_clean:
            # Generic query about something related to CSU
            return f"Tell me more about {query}?"
        
        return query  # Return original if can't expand generically
