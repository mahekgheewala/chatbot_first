"""
Context Stripper - Remove unnecessary information based on query type.

Rules:
- CONTACT queries: ONLY phone + email (strip addresses)
- PHONE queries: ONLY phone (strip email, addresses)
- EMAIL queries: ONLY email (strip phone, addresses)
- LOCATION queries: ONLY addresses (strip phone, email)
- SERVICES queries: Remove duplicates
- PRODUCTS queries: Remove duplicates
"""

import logging
import re
from typing import Tuple

logger = logging.getLogger(__name__)


class ContextStripper:
    """Strip unnecessary information from context based on query type."""
    
    @staticmethod
    def should_strip_addresses(query: str) -> bool:
        """Check if query is ONLY about phone/email (not location)."""
        # Only strip addresses if explicitly asking for ONLY phone or email
        # NOT if asking for general contact (which might imply addresses)
        phone_only_keywords = ["phone number", "phone"]
        email_only_keywords = ["email", "mail"]
        
        query_lower = query.lower()
        
        # Only strip if very specific about phone-only or email-only
        is_phone_specific = "phone" in query_lower and "email" not in query_lower and "location" not in query_lower and "address" not in query_lower
        is_email_specific = "email" in query_lower and "phone" not in query_lower
        
        return is_phone_specific or is_email_specific
    
    @staticmethod
    def should_strip_phone(query: str) -> bool:
        """Check if query is ONLY about email (not phone)."""
        query_lower = query.lower()
        
        # Only strip phone if explicitly asking for email but not phone
        return "email" in query_lower and "phone" not in query_lower
    
    @staticmethod
    def should_strip_email(query: str) -> bool:
        """Check if query is ONLY about phone (not email)."""
        query_lower = query.lower()
        
        # Only strip email if explicitly asking for phone but not email
        return "phone" in query_lower and "email" not in query_lower
    
    @staticmethod
    def strip_context(context: str, query: str) -> str:
        """
        Layer 1 Defense: Aggressive Context Filtering.
        Removes entire chunks that contain noise (testimonials, blogs, etc.)
        before the AI sees them.
        """
        query_lower = query.lower()
        
        # Categorize the query
        is_contact_location = any(k in query_lower for k in ["contact", "phone", "email", "location", "address", "where", "office", "reach"])
        is_product_service = any(k in query_lower for k in ["product", "service", "offering", "map", "risk", "training", "soc"])
        is_identity = any(k in query_lower for k in ["who are you", "what is csu", "about you", "tell me about yourself", "your company"])
        
        # 0. MULTI-INTENT PASS: If query covers both product and contact, relax all stripping
        # This prevents "Product X and also Location Y" from losing Product X info
        if is_contact_location and is_product_service:
            logger.info("[CONTEXT-STRIP] Multi-intent detected. Relaxing filters.")
            return context
        
        # Split by typical chunk separator (usually multiple newlines or specific markers)
        # ProductionRAG.build_context uses "---CHUNK_BOUNDARY---" as a separator
        chunks = re.split(r'\n+---CHUNK_BOUNDARY---\n+', context)
        useful_chunks = []
        
        # Noise patterns to ELIMINATE (Testimonials, Blog sidebars, generic expert quotes)
        noise_patterns = [
            r"testimonial", r"quote", r"sarah johnson", r"michael chen", r"emily rodriguez",
            r"expert insight", r"thought leadership", r"client story", r"success story"
        ]
        
        for chunk in chunks:
            chunk_lower = chunk.lower()
            
            # 1. SMART-FILTER: Remove clear noise while preserving company facts
            # Only remove if it's a "low-value" chunk (testimonials/blogs)
            if any(re.search(p, chunk_lower) for p in noise_patterns):
                # PRESERVATION: If it contains critical CSU keywords, DO NOT STRIP
                # (This ensures office addresses or product specs in blogs are kept)
                critical_keywords = [
                    "toronto", "surat", "dundas", "manthan", "canada", "india",
                    "cxo map", "cxo risk", "cxo training", "soc central",
                    "+1-", "+91-", "vpanel", "vsupport"
                ]
                if not any(k in chunk_lower for k in critical_keywords):
                    logger.info(f"[CONTEXT-STRIP] Removing low-value information: {chunk[:50]}...")
                    continue
            
            # 2. DEFAULT: Keep chunks that passed FAISS
            useful_chunks.append(chunk)
            
        if not useful_chunks:
            logger.warning("[CONTEXT-STRIP] All chunks filtered! Falling back to original.")
            return context # Fallback to original context if everything was somehow filtered
            
        return '\n\n'.join(useful_chunks)

    @staticmethod
    def trim_response(answer: str, query: str) -> str:
        """
        Layer 2 Defense: Response Post-Processor.
        Cuts off the AI's answer if it ignores instructions and adds 'extra info'.
        """
        # Markers that indicate the start of "extra" information
        trim_markers = [
            r'### Related Information',
            r'\n\n- \*\*Thought Leadership\*\*:',
            r'\n\n- \*\*Client Testimonials\*\*:',
            r'\n\n- \*\*Blog and Resources\*\*:',
            r'\n\n### Next Steps',
            r'\n\n### Additional Resources'
        ]
        
        trimmed_answer = answer
        for marker in trim_markers:
            # Find the first occurrence of any marker and cut everything after it
            match = re.search(marker, trimmed_answer, flags=re.IGNORECASE)
            if match:
                trimmed_answer = trimmed_answer[:match.start()].strip()
                logger.info(f"[RESPONSE-TRIM] Trimmed at marker: {marker}")
        
        return trimmed_answer
    
    @staticmethod
    def _deduplicate_sections(context: str) -> str:
        """Remove duplicate bullet points and sections."""
        lines = context.split('\n')
        seen = set()
        result = []
        
        for line in lines:
            # Check if this is a bullet point
            if line.strip().startswith(('•', '-', '*')):
                # Extract the content (without the bullet)
                content = re.sub(r'^[\s•\-*]+', '', line).strip()
                
                # Skip if we've seen this exact content
                if content and content not in seen:
                    seen.add(content)
                    result.append(line)
                elif not content:
                    result.append(line)  # Keep empty lines
            else:
                result.append(line)
        
        return '\n'.join(result)


if __name__ == "__main__":
    # Test the stripper
    sample_context = """
Global Contact Information:

CANADA Region: 
  Address: 1 Dundas Street West Suite 2500, Toronto, ON, M5G 1Z3
  Phone: +1-437-500-4194
  Phone: +1-437-782-3696
  Email: support@cybersecurityumbrella.com
  HR Email: hr@cybersecurityumbrella.com

INDIA Region:
  Address: 406 Manthan Apartment, Above Central Bank of India, Adajan, Surat - 395009
  Phone: +91-7096022911
  Email: support@cybersecurityumbrella.com
    """
    
    test_queries = [
        ("What is your phone number?", "Should strip addresses"),
        ("What is your email?", "Should strip phone"),
        ("Where are you located?", "Should keep addresses"),
        ("Contact details", "Should strip addresses"),
    ]
    
    print("Testing ContextStripper:\n")
    for query, description in test_queries:
        print(f"Query: {query}")
        print(f"Expected: {description}")
        stripped = ContextStripper.strip_context(sample_context, query)
        print(f"Result:\n{stripped}\n")
        print("-" * 60 + "\n")
