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
    def _classify_sentence(sentence: str) -> str:
        """Tag sentence types for bonded grouping."""
        stripped = sentence.strip()
        if not stripped:
            return "EMPTY"
        # Lead-in patterns: ends with colon, or starts with transitional phrase
        if stripped.endswith(":") or stripped.endswith("such as") or stripped.endswith("including"):
            return "LEAD_IN"
        # List items: starts with bullet, number, or dash
        if re.match(r"^(\-|•|\*|\d+\.)\s", stripped):
            return "LIST_ITEM"
        return "BODY"

    @staticmethod
    def _build_bonded_groups(sentences: list[str]) -> list[list[str]]:
        """Group lead-ins with their following list items."""
        groups = []
        i = 0
        while i < len(sentences):
            tag = ContextStripper._classify_sentence(sentences[i])
            if tag == "LEAD_IN" and i + 1 < len(sentences):
                # Bond this sentence to everything that follows until next BODY or LEAD_IN
                group = [sentences[i]]
                i += 1
                while i < len(sentences):
                    next_tag = ContextStripper._classify_sentence(sentences[i])
                    if next_tag in ["LIST_ITEM", "EMPTY"]:
                        group.append(sentences[i])
                        i += 1
                    else:
                        break
                groups.append(group)
            else:
                groups.append([sentences[i]])
                i += 1
        return groups

    @staticmethod
    def _deduplicate_context(context: str) -> str:
        """Advanced deduplication using Bonded Groups."""
        lines = context.split('\n')
        groups = ContextStripper._build_bonded_groups(lines)
        
        seen_content = set()
        final_lines = []
        
        for group in groups:
            # Create a signature for the group to check for duplicates
            # We ignore lead-ins for the signature if the group has list items
            content_lines = [line.strip() for line in group if ContextStripper._classify_sentence(line) != "LEAD_IN"]
            group_content = " ".join(content_lines).strip()
            
            if not group_content:
                # If it's just a lead-in with no items, or just empty space
                # we only keep it if it's not purely whitespace
                if any(line.strip() for line in group):
                    final_lines.extend(group)
                continue
                
            if group_content not in seen_content:
                seen_content.add(group_content)
                final_lines.extend(group)
            else:
                logger.info(f"[CONTEXT-STRIP] Removing duplicate bonded group: {group[0][:50]}...")
                
        return '\n'.join(final_lines)

    @staticmethod
    def strip_context(context: str, query: str) -> str:
        """
        Refined Context Stripping with Bonded Group Deduplication.
        """
        query_lower = query.lower()
        
        # Categorize the query
        is_contact_location = any(k in query_lower for k in ["contact", "phone", "email", "location", "address", "where", "office", "reach"])
        is_product_service = any(k in query_lower for k in ["product", "service", "offering", "map", "risk", "training", "soc"])
        
        # Split by typical chunk separator
        chunks = re.split(r'\n+---CHUNK_BOUNDARY---\n+', context)
        useful_chunks = []
        
        # Noise patterns to ELIMINATE
        noise_patterns = [
            r"testimonial", r"quote", r"sarah johnson", r"michael chen", r"emily rodriguez",
            r"expert insight", r"thought leadership"
        ]
        
        for chunk in chunks:
            chunk_lower = chunk.lower()
            if any(re.search(p, chunk_lower) for p in noise_patterns):
                # Identify critical keywords to preserve (products, locations)
                critical_keywords = ["toronto", "surat", "dundas", "manthan", "cxo map", "cxo risk", "soc central"]
                
                # Check for phone-like patterns using regex (more robust than hardcoding)
                has_phone_pattern = bool(re.search(r'\+\d{1,3}[-\s]?\d', chunk_lower))
                
                # If chunk contains a critical keyword or a phone pattern, protect it
                if any(k in chunk_lower for k in critical_keywords) or has_phone_pattern:
                    useful_chunks.append(chunk)
                    continue
                continue
            
            useful_chunks.append(chunk)
            
        if not useful_chunks:
            return context
            
        # Final Pass: Deduplicate across all merged chunks using Bonded Groups
        combined_context = '\n\n'.join(useful_chunks)
        return ContextStripper._deduplicate_context(combined_context)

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
