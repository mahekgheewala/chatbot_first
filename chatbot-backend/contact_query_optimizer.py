"""
QueryExpander for contact queries specifically.
Expands "contact details" to include all relevant keywords.
"""

from typing import List

class ContactQueryExpander:
    """Expand contact queries to improve FAISS retrieval."""
    
    @staticmethod
    def expand_contact_query(query: str) -> str:
        """
        Expand contact-related queries to include specific keywords.
        
        Examples:
            "What are CSU's contact details?" 
            → "phone number email address office location contact"
            
            "contact information"
            → "phone email support address office location"
        """
        # If it's already a specific contact query, don't over-expand
        specific_keywords = ["phone", "email", "address", "location", "office"]
        if any(kw in query.lower() for kw in specific_keywords):
            return query  # Already specific enough
        
        # Generic contact queries - expand to include all contact keywords
        if any(word in query.lower() for word in ["contact", "reach", "get in touch", "how to contact"]):
            # Add all contact-specific keywords that FAISS should match
            expanded = query + " phone number email address office location support"
            return expanded
        
        return query


class ContactChunkRanker:
    """Re-rank chunks for contact queries based on actual contact information presence."""
    
    # Keywords that indicate actual contact information
    CONTACT_INDICATORS = {
        "phone": r"[\+]?[\d\-\(\)\s]+", # Phone numbers
        "email": r"[\w\.\-]+@[\w\.\-]+\.\w+", # Email addresses
        "address": ["address", "street", "suite", "apartment", "toronto", "surat", "canada", "india"],
        "office": ["office", "location", "toronto", "surat", "region"],
    }
    
    @staticmethod
    def score_contact_chunk(chunk: dict) -> float:
        """
        Score a chunk for contact relevance (0.0 to 1.0).
        Higher score = more likely to contain real contact info.
        """
        text = chunk.get("text", "").lower()
        score = 0.0
        
        # Check for phone numbers (+1-437-500-4194, +91-7096022911)
        has_phone = any(phone in text for phone in 
                       ["+1-437", "+91-709", "+1-647", "phone:", "(437)", "(647)"])
        if has_phone:
            score += 0.4
        
        # Check for email
        has_email = "support@" in text or "hr@" in text or "@cybersecurityumbrella.com" in text
        if has_email:
            score += 0.3
        
        # Check for address keywords (Toronto, Surat, M5G, etc.)
        has_address = any(addr in text for addr in 
                         ["toronto", "surat", "m5g", "1z3", "396", "dundas", "manthan", "adajan"])
        if has_address:
            score += 0.3
        
        # Penalize footer/copyright chunks
        is_footer = "copyright" in text or "subscribe to our weekly" in text
        if is_footer:
            score = max(0, score - 0.3)
        
        # Penalize product chunks that happen to mention "contact"
        is_product = any(prod in text for prod in 
                        ["dlp policies", "advanced data loss", "cxo risk", "soc central", 
                         "Add to Cart", "Load More Products"])
        if is_product and not has_phone:
            score = 0.0  # Zero out if it's a product chunk without phone
        
        return min(1.0, max(0.0, score))  # Clamp to [0, 1]
    
    @staticmethod
    def rerank_for_contact(chunks: List[dict]) -> List[dict]:
        """
        Re-rank chunks specifically for contact queries.
        Moves chunks with actual contact info to the top.
        """
        if not chunks:
            return chunks
        
        # Score each chunk
        scored = []
        for chunk in chunks:
            contact_score = ContactChunkRanker.score_contact_chunk(chunk)
            scored.append((chunk, contact_score))
        
        # Sort by contact score (descending), then by original FAISS score
        scored.sort(key=lambda x: (
            x[1],  # Contact relevance score (primary)
            x[0].get("similarity_score", 0.0)  # FAISS similarity (secondary)
        ), reverse=True)
        
        return [chunk for chunk, score in scored]


if __name__ == "__main__":
    # Test the expander
    print("Testing ContactQueryExpander:")
    expander = ContactQueryExpander()
    
    test_queries = [
        "What are CSU's contact details?",
        "contact information",
        "How can I reach you?",
        "what is your phone number?",
        "email address please",
    ]
    
    for q in test_queries:
        expanded = expander.expand_contact_query(q)
        print(f"\nOriginal: {q}")
        print(f"Expanded: {expanded}")
    
    # Test the ranker
    print("\n\nTesting ContactChunkRanker:")
    ranker = ContactChunkRanker()
    
    test_chunks = [
        {"text": "Copyright © Cybersecurity", "similarity_score": 0.42},
        {"text": "Advanced data loss prevention", "similarity_score": 0.42},
        {"text": "Phone: +1-437-500-4194 Email: support@cybersecurityumbrella.com", "similarity_score": 0.41},
        {"text": "Toronto, ON, M5G 1Z3", "similarity_score": 0.40},
    ]
    
    print("\nChunk scores:")
    for chunk in test_chunks:
        score = ranker.score_contact_chunk(chunk)
        print(f"  Score {score:.2f}: {chunk['text'][:50]}...")
