"""
Hybrid retrieval for contact queries.
Falls back to keyword search when FAISS fails to retrieve contact chunks.
"""

from typing import List, Dict
import re


class ContactHybridRetriever:
    """
    Hybrid retrieval system for contact queries.
    
    Strategy:
    1. Try FAISS retrieval first
    2. If no good contact chunks found, fall back to keyword search
    3. Combine results
    """
    
    CONTACT_KEYWORDS = {
        # Phone number patterns
        "phone": ["+1-437", "+1-647", "+91-709", "phone:", "(437)", "(647)", "call us"],
        
        # Email patterns  
        "email": ["support@", "hr@", "info@", "contact@", "@cybersecurityumbrella.com"],
        
        # Address keywords
        "address": ["toronto", "surat", "canada", "india", "office location", "m5g", "1z3", 
                   "dundas", "manthan", "adajan", "apartment", "street", "suite", "region"],
        
        # Contact section headers
        "section": ["contact us", "contact information", "get in touch", "offices", "our offices"],
    }
    
    @staticmethod
    def score_chunk_for_contact(chunk: Dict) -> float:
        """Score chunk for contact relevance (0.0 to 1.0)."""
        text = chunk.get("text", "").lower()
        score = 0.0
        keywords_found = 0
        
        # Check each category
        for category, keywords in ContactHybridRetriever.CONTACT_KEYWORDS.items():
            for keyword in keywords:
                if keyword in text:
                    keywords_found += 1
                    if category == "phone":
                        score += 0.35  # High weight for actual phone numbers
                    elif category == "email":
                        score += 0.25
                    elif category == "address":
                        score += 0.15
                    elif category == "section":
                        score += 0.25
        
        # Penalize footer chunks
        if "copyright" in text or "subscribe to our weekly" in text:
            score = 0.0
        
        # Penalize product chunks
        if any(prod in text for prod in ["dlp policies", "cxo risk", "soc central", "add to cart"]):
            if keywords_found == 0:  # Only penalize if no contact keywords
                score = 0.0
        
        return min(1.0, score)
    
    @staticmethod
    def keyword_search_contacts(all_chunks: Dict[str, Dict]) -> List[Dict]:
        """
        Perform keyword-based search for contact chunks.
        
        Returns list of chunk objects (not just IDs) scored by contact relevance.
        """
        scored_chunks = []
        
        for chunk_id, chunk_data in all_chunks.items():
            # Create chunk object like FAISS returns
            chunk_obj = {
                "chunk_id": chunk_id,
                "text": chunk_data.get("text", ""),
                "page_url": chunk_data.get("page_url", ""),
                "section_heading": chunk_data.get("section_heading", ""),
                "similarity_score": 0.0,  # Not from FAISS
            }
            
            contact_score = ContactHybridRetriever.score_chunk_for_contact(chunk_obj)
            
            if contact_score > 0.0:  # Only include chunks with contact keywords
                scored_chunks.append((chunk_obj, contact_score))
        
        # Sort by score (descending)
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        
        # Return top chunks
        return [chunk for chunk, score in scored_chunks[:4]]
    
    @staticmethod
    def hybrid_retrieve_contact(faiss_chunks: List[Dict], all_chunks: Dict[str, Dict]) -> List[Dict]:
        """
        Hybrid retrieval for contact queries.
        
        If FAISS chunks don't contain contact info, fall back to keyword search.
        
        Args:
            faiss_chunks: Chunks retrieved by FAISS
            all_chunks: All available chunks (for fallback keyword search)
            
        Returns:
            Best available chunks for contact query
        """
        # Check if FAISS chunks have real contact info
        good_chunks_count = 0
        for chunk in faiss_chunks:
            score = ContactHybridRetriever.score_chunk_for_contact(chunk)
            if score > 0.0:
                good_chunks_count += 1
        
        # If FAISS has good contact chunks, use them
        if good_chunks_count >= 2:  # At least 2 chunks with contact info
            return faiss_chunks
        
        # Otherwise, fall back to keyword search
        keyword_chunks = ContactHybridRetriever.keyword_search_contacts(all_chunks)
        
        # Combine: prefer keyword results but add any good FAISS results
        combined = []
        seen_ids = set()
        
        # First add keyword results
        for chunk in keyword_chunks:
            chunk_id = chunk["chunk_id"]
            combined.append(chunk)
            seen_ids.add(chunk_id)
        
        # Then add any good FAISS chunks not already included
        for chunk in faiss_chunks:
            chunk_id = chunk["chunk_id"]
            if chunk_id not in seen_ids:
                score = ContactHybridRetriever.score_chunk_for_contact(chunk)
                if score > 0.0:
                    combined.append(chunk)
                    seen_ids.add(chunk_id)
        
        return combined if combined else faiss_chunks  # Return something, never empty


if __name__ == "__main__":
    # Test the scoring
    print("Testing ContactHybridRetriever:")
    
    test_chunk_1 = {
        "chunk_id": "chunk_0070",
        "text": "🇨🇦+1-437-500-4194 🇰 +1-437-782-3696 🇮🇳+91-7096022911 support@cybersecurityumbrella.com"
    }
    
    test_chunk_2 = {
        "chunk_id": "chunk_0047",
        "text": "Advanced data loss prevention and backup solutions DLP policiesAutomated backups"
    }
    
    test_chunk_3 = {
        "chunk_id": "chunk_0071",
        "text": "Copyright © Cybersecurity Umbrella Subscribe to our weekly newsletter"
    }
    
    print(f"\nChunk scores:")
    for chunk in [test_chunk_1, test_chunk_2, test_chunk_3]:
        score = ContactHybridRetriever.score_chunk_for_contact(chunk)
        print(f"  {chunk['chunk_id']}: {score:.2f} - {chunk['text'][:60]}...")
