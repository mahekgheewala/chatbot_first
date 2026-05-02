"""Targeted query expansion for better retrieval quality."""
from typing import List

QUERY_EXPANSIONS = {
    "product": [
        "products offered",
        "services available", 
        "what do you sell",
        "product overview",
        "product list",
        "platforms offered",
        "cybersecurity products"
    ],
    "contact": [
        "contact information",
        "phone number",
        "email address",
        "office location",
        "how to reach",
        "get in touch",
        "support contact"
    ],
    "pricing": [
        "cost",
        "price",
        "pricing plans",
        "pricing tiers",
        "how much does it cost",
        "subscription cost"
    ],
    "service": [
        "services offered",
        "what services",
        "service offerings",
        "consulting services",
        "professional services"
    ],
    "training": [
        "training programs",
        "security awareness training",
        "employee training",
        "training courses",
        "learning programs"
    ],
    "soc": [
        "security operations center",
        "managed detection",
        "SOC services",
        "monitoring services",
        "incident response"
    ]
}

def expand_query(query: str) -> List[str]:
    """Expand query with semantically similar variants for better retrieval."""
    query_lower = query.lower()
    expansions = [query]  # Always include original query
    
    # Check which expansion category matches
    for category, variants in QUERY_EXPANSIONS.items():
        if category in query_lower:
            expansions.extend(variants)
            break
    
    return expansions

def merge_retrieval_results(all_results: List[List[dict]]) -> List[dict]:
    """
    Merge results from multiple query expansions.
    Keeps unique chunks with their best similarity scores.
    """
    seen_chunks = {}
    
    for results in all_results:
        for chunk in results:
            chunk_id = chunk.get('chunk_id')
            score = chunk.get('similarity_score', 0)
            
            # Keep chunk with highest score
            if chunk_id not in seen_chunks or score > seen_chunks[chunk_id].get('similarity_score', 0):
                seen_chunks[chunk_id] = chunk
    
    # Sort by score descending
    return sorted(
        seen_chunks.values(), 
        key=lambda x: x.get('similarity_score', 0), 
        reverse=True
    )
