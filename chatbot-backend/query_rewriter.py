import logging
from github_llm_client import get_default_client

logger = logging.getLogger(__name__)

class QueryRewriter:
    """
    Rewrites search queries to improve retrieval when initial attempts fail.
    Uses an LLM to generate synonyms and more specific terminology.
    """
    
    @staticmethod
    def rewrite(query: str, failure_reason: str) -> str:
        """
        Rewrite a query based on the failure reason.
        
        Args:
            query: Original user query
            failure_reason: Explanation of why the previous attempt failed
            
        Returns:
            The rewritten query or the original query if rewrite fails.
        """
        system_prompt = (
            "You rewrite search queries that failed to find relevant results. "
            "Return ONLY the rewritten query. No explanation. No preamble."
        )
        
        user_prompt = f"""Original query: {query}
Failure reason: {failure_reason}

Rewrite this query using:
- Different keywords that mean the same thing
- More specific terminology
- Synonyms for the main concept

Return only the rewritten query."""

        try:
            client = get_default_client()
            rewritten, _ = client.generate(system_prompt, user_prompt, temperature=0.3)
            
            if not rewritten:
                return query
                
            rewritten = rewritten.strip()
            
            # If identical, return original
            if rewritten.lower() == query.lower():
                return query
                
            logger.info(f"[QUERY-REWRITE] '{query}' → '{rewritten}'")
            return rewritten
            
        except Exception as e:
            logger.error(f"[REWRITE-ERROR] Failed to rewrite query: {str(e)}")
            return query
