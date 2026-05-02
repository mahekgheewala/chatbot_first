"""
Query Decomposition Module - LLM-Based (v2)

Breaks down compound queries into separate sub-queries for better retrieval.
Uses LLM for intelligent decomposition.

Flow:
1. Detect if compound (regex check for keywords)
2. If compound, ask LLM to decompose intelligently
3. Retrieve for each sub-query separately
4. Merge chunks and generate unified answer
"""

import re
import logging
import requests
import json
from typing import List, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class DecomposedQuery:
    """Result from query decomposition"""
    original_query: str
    is_compound: bool
    sub_queries: List[str]
    decomposition_type: str  # "and", "or", "also", "multiple", "single"
    confidence: float
    decomposition_method: str  # "llm" or "regex"


class QueryDecomposer:
    """Intelligently splits compound queries using LLM"""
    
    COMPOUND_INDICATORS = {
        'and': r'\band\b',
        'plus': r'\bplus\b',
        'as_well_as': r'\bas well as\b'
    }
    
    def __init__(self):
        """Initialize decomposer with LLM connection"""
        
        # Known entities in the knowledge base
        self.KNOWN_ENTITIES = {
            'csu': ['CSU', 'cybersecurity union', 'cybersecurityunion'],
            'company': ['company', 'organization', 'business'],
            'we': ['we', 'us', 'our']
        }
    
    def extract_entity_context(self, query: str) -> Optional[str]:
        """
        Extract entity/organization mentioned in the query.
        
        Returns: Entity name (e.g., "CSU") or None
        """
        query_lower = query.lower()
        
        # Check for known entities
        if 'csu' in query_lower or 'cybersecurity' in query_lower:
            return 'CSU'
        
        return None
    
    def preserve_entity_in_subqueries(self, original_query: str, sub_queries: List[str]) -> List[str]:
        """
        Ensure entity context is preserved in all sub-queries.
        
        If original query mentions CSU but a sub-query doesn't, add it.
        
        Example:
        - Original: "What is CXO Risk and phone no?"
        - Entity: "CSU"
        - Sub-query: "phone no?" → "CSU's phone number?" (modified)
        
        Args:
            original_query: The full original query
            sub_queries: List of decomposed sub-queries
            
        Returns:
            List of sub-queries with entity context preserved
        """
        entity = self.extract_entity_context(original_query)
        if not entity:
            return sub_queries  # No entity to preserve
        
        enriched_queries = []
        for sub_query in sub_queries:
            sub_lower = sub_query.lower()
            entity_lower = entity.lower()
            
            # Check if sub-query already mentions the entity
            if entity_lower not in sub_lower and 'company' not in sub_lower and 'organization' not in sub_lower:
                # Check if this is a short/vague query about contact info, phone, location, etc.
                if any(keyword in sub_lower for keyword in ['phone', 'contact', 'address', 'location', 'number', 'mobile', 'email']):
                    # Add entity context to the query
                    # Be smart about it - don't just prepend, structure it naturally
                    if sub_query.startswith('What is') or sub_query.startswith('what is'):
                        enriched = f"What is {entity}'s {sub_query[8:].lstrip()}"
                    elif sub_query.startswith('Where'):
                        enriched = f"Where is {entity} {sub_query[5:].lstrip()}"
                    else:
                        enriched = f"{entity}'s {sub_query}"
                    
                    logger.info(f"[ENTITY PRESERVATION] Enhanced '{sub_query}' → '{enriched}'")
                    enriched_queries.append(enriched)
                else:
                    # Doesn't need entity context, keep as-is
                    enriched_queries.append(sub_query)
            else:
                # Already has entity context
                enriched_queries.append(sub_query)
        
        return enriched_queries
    
    def is_compound(self, query: str) -> bool:
        """
        Step 1: Detect if query is compound using regex indicators.
        
        Smart detection:
        - Ignores "and" if it's part of entity names (e.g., "addresses and locations of CSU")
        - Requires clear compound structure (multiple independent clauses/questions)
        
        Returns True if query contains compound keywords
        """
        query_lower = query.lower().strip()
        
        # Heuristic: If query has structure like "X and Y of Z" or is very short, ignore 'and'
        if "and" in query_lower:
            # Skip if query is very short (likely not a complex compound)
            if len(query_lower.split()) < 4:
                logger.debug(f"[SMART-DECOMPOSE] Query too short to be compound: {query}")
                return False

            # Pattern: "X and Y of Z" suggests single concept
            and_pattern = r'(.+?)\s+and\s+(.+?)\s+of\s+(.+)'
            if re.match(and_pattern, query_lower):
                logger.debug(f"[SMART-DECOMPOSE] Skipping 'and' in phrase-like pattern: {query}")
                return False
        
        # Standard compound detection
        for indicator_type, pattern in self.COMPOUND_INDICATORS.items():
            if re.search(pattern, query_lower):
                logger.info(f"Detected compound indicator '{indicator_type}' in: {query}")
                return True
        
        return False
    
    def decompose(self, query: str, verbose: bool = False) -> DecomposedQuery:
        """
        Decompose compound queries using LLM
        
        Flow:
        1. Check if compound (regex)
        2. If compound, use LLM for intelligent decomposition
        3. If single, return as-is
        """
        # Step 1: Detect if compound
        if not self.is_compound(query):
            logger.info(f"Single query detected: {query}")
            return DecomposedQuery(
                original_query=query,
                is_compound=False,
                sub_queries=[query],
                decomposition_type='single',
                confidence=1.0,
                decomposition_method='none'
            )
        
        # Step 2: Try fast regex-based decomposition FIRST (before slow LLM call)
        logger.info(f"Compound query detected. Attempting fast regex decomposition: {query}")
        regex_sub_queries = self._regex_decompose(query)
        
        if len(regex_sub_queries) > 1:
            # Successfully decomposed with regex - preserve entity context
            regex_sub_queries = self.preserve_entity_in_subqueries(query, regex_sub_queries)
            logger.info(f"Regex decomposed into {len(regex_sub_queries)} sub-queries: {regex_sub_queries}")
            return DecomposedQuery(
                original_query=query,
                is_compound=True,
                sub_queries=regex_sub_queries,
                decomposition_type='multiple',
                confidence=0.90,  # High confidence for clear regex patterns
                decomposition_method='regex'
            )
        
        # Step 3: If regex failed, fall back to slower LLM decomposition
        logger.info(f"Regex decomposition failed. Using LLM to decompose: {query}")
        sub_queries = self._llm_decompose(query, verbose=verbose)
        
        # Step 3.5: Preserve entity context in sub-queries
        sub_queries = self.preserve_entity_in_subqueries(query, sub_queries)
        
        if len(sub_queries) > 1:
            logger.info(f"LLM decomposed into {len(sub_queries)} sub-queries: {sub_queries}")
            return DecomposedQuery(
                original_query=query,
                is_compound=True,
                sub_queries=sub_queries,
                decomposition_type='multiple',
                confidence=0.85,
                decomposition_method='llm'
            )
        else:
            # LLM couldn't decompose, treat as single
            logger.warning(f"LLM decomposition failed or returned single query, treating as single")
            return DecomposedQuery(
                original_query=query,
                is_compound=False,
                sub_queries=[query],
                decomposition_type='single',
                confidence=0.5,
                decomposition_method='llm_fallback'
            )
    
    def _regex_decompose(self, query: str) -> List[str]:
        """
        Step 2: Fast regex-based decomposition for simple compound queries.
        
        Handles obvious patterns without needing LLM:
        - "X and Y" → ["X", "Y"]
        - "X, Y" → ["X", "Y"]
        - "X; Y" → ["X", "Y"]
        
        This prevents timeouts on simple compound queries.
        Returns list of sub-queries, or single query if decomposition fails.
        """
        query_lower = query.lower().strip()
        
        # Pattern 1: "X and Y" or "X and Y and Z"
        and_pattern = r'\s+and\s+'
        if re.search(and_pattern, query_lower):
            # Split by 'and' and clean up
            parts = re.split(and_pattern, query_lower, flags=re.IGNORECASE)
            if len(parts) > 1:
                # Clean and validate parts
                cleaned_parts = [p.strip() for p in parts if p.strip() and len(p.strip()) > 2]
                if len(cleaned_parts) > 1:
                    logger.debug(f"[REGEX-DECOMPOSE] Split by 'and': {cleaned_parts}")
                    return cleaned_parts
        
        # Pattern 2: "X or Y" or "X or Y or Z"
        or_pattern = r'\s+or\s+'
        if re.search(or_pattern, query_lower):
            # Split by 'or' and clean up
            parts = re.split(or_pattern, query_lower, flags=re.IGNORECASE)
            if len(parts) > 1:
                # Clean and validate parts
                cleaned_parts = [p.strip() for p in parts if p.strip() and len(p.strip()) > 2]
                if len(cleaned_parts) > 1:
                    logger.debug(f"[REGEX-DECOMPOSE] Split by 'or': {cleaned_parts}")
                    return cleaned_parts
        
        # Pattern 3: "X, Y" (comma-separated)
        if ',' in query_lower:
            parts = query_lower.split(',')
            if len(parts) > 1:
                # Clean and validate parts
                cleaned_parts = [p.strip() for p in parts if p.strip() and len(p.strip()) > 2]
                if len(cleaned_parts) > 1:
                    logger.debug(f"[REGEX-DECOMPOSE] Split by comma: {cleaned_parts}")
                    return cleaned_parts
        
        # Pattern 4: "X; Y" (semicolon-separated)
        if ';' in query_lower:
            parts = query_lower.split(';')
            if len(parts) > 1:
                # Clean and validate parts
                cleaned_parts = [p.strip() for p in parts if p.strip() and len(p.strip()) > 2]
                if len(cleaned_parts) > 1:
                    logger.debug(f"[REGEX-DECOMPOSE] Split by semicolon: {cleaned_parts}")
                    return cleaned_parts
        
        # No clear decomposition pattern found
        logger.debug(f"[REGEX-DECOMPOSE] No clear pattern for: {query}")
        return [query]
    
    def _llm_decompose(self, query: str, verbose: bool = False) -> List[str]:
        """
        Step 2: Use LLM to intelligently break down compound query
        
        Sends the query to LLM with instruction to decompose.
        Returns list of sub-queries.
        """
        decompose_prompt = f"""You are a query decomposition assistant. Your job is to break down user queries into independent sub-questions.

IMPORTANT: Return ONLY natural language questions, one per line. NO numbering, NO bullets, NO headers, NO SQL.

User Query: {query}

If this query asks about multiple independent topics, break it into separate questions.
If this query asks about one topic, return it as-is.

Example 1:
Input: "What is SOC Central and CXO Risk?"
Output:
What is SOC Central?
What is CXO Risk?

Example 2:
Input: "Give me location and mobile"
Output:
Where is CSU located?
What is CSU's mobile/phone number?

Example 3:
Input: "Tell me about your services"
Output:
Tell me about your services

Now decompose this query:"""
        
        try:
            if verbose:
                print(f"[LLM DECOMPOSE] Sending to LLM: {query}")
            
            from github_llm_client import get_default_client
            client = get_default_client()
            
            llm_response = client.generate(
                system_prompt="You are a query decomposition assistant. Follow the prompt instructions precisely.",
                user_prompt=decompose_prompt,
                temperature=0.1,
                max_tokens=300
            )
            
            if llm_response:
                llm_response = llm_response.strip()
                
                # Parse LLM response - should be one query per line
                # Filter out SQL-like responses and invalid entries
                sub_queries = []
                for line in llm_response.split('\n'):
                    line = line.strip()
                    # Skip empty lines, SQL keywords, numbering, bullets
                    if (line and 
                        not line.startswith('#') and 
                        not line.startswith('*') and
                        not line.startswith('-') and
                        not line[0].isdigit() and
                        len(line) > 5 and
                        'SELECT' not in line.upper() and
                        'FROM' not in line.upper() and
                        'WHERE' not in line.upper()):
                        sub_queries.append(line)
                
                if verbose:
                    print(f"[LLM DECOMPOSE] Result: {sub_queries}")
                
                # Validate we got meaningful sub-queries
                if sub_queries:
                    return sub_queries
                else:
                    logger.warning(f"LLM returned no valid sub-queries from: {llm_response}")
                    return [query]
            else:
                logger.error(f"LLM request failed or returned empty.")
                return [query]
                
        except Exception as e:
            logger.error(f"Error during LLM decomposition: {str(e)}. Returning original query.")
            return [query]
    
    def should_retrieve_separately(self, decomposed: DecomposedQuery) -> bool:
        """
        Determine if we should retrieve separately for each sub-query
        
        Returns True if query was successfully decomposed into multiple parts
        """
        return decomposed.is_compound and len(decomposed.sub_queries) > 1
