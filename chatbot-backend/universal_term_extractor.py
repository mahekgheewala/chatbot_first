"""
Universal Term Extractor
Dynamically extracts all products, services, and key terms from the knowledge base.

Purpose:
    Instead of hardcoding products/services, this module:
    1. Loads all terms from csu_website_data.py
    2. Builds a dynamic database of products/services
    3. Enables universal typo correction and expansion for ANY term
    4. Scales automatically as knowledge base grows

Features:
    - Dynamic extraction from knowledge base
    - Semantic categorization (Product, Service, Feature, Location, etc.)
    - Fuzzy matching for universal typo handling
    - No hardcoding needed - works with any product/service
"""

import logging
from typing import Dict, List, Set, Tuple
from difflib import SequenceMatcher
import json

logger = logging.getLogger(__name__)


class UniversalTermExtractor:
    """
    Dynamically extract and categorize all terms from knowledge base.
    """
    
    # Term categories for intelligent expansion
    TERM_CATEGORIES = {
        "product": {
            "question_template": "What is {term}?",
            "keywords": ["product", "solution", "tool", "platform"]
        },
        "service": {
            "question_template": "What is the {term} service?",
            "keywords": ["service", "offering", "managed service"]
        },
        "feature": {
            "question_template": "Tell me about {term}",
            "keywords": ["feature", "capability", "functionality"]
        },
        "location": {
            "question_template": "Where is CSU located in {term}?",
            "keywords": ["location", "office", "canada", "india", "toronto", "calgary"]
        }
    }
    
    def __init__(self):
        """Initialize the term extractor with knowledge base data."""
        self.products = {}       # {canonical_name: {category, synonyms, headings}}
        self.services = {}       # {canonical_name: {category, synonyms, headings}}
        self.all_terms = {}      # All extracted terms for fuzzy matching
        self.extract_from_knowledge_base()
    
    def extract_from_knowledge_base(self):
        """
        Dynamically extract all products, services, and key terms from CSU knowledge base.
        """
        try:
            from csu_website_data import WEBSITE_DATA
            
            logger.info("[INIT] Extracting terms from knowledge base...")
            
            # Extract from Services page
            pages = WEBSITE_DATA.get("pages", []) if isinstance(WEBSITE_DATA, dict) else WEBSITE_DATA
            for page in pages:
                if isinstance(page, dict) and page.get("url") == "/services":
                    self._extract_services(page)
                elif isinstance(page, dict) and page.get("url") == "/products":
                    self._extract_products(page)
            
            logger.info(f"[EXTRACTED] {len(self.products)} products, {len(self.services)} services")
            logger.info(f"[TERMS] Total unique terms: {len(self.all_terms)}")
            
        except Exception as e:
            logger.error(f"[ERROR] Failed to extract terms: {str(e)}")
    
    def _extract_services(self, page: dict):
        """Extract service names from services page."""
        try:
            sections = page.get("sections", [])
            
            for section in sections:
                heading = section.get("heading", "").strip()
                
                if heading and heading not in ["Our Core Security Services", "Dynamic Scale-out Ability"]:
                    # Clean up heading to get service name
                    service_name = self._clean_term(heading)
                    
                    # Get description/content
                    content_text = self._extract_section_content(section)
                    
                    if service_name:
                        self.services[service_name] = {
                            "category": "service",
                            "synonyms": [service_name, heading],
                            "description": content_text,
                            "original_heading": heading
                        }
                        
                        # Add to all_terms for fuzzy matching
                        self._add_to_all_terms(service_name, "service")
                        
                        logger.debug(f"[SERVICE] Extracted: {service_name}")
        
        except Exception as e:
            logger.warning(f"[WARNING] Error extracting services: {str(e)}")
    
    def _extract_products(self, page: dict):
        """Extract product names from products page."""
        try:
            sections = page.get("sections", [])
            
            for section in sections:
                heading = section.get("heading", "").strip()
                
                if heading and heading not in ["Our Products", "Additional Product Solutions"]:
                    # Clean up heading to get product name
                    product_name = self._clean_term(heading)
                    
                    # Get description/content
                    content_text = self._extract_section_content(section)
                    
                    if product_name:
                        self.products[product_name] = {
                            "category": "product",
                            "synonyms": [product_name, heading],
                            "description": content_text,
                            "original_heading": heading
                        }
                        
                        # Add to all_terms for fuzzy matching
                        self._add_to_all_terms(product_name, "product")
                        
                        logger.debug(f"[PRODUCT] Extracted: {product_name}")
        
        except Exception as e:
            logger.warning(f"[WARNING] Error extracting products: {str(e)}")
    
    def _extract_section_content(self, section: dict) -> str:
        """Extract text content from a section."""
        try:
            texts = []
            for item in section.get("content", []):
                if item.get("type") == "text":
                    texts.append(item.get("text", ""))
            return " ".join(texts)
        except:
            return ""
    
    def _clean_term(self, term: str) -> str:
        """Clean and normalize a term name."""
        # Remove extra whitespace
        term = term.strip()
        # Convert to lowercase for matching
        return term.lower()
    
    def _add_to_all_terms(self, term: str, category: str):
        """Add term to universal matching dictionary."""
        self.all_terms[term] = {
            "original": term,
            "category": category,
            "canonical": term
        }
    
    def find_matching_term(self, user_input: str, threshold: float = 0.75) -> Tuple[str, str, float]:
        """
        Find matching term in knowledge base using fuzzy matching.
        
        Args:
            user_input: User's input (possibly with typo)
            threshold: Minimum similarity ratio (0.75 = 75% match)
        
        Returns:
            Tuple of (matching_term, category, similarity_score)
        """
        user_input_lower = user_input.strip().lower()
        
        best_match = None
        best_category = None
        best_ratio = threshold
        
        # Search through all extracted terms
        all_searchable_terms = {**self.products, **self.services}
        
        for canonical_term in all_searchable_terms.keys():
            # Direct match
            if user_input_lower == canonical_term:
                entry = all_searchable_terms[canonical_term]
                return canonical_term, entry["category"], 1.0
            
            # Fuzzy match
            ratio = SequenceMatcher(None, user_input_lower, canonical_term).ratio()
            
            if ratio > best_ratio:
                best_ratio = ratio
                best_match = canonical_term
                best_category = all_searchable_terms[canonical_term]["category"]
        
        if best_match:
            logger.info(f"[UNIVERSAL-MATCH] '{user_input}' → '{best_match}' (similarity: {best_ratio:.2f}, category: {best_category})")
            return best_match, best_category, best_ratio
        
        return None, None, 0.0
    
    def generate_expansion(self, term: str, category: str) -> str:
        """
        Generate appropriate question for a recognized term.
        
        Args:
            term: The recognized term
            category: Category of term (product/service/feature/location)
        
        Returns:
            Expanded question
        """
        if category == "product":
            return f"What is {term}?"
        elif category == "service":
            return f"What is the {term} service?"
        elif category == "feature":
            return f"Tell me about {term}"
        elif category == "location":
            return f"Where is CSU located?"
        else:
            return f"Tell me more about {term}?"
    
    def get_all_products(self) -> Dict:
        """Get all extracted products."""
        return self.products
    
    def get_all_services(self) -> Dict:
        """Get all extracted services."""
        return self.services
    
    def get_all_terms_list(self) -> List[str]:
        """Get list of all extracted terms."""
        return list(self.all_terms.keys())


# Global instance
_extractor = None


def get_universal_extractor() -> UniversalTermExtractor:
    """Get or initialize the global UniversalTermExtractor."""
    global _extractor
    if _extractor is None:
        _extractor = UniversalTermExtractor()
    return _extractor


if __name__ == "__main__":
    # Test the extractor
    extractor = get_universal_extractor()
    
    print("\n" + "="*80)
    print("UNIVERSAL TERM EXTRACTOR TEST")
    print("="*80 + "\n")
    
    print("Extracted Products:")
    for product, details in extractor.get_all_products().items():
        print(f"  - {product}")
    
    print("\nExtracted Services:")
    for service, details in extractor.get_all_services().items():
        print(f"  - {service}")
    
    print("\n" + "="*80)
    print("TESTING FUZZY MATCHING FOR TYPOS")
    print("="*80 + "\n")
    
    test_inputs = [
        "prodects",  # typo for products
        "soc",       # abbreviation
        "cyber sec",  # partial
        "automation",  # service
    ]
    
    for test_input in test_inputs:
        match, category, ratio = extractor.find_matching_term(test_input)
        if match:
            expansion = extractor.generate_expansion(match, category)
            print(f"Input: '{test_input}'")
            print(f"  → Match: '{match}' (Category: {category}, Score: {ratio:.2f})")
            print(f"  → Expansion: '{expansion}'")
        else:
            print(f"Input: '{test_input}' - No match found")
        print()
