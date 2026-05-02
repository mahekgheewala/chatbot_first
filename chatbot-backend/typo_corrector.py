"""
Typo Corrector Module
Handles spelling errors in user queries using similarity matching.

Purpose:
    Users might make typos (e.g., "loceted" instead of "located")
    This module corrects common spelling errors before query processing.

Features:
    - Fuzzy string matching for typo detection
    - Context-aware correction based on known company terms
    - Preserves query intent while fixing spelling
"""

import logging
from typing import Tuple
from difflib import SequenceMatcher
import re
from universal_term_extractor import get_universal_extractor

logger = logging.getLogger(__name__)


class TypoCorrector:
    """
    Correct spelling errors in queries using fuzzy matching.
    """
    
    # Known CSU-related terms and common variations
    KNOWN_TERMS = {
        # Location terms
        "canada": ["canada", "cananda", "candad", "canad"],
        "located": ["located", "loceted", "lokated", "location", "locatin"],
        "office": ["office", "offce", "offise", "ofice"],
        "toronto": ["toronto", "toranto", "toroto", "torono"],
        "calgary": ["calgary", "cagary", "callgary"],
        "vancouver": ["vancouver", "vancover", "vancuver"],
        
        # Contact terms
        "phone": ["phone", "phon", "fone", "phn", "mobile"],
        "email": ["email", "emial", "emai", "mail"],
        "address": ["address", "addres", "adress", "adrress"],
        "contact": ["contact", "contct", "conatact", "contat"],
        
        # Company terms
        "csu": ["csu", "cus", "su"],
        "cybersecurity": ["cybersecurity", "cybersecuirty", "cybsecurity", "cybersec"],
        "umbrella": ["umbrella", "umbrrella", "umbrela"],
        
        # Service terms
        "services": ["services", "servises", "survices", "cervices"],
        "solutions": ["solutions", "solutuons", "sollutions"],
        "security": ["security", "secuirty", "secrurity", "securty"],
        "products": ["products", "prodects", "prodcuts", "proucts", "product"],
        "pricing": ["pricing", "pricng", "prcing", "pricin", "price", "prices"],
        
        # CSU specific terms
        "soc": ["soc", "sock"],
        "central": ["central", "cetnral", "centrl"],
        "cxo": ["cxo", "cxo risk", "cxorisk"],
        "risk": ["risk", "rsk", "risc"],
        "assessment": ["assessment", "assesment", "asessment"],
        
        # Common words
        "what": ["what", "wht", "waht"],
        "where": ["where", "were", "wher"],
        "how": ["how", "hwo"],
        "information": ["information", "infomation", "informatoin"],
        
        # Abbreviations/Mobile typing
        "your": ["your", "ur", "ure"],
        "yourself": ["yourself", "urseld", "urself"],
        "are": ["are", "r"],
        "you": ["you", "u"],
    }
    
    @staticmethod
    def similarity_ratio(a: str, b: str) -> float:
        """Calculate similarity between two strings (0-1)."""
        return SequenceMatcher(None, a.lower(), b.lower()).ratio()
    
    @staticmethod
    def correct_typo(word: str, threshold: float = 0.80) -> str:
        """
        Correct a single word using fuzzy matching UNIVERSALLY.
        
        UNIVERSAL APPROACH:
        - Gets all terms dynamically from knowledge base (products, services)
        - Uses fuzzy matching to find closest match in KB
        - Works for ANY product/service with ANY typo - no hardcoding needed
        
        Args:
            word: Word that might have typo
            threshold: Minimum similarity ratio for correction (0.80 = ~80% match)
        
        Returns:
            Corrected word or original if no match found
        """
        word_lower = word.lower()
        
        # Preserve acronyms (all uppercase words like CSU, AI, etc)
        if word.isupper() and len(word) > 1:
            return word
        
        # Check if word is already in hardcoded known terms (fast path)
        for correct_term, variations in TypoCorrector.KNOWN_TERMS.items():
            if word_lower in variations:
                return correct_term if word.islower() else correct_term.title()
        
        # UNIVERSAL MATCHING: Try matching against knowledge base terms
        try:
            extractor = get_universal_extractor()
            all_kb_terms = list(extractor.get_all_products().keys()) + list(extractor.get_all_services().keys())
            
            best_match = None
            best_ratio = threshold
            
            for kb_term in all_kb_terms:
                ratio = TypoCorrector.similarity_ratio(word_lower, kb_term)
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_match = kb_term
            
            if best_match:
                logger.info(f"[UNIVERSAL-TYPO-FIX] '{word}' → '{best_match}' (similarity: {best_ratio:.2f})")
                return best_match if word.islower() else best_match.title()
        except Exception as e:
            logger.warning(f"[WARNING] Universal term extraction failed: {str(e)}")
        
        # Fallback: Use hardcoded KNOWN_TERMS for fuzzy matching
        best_match = None
        best_ratio = threshold
        
        for correct_term, variations in TypoCorrector.KNOWN_TERMS.items():
            for variation in variations:
                ratio = TypoCorrector.similarity_ratio(word_lower, variation)
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_match = correct_term
        
        if best_match:
            logger.info(f"[TYPO-CORRECTED] '{word}' → '{best_match}' (similarity: {best_ratio:.2f})")
            return best_match if word.islower() else best_match.title()
        
        return word
    
    @staticmethod
    def correct_query(query: str, threshold: float = 0.80) -> Tuple[str, bool]:
        """
        Correct typos in entire query.
        
        Args:
            query: User's query that might contain typos
            threshold: Minimum similarity ratio for correction
        
        Returns:
            Tuple of (corrected_query, was_corrected)
        
        Example:
            Input: "What is loceted in canada?"
            Output: ("What is location in canada?", True)
        """
        original_query = query
        words = re.findall(r'\b\w+\b|\W+', query)
        corrected_words = []
        
        for word in words:
            # Only process actual words, not whitespace/punctuation
            if re.match(r'\w+', word):
                corrected_word = TypoCorrector.correct_typo(word, threshold)
                corrected_words.append(corrected_word)
            else:
                corrected_words.append(word)
        
        corrected_query = ''.join(corrected_words)
        was_corrected = corrected_query != original_query
        
        if was_corrected:
            logger.info(f"[TYPO-CORRECTION] '{original_query}' → '{corrected_query}'")
        
        return corrected_query, was_corrected
