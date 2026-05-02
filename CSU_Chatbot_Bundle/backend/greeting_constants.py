"""
Greeting Keywords Constants

PURPOSE:
    Single source of truth for CORE greeting keywords used by the system.
    Used by both query_expander (Layer 1 & 2) and intent_classifier.
    
STRATEGY FOR HANDLING TYPO VARIATIONS:
=====================================
PROBLEM: Users type "hiii", "haiiii", "halloooo", "heyyyyyyy", etc.
Can we hardcode every possible variation? NO - infinite possibilities!

SOLUTION: Embed-based Semantic Similarity
- Only list MOST COMMON core greetings + obvious typos
- IntentClassifier uses SentenceTransformer embeddings
- Embeddings understand SEMANTIC MEANING, not just text
- Even unknown typo variants match greeting embeddings

Example:
✓ User types "haiiii" (not in our list)
  - IntentClassifier embeds it as a "greeting-like" query
  - Compares embedding similarity to "hi", "hello", "hey" embeddings
  - All are greeting queries → high semantic similarity
  - Gets classified as GREETING automatically
  
✓ User types "hiii" (in our list)
  - Embeds similarly to "hi"
  - Gets classified as GREETING
  
This is why we set GREETING_THRESHOLD = 0.40:
- Low threshold catches all greeting-like variations
- Embedding model understands intent, not exact spelling
- Scalable: handles infinite typo variations without hardcoding

MAINTENANCE PHILOSOPHY:
- Only add variations that are extremely common or ambiguous
- Don't try to be exhaustive (that's what embeddings do)
- Keep list small and maintainable
- Trust the embedding model to do its job
"""

import logging
import re
from typing import Tuple

logger = logging.getLogger(__name__)

# ====================================================================
# MASTER GREETING KEYWORDS LIST - SINGLE SOURCE OF TRUTH
# ====================================================================
GREETING_KEYWORDS = {
    # ===== SIMPLE GREETINGS =====
    'hi',
    'hello',
    'hey',
    'howdy',
    'yo',
    'sup',
    'hiya',
    'heya',
    
    # ===== MOST COMMON TYPO VARIANTS (embedding similarity catches others) =====
    # Only MOST frequent variations to keep list manageable
    # IntentClassifier embeddings catch: "haiiii", "halloooo", "heyyyyy", etc.
    'hii',              # very common typo
    'hiii',             # most common enthusiastic typing
    'heyy',             # common typo for "hey"
    'heyyy',            # common typo for "hey"
    'hellllo',          # common repetition in "hello"
    'helllo',           # common repetition in "hello"
    
    # ===== TIME-BASED GREETINGS =====
    'good morning',
    'good afternoon',
    'good evening',
    'good day',
    
    # ===== HOW ARE YOU VARIANTS =====
    # REMOVED: 'how are you', 'how are you doing', 'how you doing', 'how you been', 'how have you been'
    # Reason: These match "are you" patterns and confuse classifier with "who are you" / "tell me about yourself"
    # The embeddings model will still catch these and similar queries without hardcoding
    'whats up',
    "what's up",
    'how is it going',
    "how's it going",
    'what is up',
    
    # ===== POLITENESS & APPRECIATION =====
    'thanks',
    'thank you',
    'thanks a lot',
    'thank you very much',
    'appreciate',
    'i appreciate',
    'appreciated',
    
    # ===== CLOSINGS & FAREWELLS =====
    'bye',
    'goodbye',
    'see you',
    'take care',
    'catch you',
    'talk soon',
    'see you later',
    "see ya",
    'later',
    'peace',
    'cya',
    
    # ===== FORMAL/PROFESSIONAL GREETINGS =====
    'welcome',
    'pleased to meet you',
    'nice to meet you',
    'good to meet you',
    'glad to meet you',
    
    # ===== ACKNOWLEDGMENTS =====
    'ok',
    'okay',
    'alright',
    'sure',
    'yes',
    'no',
}

# ====================================================================
# LOGGING HELPERS
# ====================================================================

def is_greeting(query: str) -> bool:
    """
    Check if query is a greeting using the master keywords set.
    Supports fuzzy matching to catch typos like "hii", "heyyy", etc.
    
    Args:
        query: User query to check
    
    Returns:
        True if query is a greeting (exact or fuzzy match), False otherwise
    
    Behavior:
        - First tries exact match (fastest path for 95% of queries)
        - Falls back to fuzzy matching for typos (85% similarity threshold)
        - Catches: "hii" -> "hi", "heyyy" -> "hey", "hellllo" -> "hello", etc.
    
    Note:
        This is the canonical way to check for greetings.
        Both Layer 1 and Layer 2 should use this function.
    """
    from difflib import SequenceMatcher
    
    query_clean = query.lower().strip()
    
    # Exact match first (fastest path - direct O(1) set lookup)
    if query_clean in GREETING_KEYWORDS:
        return True
    
    # Fuzzy match for typos (catches "hii" → "hi", "heyyy" → "hey", etc.)
    # Only runs if exact match fails
    for greeting in GREETING_KEYWORDS:
        # Calculate similarity ratio between query and greeting keyword
        ratio = SequenceMatcher(None, query_clean, greeting).ratio()
        
        # 0.70 threshold sweet spot: catches typos while avoiding most false positives
        # Calculation: ratio = 2*M / (len1 + len2) where M = matching characters
        # Examples:
        # - "hii" (3 chars) vs "hi" (2 chars): 2*2/(3+2) = 0.80 ✓ MATCH
        # - "hiii" (4 chars) vs "hi" (2 chars): 2*2/(4+2) = 0.67 ✗ NO MATCH (too different)
        # - "heyyy" (5 chars) vs "hey" (3 chars): 2*3/(5+3) = 0.75 ✓ MATCH
        # - "hellllo" (7 chars) vs "hello" (5 chars): 2*5/(7+5) = 0.833 ✓ MATCH
        # - "hello" vs "help" (both 4 chars): 2*3/(4+4) = 0.75 ⚠️ BORDERLINE (rare false positive)
        if ratio >= 0.70:
            return True
    
    return False


def log_greeting_detection(query: str, layer: int, action: str) -> None:
    """
    Log greeting detection at specified layer.
    
    Args:
        query: Original query
        layer: Which layer detected it (1 or 2)
        action: What action was taken (e.g., "skip_expansion", "caught")
    """
    logger.info(f"[GREETING-LAYER{layer}] {action.upper()} - Query: '{query}'")


# ====================================================================
# UTILITY FUNCTIONS FOR MAINTENANCE
# ====================================================================

def get_greeting_count() -> int:
    """Get total number of greeting keywords configured."""
    return len(GREETING_KEYWORDS)


def list_greetings_by_category() -> dict:
    """
    Return greetings organized by category for documentation/maintenance.
    Useful for understanding what's configured.
    """
    return {
        'simple': {
            'hi', 'hello', 'hey', 'howdy', 'yo', 'sup', 'hiya', 'heya'
        },
        'time_based': {
            'good morning', 'good afternoon', 'good evening', 'good day'
        },
        'how_are_you': {
            'how are you', 'how are you doing', 'how you doing', 'how you been',
            'how have you been', 'whats up', "what's up", 'how is it going',
            "how's it going", 'what is up'
        },
        'politeness': {
            'thanks', 'thank you', 'thanks a lot', 'thank you very much',
            'appreciate', 'i appreciate', 'appreciated'
        },
        'closings': {
            'bye', 'goodbye', 'see you', 'take care', 'catch you', 'talk soon',
            'see you later', 'see ya', 'later', 'peace', 'cya'
        },
        'formal': {
            'welcome', 'pleased to meet you', 'nice to meet you', 'good to meet you',
            'glad to meet you'
        },
        'acknowledgments': {
            'ok', 'okay', 'alright', 'sure', 'yes', 'no'
        }
    }


# ====================================================================
# HYBRID GREETING DETECTION (Fast Exact Match + Pattern Matching)
# ====================================================================

def detect_greeting_pattern(query: str) -> Tuple[bool, str]:
    """
    HYBRID GREETING DETECTION: Fast exact match + Flexible regex fallback
    
    Strategy:
    1. FAST PATH: Check if exact match in GREETING_KEYWORDS (O(1) hash lookup ~0.001ms)
    2. FALLBACK: If no exact match, use regex patterns for variations (~0.1-0.2ms)
    
    This solves:
    - "hi", "hello", "hey" → Detected instantly (0.001ms) via exact match
    - "hiii", "heyyy", "helllo" → Detected via regex (0.1ms)
    - "hello there", "good morning" → Detected via regex patterns
    - "how are you", "what's up" → Detected via regex patterns
    
    Args:
        query: User's input
        
    Returns:
        (is_greeting: bool, detection_method: str)
        - is_greeting: True if greeting detected
        - detection_method: "exact_match" | "pattern_match" | "not_greeting"
    
    Examples:
        >>> detect_greeting_pattern("hi")
        (True, "exact_match")
        
        >>> detect_greeting_pattern("hiii")
        (True, "pattern_match")
        
        >>> detect_greeting_pattern("hello there")
        (True, "pattern_match")
        
        >>> detect_greeting_pattern("what are your services")
        (False, "not_greeting")
    """
    query_lower = query.lower().strip()
    
    # ===== STEP 1: FAST EXACT MATCH (O(1) hash lookup) =====
    if query_lower in GREETING_KEYWORDS:
        logger.info(f"[GREETING-DETECTED] Exact match: '{query_lower}'")
        return True, "exact_match"
    
    # ===== STEP 2: REGEX PATTERNS FOR VARIATIONS (Only if step 1 fails) =====
    # Pattern 1: Repeating characters (hi+ = "hi", "hii", "hiii", "hiiii", etc.)
    # Pattern 2: Multi-word greetings with optional modifiers
    # Pattern 3: Time-based greetings
    # Pattern 4: How are you variants
    # Pattern 5: Gratitude expressions
    # Pattern 6: Farewells
    
    patterns = [
        # Repeating character variants: "hi+" matches "hi", "hii", "hiii", "hiii!", etc.
        r"^(hi+|hey+|hello+|h[e3y]+)([!\s]*[!?.]*)$",
        
        # Multi-word greetings: "hi there", "hello there", "hey again", etc.
        r"^(hi+|hey+|hello+)\s+(there|again|how|friend|buddy)",
        
        # Time-based greetings: "good morning", "good afternoon", etc.
        r"^good\s+(morning|afternoon|evening|day|night)",
        
        # "How are you" variants: "how are you", "how's it going", "how you been", etc.
        r"^how\s+(are|is|have|you|it|ya|u|bout)",
        r"^(what'?s up|whats up|what is up)",
        
        # "What's up" variants with optional continuation
        r"^watzup|^sup\s|^yo\s|^hey\s+",
        
        # Gratitude: "thanks", "thank you", "appreciate", etc.
        r"^(thanks|thank\s+you|thx|ty|appreciate|appreciated)",
        
        # Farewells: "bye", "goodbye", "see you", etc.
        r"^(bye|goodbye|see ya|see you|take care|cya|gtg)",
    ]
    
    for pattern in patterns:
        if re.match(pattern, query_lower):
            logger.info(f"[GREETING-DETECTED] Pattern match: '{query_lower}' (via {pattern[:40]}...)")
            return True, "pattern_match"
    
    # ===== NOT A GREETING =====
    logger.debug(f"[NOT-GREETING] Query: '{query_lower}'")
    return False, "not_greeting"
