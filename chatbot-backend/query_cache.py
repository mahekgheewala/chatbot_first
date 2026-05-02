import time
import hashlib
import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

class QueryCache:
    """
    In-memory cache for RAG responses with TTL expiry.
    Decouples query semantic intent from session context for efficiency.
    """
    
    def __init__(self, max_size: int = 500, ttl: int = 3600):
        """
        Initialize the cache.
        
        Args:
            max_size: Maximum number of entries before eviction
            ttl: Time-to-live for cache entries in seconds
        """
        self.store: Dict[str, Dict[str, Any]] = {}
        self.max_size = max_size
        self.ttl = ttl
        
        # Stats tracking
        self.hits = 0
        self.misses = 0
        
        logger.info(f"[INIT] QueryCache initialized (Max size: {max_size}, TTL: {ttl}s)")

    def _get_hash(self, query: str) -> str:
        """Normalize query and return MD5 hash."""
        normalized = query.lower().strip()
        return hashlib.md5(normalized.encode('utf-8')).hexdigest()

    def get(self, query: str) -> Optional[str]:
        """
        Retrieve answer from cache if present and valid.
        """
        key = self._get_hash(query)
        entry = self.store.get(key)
        
        if not entry:
            self.misses += 1
            return None
            
        # Check expiry
        if time.time() - entry['timestamp'] > self.ttl:
            logger.info(f"[CACHE] Expired entry removed for: '{query[:30]}...'")
            del self.store[key]
            self.misses += 1
            return None
            
        self.hits += 1
        logger.info(f"[CACHE HIT] Serving answer for: '{query[:50]}...'")
        return entry['answer']

    def set(self, query: str, answer: str) -> None:
        """
        Store an answer in the cache.
        """
        # Ensure we don't exceed max size (Evict oldest by timestamp)
        if len(self.store) >= self.max_size:
            oldest_key = min(self.store.keys(), key=lambda k: self.store[k]['timestamp'])
            logger.info(f"[CACHE] Evicting oldest entry: '{self.store[oldest_key]['original_query'][:30]}...'")
            del self.store[oldest_key]
            
        key = self._get_hash(query)
        self.store[key] = {
            'answer': answer,
            'timestamp': time.time(),
            'original_query': query
        }
        logger.info(f"[CACHE SET] Cached response for: '{query[:50]}...'")

    def invalidate(self, query: str) -> None:
        """Remove a specific entry from the cache."""
        key = self._get_hash(query)
        if key in self.store:
            del self.store[key]
            logger.info(f"[CACHE INVALIDATE] Removed: '{query[:30]}...'")

    def clear(self) -> None:
        """Wipe the entire cache."""
        self.store.clear()
        self.hits = 0
        self.misses = 0
        logger.warning("[CACHE CLEAR] QueryCache wiped clean")

    @property
    def stats(self) -> Dict[str, Any]:
        """Return cache performance statistics."""
        total = self.hits + self.misses
        hit_rate = (self.hits / total * 100) if total > 0 else 0
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": f"{hit_rate:.1f}%",
            "cached_entries": len(self.store),
            "max_capacity": self.max_size,
            "ttl_seconds": self.ttl
        }
