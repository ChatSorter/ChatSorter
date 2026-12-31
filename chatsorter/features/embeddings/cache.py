import time
import threading
from typing import List, Dict, Optional, Tuple
from collections import OrderedDict
from chatsorter.config import CACHE_MAX_SIZE, EMBEDDING_CACHE_ENABLED


class EmbeddingCache:
    """LRU cache for embeddings with TTL and statistics"""

    def __init__(self, max_size: int = None, ttl: Optional[int] = None):
        self.max_size = max_size or CACHE_MAX_SIZE
        self.ttl = ttl
        self.enabled = EMBEDDING_CACHE_ENABLED
        self._cache: OrderedDict[int, Tuple[List[float], float]] = (
            OrderedDict()
        )
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        # Many request threads share this cache. OrderedDict.move_to_end() on a
        # key another thread just evicted raises KeyError, so every access
        # takes the lock.
        self._lock = threading.Lock()

    def get(self, text: str) -> Optional[List[float]]:
        """Get embedding from cache"""
        if not self.enabled:
            return None

        key = hash(text)

        with self._lock:
            if key not in self._cache:
                self._misses += 1
                return None

            embedding, timestamp = self._cache[key]

            if self.ttl and (time.time() - timestamp) > self.ttl:
                del self._cache[key]
                self._misses += 1
                return None

            self._cache.move_to_end(key)
            self._hits += 1
            return embedding

    def set(self, text: str, embedding: List[float]):
        """Store embedding in cache"""
        if not self.enabled:
            return

        key = hash(text)
        with self._lock:
            self._cache[key] = (embedding, time.time())
            self._cache.move_to_end(key)

            if len(self._cache) > self.max_size:
                self._cache.popitem(last=False)
                self._evictions += 1

    def clear(self):
        """Clear all cached embeddings"""
        self._cache.clear()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def stats(self) -> Dict[str, any]:
        """Get cache statistics"""
        total = self._hits + self._misses
        hit_rate = (self._hits / total * 100) if total > 0 else 0.0

        return {
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "size": len(self._cache),
            "max_size": self.max_size,
            "hit_rate": round(hit_rate, 2),
            "enabled": self.enabled,
        }

    def size(self) -> int:
        """Get current cache size"""
        return len(self._cache)

    def is_full(self) -> bool:
        """Check if cache is at capacity"""
        return len(self._cache) >= self.max_size

    def prune_expired(self) -> int:
        """Remove expired entries"""
        if not self.ttl:
            return 0

        now = time.time()
        expired_keys = [
            key
            for key, (_, ts) in self._cache.items()
            if (now - ts) > self.ttl
        ]

        for key in expired_keys:
            del self._cache[key]

        return len(expired_keys)


embedding_cache = EmbeddingCache()


def get_embedding_checked(text: str) -> Tuple[List[float], bool]:
    """Get an embedding with the global cache AND say whether it is real."""
    cached = embedding_cache.get(text)
    if cached is not None:
        return cached, True

    from .simple import simple_embedding_checked

    embedding, is_real = simple_embedding_checked(text)
    # Only cache real Ollama vectors. Caching the hash fallback would keep
    # serving a wrong-sized, meaningless vector for this text long after
    # Ollama has recovered.
    if is_real:
        embedding_cache.set(text, embedding)

    return embedding, is_real


def get_embedding_cached(text: str) -> List[float]:
    """Get embedding with global cache (vector only, see
    get_embedding_checked)."""
    return get_embedding_checked(text)[0]
