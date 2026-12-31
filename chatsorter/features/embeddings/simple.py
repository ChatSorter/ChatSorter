import math
import time
import hashlib
import logging
from typing import List

logger = logging.getLogger(__name__)

try:
    from chatsorter.config import EMBEDDING_DIMENSION
except ImportError:
    EMBEDDING_DIMENSION = 128

OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
OLLAMA_EMBED_MODEL = "nomic-embed-text"

# nomic-embed-text outputs 768 dims. We track the real dim once we've seen it
# so the fallback vector stays consistent if config still says 128.
_detected_dim: int = 0
_last_dim_warn: float = 0.0
_dim_warn_suppressed: int = 0

EMBED_STATS = {"fallbacks": 0}
EMBED_ATTEMPTS = 3


def simple_embedding(text: str, use_cache: bool = True) -> List[float]:
    """Generate a semantic embedding for text using Ollama nomic-embed-text.
    Falls back to a deterministic hash-based vector if Ollama is unavailable.
    """
    return simple_embedding_checked(text)[0]


def simple_embedding_checked(text: str):
    """Same as simple_embedding() but also says whether the vector is REAL."""
    if not text or not text.strip():
        return _zero_vector(), False

    import requests

    global _detected_dim
    # Three attempts with a short pause: a single timeout while Ollama is busy
    # with an extraction job is common and usually clears within a moment.
    for attempt in range(1, EMBED_ATTEMPTS + 1):
        try:
            resp = requests.post(
                OLLAMA_EMBED_URL,
                json={
                    "model": OLLAMA_EMBED_MODEL,
                    "prompt": text.strip(),
                    "options": {"num_gpu": 99},
                },
                timeout=30,
            )
            if resp.status_code == 200:
                embedding = resp.json().get("embedding", [])
                if embedding:
                    _detected_dim = len(embedding)
                    return embedding, True
            else:
                logger.warning(
                    "[EMBED] Ollama embedding attempt "
                    f"{attempt}/{EMBED_ATTEMPTS} "
                    f"returned HTTP {resp.status_code}"
                )
        except Exception as e:
            logger.warning(
                f"[EMBED] Ollama embedding attempt {attempt}/{EMBED_ATTEMPTS} "
                f"failed: {e}"
            )
        if attempt < EMBED_ATTEMPTS:
            time.sleep(attempt)

    EMBED_STATS["fallbacks"] += 1
    logger.error(
        f"[EMBED] Ollama embedding UNAVAILABLE after {EMBED_ATTEMPTS} "
        "attempts "
        f"(total fallbacks so far: {EMBED_STATS['fallbacks']}). Returning a "
        "hash vector "
        "that is NOT a real embedding; callers must treat the result as "
        "failed."
    )
    return _hash_fallback(text), False


def _zero_vector() -> List[float]:
    dim = _detected_dim or EMBEDDING_DIMENSION
    return [0.0] * dim


def _hash_fallback(text: str) -> List[float]:
    """Deterministic hash-based embedding. Not semantically meaningful but
    consistent — identical text always produces the same vector.
    Used only when Ollama is down.
    """
    text = text.lower().strip()
    embedding = []
    for i in range(EMBEDDING_DIMENSION):
        hash_input = f"{text}_{i}".encode("utf-8")
        hash_value = int(hashlib.md5(hash_input).hexdigest(), 16)
        normalized = (hash_value % 10000) / 5000.0 - 1.0
        embedding.append(normalized)
    magnitude = math.sqrt(sum(x * x for x in embedding))
    if magnitude > 0:
        embedding = [x / magnitude for x in embedding]
    return embedding


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """Cosine similarity between two vectors."""
    if not vec1 or not vec2:
        return 0.0

    if len(vec1) != len(vec2):
        # A single search compares the query against dozens of memories, so an
        # unthrottled warning prints dozens of identical lines per request.
        # Log at most once a minute and say how many were suppressed.
        global _last_dim_warn, _dim_warn_suppressed
        now = time.time()
        if now - _last_dim_warn >= 60:
            extra = (
                f" (+{_dim_warn_suppressed} similar suppressed)"
                if _dim_warn_suppressed
                else ""
            )
            logger.warning(
                f"[EMBED] cosine_similarity: dimension mismatch "
                f"({len(vec1)} vs {len(vec2)}) — returning 0.0{extra}. "
                "Usually means Ollama embedding timed out for the query or a "
                "memory."
            )
            _last_dim_warn = now
            _dim_warn_suppressed = 0
        else:
            _dim_warn_suppressed += 1
        return 0.0

    dot = sum(a * b for a, b in zip(vec1, vec2))
    mag1 = math.sqrt(sum(x * x for x in vec1))
    mag2 = math.sqrt(sum(x * x for x in vec2))

    if mag1 == 0 or mag2 == 0:
        return 0.0

    return max(-1.0, min(1.0, dot / (mag1 * mag2)))


def batch_embeddings(texts: List[str]) -> List[List[float]]:
    """Generate embeddings for a list of texts."""
    return [simple_embedding(t) for t in texts]


def euclidean_distance(vec1: List[float], vec2: List[float]) -> float:
    if not vec1 or not vec2:
        return float("inf")
    max_len = max(len(vec1), len(vec2))
    vec1 = vec1 + [0.0] * (max_len - len(vec1))
    vec2 = vec2 + [0.0] * (max_len - len(vec2))
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(vec1, vec2)))


def dot_product(vec1: List[float], vec2: List[float]) -> float:
    if not vec1 or not vec2:
        return 0.0
    min_len = min(len(vec1), len(vec2))
    return sum(a * b for a, b in zip(vec1[:min_len], vec2[:min_len]))
