import faiss
import numpy as np
import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple

logger = logging.getLogger(__name__)


class VectorDB:
    """FAISS vector index per chat.

    Uses exact search (IndexFlatL2) by default. A compressed IVF+PQ index is
    available with use_compression=True, but it needs 256+ training vectors
    before it can search.
    """

    def __init__(self, dimension: int = 128, use_compression: bool = True):
        self.dimension = dimension
        self.use_compression = use_compression
        self.indexes: Dict[str, faiss.Index] = {}
        self.metadata: Dict[str, Dict] = {}

        self.n_subquantizers = 8
        self.n_bits = 8
        self.n_clusters = 50

        logger.info(
            f"[VECTOR_DB] Initialized (dimension={dimension}, "
            f"compression={use_compression})"
        )

    def _get_index_path(
        self, company_id: str, chat_id: str
    ) -> Tuple[str, str]:
        """Get paths for FAISS index and metadata"""
        from chatsorter.config import BASE_DIR

        vectors_dir = os.path.join(BASE_DIR, "vectors", company_id)
        Path(vectors_dir).mkdir(parents=True, exist_ok=True)

        index_file = os.path.join(vectors_dir, f"{chat_id}.faiss")
        meta_file = os.path.join(vectors_dir, f"{chat_id}_meta.json")

        return index_file, meta_file

    def _create_index(self, use_gpu: bool = False) -> faiss.Index:
        """Create FAISS index with or without compression"""
        if self.use_compression:
            logger.info("[VECTOR_DB] Creating PQ compressed index")

            quantizer = faiss.IndexFlatL2(self.dimension)

            index = faiss.IndexIVFPQ(
                quantizer,
                self.dimension,
                self.n_clusters,
                self.n_subquantizers,
                self.n_bits,
            )

            logger.info(
                f"[VECTOR_DB] PQ Index: {self.n_clusters} clusters, "
                f"{self.n_subquantizers}×{self.n_bits} bits = "
                f"{self.n_subquantizers} bytes per vector"
            )

        else:
            logger.info("[VECTOR_DB] Creating flat index (no compression)")
            index = faiss.IndexFlatL2(self.dimension)

        if use_gpu and faiss.get_num_gpus() > 0:
            logger.info("[VECTOR_DB] Moving index to GPU")
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)

        return index

    def _load_or_create_index(
        self, company_id: str, chat_id: str
    ) -> faiss.Index:
        """Load existing index or create new one"""
        cache_key = f"{company_id}:{chat_id}"

        if cache_key in self.indexes:
            logger.debug(f"[VECTOR_DB] Using cached index for {cache_key}")
            return self.indexes[cache_key]

        index_file, meta_file = self._get_index_path(company_id, chat_id)

        if os.path.exists(index_file):
            logger.info(f"[VECTOR_DB] Loading index from {index_file}")
            index = faiss.read_index(index_file)

            if os.path.exists(meta_file):
                with open(meta_file, "r") as f:
                    self.metadata[cache_key] = json.load(f)

            self.indexes[cache_key] = index

            logger.info(
                f"[VECTOR_DB] Loaded index with {index.ntotal} vectors"
            )
            return index

        logger.info(f"[VECTOR_DB] Creating new index for {cache_key}")
        index = self._create_index()
        self.indexes[cache_key] = index
        self.metadata[cache_key] = {
            "company_id": company_id,
            "chat_id": chat_id,
            "total_vectors": 0,
            "dimension": self.dimension,
            "compression": self.use_compression,
            "vectors": [],
        }

        return index

    def add_memory(
        self,
        chat_id: str,
        content: str,
        embedding: List[float],
        metadata: Dict[str, Any],
        company_id: str = "default",
    ) -> bool:
        """Add one vector to the chat's FAISS index.

        Args:
            chat_id: Chat identifier
            content: Summary text (metadata only, not stored in FAISS)
            embedding: Vector; its length must match the index dimension
                (768 for nomic-embed-text)
            metadata: Extra info such as summary_id and importance
            company_id: Company identifier
        """
        try:
            cache_key = f"{company_id}:{chat_id}"
            index = self._load_or_create_index(company_id, chat_id)

            # simple_embedding() can return different dimensions depending on
            # whether Ollama/nomic-embed-text answered (768) or it fell back
            # to the hash-based vector (config.EMBEDDING_DIMENSION, e.g. 128).
            # FAISS indexes are fixed-dimension once created, so a mismatch
            # here means the embedding source changed since this chat's
            # index was first created, not something to silently crash on.
            if len(embedding) != self.dimension:
                logger.warning(
                    "[VECTOR_DB] Skipping memory: embedding dim "
                    f"{len(embedding)} "
                    f"!= index dim {self.dimension} for {cache_key}. This "
                    "usually "
                    "means the embedding source (real model vs. hash "
                    "fallback) "
                    f"changed after this chat's index was created."
                )
                return False

            vector = np.array([embedding], dtype=np.float32)

            if self.use_compression and not index.is_trained:
                if cache_key not in self.metadata:
                    self.metadata[cache_key] = {
                        "company_id": company_id,
                        "chat_id": chat_id,
                        "total_vectors": 0,
                        "dimension": self.dimension,
                        "compression": self.use_compression,
                        "vectors": [],
                        "training_vectors": [],
                    }

                if "training_vectors" not in self.metadata[cache_key]:
                    self.metadata[cache_key]["training_vectors"] = []

                self.metadata[cache_key]["training_vectors"].append(embedding)

                if len(self.metadata[cache_key]["training_vectors"]) >= 256:
                    logger.info(
                        "[VECTOR_DB] Training PQ index with 256+ vectors"
                    )
                    training_data = np.array(
                        self.metadata[cache_key]["training_vectors"],
                        dtype=np.float32,
                    )
                    index.train(training_data)

                    index.add(training_data)

                    for i, vec in enumerate(
                        self.metadata[cache_key]["training_vectors"]
                    ):
                        self.metadata[cache_key]["vectors"].append(
                            {
                                "position": i,
                                "summary_id": metadata.get(
                                    "summary_id", f"temp_{i}"
                                ),
                                "content_preview": content[:100],
                            }
                        )

                    self.metadata[cache_key]["total_vectors"] = len(
                        training_data
                    )
                    del self.metadata[cache_key]["training_vectors"]

                    logger.info(
                        "[VECTOR_DB] Index trained and populated with "
                        f"{len(training_data)} vectors"
                    )

                    self._save_index(company_id, chat_id)
                    logger.info("[VECTOR_DB] Index saved to disk")
                else:
                    training = self.metadata[cache_key]["training_vectors"]
                    logger.info(
                        f"[VECTOR_DB] Collecting training data "
                        f"({len(training)}/256)"
                    )
                    return True

            elif not self.use_compression or index.is_trained:
                position = index.ntotal
                index.add(vector)

                if cache_key not in self.metadata:
                    self.metadata[cache_key] = {
                        "company_id": company_id,
                        "chat_id": chat_id,
                        "vectors": [],
                    }

                self.metadata[cache_key]["vectors"].append(
                    {
                        "position": position,
                        "summary_id": metadata.get("summary_id"),
                        "content_preview": content[:100],
                        "importance": metadata.get("importance", 5.0),
                        "timestamp": metadata.get("timestamp"),
                    }
                )

                self.metadata[cache_key]["total_vectors"] = index.ntotal

                logger.info(
                    f"[VECTOR_DB] Added vector at position {position} "
                    f"(total: {index.ntotal})"
                )

            # Save to disk periodically (every 10 vectors)
            if index.ntotal % 10 == 0:
                self._save_index(company_id, chat_id)

            return True

        except Exception as e:
            logger.error(
                f"[VECTOR_DB] Error adding memory: {e}", exc_info=True
            )
            return False

    def search(
        self,
        chat_id: str,
        query_embedding: List[float],
        k: int = 5,
        company_id: str = "default",
    ) -> List[Dict[str, Any]]:
        """Search for similar vectors using FAISS

        Returns:
            List of {position, distance, summary_id, content_preview}
        """
        try:
            cache_key = f"{company_id}:{chat_id}"
            index = self._load_or_create_index(company_id, chat_id)

            if index.ntotal == 0:
                logger.warning(
                    f"[VECTOR_DB] No vectors in index for {cache_key}"
                )
                return []

            # If PQ index not trained yet, can't search
            if self.use_compression and not index.is_trained:
                logger.warning(
                    "[VECTOR_DB] Index not trained yet (need 256 vectors)"
                )
                return []

            query = np.array([query_embedding], dtype=np.float32)

            k = min(k, index.ntotal)

            if self.use_compression:
                index.nprobe = 10

            distances, indices = index.search(query, k)

            # Build a position -> metadata dict once, so each result lookup is
            # O(1).
            results = []
            meta = self.metadata.get(cache_key, {})
            vectors_meta = meta.get("vectors", [])
            meta_by_position = {v["position"]: v for v in vectors_meta}

            for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
                if idx < 0:  # FAISS returns -1 for empty slots
                    continue

                vector_info = meta_by_position.get(int(idx))

                results.append(
                    {
                        "position": int(idx),
                        "distance": float(distance),
                        "similarity": 1.0 / (1.0 + float(distance)),
                        "summary_id": (
                            vector_info["summary_id"] if vector_info else None
                        ),
                        "content_preview": (
                            vector_info["content_preview"]
                            if vector_info
                            else None
                        ),
                        "importance": (
                            vector_info.get("importance", 5.0)
                            if vector_info
                            else 5.0
                        ),
                    }
                )

            logger.info(
                f"[VECTOR_DB] Found {len(results)} results for {cache_key}"
            )

            return results

        except Exception as e:
            logger.error(f"[VECTOR_DB] Search error: {e}", exc_info=True)
            return []

    def _save_index(self, company_id: str, chat_id: str) -> bool:
        """Save index and metadata to disk"""
        try:
            cache_key = f"{company_id}:{chat_id}"

            if cache_key not in self.indexes:
                return False

            index = self.indexes[cache_key]
            index_file, meta_file = self._get_index_path(company_id, chat_id)

            faiss.write_index(index, index_file)

            if cache_key in self.metadata:
                with open(meta_file, "w") as f:
                    json.dump(self.metadata[cache_key], f, indent=2)

            size_mb = os.path.getsize(index_file) / (1024 * 1024)
            logger.info(
                f"[VECTOR_DB] Saved index: {index_file} ({size_mb:.2f} MB)"
            )

            return True

        except Exception as e:
            logger.error(f"[VECTOR_DB] Error saving index: {e}", exc_info=True)
            return False

    def get_stats(self, company_id: str, chat_id: str) -> Dict[str, Any]:
        """Get statistics about the index"""
        try:
            index = self._load_or_create_index(company_id, chat_id)
            index_file, _ = self._get_index_path(company_id, chat_id)

            stats = {
                "total_vectors": index.ntotal,
                "dimension": self.dimension,
                "compression": self.use_compression,
                "trained": index.is_trained if self.use_compression else True,
                "index_type": type(index).__name__,
            }

            if os.path.exists(index_file):
                size_bytes = os.path.getsize(index_file)
                stats["file_size_mb"] = size_bytes / (1024 * 1024)
                stats["bytes_per_vector"] = size_bytes / max(index.ntotal, 1)

            return stats

        except Exception as e:
            logger.error(f"[VECTOR_DB] Error getting stats: {e}")
            return {}


vector_db = None

try:
    from chatsorter.config import VECTOR_DB_ENABLED

    if VECTOR_DB_ENABLED:
        # use_compression=False: the compressed (PQ) index needs 256+ training
        # vectors before it can search, so exact search (IndexFlatL2) is used.
        # dimension=768 must match what nomic-embed-text returns; if the
        # embedding model changes, change this too.
        vector_db = VectorDB(dimension=768, use_compression=False)
        logger.info(
            "[VECTOR_DB] FAISS initialized (flat index, 768-dim, no PQ)"
        )
except Exception as e:
    logger.warning(f"[VECTOR_DB] Not initialized: {e}")


__all__ = ["VectorDB", "vector_db"]
