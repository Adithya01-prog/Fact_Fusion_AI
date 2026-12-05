"""Persistent FAISS vector store for historical RAG.

Step 6 of 8: Manages local on-disk FAISS index, cosine similarity searches,
and strict enforcement of configurable vector storage limits.
"""

import os
from typing import List, Optional, Tuple
import faiss
import numpy as np

from app.config import settings
from app.services.embedding_service import EMBEDDING_DIM


class StorageLimitExceededError(Exception):
    """Raised when adding vectors would exceed max_storage_vectors threshold."""


class FAISSVectorStore:
    """Manages persistent FAISS IndexFlatIP index with L2-normalized cosine similarity."""

    def __init__(self, index_path: Optional[str] = None, dim: int = EMBEDDING_DIM) -> None:
        self.index_path = index_path or settings.faiss_index_path
        self.dim = dim
        self._ensure_index_dir()
        self._index: Optional[faiss.IndexFlatIP] = None
        self._load_or_create_index()

    def _ensure_index_dir(self) -> None:
        """Create directory for the FAISS index file if needed."""
        dir_name = os.path.dirname(self.index_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)

    def _load_or_create_index(self) -> None:
        """Load index from disk if exists, otherwise initialize an empty IndexFlatIP."""
        if os.path.exists(self.index_path):
            try:
                self._index = faiss.read_index(self.index_path)
            except Exception:
                # If corrupted, reinitialize clean index
                self._index = faiss.IndexFlatIP(self.dim)
                self._save_index()
        else:
            self._index = faiss.IndexFlatIP(self.dim)
            self._save_index()

    def _save_index(self) -> None:
        """Persist current FAISS index state to disk."""
        if self._index is not None:
            faiss.write_index(self._index, self.index_path)

    @property
    def total_vectors(self) -> int:
        """Return total number of vectors currently indexed."""
        return self._index.ntotal if self._index is not None else 0

    def add_vectors(self, vectors: np.ndarray) -> List[int]:
        """Add batch of normalized float32 vectors to the index and return their sequential IDs.

        Args:
            vectors: 2D numpy array of shape (N, dim), dtype float32.

        Returns:
            List of assigned integer FAISS IDs.

        Raises:
            StorageLimitExceededError: If adding vectors would exceed max_storage_vectors.
        """
        if len(vectors) == 0:
            return []

        count = len(vectors)
        current_total = self.total_vectors
        max_allowed = settings.max_storage_vectors

        if current_total + count > max_allowed:
            raise StorageLimitExceededError(
                f"Cannot add {count} vectors: total would reach {current_total + count}, "
                f"exceeding configured MAX_STORAGE_VECTORS limit of {max_allowed}."
            )

        start_id = current_total
        self._index.add(vectors.astype(np.float32))
        self._save_index()

        assigned_ids = list(range(start_id, start_id + count))
        return assigned_ids

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
    ) -> Tuple[List[int], List[float]]:
        """Perform semantic similarity search against indexed vectors.

        Args:
            query_vector: 2D numpy array of shape (1, dim), float32, L2-normalized.
            top_k: Number of nearest neighbors to retrieve.

        Returns:
            Tuple of (faiss_ids_list, similarity_scores_list).
        """
        if self.total_vectors == 0:
            return [], []

        effective_k = min(top_k, self.total_vectors)
        scores, indices = self._index.search(query_vector.astype(np.float32), effective_k)

        faiss_ids = [int(idx) for idx in indices[0] if int(idx) >= 0]
        similarity_scores = [round(float(score), 4) for score in scores[0][:len(faiss_ids)]]

        return faiss_ids, similarity_scores

    def clear_all(self) -> None:
        """Reset the vector index to empty and persist to disk."""
        self._index = faiss.IndexFlatIP(self.dim)
        self._save_index()


# Global default FAISS vector store
faiss_store = FAISSVectorStore()

