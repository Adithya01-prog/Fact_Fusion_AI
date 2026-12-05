"""Local embedding service using intfloat/multilingual-e5-small.

Phases 6 & 7: Generates normalized semantic dense embeddings with strict E5 prefixes:
- 'query: ' for queries and claim statements.
- 'passage: ' for document passages and evidence chunks.
"""

from typing import List, Optional
import numpy as np

from app.config import settings

# Approved initial multilingual embedding model
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_DIM = 384


class EmbeddingService:
    """Manages local SentenceTransformer embedding model lifecycle with E5 prefix enforcement."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or settings.embedding_model_name or DEFAULT_EMBEDDING_MODEL
        self._model = None
        self._mock_mode = False

    def enable_mock_mode(self) -> None:
        """Enable fast deterministic mock embeddings for offline zero-cost testing."""
        self._mock_mode = True

    def disable_mock_mode(self) -> None:
        """Disable mock mode to use genuine local model inference."""
        self._mock_mode = False

    @property
    def model(self):
        """Lazy load SentenceTransformer model on first usage."""
        if self._mock_mode:
            return None
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_queries(self, queries: List[str]) -> np.ndarray:
        """Embed search queries or claims using the mandatory 'query: ' prefix.

        Args:
            queries: List of query strings.

        Returns:
            2D numpy array of shape (len(queries), 384) with L2-normalized float32 vectors.
        """
        if not queries:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

        prefixed = [f"query: {q.strip()}" for q in queries]
        return self._encode(prefixed)

    def embed_passages(self, passages: List[str]) -> np.ndarray:
        """Embed evidence document chunks using the mandatory 'passage: ' prefix.

        Args:
            passages: List of passage strings.

        Returns:
            2D numpy array of shape (len(passages), 384) with L2-normalized float32 vectors.
        """
        if not passages:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

        prefixed = [f"passage: {p.strip()}" for p in passages]
        return self._encode(prefixed)

    def _encode(self, texts: List[str]) -> np.ndarray:
        """Internal encoding handler supporting both mock mode and genuine inference."""
        if self._mock_mode:
            return self._generate_mock_embeddings(texts)

        # Genuine local SentenceTransformer execution
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def _generate_mock_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate deterministic semantic unit vectors based on MD5 token hashes for offline testing."""
        import hashlib
        import re
        vectors = []
        for text in texts:
            vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
            # Strip E5 prefix for token matching ('query: ' or 'passage: ')
            clean_text = text
            if clean_text.startswith("query: "):
                clean_text = clean_text[7:]
            elif clean_text.startswith("passage: "):
                clean_text = clean_text[9:]

            words = re.findall(r"\w+", clean_text.lower())
            if not words:
                words = [clean_text.lower().strip() or "empty"]

            for word in words:
                # Deterministic MD5 hash bucket independent of PYTHONHASHSEED
                h = int(hashlib.md5(word.encode("utf-8")).hexdigest()[:8], 16)
                idx = h % EMBEDDING_DIM
                vec[idx] += 1.0

            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            else:
                vec[0] = 1.0
            vectors.append(vec)
        return np.array(vectors, dtype=np.float32)


# Global singleton instance
embedding_service = EmbeddingService()

