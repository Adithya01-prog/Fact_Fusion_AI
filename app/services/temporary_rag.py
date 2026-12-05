"""Temporary RAG processing for live evidence.

Step 5 of 8: Chunks accessible live evidence text, generates local multilingual-e5 embeddings,
creates an ephemeral in-memory FAISS index, and retrieves top relevant passages with full attribution.
Temporary indexes and vectors are cleaned up after request lifecycle.
"""

import re
from typing import List, Optional
import faiss
import numpy as np

from app.schemas.evidence_schemas import EvidenceDocument, RAGChunk
from app.services.embedding_service import embedding_service


def split_text_into_chunks(
    text: str,
    target_chunk_size: int = 350,
    overlap_chars: int = 50,
) -> List[str]:
    """Split text into coherent semantic passages respecting sentence boundaries.

    Args:
        text: Normalized article or evidence text.
        target_chunk_size: Target character count per chunk.
        overlap_chars: Number of overlapping characters between adjacent chunks.

    Returns:
        List of chunk text strings.
    """
    if not text or not text.strip():
        return []

    # Clean and split into sentences
    cleaned = text.strip()
    sentences = re.split(r"(?<=[.!?।])\s+", cleaned)
    if not sentences:
        sentences = [cleaned]

    chunks: List[str] = []
    current_chunk: List[str] = []
    current_length = 0

    for sentence in sentences:
        s = sentence.strip()
        if not s:
            continue

        if current_length + len(s) > target_chunk_size and current_chunk:
            chunk_str = " ".join(current_chunk).strip()
            if len(chunk_str) >= 40:
                chunks.append(chunk_str)

            # Preserve small overlap from the end of current chunk
            overlap_words = []
            ov_len = 0
            for word in reversed(current_chunk[-1].split()):
                overlap_words.insert(0, word)
                ov_len += len(word) + 1
                if ov_len >= overlap_chars:
                    break

            current_chunk = [" ".join(overlap_words), s] if overlap_words else [s]
            current_length = sum(len(x) for x in current_chunk)
        else:
            current_chunk.append(s)
            current_length += len(s) + 1

    if current_chunk:
        chunk_str = " ".join(current_chunk).strip()
        if len(chunk_str) >= 40:
            chunks.append(chunk_str)

    # Fallback if no chunks were formed
    if not chunks and len(cleaned) >= 20:
        chunks = [cleaned[:target_chunk_size]]

    return chunks


class TemporaryRAGProcessor:
    """Manages ephemeral in-memory FAISS index creation and semantic passage retrieval for live evidence."""

    @classmethod
    def index_and_retrieve(
        cls,
        documents: List[EvidenceDocument],
        query: str,
        claim_id: str,
        top_k: int = 4,
        similarity_threshold: float = 0.50,
    ) -> List[RAGChunk]:
        """Divide documents into chunks, index in temporary FAISS, and retrieve top relevant chunks.

        Args:
            documents: List of retrieved evidence documents.
            query: Claim text or verification objective to query against.
            claim_id: ID of the claim being verified.
            top_k: Maximum number of relevant passages to return.
            similarity_threshold: Minimum cosine similarity score required.

        Returns:
            List of RAGChunk models with source attribution and similarity scores.
        """
        if not documents or not query or not query.strip():
            return []

        # 1. Chunk documents while tracking document attribution
        chunk_entries = []
        chunk_texts: List[str] = []

        for doc in documents:
            text_to_chunk = doc.extracted_text
            if not text_to_chunk or len(text_to_chunk.strip()) < 40:
                continue

            doc_chunks = split_text_into_chunks(text_to_chunk)
            for idx, c_text in enumerate(doc_chunks):
                chunk_id = f"{doc.evidence_id}_chk_{idx + 1}"
                chunk_entries.append({
                    "chunk_id": chunk_id,
                    "evidence_id": doc.evidence_id,
                    "claim_id": claim_id,
                    "chunk_index": idx,
                    "text": c_text,
                    "source_url": doc.original_url,
                    "publisher": doc.publisher,
                    "publication_date": doc.publication_date,
                    "evidence_source_type": doc.evidence_source_type,
                })
                chunk_texts.append(c_text)

        if not chunk_texts:
            return []

        # 2. Generate local embeddings with mandatory E5 prefixes
        passage_vectors = embedding_service.embed_passages(chunk_texts)  # (N, 384), float32, L2-normalized
        query_vector = embedding_service.embed_queries([query])          # (1, 384), float32, L2-normalized

        # 3. Build ephemeral in-memory FAISS index (IndexFlatIP for exact cosine similarity of unit vectors)
        dim = passage_vectors.shape[1]
        temp_index = faiss.IndexFlatIP(dim)
        temp_index.add(passage_vectors)

        # 4. Search top-k
        effective_k = min(top_k, len(chunk_texts))
        scores, indices = temp_index.search(query_vector, effective_k)

        # 5. Collect relevant chunks matching threshold
        retrieved_chunks: List[RAGChunk] = []
        for rank in range(effective_k):
            idx = int(indices[0][rank])
            score = float(scores[0][rank])
            if idx < 0 or idx >= len(chunk_entries):
                continue
            if score < similarity_threshold:
                continue

            entry = chunk_entries[idx]
            retrieved_chunks.append(
                RAGChunk(
                    chunk_id=entry["chunk_id"],
                    evidence_id=entry["evidence_id"],
                    claim_id=entry["claim_id"],
                    chunk_index=entry["chunk_index"],
                    text=entry["text"],
                    similarity_score=round(score, 4),
                    source_url=entry["source_url"],
                    publisher=entry["publisher"],
                    publication_date=entry["publication_date"],
                    evidence_source_type=entry["evidence_source_type"],
                    metadata={"rank": rank + 1, "query_used": query},
                )
            )

        # 6. Ephemeral index lifecycle cleanup (explicitly reset index)
        temp_index.reset()
        del temp_index

        return retrieved_chunks

