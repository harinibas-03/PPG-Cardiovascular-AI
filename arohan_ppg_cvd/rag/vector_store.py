"""Vector Database Store for Arohan RAG.

Provides in-memory and disk-persisted vector storage with exact cosine similarity search.
Uses numpy dot-products over L2-normalized embeddings for fast, deterministic indexing
with zero external server requirements.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from arohan_ppg_cvd.rag.text_chunker import DocumentChunk


class VectorStore:
    """In-memory and file-backed vector database for document chunks."""

    def __init__(self, persist_dir: Optional[str] = None):
        self.persist_dir = persist_dir
        self.chunks: List[DocumentChunk] = []
        self.embeddings: Optional[np.ndarray] = None  # Shape (N, D)
        self.chunk_ids: List[str] = []

    def add_chunks(self, chunks: List[DocumentChunk], embeddings: np.ndarray) -> None:
        """Add chunks and corresponding normalized embedding vectors."""
        if len(chunks) != len(embeddings):
            raise ValueError(f"Mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings.")

        if len(chunks) == 0:
            return

        # Ensure L2 normalization
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        normed_embs = (embeddings / norms).astype(np.float32)

        if self.embeddings is None or len(self.chunks) == 0:
            self.embeddings = normed_embs
        else:
            self.embeddings = np.vstack([self.embeddings, normed_embs])

        for c in chunks:
            self.chunks.append(c)
            self.chunk_ids.append(c.chunk_id)

    def similarity_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 4,
        score_threshold: float = 0.05,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Perform exact cosine similarity search against stored embeddings."""
        if self.embeddings is None or len(self.chunks) == 0:
            return []

        # Normalize query vector
        q_norm = np.linalg.norm(query_embedding)
        if q_norm == 0:
            return []
        q_normed = (query_embedding / q_norm).astype(np.float32)

        # Cosine similarity is dot product of normalized vectors
        scores = np.dot(self.embeddings, q_normed)

        # Sort descending
        top_indices = np.argsort(scores)[::-1]

        results: List[Tuple[DocumentChunk, float]] = []
        for idx in top_indices:
            score = float(scores[idx])
            if score < score_threshold:
                continue
            results.append((self.chunks[idx], score))
            if len(results) >= top_k:
                break

        return results

    def save(self, filepath: Optional[str] = None) -> str:
        """Persist vector index and metadata to disk."""
        target_path = filepath or (os.path.join(self.persist_dir, "vector_store.json") if self.persist_dir else "vector_store.json")
        os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)

        data = {
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "content": c.content,
                    "metadata": c.metadata,
                    "section": c.section,
                    "token_count": c.token_count,
                }
                for c in self.chunks
            ],
            "embeddings": self.embeddings.tolist() if self.embeddings is not None else [],
        }

        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        return target_path

    @classmethod
    def load(cls, filepath: str) -> "VectorStore":
        """Load a persisted vector store from disk."""
        if not os.path.isfile(filepath):
            raise FileNotFoundError(f"Vector store file not found: {filepath}")

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        store = cls()
        chunks = [
            DocumentChunk(
                chunk_id=c["chunk_id"],
                doc_id=c["doc_id"],
                content=c["content"],
                metadata=c["metadata"],
                section=c.get("section", ""),
                token_count=c.get("token_count", 0),
            )
            for c in data.get("chunks", [])
        ]
        raw_embs = data.get("embeddings", [])
        embs = np.array(raw_embs, dtype=np.float32) if raw_embs else np.empty((0, 0), dtype=np.float32)

        if chunks and len(embs) == len(chunks):
            store.add_chunks(chunks, embs)

        return store

    def __len__(self) -> int:
        return len(self.chunks)

