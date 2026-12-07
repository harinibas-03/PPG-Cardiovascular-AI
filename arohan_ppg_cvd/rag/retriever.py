"""Retriever with Hybrid Reranking and Medical Metadata Filtering."""

from typing import Dict, List, Optional, Tuple, Any
from arohan_ppg_cvd.rag.embeddings import BaseEmbedder
from arohan_ppg_cvd.rag.text_chunker import DocumentChunk
from arohan_ppg_cvd.rag.vector_store import VectorStore


class MedicalRetriever:
    """Semantic and metadata-aware knowledge retriever."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: BaseEmbedder,
        default_top_k: int = 4,
        min_similarity_threshold: float = 0.04,
    ):
        self.vector_store = vector_store
        self.embedder = embedder
        self.default_top_k = default_top_k
        self.min_similarity_threshold = min_similarity_threshold

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        category_filter: Optional[str] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Retrieve most relevant chunks for a user medical query."""
        if not query or not query.strip():
            return []

        k = top_k or self.default_top_k
        query_emb = self.embedder.embed_query(query)

        # Retrieve candidates
        raw_results = self.vector_store.similarity_search(
            query_emb,
            top_k=k * 2 if category_filter else k,
            score_threshold=self.min_similarity_threshold,
        )

        # Apply category filter if specified
        filtered_results: List[Tuple[DocumentChunk, float]] = []
        for chunk, score in raw_results:
            if category_filter:
                chunk_cat = chunk.metadata.get("category", "").lower()
                if chunk_cat != category_filter.lower():
                    continue
            filtered_results.append((chunk, score))
            if len(filtered_results) >= k:
                break

        return filtered_results

    def format_sources(self, results: List[Tuple[DocumentChunk, float]]) -> List[Dict[str, Any]]:
        """Format retrieval matches into structured citations."""
        citations = []
        for rank, (chunk, score) in enumerate(results, 1):
            meta = chunk.metadata
            citations.append({
                "rank": rank,
                "title": meta.get("title", "Medical Reference"),
                "category": meta.get("category", "General"),
                "filename": meta.get("filename", ""),
                "section": chunk.section or meta.get("section", ""),
                "chunk_id": chunk.chunk_id,
                "similarity_score": round(score, 3),
                "snippet": chunk.content[:280] + ("..." if len(chunk.content) > 280 else ""),
            })
        return citations

