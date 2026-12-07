"""Arohan Unified RAG Pipeline.

Orchestrates document loading, text chunking, embedding generation, vector indexing,
semantic similarity search, model context adaptation, and context-aware answer generation.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

from arohan_ppg_cvd.rag.document_loader import Document, DocumentLoader
from arohan_ppg_cvd.rag.text_chunker import DocumentChunk, TextChunker
from arohan_ppg_cvd.rag.embeddings import BaseEmbedder, TFIDFEmbedder
from arohan_ppg_cvd.rag.vector_store import VectorStore
from arohan_ppg_cvd.rag.retriever import MedicalRetriever
from arohan_ppg_cvd.rag.model_context import ModelContextAdapter
from arohan_ppg_cvd.rag.llm_generator import BaseGenerator, ClinicalExtractiveGenerator


class ArohanRAGPipeline:
    """End-to-end RAG orchestrator for Arohan Cardiovascular AI."""

    def __init__(
        self,
        knowledge_base_dir: Optional[str] = None,
        embedder: Optional[BaseEmbedder] = None,
        generator: Optional[BaseGenerator] = None,
        chunk_size: int = 380,
        chunk_overlap: int = 60,
        persist_dir: Optional[str] = None,
    ):
        self.knowledge_base_dir = knowledge_base_dir or os.path.join(
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
            "knowledge_base"
        )
        self.chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embedder = embedder or TFIDFEmbedder(max_features=512)
        self.vector_store = VectorStore(persist_dir=persist_dir)
        self.retriever: Optional[MedicalRetriever] = None
        self.generator = generator or ClinicalExtractiveGenerator()
        self.is_indexed = False
        self.documents: List[Document] = []
        self.chunks: List[DocumentChunk] = []

    def initialize_and_index(self, force_reload: bool = False) -> int:
        """Scan knowledge base directory, chunk documents, compute embeddings, and build index."""
        if self.is_indexed and not force_reload:
            return len(self.chunks)

        if not os.path.exists(self.knowledge_base_dir):
            raise FileNotFoundError(f"Knowledge base directory '{self.knowledge_base_dir}' does not exist.")

        # 1. Load documents
        self.documents = DocumentLoader.load_directory(self.knowledge_base_dir, recursive=True)
        if not self.documents:
            raise ValueError(f"No valid .md, .txt, or .pdf documents found in '{self.knowledge_base_dir}'.")

        # 2. Chunk documents
        self.chunks = self.chunker.chunk_documents(self.documents)
        if not self.chunks:
            raise ValueError("Chunking resulted in 0 text chunks.")

        # 3. Fit embedder and generate embeddings
        chunk_texts = [c.content for c in self.chunks]
        embeddings = self.embedder.embed_texts(chunk_texts)

        # 4. Populate vector store
        self.vector_store = VectorStore()
        self.vector_store.add_chunks(self.chunks, embeddings)

        # 5. Initialize retriever
        self.retriever = MedicalRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
            default_top_k=4,
            min_similarity_threshold=0.03,
        )

        self.is_indexed = True
        return len(self.chunks)

    def ask(
        self,
        query: str,
        top_k: int = 4,
        category_filter: Optional[str] = None,
        model_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Query the knowledge base and synthesize a context-aware medical explanation."""
        if not self.is_indexed:
            self.initialize_and_index()

        # Retrieve relevant chunks
        results = self.retriever.retrieve(query, top_k=top_k, category_filter=category_filter)
        citations = self.retriever.format_sources(results)

        # Generate answer with model correlation
        gen_output = self.generator.generate_response(
            query=query,
            retrieved_chunks=results,
            model_context=model_context,
        )

        return {
            "query": query,
            "answer": gen_output["answer"],
            "citations": citations,
            "has_sufficient_evidence": gen_output.get("has_sufficient_evidence", True),
            "model_telemetry_cited": gen_output.get("model_telemetry_cited", False),
            "disclaimer": gen_output["disclaimer"],
            "retrieved_count": len(results),
        }

    def get_stats(self) -> Dict[str, Any]:
        """Return diagnostic metrics of the current index."""
        categories = {}
        for c in self.chunks:
            cat = c.metadata.get("category", "General")
            categories[cat] = categories.get(cat, 0) + 1

        return {
            "indexed": self.is_indexed,
            "document_count": len(self.documents),
            "chunk_count": len(self.chunks),
            "categories": categories,
            "embedding_dimension": self.embedder.dimension if self.is_indexed else 0,
            "embedder_type": type(self.embedder).__name__,
            "generator_type": type(self.generator).__name__,
        }

