"""Arohan RAG (Retrieval-Augmented Generation) Subpackage.

Provides clinical knowledge indexing, semantic retrieval, and context-aware
medical explanations grounded in real model telemetry.
"""

from arohan_ppg_cvd.rag.document_loader import Document, DocumentLoader
from arohan_ppg_cvd.rag.text_chunker import DocumentChunk, TextChunker
from arohan_ppg_cvd.rag.embeddings import BaseEmbedder, TFIDFEmbedder, HuggingFaceEmbedder
from arohan_ppg_cvd.rag.vector_store import VectorStore
from arohan_ppg_cvd.rag.retriever import MedicalRetriever
from arohan_ppg_cvd.rag.model_context import ModelContextAdapter
from arohan_ppg_cvd.rag.llm_generator import BaseGenerator, ClinicalExtractiveGenerator
from arohan_ppg_cvd.rag.rag_pipeline import ArohanRAGPipeline

__all__ = [
    "Document",
    "DocumentLoader",
    "DocumentChunk",
    "TextChunker",
    "BaseEmbedder",
    "TFIDFEmbedder",
    "HuggingFaceEmbedder",
    "VectorStore",
    "MedicalRetriever",
    "ModelContextAdapter",
    "BaseGenerator",
    "ClinicalExtractiveGenerator",
    "ArohanRAGPipeline",
]

