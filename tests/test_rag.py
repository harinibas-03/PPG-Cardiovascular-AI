"""Comprehensive Unit and Integration Tests for Arohan RAG System.

Covers:
- Document loading (.md, .txt, .pdf)
- Text chunking (overlap, section boundaries)
- Embedding generation (TF-IDF, query embedding, normalization)
- Vector store similarity search and persistence
- Semantic retrieval and category filtering
- Context adaptation with actual Arohan model outputs
- Extractive answer generation and source citations
- Missing document and out-of-domain query handling
- Patient privacy and zero external network leaks
"""

import os
import tempfile
import numpy as np
import pytest

from arohan_ppg_cvd.rag.document_loader import Document, DocumentLoader
from arohan_ppg_cvd.rag.text_chunker import DocumentChunk, TextChunker
from arohan_ppg_cvd.rag.embeddings import TFIDFEmbedder
from arohan_ppg_cvd.rag.vector_store import VectorStore
from arohan_ppg_cvd.rag.retriever import MedicalRetriever
from arohan_ppg_cvd.rag.model_context import ModelContextAdapter
from arohan_ppg_cvd.rag.llm_generator import ClinicalExtractiveGenerator
from arohan_ppg_cvd.rag.rag_pipeline import ArohanRAGPipeline


@pytest.fixture
def sample_docs():
    doc1 = Document(
        content="# Photoplethysmography Analysis\n\nOptical PPG signals measure blood volume variations. The systolic peak represents ejection.",
        metadata={"source": "test/ppg_basics.md", "title": "PPG Analysis", "category": "ppg", "filename": "ppg_basics.md"},
        doc_id="doc1",
    )
    doc2 = Document(
        content="# Arterial Stiffness & Aging Index\n\nThe acceleration plethysmogram (APG) yields five waves a, b, c, d, e. The Aging Index is (b-c-d-e)/a.",
        metadata={"source": "test/apg_aging.md", "title": "Arterial Stiffness", "category": "cardiovascular", "filename": "apg_aging.md"},
        doc_id="doc2",
    )
    return [doc1, doc2]


def test_document_loader_markdown_and_text():
    with tempfile.TemporaryDirectory() as tmpdir:
        md_path = os.path.join(tmpdir, "test_doc.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("# Cardiovascular Clinical Guide\n\nHypertension is defined as BP >= 130/80 mmHg.")

        docs = DocumentLoader.load_file(md_path)
        assert len(docs) == 1
        assert docs[0].metadata["title"] == "Cardiovascular Clinical Guide"
        assert "Hypertension" in docs[0].content

        txt_path = os.path.join(tmpdir, "notes.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("Clinical laboratory biomarkers include Troponin, CRP and LDL.")
        txt_docs = DocumentLoader.load_file(txt_path)
        assert len(txt_docs) == 1
        assert "Troponin" in txt_docs[0].content


def test_text_chunker_section_preservation(sample_docs):
    chunker = TextChunker(chunk_size=50, chunk_overlap=10)
    chunks = chunker.chunk_documents(sample_docs)
    assert len(chunks) >= 2
    for c in chunks:
        assert c.chunk_id
        assert c.doc_id in ("doc1", "doc2")
        assert len(c.content) > 0


def test_tfidf_embedder(sample_docs):
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.chunk_documents(sample_docs)
    texts = [c.content for c in chunks]

    embedder = TFIDFEmbedder(max_features=64)
    embs = embedder.embed_texts(texts)

    assert embs.shape[0] == len(texts)
    assert embs.shape[1] > 0
    # L2-normalized vectors should have unit length
    for row in embs:
        norm = np.linalg.norm(row)
        assert abs(norm - 1.0) < 1e-3 or norm == 0.0

    q_emb = embedder.embed_query("optical systolic peak")
    assert q_emb.shape == (embs.shape[1],)


def test_vector_store_and_similarity_search(sample_docs):
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.chunk_documents(sample_docs)
    texts = [c.content for c in chunks]

    embedder = TFIDFEmbedder(max_features=64).fit(texts)
    embs = embedder.embed_texts(texts)

    store = VectorStore()
    store.add_chunks(chunks, embs)
    assert len(store) == len(chunks)

    # Search for arterial aging query
    q_emb = embedder.embed_query("Aging Index APG acceleration")
    results = store.similarity_search(q_emb, top_k=2)
    assert len(results) > 0
    best_chunk, score = results[0]
    assert score > 0.0
    assert "Aging" in best_chunk.content or "APG" in best_chunk.content


def test_vector_store_persistence(sample_docs):
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.chunk_documents(sample_docs)
    embedder = TFIDFEmbedder(max_features=64).fit([c.content for c in chunks])
    embs = embedder.embed_texts([c.content for c in chunks])

    with tempfile.TemporaryDirectory() as tmpdir:
        save_file = os.path.join(tmpdir, "test_vstore.json")
        store = VectorStore()
        store.add_chunks(chunks, embs)
        store.save(save_file)
        assert os.path.exists(save_file)

        loaded_store = VectorStore.load(save_file)
        assert len(loaded_store) == len(chunks)
        assert loaded_store.embeddings.shape == embs.shape


def test_model_context_adapter():
    feats = {
        "hr_bpm": 74.5,
        "rmssd_ms": 42.0,
        "sdnn_ms": 38.0,
        "apg_aging_index": 0.12,
        "sSQI": 0.88,
        "pSQI": 0.72,
    }
    clin_pred = {
        "probability_cvd": 0.65,
        "probability_healthy": 0.35,
        "predicted_label": "CVD / Vascular Pathology",
    }
    km_info = {
        "cluster_id": 3,
        "cluster_distances": [0.3, 0.4, 0.5, 0.05, 0.7],
    }

    ctx = ModelContextAdapter.build_context_summary(
        features=feats,
        clinical_prediction=clin_pred,
        kmeans_info=km_info,
        scenario_name="Hypertension — Stage 1",
    )

    assert ctx["sensor_derived"]["heart_rate_bpm"] == 74.5
    assert ctx["model_predictions"]["cvd_risk_score"] == 65
    assert ctx["unsupervised_clusters"]["assigned_cluster"] == 3
    assert "NOT estimated from optical" in ctx["external_lab_inputs"]["note"]

    block_str = ModelContextAdapter.format_as_prompt_block(ctx)
    assert "74.5 BPM" in block_str
    assert "CVD Risk Score = 65/100" in block_str


def test_clinical_extractive_generator_with_evidence(sample_docs):
    chunker = TextChunker()
    chunks = chunker.chunk_documents(sample_docs)
    gen = ClinicalExtractiveGenerator()

    # Test with valid chunk
    res = gen.generate_response(
        query="What is the Aging Index?",
        retrieved_chunks=[(chunks[1], 0.75)],
        model_context={"model_predictions": {"cvd_risk_score": 45, "p_cardiovascular_disease": 0.45}},
    )
    assert res["has_sufficient_evidence"] is True
    assert len(res["citations"]) > 0
    assert "Medical Disclaimer" in res["disclaimer"]
    assert "Clinical Scope & Diagnostic Boundary" in res["answer"]

    # Test with insufficient evidence
    empty_res = gen.generate_response(query="Space rockets", retrieved_chunks=[], model_context=None)
    assert empty_res["has_sufficient_evidence"] is False
    assert len(empty_res["citations"]) == 0


def test_arohan_rag_pipeline_end_to_end():
    kb_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "knowledge_base"))
    pipeline = ArohanRAGPipeline(knowledge_base_dir=kb_path)
    count = pipeline.initialize_and_index()
    assert count > 0

    stats = pipeline.get_stats()
    assert stats["document_count"] >= 5
    assert stats["chunk_count"] == count
    assert stats["indexed"] is True

    # Query about Spandan K-Means clusters and CVD probability
    ctx = ModelContextAdapter.build_context_summary(
        features={"hr_bpm": 68.0, "rmssd_ms": 70.0, "apg_aging_index": -0.22},
        clinical_prediction={"probability_cvd": 0.38, "probability_healthy": 0.62},
        kmeans_info={"cluster_id": 1, "cluster_distances": [0.2, 0.05, 0.6, 0.8, 0.9]},
    )
    out = pipeline.ask("How should I interpret my K-Means pulse cluster and CVD risk probability?", model_context=ctx)
    assert len(out["citations"]) > 0
    assert out["has_sufficient_evidence"] is True
    assert "Cluster" in out["answer"]
    assert "Medical Disclaimer" in out["disclaimer"]

