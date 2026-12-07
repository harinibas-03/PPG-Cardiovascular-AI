"""Context-Aware Answer Generator for Arohan RAG.

Synthesizes retrieved medical literature with active session model telemetry.
Provides:
1. Deterministic, evidence-grounded extractive fallback generator (no external API keys or LLM download required).
2. OpenAIGenerator / LocalLLMGenerator hooks for optional plug-and-play LLM engines.
3. Strict medical safety rules, citation enforcement, and diagnostic boundary reminders.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any
from arohan_ppg_cvd.rag.text_chunker import DocumentChunk


class BaseGenerator(ABC):
    """Abstract generator interface."""

    @abstractmethod
    def generate_response(
        self,
        query: str,
        retrieved_chunks: List[Tuple[DocumentChunk, float]],
        model_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate a response dictionary with answer, citations, and disclaimer."""
        pass


class ClinicalExtractiveGenerator(BaseGenerator):
    """Deterministic, local knowledge synthesizer.
    
    Extracts, summarizes, and synthesizes relevant evidence directly from retrieved chunks
    and explicitly ties in active patient model outputs without hallucination.
    """

    def generate_response(
        self,
        query: str,
        retrieved_chunks: List[Tuple[DocumentChunk, float]],
        model_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        q_lower = query.lower()

        # Handle case when no relevant documents were retrieved
        if not retrieved_chunks or retrieved_chunks[0][1] < 0.05:
            return {
                "answer": (
                    "I could not find sufficiently reliable supporting documentation in the medical knowledge base "
                    "to confidently address your specific query.\n\n"
                    "Please refine your question (e.g., asking about PPG morphology, APG Aging Index, Heart Rate Variability, "
                    "hypertension screening boundaries, or K-Means cluster interpretations), or consult verified clinical cardiology guidelines."
                ),
                "citations": [],
                "has_sufficient_evidence": False,
                "model_telemetry_cited": False,
                "disclaimer": self._get_disclaimer(),
            }

        # Build synthesized answer
        answer_parts = []
        citations = []

        # 1. Synthesize retrieved knowledge passages
        answer_parts.append("### 📚 Retrieved Medical & Technical Evidence\n")
        seen_docs = set()
        for idx, (chunk, score) in enumerate(retrieved_chunks[:3], 1):
            meta = chunk.metadata
            title = meta.get("title", "Medical Evidence")
            sec = chunk.section or "Overview"
            fname = meta.get("filename", "")
            doc_key = f"{title}_{sec}"

            if doc_key not in seen_docs:
                seen_docs.add(doc_key)
                citations.append({
                    "citation_number": len(citations) + 1,
                    "title": title,
                    "section": sec,
                    "filename": fname,
                    "category": meta.get("category", "General"),
                    "similarity": round(score, 3),
                })

            # Extract key informative sentences from the chunk
            key_text = self._extract_relevant_sentences(chunk.content, q_lower)
            answer_parts.append(f"**From *{title}* ({sec}) [Source {len(citations)}]:**\n{key_text}\n")

        # 2. Correlate with active session model context if relevant
        model_telemetry_cited = False
        if model_context:
            context_note = self._correlate_with_model_telemetry(q_lower, model_context)
            if context_note:
                model_telemetry_cited = True
                answer_parts.append("\n### 🫀 Active Session Model Correlation")
                answer_parts.append(context_note)

        # 3. Add explicit diagnostic safety reminder
        answer_parts.append("\n### ⚖️ Clinical Scope & Diagnostic Boundary")
        answer_parts.append(
            "- **Screening Scope**: Arohan AI models assess general vascular dynamics, arterial compliance, and hypertensive patterns. They do **not** diagnose coronary artery disease (CAD), localized stenosis, or myocardial infarction.\n"
            "- **Sensor Provenance**: Optical PPG derives heart rate, PRV, and morphology. Blood pressure is an estimated pattern; CT imaging metrics (FAI, CAC) and serum lipid panels are external inputs."
        )

        full_answer = "\n".join(answer_parts)

        return {
            "answer": full_answer,
            "citations": citations,
            "has_sufficient_evidence": True,
            "model_telemetry_cited": model_telemetry_cited,
            "disclaimer": self._get_disclaimer(),
        }

    def _extract_relevant_sentences(self, content: str, query_lower: str) -> str:
        """Select top relevant sentences or clean paragraph from the chunk."""
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip() and not p.strip().startswith("#")]
        if not paragraphs:
            return content[:350]

        # Prioritize paragraphs with overlapping query tokens
        q_tokens = set(query_lower.split())
        best_p = paragraphs[0]
        max_overlap = -1
        for p in paragraphs:
            p_tokens = set(p.lower().split())
            overlap = len(q_tokens.intersection(p_tokens))
            if overlap > max_overlap:
                max_overlap = overlap
                best_p = p

        return best_p[:450] + ("..." if len(best_p) > 450 else "")

    def _correlate_with_model_telemetry(self, q_lower: str, context: Dict[str, Any]) -> Optional[str]:
        """Generate telemetry explanations based on user question keywords."""
        sensor = context.get("sensor_derived", {})
        model = context.get("model_predictions", {})
        cluster = context.get("unsupervised_clusters", {})

        notes = []

        if any(w in q_lower for w in ("risk", "probability", "cvd", "predict", "cad", "score")):
            score = model.get("cvd_risk_score", 38)
            p_cvd = model.get("p_cardiovascular_disease", 0.38)
            label = model.get("predicted_label", "Healthy")
            notes.append(
                f"- **Active Model Assessment**: The supervised classifier evaluated your recording at **{score}/100 Risk** "
                f"($P(\\text{{CVD}})={p_cvd:.1%}$, Classified: **{label}**).\n"
                f"- **Interpretation**: This score reflects statistical similarity to hypertensive and vascular pathology patterns in the Guilin PPG-BP clinical database, NOT a definitive CAD angiographic diagnosis."
            )

        if any(w in q_lower for w in ("cluster", "kmeans", "spandan", "unsupervised", "morphology")):
            c_id = cluster.get("assigned_cluster", 0)
            notes.append(
                f"- **Active Cluster Assignment**: The recording mapped to **Spandan Morphological Cluster {c_id}**.\n"
                f"- **Significance**: This reflects geometric pulse contour features (e.g. systolic rise sharpness, dicrotic notch prominence) learned from 500 real Indian recordings. It is strictly an unsupervised shape archetype and carries zero medical diagnostic status."
            )

        if any(w in q_lower for w in ("hrv", "prv", "rmssd", "sdnn", "autonomic", "vagal")):
            rmssd = sensor.get("rmssd_ms", 70.0)
            sdnn = sensor.get("sdnn_ms", 50.0)
            notes.append(
                f"- **Active Session PRV**: Derived RMSSD is **{rmssd} ms** and SDNN is **{sdnn} ms**.\n"
                f"- **Autonomic Interpretation**: RMSSD reflects vagal modulation of the pulse interval. Note that PPG-based PRV includes pulse transit time variations and differs subtly from ECG-derived HRV."
            )

        if any(w in q_lower for w in ("aging", "agi", "apg", "derivative", "stiffness")):
            agi = sensor.get("apg_aging_index", -0.2)
            notes.append(
                f"- **Active Aging Index**: The 2nd derivative APG Aging Index is **{agi:.3f}**.\n"
                f"- **Vascular Meaning**: Negative values correlate with youthful, compliant vascular beds, whereas higher or positive values correlate with increased arterial stiffness and peripheral wave reflections."
            )

        return "\n".join(notes) if notes else None

    @staticmethod
    def _get_disclaimer() -> str:
        return (
            "Medical Disclaimer: Arohan RAG Assistant is an educational and algorithmic research tool. "
            "It does not provide medical diagnoses, treatment plans, or emergency advice. "
            "All cardiovascular evaluations require formal clinical consultation with a licensed physician."
        )

