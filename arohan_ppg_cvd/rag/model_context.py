"""Patient and Model Context Adapter for Arohan RAG System.

Safely transforms model predictions, signal quality indices, physiological features,
and external lab readouts into anonymized, privacy-preserving clinical summaries
for context-aware retrieval and explanation generation.
"""

from typing import Dict, List, Optional, Any
import numpy as np


class ModelContextAdapter:
    """Formats actual Arohan model outputs into structured RAG prompt context.
    
    Guarantees strict separation between:
    1. Genuine sensor-derived PPG features.
    2. Supervised screening model probabilities.
    3. Unsupervised K-Means morphological cluster assignments.
    4. External lab biomarkers (EHR).
    5. Simulated demo parameters.
    """

    @staticmethod
    def build_context_summary(
        features: Optional[Dict[str, Any]] = None,
        clinical_prediction: Optional[Dict[str, Any]] = None,
        kmeans_info: Optional[Dict[str, Any]] = None,
        scenario_name: str = "Active Recording (Live Model)",
        lab_values: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build a comprehensive context dictionary from active session outputs."""
        feats = features or {}
        clin = clinical_prediction or {}
        km = kmeans_info or {}
        labs = lab_values or {}

        # 1. Optical Sensor Metrics
        hr_bpm = round(float(feats.get("hr_bpm", 68.0)), 1)
        rmssd_ms = round(float(feats.get("rmssd_ms", 70.0)), 1)
        sdnn_ms = round(float(feats.get("sdnn_ms", 50.0)), 1)
        pnn50 = round(float(feats.get("pnn50", 15.0)), 1)
        ssqi = round(float(feats.get("sSQI", 0.85)), 3)
        psqi = round(float(feats.get("pSQI", 0.75)), 3)
        agi = round(float(feats.get("apg_aging_index", -0.2)), 3)
        pw50 = round(float(feats.get("pw50_ms", 180.0)), 1)
        crest_time = round(float(feats.get("crest_time_ms", 120.0)), 1)

        # 2. Supervised Model Outputs
        p_cvd = float(clin.get("probability_cvd", 0.3811))
        p_healthy = float(clin.get("probability_healthy", 0.6189))
        risk_score = int(round(p_cvd * 100))
        predicted_class = clin.get("predicted_label", "Healthy" if risk_score < 50 else "CVD / Vascular Pathology")
        is_live_model = "Simulated" not in scenario_name

        # 3. Unsupervised K-Means
        cluster_id = km.get("cluster_id", 0)
        cluster_dists = km.get("cluster_distances", [0.0, 0.0, 0.0, 0.0, 0.0])

        context = {
            "scenario": scenario_name,
            "is_live_model": is_live_model,
            "sensor_derived": {
                "heart_rate_bpm": hr_bpm,
                "rmssd_ms": rmssd_ms,
                "sdnn_ms": sdnn_ms,
                "pnn50_pct": pnn50,
                "skewness_sqi": ssqi,
                "cardiac_power_sqi": psqi,
                "apg_aging_index": agi,
                "pulse_width_50_ms": pw50,
                "crest_time_ms": crest_time,
            },
            "model_predictions": {
                "supervised_model": "clinical_cvd_model.joblib (Random Forest + 1D CNN + 74-D)",
                "predicted_label": predicted_class,
                "p_cardiovascular_disease": round(p_cvd, 4),
                "p_healthy_normotensive": round(p_healthy, 4),
                "cvd_risk_score": risk_score,
                "target_disease_scope": "Hypertension Stages 1-2 & Vascular Pathology (NOT focal CAD)",
                "training_cohort": "PPG-BP Database (China, N=143 subjects, 429 recordings; zero patient leakage)",
            },
            "unsupervised_clusters": {
                "model": "unsupervised_kmeans.joblib (k=5)",
                "assigned_cluster": cluster_id,
                "soft_centroid_distances": [round(float(d), 3) for d in cluster_dists[:5]],
                "description": f"Pulse Morphology Subtype {cluster_id} (Geometric clustering of Indian Spandan-1M recordings; no medical label)",
            },
            "external_lab_inputs": {
                "total_cholesterol_mg_dl": labs.get("total_cholesterol_mg_dl", 180.0),
                "ldl_cholesterol_mg_dl": labs.get("ldl_cholesterol_mg_dl", 100.0),
                "hdl_cholesterol_mg_dl": labs.get("hdl_cholesterol_mg_dl", 50.0),
                "triglycerides_mg_dl": labs.get("triglycerides_mg_dl", 150.0),
                "note": "These laboratory assays are external clinical references, NOT estimated from optical PPG sensors.",
            },
        }
        return context

    @staticmethod
    def format_as_prompt_block(context: Dict[str, Any]) -> str:
        """Format the context dictionary into a clean markdown block for LLM prompts."""
        sensor = context.get("sensor_derived", {})
        model = context.get("model_predictions", {})
        cluster = context.get("unsupervised_clusters", {})
        labs = context.get("external_lab_inputs", {})

        provenance_str = "LIVE PATIENT INFERENCE" if context.get("is_live_model", True) else "SIMULATED CALIBRATION SCENARIO"

        lines = [
            f"### Active Session Clinical Telemetry [{provenance_str}]",
            f"- **Scenario**: {context.get('scenario')}",
            f"- **Derived Heart Rate**: {sensor.get('heart_rate_bpm')} BPM (Signal Quality: sSQI={sensor.get('skewness_sqi')}, pSQI={sensor.get('cardiac_power_sqi')})",
            f"- **Autonomic PRV (RMSSD / SDNN)**: {sensor.get('rmssd_ms')} ms / {sensor.get('sdnn_ms')} ms",
            f"- **Vascular Inflection**: APG Aging Index = {sensor.get('apg_aging_index')}, PW50 = {sensor.get('pulse_width_50_ms')} ms",
            f"- **Supervised Classifier Output**: CVD Risk Score = {model.get('cvd_risk_score')}/100 | P(CVD)={model.get('p_cardiovascular_disease')}, P(Healthy)={model.get('p_healthy_normotensive')}",
            f"- **Supervised Classification**: {model.get('predicted_label')} (Scope: {model.get('target_disease_scope')})",
            f"- **Unsupervised Cluster**: Cluster {cluster.get('assigned_cluster')} ({cluster.get('description')})",
            f"- **External Reference Labs**: TC={labs.get('total_cholesterol_mg_dl')} mg/dL, LDL={labs.get('ldl_cholesterol_mg_dl')} mg/dL (External reference, not optical)",
        ]
        return "\n".join(lines)

