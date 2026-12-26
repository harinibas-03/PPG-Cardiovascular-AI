"""Stage 4 End-to-End Integration & Safety Tests.

Covers:
1. Original clinical PPG model (`models/clinical_cvd_model.joblib`) & `ArohanPredictor` preservation.
2. Backward compatibility of `MultimodalPatientRecord` (`to_dict`, 248-D `get_fused_feature_vector`).
3. Individual modality provenance tracking (measured, experimental, synthetic, external, unavailable).
4. Missing-modality handling without fabricating defaults + dynamic weight renormalization.
5. Low-quality optical SQI gating, vigorous-motion IMU attenuation, and all-failed refusal.
6. Strict exclusion of experimental uncalibrated PTT BP from clinical vitals weighting.
7. Stage3ResearchBridge isolated cohort attachments (Auricle, PTT, LifeSnaps, PPG-DaLiA).
8. RAG integration (`ModelContextAdapter`, `ClinicalExtractiveGenerator`, KB retrieval, citations, fallback).
9. Dashboard rendering integration (`Fusion Layers` and `RAG Assistant` via Streamlit `AppTest`).
"""

import os
import sys
import numpy as np
import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from arohan_ppg_cvd.features.extractor import PPGFeatureExtractor
from arohan_ppg_cvd.inference.predictor import ArohanPredictor
from arohan_ppg_cvd.models import (
    ClinicalLabBiomarkers,
    GatedMultimodalFusionEngine,
    MultimodalPatientRecord,
    Stage3ResearchBridge,
    build_stage4_patient_record,
)
from arohan_ppg_cvd.models.deep_waveform import DeepWaveformEncoder
from arohan_ppg_cvd.rag import ArohanRAGPipeline, ModelContextAdapter


def _sample_ppg(hr_bpm: float = 66.0, fs: float = 30.0, sec: float = 25.0):
    t = np.arange(0, sec, 1.0 / fs)
    f0 = hr_bpm / 60.0
    sig = 0.75 * np.sin(2.0 * np.pi * f0 * t) + 0.25 * np.sin(4.0 * np.pi * f0 * t + 0.4)
    feats = PPGFeatureExtractor(default_fs=fs).extract_from_signal(sig, fs=fs)
    emb = DeepWaveformEncoder(random_state=42).transform([sig])[0]
    return sig, fs, feats, emb


def test_original_clinical_ppg_model_preserved_and_independent():
    model_path = os.path.join(PROJECT_ROOT, "models", "clinical_cvd_model.joblib")
    assert os.path.exists(model_path)

    sig, fs, feats, emb = _sample_ppg()
    predictor = ArohanPredictor(model_path)
    base = predictor.analyze_signal(sig, fs=fs, file_id="stage4_baseline_check")
    base_pred = base["clinical_prediction"]
    assert base_pred["is_available"] is True

    # Build a rich multimodal record with ECG, IMU, Sleep, and Vitals
    rec = build_stage4_patient_record(
        patient_id="stage4_baseline_check",
        ppg_features=feats,
        waveform_embedding_32d=emb,
        baseline_prediction=base_pred,
        sampling_rate_hz=fs,
        ppg_signal=sig,
        ecg_metrics={"heart_rate_bpm": 110.0, "rpeak_count": 30, "rmssd_ms": 15.0, "pat_foot_ms": 200.0},
        sleep_metrics={"sleep_duration_hours": 5.0, "sleep_efficiency_pct": 70.0, "adherence_days": 20, "passes_adherence_gate": True},
        vitals_metrics={"systolic_bp_mmhg": 155.0, "diastolic_bp_mmhg": 95.0, "bp_origin": "measured_cuff"},
    )
    out = GatedMultimodalFusionEngine().assess(rec, original_ppg_prediction=base_pred)

    # Original baseline prediction MUST remain identical and separate
    assert out["original_ppg_baseline"]["probability_cvd"] == base_pred["probability_cvd"]
    assert out["original_ppg_baseline"]["risk_tier"] == base_pred["risk_tier"]
    assert out["multimodal_research_assessment"]["available"] is True
    assert out["multimodal_research_assessment"]["research_probability"] != base_pred["probability_cvd"]


def test_backward_compatibility_and_single_channel_missing_modalities():
    sig, fs, feats, emb = _sample_ppg()
    # Force passable optical SQI for clean baseline test
    feats = dict(feats)
    feats["is_acceptable"] = 1.0
    feats["pSQI"] = 0.85
    feats["kSQI"] = 2.0

    rec = build_stage4_patient_record(
        patient_id="single_ppg_only",
        ppg_features=feats,
        waveform_embedding_32d=emb,
        baseline_prediction={"is_available": True, "probability_cvd": 0.32, "risk_tier": "Low Risk"},
        sampling_rate_hz=fs,
        source_dataset="single_upload.csv",
        value_origin="measured",
        ppg_signal=sig,
    )

    # Legacy vector API (3 demo + 10 labs + struct + 32 emb, and 248-D with 75-D + 128-D text) remains intact
    rec_with_labs = MultimodalPatientRecord(
        patient_id=rec.patient_id,
        age=50.0,
        sex="F",
        bmi=24.0,
        wearable_ppg_features=rec.wearable_ppg_features,
        wearable_waveform_embedding=rec.wearable_waveform_embedding,
        clinical_labs=ClinicalLabBiomarkers(systolic_bp_mmhg=120.0),
    )
    expected_dim = 3 + 10 + len(rec.wearable_ppg_features) + len(rec.wearable_waveform_embedding)
    assert rec_with_labs.get_fused_feature_vector().shape == (expected_dim,)

    avail = rec.get_modality_availability()
    assert avail["ppg"]["available"] is True
    assert avail["ppg"]["value_origin"] == "measured"
    for missing_mod in ("ecg", "imu", "sleep", "vitals"):
        assert avail[missing_mod]["available"] is False
        assert avail[missing_mod]["value_origin"] == "unavailable"

    out = GatedMultimodalFusionEngine().assess(rec)
    assert out["contributing_modalities"] == ["ppg"]
    assert out["effective_weights"]["ppg"] == pytest.approx(1.0)
    assert all(out["effective_weights"][m] == 0.0 for m in ("ecg", "imu", "sleep", "vitals"))
    assert any("not fabricated" in w.lower() for w in out["missing_and_unreliable_warnings"])


def test_low_quality_and_all_failed_gating_refuses_fabrication():
    sig, fs, feats, emb = _sample_ppg()
    bad_feats = dict(feats)
    bad_feats["is_acceptable"] = 0.0
    bad_feats["pSQI"] = 0.05
    bad_feats["kSQI"] = 12.0

    # 1. Optical PPG failed while adherent ECG passes -> PPG zeroed, ECG weighted 100%
    rec_partial = build_stage4_patient_record(
        patient_id="bad_ppg_good_ecg",
        ppg_features=bad_feats,
        waveform_embedding_32d=emb,
        baseline_prediction={"is_available": True, "probability_cvd": 0.70, "risk_tier": "Elevated"},
        sampling_rate_hz=fs,
        ecg_metrics={"heart_rate_bpm": 72.0, "rpeak_count": 25, "rmssd_ms": 45.0, "pat_foot_ms": 270.0, "quality_acceptable": True},
    )
    res_partial = GatedMultimodalFusionEngine().assess(rec_partial)
    assert res_partial["modality_breakdown"]["ppg"]["status"] == "GATED_OUT_LOW_QUALITY"
    assert res_partial["effective_weights"]["ppg"] == 0.0
    assert res_partial["contributing_modalities"] == ["ecg"]
    assert res_partial["effective_weights"]["ecg"] == pytest.approx(1.0)

    # 2. All supplied modalities fail quality/adherence -> refuses to fabricate multimodal score
    rec_none = build_stage4_patient_record(
        patient_id="all_bad",
        ppg_features=bad_feats,
        waveform_embedding_32d=emb,
        baseline_prediction={"is_available": True, "probability_cvd": 0.70, "risk_tier": "Elevated"},
        sampling_rate_hz=fs,
        sleep_metrics={"sleep_duration_hours": 4.0, "passes_adherence_gate": False, "adherence_days": 3},
    )
    res_none = GatedMultimodalFusionEngine().assess(rec_none)
    assert res_none["multimodal_research_assessment"]["available"] is False
    assert res_none["multimodal_research_assessment"]["status"] == "insufficient_valid_modalities"
    assert res_none["multimodal_research_assessment"]["research_probability"] is None


def test_experimental_ptt_bp_excluded_and_motion_attenuates_ppg():
    sig, fs, feats, emb = _sample_ppg()
    feats = dict(feats)
    feats["is_acceptable"] = 1.0
    feats["pSQI"] = 0.85
    feats["kSQI"] = 2.0

    t = np.arange(len(sig)) / fs
    vigorous_acc = np.column_stack([
        0.48 * np.sin(2 * np.pi * 2.1 * t),
        0.38 * np.cos(2 * np.pi * 2.1 * t),
        1.0 + 0.30 * np.sin(2 * np.pi * 2.1 * t),
    ])

    rec = build_stage4_patient_record(
        patient_id="motion_and_ptt_probe",
        ppg_features=feats,
        waveform_embedding_32d=emb,
        baseline_prediction={"is_available": True, "probability_cvd": 0.45, "risk_tier": "Moderate"},
        sampling_rate_hz=fs,
        ppg_signal=sig,
        accel=vigorous_acc,
        fs_imu=fs,
        ecg_metrics={"heart_rate_bpm": 115.0, "rpeak_count": 30, "rmssd_ms": 20.0, "pat_foot_ms": 230.0},
        vitals_metrics={"systolic_bp_mmhg": 165.0, "diastolic_bp_mmhg": 100.0, "bp_origin": "experimental_estimate"},
    )
    res = GatedMultimodalFusionEngine().assess(rec)

    # Experimental cuffless BP MUST be gated out of clinical vitals fusion
    assert res["modality_breakdown"]["vitals"]["status"] == "GATED_OUT_EXPERIMENTAL_ONLY"
    assert res["effective_weights"]["vitals"] == 0.0
    assert res["modality_breakdown"]["vitals"]["value_origin"] == "experimental_estimate"

    # Motion regime captured & PPG attenuated or gated vs clean rest
    assert res["modality_breakdown"]["ppg"]["effective_weight"] < 0.25


def test_rag_multimodal_provenance_citations_and_fallback():
    sig, fs, feats, emb = _sample_ppg()
    feats = dict(feats)
    feats["is_acceptable"] = 1.0
    feats["pSQI"] = 0.85
    feats["kSQI"] = 2.0

    bridge = Stage3ResearchBridge()
    insights = bridge.from_stage3_report({
        "auricle": {"experiments": {"multimodal_physiology_rf": {"subject_level": {"roc_auc": 0.9847}}}},
        "pulse_transit_time": {"bp_experiments": {"sit_only_bp_sys_interp_vascular_rf": {"subject_level": {"mae": 8.967, "r2": -0.1702}}}},
        "lifesnaps": {"missingness_audit": {"zero_sentinel_rates_pct": {"rmssd": 0.4}}},
        "ppg_dalia": {"hr_reliability_loso_rf": {"roc_auc": 0.7617}, "hr_reliability_optical_only_baseline": {"roc_auc": 0.7150}},
    })
    rec = build_stage4_patient_record(
        patient_id="rag_probe_patient",
        ppg_features=feats,
        waveform_embedding_32d=emb,
        baseline_prediction={"is_available": True, "probability_cvd": 0.35, "risk_tier": "Low Risk"},
        sampling_rate_hz=fs,
        ppg_signal=sig,
        ecg_metrics={"heart_rate_bpm": 66.0, "rpeak_count": 26, "rmssd_ms": 48.0, "source_dataset": "ecg_demo"},
        vitals_metrics={"systolic_bp_mmhg": 130.0, "bp_origin": "experimental_estimate", "source_dataset": "ptt_demo"},
        research_insights=insights,
    )
    fusion_out = GatedMultimodalFusionEngine().assess(rec)

    ctx = ModelContextAdapter.build_context_summary(
        features=feats,
        clinical_prediction={"is_available": True, "probability_cvd": 0.35, "probability_healthy": 0.65, "risk_tier": "Low Risk"},
        kmeans_info={"cluster_id": 1},
        scenario_name="Active Patient Upload",
        multimodal_record=rec,
        gated_fusion_result=fusion_out,
    )
    prompt_block = ModelContextAdapter.format_as_prompt_block(ctx)
    assert "Stage 4 Separate Multimodal Research Assessment" in prompt_block
    assert "models/clinical_cvd_model.joblib" in ctx["multimodal_fusion"]["original_ppg_baseline"]["model_provenance"]

    rag = ArohanRAGPipeline(knowledge_base_dir=os.path.join(PROJECT_ROOT, "knowledge_base"))
    rag.initialize_and_index()

    ans = rag.ask(
        "How does the separate multimodal gated fusion compare to the original baseline PPG model, and why is PTT BP experimental?",
        top_k=4,
        model_context=ctx,
    )
    assert ans["has_sufficient_evidence"] is True
    assert ans["model_telemetry_cited"] is True
    assert len(ans["citations"]) >= 1
    assert "Baseline vs. Multimodal Separation" in ans["answer"]
    assert "Experimental BP & Vascular Timing Caveat" in ans["answer"]
    assert "Unavailable / Gated Modalities" in ans["answer"]

    # Out-of-scope query still triggers insufficient-evidence fallback
    fallback = rag.ask("What is the price of crude oil futures on Tuesday?", model_context=ctx)
    assert fallback["has_sufficient_evidence"] is False
    assert fallback["citations"] == []


def test_dashboard_fusion_and_rag_tabs_render():
    from streamlit.testing.v1 import AppTest

    app_path = os.path.join(PROJECT_ROOT, "dashboard", "app.py")
    at = AppTest.from_file(app_path, default_timeout=45)
    at.session_state["current_page"] = "dashboard"
    at.session_state["active_nav"] = "Fusion Layers"
    at.run()
    assert not at.exception
    assert any("Stage 4" in str(m.value) for m in at.markdown)

    at.session_state["active_nav"] = "RAG Assistant"
    at.run()
    assert not at.exception
    assert any("Arohan Medical RAG Assistant" in str(s.value) for s in at.subheader)


def test_dashboard_stage4_demo_presets_preserve_simulated_provenance():
    from streamlit.testing.v1 import AppTest

    app_path = os.path.join(PROJECT_ROOT, "dashboard", "app.py")
    at = AppTest.from_file(app_path, default_timeout=45)
    at.session_state["current_page"] = "dashboard"
    at.session_state["active_nav"] = "Fusion Layers"
    at.run()
    assert not at.exception

    # Both Stage 4 demo presets must tag simulated non-PPG sources explicitly as synthetic/demo
    for preset_label in [
        "Demo / Simulated Multimodal Profile (ECG + Rest IMU + Sleep + Demo Vitals)",
        "Demo / Simulated Stress Test (High-Motion IMU + Experimental PTT BP)",
    ]:
        sb = [s for s in at.selectbox if s.key == "stage4_profile_select"][0]
        sb.select(preset_label).run()
        assert not at.exception
        rec = at.session_state["stage4_record"]
        res = at.session_state["stage4_fusion_result"]
        assert rec.ecg_modality.provenance.value_origin == "synthetic"
        assert "Demo / Simulated" in rec.ecg_modality.provenance.source_dataset
        assert rec.imu_modality.provenance.value_origin == "synthetic"
        assert res["modality_breakdown"]["vitals"]["effective_weight"] == 0.0

        # Navigate back to Main Dashboard: Demo Stage 4 PTT/SpO2 must stay badged Demo / Simulated
        [b for b in at.button if "Dashboard" in b.label and "Open" not in b.label][0].click().run()
        assert not at.exception
        md_main = "\n".join(str(m.value) for m in at.markdown)
        assert "Demo / Simulated (Stage 4 Preset" in md_main
        assert "Non-PPG Fields: Demo / Simulated" in md_main

        # Return to Fusion Layers for next preset iteration
        [b for b in at.button if "Fusion Layers" in b.label][0].click().run()
        assert not at.exception

    # Verify genuinely measured external Stage 4 telemetry IS labeled Measured with documented provenance
    sig, fs, feats, emb = _sample_ppg()
    genuine_rec = build_stage4_patient_record(
        patient_id="genuine_auricle_probe",
        ppg_features=feats,
        waveform_embedding_32d=emb,
        sampling_rate_hz=fs,
        ecg_metrics={
            "heart_rate_bpm": 68.0,
            "rpeak_count": 28,
            "rmssd_ms": 44.0,
            "pat_foot_ms": 268.4,
            "value_origin": "measured",
            "source_dataset": "physionet_auricle_v1.0.0",
            "quality_acceptable": True,
        },
        vitals_metrics={
            "systolic_bp_mmhg": 119.0,
            "diastolic_bp_mmhg": 76.0,
            "bp_origin": "measured_cnap",
            "spo2_pct": 98.5,
            "source_dataset": "physionet_auricle_v1.0.0",
            "quality_acceptable": True,
        },
    )
    at.session_state["stage4_record"] = genuine_rec
    [b for b in at.button if "Dashboard" in b.label and "Open" not in b.label][0].click().run()
    assert not at.exception
    md_genuine = "\n".join(str(m.value) for m in at.markdown)
    assert "Measured (measured: physionet_auricle_v1.0.0)" in md_genuine
    assert "Measured (measured_cnap: physionet_auricle_v1.0.0)" in md_genuine
    assert "Mixed PPG + Genuine Wearable Measurements" in md_genuine
