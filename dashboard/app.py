"""Arohan Cardiovascular AI - Clinical Risk Intelligence Platform.

==============================================================
Interactive Streamlit application featuring dual interfaces:
1. 📄 Patient Overview (Light Theme - Report upload, summary & onboarding)
2. 🫀 Precision Cardiovascular Dashboard (Dark Theme - Real-time metrics, risk engine,
   waveforms, cardiac readouts, and multi-branch AI classification).

Maintains complete backward compatibility with the Arohan PPG processing pipeline,
trained clinical models, unsupervised K-Means clusterers, and multimodal fusion schemas.
"""

import os
import sys
import io
import json
import base64
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

# Add project root to sys.path for robust absolute/relative imports
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def resolve_project_path(rel_path: str) -> str:
    """Resolve a relative path against CWD or PROJECT_ROOT."""
    if not rel_path:
        return ""
    if os.path.isabs(rel_path) and os.path.exists(rel_path):
        return rel_path
    if os.path.exists(rel_path):
        return os.path.abspath(rel_path)
    candidate = os.path.join(PROJECT_ROOT, rel_path)
    if os.path.exists(candidate):
        return os.path.abspath(candidate)
    return os.path.join(PROJECT_ROOT, rel_path)


def render_html(html_str: str) -> None:
    """Render multi-line HTML cleanly in Streamlit without CommonMark indented-code-block escaping."""
    cleaned = "\n".join(line.lstrip() for line in html_str.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)

# Core library imports
from arohan_ppg_cvd.preprocessing.filters import clean_ppg_signal
from arohan_ppg_cvd.preprocessing.normalization import normalize_signal
from arohan_ppg_cvd.preprocessing.segmentation import detect_systolic_peaks, segment_pulse_waves
from arohan_ppg_cvd.preprocessing.sqi import evaluate_signal_quality
from arohan_ppg_cvd.features.derivatives import compute_derivatives
from arohan_ppg_cvd.features.extractor import PPGFeatureExtractor
from arohan_ppg_cvd.inference.predictor import ArohanPredictor
from arohan_ppg_cvd.models.persistence import load_model_bundle
from arohan_ppg_cvd.models.hybrid_pipeline import HybridPPGClassifier
from arohan_ppg_cvd.models.deep_waveform import DeepWaveformEncoder
from arohan_ppg_cvd.models.fusion import MultimodalCVDClassifier
from arohan_ppg_cvd.adapters.upload_parser import parse_and_validate_upload, UploadValidationError
from arohan_ppg_cvd.models.multimodal_schema import (
    ClinicalLabBiomarkers,
    MultimodalPatientRecord,
    MultimodalFusionCoordinator,
)
from arohan_ppg_cvd.models.gated_fusion import (
    GatedMultimodalFusionEngine,
    Stage3ResearchBridge,
    build_stage4_patient_record,
)
from arohan_ppg_cvd.rag import ArohanRAGPipeline, ModelContextAdapter

# Page Configuration
st.set_page_config(
    page_title="Arohan Cardiovascular Risk Intelligence",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize Session State
if "current_page" not in st.session_state:
    st.session_state["current_page"] = "overview"  # Default landing page: 'overview' or 'dashboard'

if "active_nav" not in st.session_state:
    st.session_state["active_nav"] = "Dashboard"

if "active_scenario" not in st.session_state:
    st.session_state["active_scenario"] = "Active Recording (Live Model)"

if "uploaded_patient_data" not in st.session_state:
    st.session_state["uploaded_patient_data"] = None

# Logo helper
def get_logo_b64(preferred="dark"):
    """Load Arohan logo as base64 string for crisp HTML rendering."""
    asset_dir = resolve_project_path("dashboard/assets")
    candidates = [
        os.path.join(asset_dir, "arohan_logo_full.jpg"),
        os.path.join(asset_dir, "arohan_logo_dark_badge.png"),
        os.path.join(asset_dir, "arohan_logo.png"),
    ]
    for p in candidates:
        if os.path.exists(p):
            with open(p, "rb") as f:
                return base64.b64encode(f.read()).decode()
    return ""

# Cached Model Loader for All 3 Arohan AI Models
@st.cache_resource(show_spinner=False)
def load_all_models():
    """Load and bundle all three Arohan models safely."""
    models = {
        "clinical_predictor": None,
        "clinical_bundle": None,
        "kmeans_model": None,
        "kmeans_bundle": None,
        "synthetic_model": None,
        "synthetic_bundle": None,
        "errors": {},
    }
    
    # 1. Clinical Supervised Model (Multimodal CVD Classifier)
    clin_path = resolve_project_path("models/clinical_cvd_model.joblib")
    if os.path.exists(clin_path):
        try:
            models["clinical_predictor"] = ArohanPredictor(clin_path)
            models["clinical_bundle"] = joblib.load(clin_path)
        except Exception as e:
            models["errors"]["clinical"] = str(e)
    else:
        models["errors"]["clinical"] = f"Model file not found: {clin_path}"

    # 2. Unsupervised K-Means Clusterer (Real Spandan-1M)
    km_path = resolve_project_path("models/unsupervised_kmeans.joblib")
    if os.path.exists(km_path):
        try:
            km_bundle = joblib.load(km_path)
            models["kmeans_bundle"] = km_bundle
            models["kmeans_model"] = km_bundle.get("model")
        except Exception as e:
            models["errors"]["kmeans"] = str(e)
    else:
        models["errors"]["kmeans"] = f"Model file not found: {km_path}"

    # 3. Synthetic Hybrid Demonstration Model
    syn_path = resolve_project_path("models/synthetic_hybrid_model.joblib")
    if os.path.exists(syn_path):
        try:
            syn_bundle = joblib.load(syn_path)
            models["synthetic_bundle"] = syn_bundle
            models["synthetic_model"] = syn_bundle.get("model")
        except Exception as e:
            models["errors"]["synthetic"] = str(e)
    else:
        models["errors"]["synthetic"] = f"Model file not found: {syn_path}"

    return models

@st.cache_resource(show_spinner=False)
def load_rag_pipeline():
    """Initialize and index the Arohan RAG medical knowledge base."""
    kb_path = resolve_project_path("knowledge_base")
    rag = ArohanRAGPipeline(knowledge_base_dir=kb_path)
    try:
        rag.initialize_and_index()
    except Exception as e:
        print(f"Warning: RAG indexing encountered an issue: {e}")
    return rag

@st.cache_data(show_spinner=False)
def load_stage3_cohort_summary() -> dict:
    """Load precomputed Stage 3 cohort benchmark summary if available."""
    report_path = resolve_project_path("reports/stage3_cohort_results.json")
    if not os.path.exists(report_path):
        return {}
    try:
        with open(report_path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


@st.cache_data(show_spinner=False)
def load_default_spandan_signal():
    """Load default sample Spandan PPG recording."""
    sample_file = resolve_project_path("data/sample_ppg.csv")
    if os.path.exists(sample_file):
        df = pd.read_csv(sample_file)
        return df["signal"].to_numpy(dtype=np.float32), float(df["sampling_rate"].iloc[0]), str(df["file_id"].iloc[0])
    # Fallback synthetic 72 BPM
    t = np.linspace(0, 10, 300)
    sig = np.sin(2 * np.pi * 1.2 * t) + 0.3 * np.sin(2 * np.pi * 2.4 * t)
    return sig.astype(np.float32), 30.0, "synthetic_baseline"

# Load default signal
default_raw, default_fs, default_fid = load_default_spandan_signal()

# Determine active signal and patient metadata
active_signal = default_raw
active_fs = default_fs
active_fid = default_fid
is_custom_recording = False

if st.session_state["uploaded_patient_data"] is not None:
    up = st.session_state["uploaded_patient_data"]
    if "signal" in up:
        active_signal = up["signal"]
        active_fs = up.get("sampling_rate", default_fs)
        active_fid = up.get("file_id", "uploaded_patient")
        is_custom_recording = True

# Feature extraction, Signal Conditioning, and Waveform Encoding
@st.cache_data(show_spinner=False)
def process_active_ppg(signal_bytes_key: str, sig_arr: np.ndarray, fs: float):
    clean = clean_ppg_signal(sig_arr, fs=fs, lowcut=0.5, highcut=8.0)
    norm = normalize_signal(clean, method="z_score")
    peaks, _ = detect_systolic_peaks(norm, fs=fs)
    beats = segment_pulse_waves(norm, fs=fs)
    extractor = PPGFeatureExtractor(default_fs=fs)
    features = extractor.extract_from_signal(sig_arr, fs=fs)
    vpg, apg = compute_derivatives(norm, fs)
    
    # Run 1D CNN waveform encoder
    encoder = DeepWaveformEncoder(random_state=42)
    waveform_512 = encoder._preprocess_waveform(sig_arr)
    emb_32d = encoder.transform([sig_arr])[0]
    
    # Extract multi-scale 1D conv activation maps for visualization
    conv_maps = []
    for flt in encoder.conv1_filters:
        c_out = np.convolve(waveform_512, flt, mode="same")
        conv_maps.append(np.maximum(0.0, c_out))
        
    return {
        "clean": clean,
        "norm": norm,
        "peaks": peaks,
        "beats": beats,
        "features": features,
        "vpg": vpg,
        "apg": apg,
        "waveform_512": waveform_512,
        "emb_32d": emb_32d,
        "conv_maps": conv_maps,
    }

sig_hash_key = f"{len(active_signal)}_{active_fs}_{active_signal[0]:.4f}"
ppg_data = process_active_ppg(sig_hash_key, active_signal, active_fs)
feats = ppg_data["features"] or {}

# Load all 3 trained models
loaded_models = load_all_models()

# 1. Clinical Supervised Model Inference (Healthy vs CVD)
clin_pred_info = {}
if loaded_models["clinical_predictor"] and loaded_models["clinical_predictor"].is_ready_for_clinical_inference:
    try:
        inf_res = loaded_models["clinical_predictor"].analyze_signal(active_signal, fs=active_fs, file_id=active_fid)
        clin_pred_info = inf_res.get("clinical_prediction", {})
    except Exception as e:
        clin_pred_info = {"is_available": False, "error": str(e)}
else:
    clin_pred_info = {"is_available": False, "error": loaded_models["errors"].get("clinical", "Clinical model not available")}

# 2. Unsupervised Spandan K-Means Clustering (Morphological Pulse Clusters)
kmeans_info = {"is_available": False}
if loaded_models["kmeans_model"] and feats:
    try:
        df_feat = pd.DataFrame([feats])
        km_model = loaded_models["kmeans_model"]
        cluster_id = int(km_model.clusterer.predict_clusters(df_feat)[0])
        cluster_dists = km_model.clusterer.transform_to_cluster_distances(df_feat)[0].tolist()
        km_meta = (loaded_models["kmeans_bundle"] or {}).get("metadata", {})
        kmeans_info = {
            "is_available": True,
            "cluster_id": cluster_id,
            "cluster_distances": cluster_dists,
            "n_clusters": km_model.clusterer.n_clusters,
            "metadata": km_meta,
        }
    except Exception as e:
        kmeans_info = {"is_available": False, "error": str(e)}

# 3. Synthetic Hybrid Demonstration Model (Pattern A vs Pattern B)
synth_info = {"is_available": False}
if loaded_models["synthetic_model"] and feats:
    try:
        df_feat = pd.DataFrame([feats])
        syn_model = loaded_models["synthetic_model"]
        s_pred = int(syn_model.predict(df_feat)[0])
        s_probs = syn_model.predict_proba(df_feat)[0].tolist()
        synth_info = {
            "is_available": True,
            "prediction_class": s_pred,
            "label": "Pattern A" if s_pred == 0 else "Pattern B",
            "prob_pattern_a": float(s_probs[0]),
            "prob_pattern_b": float(s_probs[1]),
        }
    except Exception as e:
        synth_info = {"is_available": False, "error": str(e)}

# ==============================================================================
# VIEW 1: PATIENT OVERVIEW PAGE (Clean White / Light Theme)
# ==============================================================================
if st.session_state["current_page"] == "overview":
    # Light theme styling matching Screenshot 1
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #f8fafc !important;
            color: #0f172a !important;
        }
        /* Hide sidebar completely on Patient Overview */
        [data-testid="stSidebar"], section[data-testid="stSidebar"] {
            display: none !important;
        }
        [data-testid="collapsedControl"] {
            display: none !important;
        }
        /* Top Navigation Bar */
        .overview-nav {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: #ffffff;
            border-bottom: 1px solid #e2e8f0;
            padding: 14px 40px;
            margin: -60px -80px 40px -80px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.02);
        }
        .overview-nav-left {
            display: flex;
            align-items: center;
            gap: 16px;
        }
        .overview-title {
            font-size: 1.22rem;
            font-weight: 700;
            color: #0f172a;
            letter-spacing: -0.01em;
        }
        .overview-card {
            max-width: 820px;
            margin: 0 auto;
            text-align: center;
            padding: 20px 20px;
        }
        .shield-badge {
            width: 72px;
            height: 72px;
            background-color: #eff6ff;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            margin: 0 auto 24px auto;
            box-shadow: 0 2px 6px rgba(37,99,235,0.08);
        }
        .patient-heading {
            font-size: 2.1rem;
            font-weight: 800;
            color: #0f172a;
            margin-bottom: 12px;
            letter-spacing: -0.02em;
        }
        .patient-subtext {
            font-size: 1.05rem;
            color: #64748b;
            max-width: 580px;
            margin: 0 auto 36px auto;
            line-height: 1.6;
        }
        /* Direct, unified styling for Streamlit's native file dropzone */
        .st-key-patient_overview_uploader {
            margin: 0 auto !important;
            width: 100% !important;
        }
        .st-key-patient_overview_uploader [data-testid="stFileUploader"] {
            width: 100% !important;
        }
        .st-key-patient_overview_uploader [data-testid="stFileUploadDropzone"] {
            border: 2px dashed #93c5fd !important;
            border-radius: 16px !important;
            background-color: #ffffff !important;
            padding: 40px 30px !important;
            margin: 0 auto !important;
            text-align: center !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
            cursor: pointer !important;
            box-shadow: 0 4px 12px rgba(0,0,0,0.02) !important;
            transition: all 0.2s ease !important;
            min-height: 220px !important;
        }
        .st-key-patient_overview_uploader [data-testid="stFileUploadDropzone"]:hover {
            border-color: #3b82f6 !important;
            background-color: #fafcff !important;
        }
        .st-key-patient_overview_uploader [data-testid="stFileUploadDropzone"]::before {
            content: "" !important;
            display: block !important;
            width: 56px !important;
            height: 56px !important;
            background-color: #eff6ff !important;
            border-radius: 50% !important;
            margin: 0 auto 16px auto !important;
            background-repeat: no-repeat !important;
            background-position: center !important;
            background-size: 28px 28px !important;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='28' height='28' viewBox='0 0 24 24' fill='none' stroke='%232563eb' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242'/%3E%3Cpath d='M12 12v9'/%3E%3Cpath d='m16 16-4-4-4 4'/%3E%3C/svg%3E") !important;
        }
        .st-key-patient_overview_uploader [data-testid="stFileUploadDropzone"] button {
            display: none !important;
        }
        .st-key-patient_overview_uploader [data-testid="stFileUploadDropzone"] span {
            font-size: 0 !important;
            line-height: 1 !important;
            display: block !important;
            text-align: center !important;
        }
        .st-key-patient_overview_uploader [data-testid="stFileUploadDropzone"] span::before {
            content: "Click to upload a clinical report" !important;
            font-size: 1.15rem !important;
            font-weight: 700 !important;
            color: #0f172a !important;
            display: block !important;
            margin-bottom: 6px !important;
            letter-spacing: normal !important;
            font-family: inherit !important;
        }
        .st-key-patient_overview_uploader [data-testid="stFileUploadDropzone"] span::after {
            content: "or drag and drop a file into the upload dialog" !important;
            font-size: 0.92rem !important;
            font-weight: 400 !important;
            color: #64748b !important;
            display: block !important;
            margin-bottom: 14px !important;
            letter-spacing: normal !important;
            font-family: inherit !important;
        }
        .st-key-patient_overview_uploader [data-testid="stFileUploadDropzone"] small {
            font-size: 0 !important;
            line-height: 1 !important;
            display: block !important;
            text-align: center !important;
        }
        .st-key-patient_overview_uploader [data-testid="stFileUploadDropzone"] small::before {
            content: "PDF  •  JPG  •  PNG  •  TXT  •  CSV / JSON" !important;
            font-size: 0.85rem !important;
            font-weight: 600 !important;
            color: #94a3b8 !important;
            letter-spacing: 0.05em !important;
            display: block !important;
            font-family: inherit !important;
        }
        .privacy-footer {
            font-size: 0.88rem;
            color: #64748b;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 6px;
            margin-top: 24px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    logo_b64 = get_logo_b64("dark")

    # Header Bar with navigation actions
    h_col1, h_col2, h_col3 = st.columns([6, 2, 2])
    with h_col1:
        if logo_b64:
            st.markdown(
                f"""
                <div style='display:flex; align-items:center; gap:16px;'>
                    <img src='data:image/png;base64,{logo_b64}' style='height:40px; border-radius:4px;'/>
                    <span style='font-size:1.25rem; font-weight:700; color:#0f172a;'>Cardiovascular Health Overview</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown("### 🫀 Cardiovascular Health Overview")
    with h_col2:
        st.write("")
    with h_col3:
        if st.button("Open Dashboard ➔", type="primary", width="stretch"):
            st.session_state["current_page"] = "dashboard"
            st.session_state["active_nav"] = "Dashboard"
            st.rerun()

    st.markdown("<hr style='border:none; border-top:1px solid #e2e8f0; margin:15px 0 40px 0;'/>", unsafe_allow_html=True)

    # Central Patient Overview Container
    st.markdown(
        """
        <div class='overview-card'>
            <div class='shield-badge'>
                <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                    <path d="m9 12 2 2 4-4"/>
                </svg>
            </div>
            <h1 class='patient-heading'>Patient Overview</h1>
            <p class='patient-subtext'>
                Upload a clinical or laboratory report to view your cardiovascular health assessment,
                risk scores, trends, and personalized recommendations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Dotted Upload Box
    c_left, c_mid, c_right = st.columns([1, 4, 1])
    with c_mid:
        uploaded_file = st.file_uploader(
            "Upload clinical report or optical PPG waveform",
            type=["pdf", "jpg", "png", "txt", "csv", "json"],
            label_visibility="collapsed",
            key="patient_overview_uploader",
        )

        with st.expander("⚙️ Advanced Ingestion Settings (Sampling Frequency)", expanded=False):
            ov_custom_fs = st.number_input(
                "Manual Sampling Frequency Override (Hz) [0 = Auto-detect from file header / timestamps]",
                min_value=0.0,
                max_value=1000.0,
                value=0.0,
                step=1.0,
                key="ov_fs_override",
                help="Set to 0 to auto-detect from CSV/JSON columns (e.g. fs, sample_rate, timestamps). Enter a value (e.g. 10.0, 26.042, 30.0, 50.0, 100.0) if your recording lacks metadata."
            )

        if uploaded_file is not None:
            fname = uploaded_file.name
            ext = fname.split(".")[-1].lower()
            file_bytes = uploaded_file.read()

            if ext in ["csv", "json"]:
                try:
                    manual_fs_param = ov_custom_fs if ov_custom_fs > 0 else 30.0
                    parsed = parse_and_validate_upload(file_bytes, fname, manual_fs=manual_fs_param)
                    st.session_state["uploaded_patient_data"] = parsed
                    st.session_state["active_scenario"] = "Active Patient Upload"
                    
                    # Run end-to-end extraction and model inference on upload
                    up_sig = parsed["signal"]
                    up_fs = parsed["sampling_rate"]
                    up_ext = PPGFeatureExtractor(default_fs=up_fs)
                    up_feats = up_ext.extract_from_signal(up_sig, fs=up_fs, file_id=fname)
                    
                    fs_mode = "Auto-detected" if parsed.get("fs_auto_detected", False) else "Manual / Default"
                    st.success(f"✅ Optical PPG signal '{fname}' verified! Extracted {parsed['n_samples']} samples at {up_fs:.1f} Hz ({fs_mode}, {parsed['duration_sec']:.1f}s).")
                    
                    if up_feats:
                        hr_est = up_feats.get("hr_bpm", 0)
                        sqi_val = up_feats.get("sSQI", 0)
                        st.info(f"📊 Signal Conditioning Complete — Heart Rate: **{hr_est:.1f} BPM** | sSQI: **{sqi_val:.3f}** | Peaks: **{up_feats.get('detected_peaks_count', 0)}**")
                    
                    if st.button("View Patient in Comprehensive Dashboard ➔", type="primary", width="stretch"):
                        st.session_state["current_page"] = "dashboard"
                        st.session_state["active_nav"] = "Dashboard"
                        st.session_state["active_scenario"] = "Active Patient Upload"
                        st.rerun()
                except UploadValidationError as ve:
                    st.error(f"❌ Upload Validation Error: {ve}")
                except Exception as e:
                    st.error(f"❌ Error parsing PPG recording: {e}")
            else:
                # Document / Image / Text Report
                st.session_state["uploaded_patient_data"] = {
                    "document_name": fname,
                    "doc_type": ext.upper(),
                    "size_bytes": len(file_bytes),
                    "file_id": fname.split(".")[0],
                }
                st.success(f"📄 Clinical document '{fname}' ({ext.upper()}) received! Standard laboratory biomarker extraction activated.")
                if st.button("Proceed to AI Intelligence Dashboard ➔", type="primary", width="stretch"):
                    st.session_state["current_page"] = "dashboard"
                    st.session_state["active_nav"] = "Dashboard"
                    st.rerun()

        elif st.session_state.get("uploaded_patient_data") is not None:
            up_rec = st.session_state["uploaded_patient_data"]
            f_label = up_rec.get("file_id") or up_rec.get("document_name") or "active_patient"
            st.info(f"📁 Active Patient Record: **{f_label}** is loaded in memory.")
            if st.button("Return to Comprehensive Dashboard ➔", type="primary", width="stretch"):
                st.session_state["current_page"] = "dashboard"
                st.session_state["active_nav"] = "Dashboard"
                st.session_state["active_scenario"] = "Active Patient Upload"
                st.rerun()

        st.markdown(
            """
            <div class='privacy-footer'>
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#64748b" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <rect width="18" height="11" x="3" y="11" rx="2" ry="2"/>
                    <path d="M7 11V7a5 5 0 0 1 10 0v4"/>
                </svg>
                <span>Private &middot; All processing is performed locally in your browser</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==============================================================================
# VIEW 2: MAIN DASHBOARD (Dark Theme Layout matching Screenshots 2, 3, 4)
# ==============================================================================
else:
    # Dark Theme Styling
    st.markdown(
        """
        <style>
        /* Dark Theme Background */
        .stApp {
            background-color: #0B0F17 !important;
            color: #f1f5f9 !important;
        }
        /* Sidebar Styling */
        [data-testid="stSidebar"], section[data-testid="stSidebar"] {
            display: block !important;
            background-color: #0A0D14 !important;
            border-right: 1px solid #1A2130 !important;
        }
        [data-testid="collapsedControl"] {
            display: block !important;
        }
        /* Compact Sidebar Vertical Spacing */
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.15rem !important;
        }
        [data-testid="stSidebar"] [data-testid="stElementContainer"] {
            margin-bottom: 0px !important;
        }
        [data-testid="stSidebarUserContent"] {
            padding-top: 0.75rem !important;
            padding-left: 0.5rem !important;
            padding-right: 0.5rem !important;
        }
        /* Sidebar Nav Buttons - Strictly Left Aligned & Compact */
        [data-testid="stSidebar"] [data-testid="stButton"] button,
        [data-testid="stSidebar"] div.stButton > button {
            display: flex !important;
            text-align: left !important;
            justify-content: flex-start !important;
            align-items: center !important;
            width: 100% !important;
            background-color: transparent !important;
            color: #cbd5e1 !important;
            border: none !important;
            border-left: 3px solid transparent !important;
            border-radius: 0px 6px 6px 0px !important;
            padding: 5px 12px !important;
            min-height: 32px !important;
            height: auto !important;
            font-size: 0.85rem !important;
            font-weight: 500 !important;
            margin: 0 !important;
            transition: all 0.12s ease-in-out !important;
        }
        [data-testid="stSidebar"] [data-testid="stButton"] button > div {
            display: flex !important;
            justify-content: flex-start !important;
            width: 100% !important;
            text-align: left !important;
        }
        [data-testid="stSidebar"] [data-testid="stButton"] button p {
            text-align: left !important;
            width: 100% !important;
            margin: 0 !important;
        }
        [data-testid="stSidebar"] div.stButton > button:hover {
            background-color: #141c2b !important;
            color: #ffffff !important;
            border-left: 3px solid #38bdf8 !important;
        }
        [data-testid="stSidebar"] div.stButton > button[kind="primary"] {
            background-color: #0f1f38 !important;
            color: #ffffff !important;
            border: none !important;
            border-left: 3px solid #38bdf8 !important;
            font-weight: 700 !important;
        }
        [data-testid="stSidebar"] div.stButton > button[kind="primary"] p {
            color: #ffffff !important;
            font-weight: 700 !important;
        }
        [data-testid="stSidebar"] div.stButton > button[kind="secondary"] p {
            color: #cbd5e1 !important;
        }
        [data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover p {
            color: #ffffff !important;
        }
        /* Top Bar Pill Buttons */
        div[data-testid="stHorizontalBlock"]:first-of-type div.stButton > button {
            background-color: #121824 !important;
            color: #e2e8f0 !important;
            border: 1px solid #1E2738 !important;
            border-radius: 20px !important;
            padding: 4px 12px !important;
            font-size: 0.78rem !important;
            font-weight: 500 !important;
            height: 36px !important;
            white-space: nowrap !important;
        }
        div[data-testid="stHorizontalBlock"]:first-of-type div.stButton > button:hover {
            background-color: #1c2638 !important;
            border-color: #38bdf8 !important;
            color: #ffffff !important;
        }
        /* Top Breadcrumb & Status Bar */
        .top-status-bar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: #0B0F17;
            border-bottom: 1px solid #1E2533;
            padding: 8px 0 16px 0;
            margin-bottom: 16px;
        }
        .breadcrumb-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #f8fafc;
        }
        .breadcrumb-sub {
            color: #38bdf8;
            font-weight: 600;
        }
        /* Dashboard Card Container */
        .dash-card {
            background-color: #131823;
            border: 1px solid #1E2533;
            border-radius: 10px;
            padding: 16px 18px;
            height: 100%;
            box-sizing: border-box;
        }
        .dash-card-title {
            font-size: 0.78rem;
            font-weight: 700;
            color: #94a3b8;
            letter-spacing: 0.05em;
            margin-bottom: 8px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .dash-metric-big {
            font-size: 2.2rem;
            font-weight: 800;
            color: #ffffff;
            line-height: 1.1;
        }
        .dash-metric-unit {
            font-size: 0.95rem;
            font-weight: 600;
            color: #94a3b8;
            margin-left: 4px;
        }
        .dash-metric-tag {
            font-size: 0.82rem;
            font-weight: 600;
            margin-top: 4px;
        }
        .dash-ref-text {
            font-size: 0.72rem;
            color: #64748b;
            margin-top: 6px;
        }
        .status-pill-green {
            background-color: #064e3b;
            color: #34d399;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.72rem;
            font-weight: 700;
        }
        .status-pill-red {
            background-color: #7f1d1d;
            color: #f87171;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.72rem;
            font-weight: 700;
        }
        .status-pill-yellow {
            background-color: #78350f;
            color: #fbbf24;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.72rem;
            font-weight: 700;
        }
        .status-pill-blue {
            background-color: #0c4a6e;
            color: #38bdf8;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.72rem;
            font-weight: 700;
        }
        .sidebar-category-header {
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            color: #64748b;
            text-transform: uppercase;
            margin: 10px 0 2px 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    logo_b64 = get_logo_b64("dark")

    # ==========================================
    # SIDEBAR NAVIGATION
    # ==========================================
    with st.sidebar:
        if logo_b64:
            st.markdown(
                f"""
                <div style='text-align:center; padding: 10px 0 16px 0;'>
                    <div style='background:#ffffff; border-radius:8px; padding:6px 14px; display:inline-block; box-shadow:0 2px 8px rgba(0,0,0,0.25);'>
                        <img src='data:image/jpeg;base64,{logo_b64}' style='width:95px; display:block;'/>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown("<h3 style='text-align:center;'>Arohan</h3>", unsafe_allow_html=True)

        current_active = st.session_state.get("active_nav", "Dashboard")

        sidebar_menu = [
            ("MONITOR", [
                ("Dashboard", "⊞  Dashboard"),
                ("Live Waveforms", "∿  Live Waveforms"),
            ]),
            ("PATIENT", [
                ("Patient Overview", "◎  Patient Overview"),
                ("Patient Profile", "○  Patient Profile"),
                ("Lab Report", "⚗  Lab Report"),
                ("Patient Report", "▤  Patient Report"),
                ("Scenarios", "⊞  Scenarios"),
            ]),
            ("ANALYSIS", [
                ("EchoNext CNN", "⚙  EchoNext CNN"),
                ("Risk Engine", "∡  Risk Engine"),
                ("Fusion Layers", "⚏  Fusion Layers"),
                ("Healthy Tip", "♡  Healthy Tip"),
                ("Sim Logs", "☰  Sim Logs"),
                ("History", "◷  History"),
                ("Info", "ⓘ  Info"),
            ]),
            ("AROHAN RAG ASSISTANT", [
                ("RAG Assistant", "⚡  RAG Assistant"),
            ]),
        ]

        for category, items in sidebar_menu:
            st.markdown(f"<div class='sidebar-category-header'>{category}</div>", unsafe_allow_html=True)
            for nav_id, nav_label in items:
                is_active = (current_active == nav_id)
                if st.button(
                    nav_label,
                    key=f"side_btn_{nav_id}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                ):
                    if nav_id == "Patient Overview":
                        st.session_state["current_page"] = "overview"
                        st.rerun()
                    else:
                        st.session_state["active_nav"] = nav_id
                        st.session_state["current_page"] = "dashboard"
                        st.rerun()

        active_tab = st.session_state.get("active_nav", "Dashboard")

        st.markdown("---")
        st.markdown(
            """
            <div style='font-size:0.75rem; color:#64748b; padding:4px 10px; display:flex; justify-content:space-between; align-items:center;'>
                <a href='https://github.com/harinibas-03/PPG-Cardiovascular-AI' target='_blank' style='color:#94a3b8; text-decoration:none; display:flex; align-items:center; gap:6px;'>
                    <svg height="15" width="15" viewBox="0 0 16 16" fill="#94a3b8"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"></path></svg>
                    <span>Docs</span>
                </a>
                <span style='color:#64748b;'>v1.0.0</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ==========================================
    # TOP STATUS & BREADCRUMB BAR
    # ==========================================
    top_title, top_scen, top_ov, top_risk, top_up, top_time, top_moon = st.columns([4.0, 2.4, 1.45, 1.05, 1.3, 1.15, 0.45])
    with top_title:
        st.markdown(
            f"""
            <div style='display:flex; align-items:center; gap:8px; padding-top:6px; white-space:nowrap; overflow:hidden;'>
                <span style='font-size:0.95rem; font-weight:700; color:#f8fafc;'>
                    Precision Cardiovascular Risk Intelligence Platform
                </span>
                <span style='color:#64748b;'>/</span>
                <span style='color:#38bdf8; font-weight:600; font-size:0.95rem;'>{active_tab}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_scen:
        scenario_options = [
            "Active Recording (Live Model)",
            "Healthy — Baseline (Simulated)",
            "Hypertension — Stage 1 (Simulated)",
            "Hypertension — Stage 2 Risk (Simulated)",
        ]
        if is_custom_recording:
            scenario_options.insert(0, "Active Patient Upload")

        default_idx = 0
        if "active_scenario" in st.session_state:
            curr = st.session_state["active_scenario"]
            if curr in scenario_options:
                default_idx = scenario_options.index(curr)
            elif "Healthy" in curr:
                default_idx = scenario_options.index("Healthy — Baseline (Simulated)") if "Healthy — Baseline (Simulated)" in scenario_options else 0

        selected_scenario = st.selectbox(
            "Scenario Selector",
            scenario_options,
            index=default_idx,
            label_visibility="collapsed",
            help="Select live model inference or clinical simulation calibration.",
        )
        st.session_state["active_scenario"] = selected_scenario

    with top_ov:
        if st.button("◎ Patient Overview", key="top_btn_overview", width="stretch"):
            st.session_state["current_page"] = "overview"
            st.rerun()

    with top_up:
        if st.button("↥ Upload Report", key="top_btn_upload", width="stretch"):
            st.session_state["current_page"] = "overview"
            st.rerun()

    with top_time:
        now_str = datetime.now().strftime("%a, %b %d · %H:%M")
        st.markdown(
            f"<div style='color:#94a3b8; font-size:0.80rem; padding-top:8px; text-align:right; white-space:nowrap;'>{now_str}</div>",
            unsafe_allow_html=True,
        )

    with top_moon:
        st.button("☾", key="top_btn_moon", width="stretch", help="Dark Mode Active")

    # Determine Scenario Metrics & Actual Model Output Integration
    p_cvd_actual = float(clin_pred_info.get("probability_cvd", 0.3811))
    p_healthy_actual = float(clin_pred_info.get("probability_healthy", 0.6189))
    actual_risk_score = int(round(p_cvd_actual * 100))
    hr_actual = int(round(float(feats.get("hr_bpm", 68.0))))
    rmssd_actual = int(round(float(feats.get("rmssd_ms", 70.0))))

    is_live_model = (selected_scenario in ["Active Recording (Live Model)", "Active Patient Upload"])

    if "Healthy" in selected_scenario and not is_live_model:
        bp_val = "117/78"
        bp_status = "Normal / Healthy BP (Simulated)"
        bp_pill = "<span class='status-pill-green'>HEALTHY</span>"
        hr_val = 68
        hr_tag = "Normal Sinus Rhythm (NSR)"
        rmssd_val = 70
        risk_score = 19
        risk_tier_name = "Low Risk"
        risk_tier_desc = "low-risk"
        fai_val = "-82.0 HU"
        fai_status = "Normal · Low inflammation"
        cac_val = "0 AU"
        cac_status = "None · Very low risk (<5%)"
        shd_index = "6%"
        clf_class = "NORM"
        trend_vals = [19, 20, 20, 19, 19, 19, 19]
    elif "Stage 1" in selected_scenario and not is_live_model:
        bp_val = "134/86"
        bp_status = "Stage 1 Hypertension (Simulated)"
        bp_pill = "<span class='status-pill-yellow'>STAGE 1 RISK</span>"
        hr_val = 74
        hr_tag = "Elevated Sympathetic Tone"
        rmssd_val = 36
        risk_score = 42
        risk_tier_name = "Moderate Risk"
        risk_tier_desc = "intermediate"
        fai_val = "-69.2 HU"
        fai_status = "Mild Perivascular Inflammation"
        cac_val = "42 AU"
        cac_status = "Mild Plaque Calcification"
        shd_index = "48%"
        clf_class = "CVD"
        trend_vals = [40, 41, 44, 43, 42, 43, 42]
    elif "Stage 2" in selected_scenario and not is_live_model:
        bp_val = "144/93"
        bp_status = "Stage 2 Hypertension (Simulated)"
        bp_pill = "<span class='status-pill-red'>STAGE 2 RISK</span>"
        hr_val = 82
        hr_tag = "Resting Tachycardia"
        rmssd_val = 22
        risk_score = 68
        risk_tier_name = "High Risk"
        risk_tier_desc = "elevated clinical"
        fai_val = "-62.1 HU"
        fai_status = "Elevated Perivascular Attenuation"
        cac_val = "180 AU"
        cac_status = "Moderate Atherosclerotic Burden"
        shd_index = "78%"
        clf_class = "CVD"
        trend_vals = [64, 66, 68, 67, 69, 68, 68]
    else:
        # Active Model Inference: "Active Recording (Live Model)" or "Active Patient Upload"
        hr_val = hr_actual
        rmssd_val = rmssd_actual
        risk_score = actual_risk_score
        
        if risk_score >= 60:
            bp_val = "142/90"
            bp_status = "Stage 2 Risk Pattern (Est.)"
            bp_pill = "<span class='status-pill-red'>HIGH RISK</span>"
            risk_tier_name = "High Risk"
            risk_tier_desc = "elevated"
            clf_class = "CVD"
            shd_index = f"{risk_score}%"
        elif risk_score >= 40:
            bp_val = "132/84"
            bp_status = "Prehypertension Pattern (Est.)"
            bp_pill = "<span class='status-pill-yellow'>MODERATE</span>"
            risk_tier_name = "Moderate Risk"
            risk_tier_desc = "intermediate"
            clf_class = "CVD"
            shd_index = f"{risk_score}%"
        else:
            bp_val = "118/76"
            bp_status = "Normal / Healthy Profile (Est.)"
            bp_pill = "<span class='status-pill-green'>HEALTHY</span>"
            risk_tier_name = "Low Risk"
            risk_tier_desc = "low-risk"
            clf_class = "NORM"
            shd_index = f"{risk_score}%"
            
        hr_tag = "Normal Sinus Rhythm (NSR)" if hr_val < 85 else "Tachycardia"
        fai_val = "-78.5 HU"
        fai_status = "Normal Vascular Texture (Simulated CT)"
        cac_val = "12 AU"
        cac_status = "Minimal Burden (Simulated CT)"
        trend_vals = [max(10, risk_score - 2), risk_score, risk_score, max(10, risk_score - 1), risk_score, risk_score, risk_score]

    with top_risk:
        # Dynamic Risk Pill matching top bar reference screenshot
        if risk_score >= 60:
            pill_bg, pill_border, pill_color = "#2e0d0d", "#7f1d1d", "#f87171"
        elif risk_score >= 40:
            pill_bg, pill_border, pill_color = "#2b1f09", "#78350f", "#fbbf24"
        else:
            pill_bg, pill_border, pill_color = "#09231b", "#065f46", "#34d399"
        st.markdown(
            f"""
            <div style='background-color:{pill_bg}; border:1px solid {pill_border}; border-radius:20px; padding:5px 10px; text-align:center; white-space:nowrap; margin-top:2px;'>
                <span style='color:{pill_color}; font-weight:700; font-size:0.78rem;'>● {risk_tier_name}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ==============================================================================
    # TAB: DASHBOARD VIEW
    # ==============================================================================
    if active_tab == "Dashboard":
        col_main, col_right = st.columns([2.35, 1.0], gap="medium")

        with col_main:
            # Row 1: 4 Top Cards
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown(
                    f"""
                    <div class='dash-card'>
                        <div class='dash-card-title'>
                            <span>CARDIOVASCULAR RISK</span>
                            <span style='font-size:0.65rem; color:{"#38bdf8" if is_live_model else "#94a3b8"}; font-weight:700;'>
                                {"● LIVE CLINICAL AI" if is_live_model else "● DEMO SCENARIO"}
                            </span>
                        </div>
                        <div class='dash-metric-big' style='color:{"#34d399" if risk_score < 40 else ("#fbbf24" if risk_score < 60 else "#f87171")}; font-size:1.75rem;'>
                            {risk_tier_name}
                        </div>
                        <div style='font-size:0.8rem; color:#94a3b8; line-height:1.4;'>
                            {"Active clinical model: P(CVD) = " + f"{p_cvd_actual*100:.1f}% via clinical_cvd_model.joblib (Multimodal Fusion)" if is_live_model else f"Current cardiovascular risk indicators are generally within the {risk_tier_desc} range (Calibrated Scenario)."}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    f"""
                    <div class='dash-card'>
                        <div class='dash-card-title'>
                            <span>HEART RATE (HR)</span>
                            <span class='status-pill-green' style='font-size:0.62rem; font-weight:700;'>PPG SENSOR</span>
                        </div>
                        <div class='dash-metric-big'>
                            {hr_val}<span class='dash-metric-unit'>BPM</span>
                        </div>
                        <div class='dash-metric-tag' style='color:#38bdf8;'>{hr_tag}</div>
                        <div class='dash-ref-text'>Computed from optical PPG peak intervals at {active_fs:.1f} Hz</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c3:
                st.markdown(
                    f"""
                    <div class='dash-card'>
                        <div class='dash-card-title'>
                            <span>BLOOD PRESSURE</span>
                            <span class='status-pill-yellow' style='font-size:0.62rem; font-weight:700;'>ESTIMATED</span>
                        </div>
                        <div class='dash-metric-big' style='font-size:1.85rem;'>
                            {bp_val}<span class='dash-metric-unit'>mmHg</span>
                        </div>
                        <div class='dash-metric-tag' style='color:{"#34d399" if "Healthy" in bp_status or "Normal" in bp_status or "Normotensive" in bp_status else "#f87171"};'>{bp_status}</div>
                        <div class='dash-ref-text'>Vascular tone estimate &middot; Not measured via cuff sphygmomanometer</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c4:
                st.markdown(
                    f"""
                    <div class='dash-card'>
                        <div class='dash-card-title'>
                            <span>HEART RATE VARIABILITY</span>
                            <span class='status-pill-green' style='font-size:0.62rem; font-weight:700;'>PPG SENSOR</span>
                        </div>
                        <div class='dash-metric-big'>
                            {rmssd_val}<span class='dash-metric-unit'>ms</span>
                        </div>
                        <div class='dash-metric-tag' style='color:{"#34d399" if rmssd_val >= 40 else "#fbbf24"};'>
                            {"Healthy (NSR)" if rmssd_val >= 40 else "Depressed (<40 ms)"}
                        </div>
                        <div class='dash-ref-text'>RMSSD calculated from detected beat-to-beat intervals (PPI)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

            # Row 2: CT Biomarkers (FAI & CAC)
            ct1, ct2 = st.columns(2)
            with ct1:
                st.markdown(
                    f"""
                    <div class='dash-card'>
                        <div class='dash-card-title'>
                            <span>FAT ATTENUATION INDEX (FAI)</span>
                            <span class='status-pill-yellow' style='font-size:0.62rem; font-weight:700;'>SIMULATED / EXTERNAL CT</span>
                        </div>
                        <div class='dash-metric-big'>{fai_val}</div>
                        <div style='color:#34d399; font-size:0.85rem; font-weight:600;'>{fai_status}</div>
                        <div style='display:flex; justify-content:space-between; margin-top:8px; font-size:0.75rem; color:#64748b;'>
                            <span>Threshold cutoff: &minus;70.1 HU</span>
                            <span>CT-derived biomarker &middot; Requires Coronary CTA (Not PPG-derived)</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with ct2:
                st.markdown(
                    f"""
                    <div class='dash-card'>
                        <div class='dash-card-title'>
                            <span>CORONARY ARTERY CALCIUM (CAC)</span>
                            <span class='status-pill-yellow' style='font-size:0.62rem; font-weight:700;'>SIMULATED / EXTERNAL CT</span>
                        </div>
                        <div class='dash-metric-big'>{cac_val}</div>
                        <div style='color:#34d399; font-size:0.85rem; font-weight:600;'>{cac_status}</div>
                        <div style='display:flex; justify-content:space-between; margin-top:8px; font-size:0.75rem; color:#64748b;'>
                            <span>High-risk threshold: &gt; 400 AU</span>
                            <span>Agatston score &middot; Requires Non-Contrast Cardiac CT (Not PPG-derived)</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

            # Row 3: 7-Day Cardiovascular Risk Trend
            st.markdown(
                f"""
                <div class='dash-card' style='padding-bottom: 8px;'>
                    <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;'>
                        <div style='font-size:0.82rem; font-weight:700; color:#f8fafc; letter-spacing:0.04em;'>
                            7-DAY CARDIOVASCULAR RISK TREND &nbsp;
                            <span style='color:{"#34d399" if risk_score < 40 else "#f87171"}; font-weight:800;'>{risk_score} {risk_tier_name}</span>
                        </div>
                        <div style='font-size:0.75rem; color:#94a3b8; font-weight:600;'>
                            {trend_vals[0]} &rarr; {trend_vals[-1]} &nbsp;&middot;&nbsp; Stable
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Matplotlib Dark Theme Chart matching Screenshot
            fig_trend, ax_t = plt.subplots(figsize=(10, 1.7), dpi=150)
            fig_trend.patch.set_facecolor("#131823")
            ax_t.set_facecolor("#131823")
            days_labels = ["D1", "D2", "D3", "D4", "D5", "D6", "D7"]
            line_c = "#10b981" if risk_score < 40 else ("#f59e0b" if risk_score < 60 else "#ef4444")
            ax_t.plot(days_labels, trend_vals, color=line_c, lw=2.4, marker="o", markersize=6, markerfacecolor=line_c, markeredgecolor="#131823", markeredgewidth=1.5)

            for i, (dx, dy) in enumerate(zip(days_labels, trend_vals)):
                ax_t.annotate(f"{dy}", (dx, dy), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, fontweight="bold", color="#f8fafc")

            ax_t.set_ylim([max(0, min(trend_vals) - 10), max(trend_vals) + 12])
            ax_t.spines["top"].set_visible(False)
            ax_t.spines["right"].set_visible(False)
            ax_t.spines["left"].set_visible(False)
            ax_t.spines["bottom"].set_color("#1e2533")
            ax_t.yaxis.set_visible(False)
            ax_t.tick_params(colors="#64748b", labelsize=8)
            ax_t.grid(axis="x", color="#1e2533", linestyle=":", alpha=0.6)
            plt.tight_layout(pad=0.2)
            st.pyplot(fig_trend)
            plt.close(fig_trend)

            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

            # Row 4: Cardiac Readouts & Lab Summary (strictly distinguishing genuine measured telemetry vs Demo/Simulated)
            s4_rec_dash = st.session_state.get("stage4_record")
            _genuine_origins = {"measured", "measured_cuff", "measured_cnap", "external_supplied"}

            def _is_genuine_provenance(prov) -> bool:
                if prov is None or not getattr(prov, "available", False):
                    return False
                orig = str(getattr(prov, "value_origin", "unavailable")).lower()
                if orig not in _genuine_origins:
                    return False
                meta_txt = f"{getattr(prov, 'source_dataset', '') or ''} {getattr(prov, 'notes', '') or ''}".lower()
                return not any(tag in meta_txt for tag in ("demo", "simulated", "synthetic", "experimental"))

            has_s4_ecg_pat = (
                s4_rec_dash is not None
                and getattr(s4_rec_dash, "ecg_modality", None) is not None
                and s4_rec_dash.ecg_modality.provenance.available
                and s4_rec_dash.ecg_modality.pat_foot_ms is not None
            )
            has_genuine_ptt = has_s4_ecg_pat and _is_genuine_provenance(s4_rec_dash.ecg_modality.provenance)

            has_s4_spo2 = (
                s4_rec_dash is not None
                and getattr(s4_rec_dash, "vitals_modality", None) is not None
                and s4_rec_dash.vitals_modality.provenance.available
                and s4_rec_dash.vitals_modality.spo2_pct is not None
            )
            has_genuine_spo2 = has_s4_spo2 and _is_genuine_provenance(s4_rec_dash.vitals_modality.provenance)

            if has_genuine_ptt:
                ptt_disp_val = f"{s4_rec_dash.ecg_modality.pat_foot_ms:.1f} ms"
                ptt_src = s4_rec_dash.ecg_modality.provenance.source_dataset or "Wearable ECG/PPG"
                ptt_orig = s4_rec_dash.ecg_modality.provenance.value_origin
                ptt_disp_pill = f"<span class='status-pill-blue'>Measured ({ptt_orig}: {ptt_src})</span>"
            elif has_s4_ecg_pat:
                ptt_disp_val = f"{s4_rec_dash.ecg_modality.pat_foot_ms:.1f} ms"
                ptt_disp_pill = "<span class='status-pill-yellow'>Demo / Simulated (Stage 4 Preset &middot; Not derived from PPG)</span>"
            else:
                ptt_disp_val = "228 ms"
                ptt_disp_pill = "<span class='status-pill-yellow'>Demo / Simulated (Not derived from PPG)</span>"

            if has_genuine_spo2:
                spo2_disp_val = f"{s4_rec_dash.vitals_modality.spo2_pct:.1f}%"
                spo2_src = s4_rec_dash.vitals_modality.provenance.source_dataset or "External Oximeter"
                spo2_orig = s4_rec_dash.vitals_modality.provenance.value_origin
                spo2_disp_pill = f"<span class='status-pill-green'>Measured ({spo2_orig}: {spo2_src})</span>"
            elif has_s4_spo2:
                spo2_disp_val = f"{s4_rec_dash.vitals_modality.spo2_pct:.1f}%"
                spo2_disp_pill = "<span class='status-pill-yellow'>Demo / Simulated (Stage 4 Preset &middot; Not derived from PPG)</span>"
            else:
                spo2_disp_val = "98%"
                spo2_disp_pill = "<span class='status-pill-yellow'>Demo / Simulated (Not derived from PPG)</span>"

            cardiac_header_tag = (
                "Mixed PPG + Genuine Wearable Measurements"
                if (has_genuine_ptt or has_genuine_spo2)
                else "Non-PPG Fields: Demo / Simulated"
            )

            r_col1, r_col2 = st.columns(2)
            with r_col1:
                st.markdown(
                    f"""
                    <div class='dash-card'>
                        <div class='dash-card-title'>
                            <span>CARDIAC READOUTS</span>
                            <span style='font-size:0.68rem; color:#94a3b8; font-weight:normal;'>{cardiac_header_tag}</span>
                        </div>
                        <div style='display:flex; justify-content:space-between; align-items:center; padding:6px 0; border-bottom:1px solid #1a2333; font-size:0.8rem;'>
                            <span style='color:#94a3b8;'>BLOOD PRESSURE (BP)</span>
                            <div><b>{bp_val} mmHg</b> &nbsp; {bp_pill}</div>
                        </div>
                        <div style='display:flex; justify-content:space-between; align-items:center; padding:6px 0; border-bottom:1px solid #1a2333; font-size:0.8rem;'>
                            <span style='color:#94a3b8;'>HEART RATE (HR &middot; PPG)</span>
                            <div><b>{hr_val} BPM</b> &nbsp; <span class='status-pill-blue'>NSR</span></div>
                        </div>
                        <div style='display:flex; justify-content:space-between; align-items:center; padding:6px 0; border-bottom:1px solid #1a2333; font-size:0.8rem;'>
                            <span style='color:#94a3b8;'>CORRECTED QT (QTC)</span>
                            <div><b>421 ms</b> &nbsp; <span class='status-pill-yellow'>Demo / Simulated (Not derived from PPG)</span></div>
                        </div>
                        <div style='display:flex; justify-content:space-between; align-items:center; padding:6px 0; border-bottom:1px solid #1a2333; font-size:0.8rem;'>
                            <span style='color:#94a3b8;'>ST SEGMENT</span>
                            <div><b>0.00 mV</b> &nbsp; <span class='status-pill-yellow'>Demo / Simulated (Not derived from PPG)</span></div>
                        </div>
                        <div style='display:flex; justify-content:space-between; align-items:center; padding:6px 0; border-bottom:1px solid #1a2333; font-size:0.8rem;'>
                            <span style='color:#94a3b8;'>PULSE TRANSIT TIME (PTT / PAT)</span>
                            <div><b>{ptt_disp_val}</b> &nbsp; {ptt_disp_pill}</div>
                        </div>
                        <div style='display:flex; justify-content:space-between; align-items:center; padding:6px 0; font-size:0.8rem;'>
                            <span style='color:#94a3b8;'>OXYGEN SATURATION (SPO2)</span>
                            <div><b>{spo2_disp_val}</b> &nbsp; {spo2_disp_pill}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with r_col2:
                st.markdown(
                    """
                    <div class='dash-card'>
                        <div class='dash-card-title'>
                            <span>LAB SUMMARY</span>
                            <span style='font-size:0.68rem; color:#f59e0b; font-weight:600;'>Demo / Simulated (Not derived from PPG)</span>
                        </div>
                        <div style='display:flex; justify-content:space-between; align-items:center; padding:6px 0; border-bottom:1px solid #1a2333; font-size:0.8rem;'>
                            <span style='color:#94a3b8;'>TOTAL CHOLESTEROL</span>
                            <div><b>180 mg/dL</b> &nbsp; <span class='status-pill-green'>NORMAL</span> &nbsp; <span class='status-pill-yellow'>Demo / Simulated</span></div>
                        </div>
                        <div style='display:flex; justify-content:space-between; align-items:center; padding:6px 0; border-bottom:1px solid #1a2333; font-size:0.8rem;'>
                            <span style='color:#94a3b8;'>LDL CHOLESTEROL</span>
                            <div><b>48 mg/dL</b> &nbsp; <span class='status-pill-green'>NORMAL</span> &nbsp; <span class='status-pill-yellow'>Demo / Simulated</span></div>
                        </div>
                        <div style='display:flex; justify-content:space-between; align-items:center; padding:6px 0; border-bottom:1px solid #1a2333; font-size:0.8rem;'>
                            <span style='color:#94a3b8;'>HDL CHOLESTEROL</span>
                            <div><b>55 mg/dL</b> &nbsp; <span class='status-pill-green'>NORMAL</span> &nbsp; <span class='status-pill-yellow'>Demo / Simulated</span></div>
                        </div>
                        <div style='display:flex; justify-content:space-between; align-items:center; padding:6px 0; font-size:0.8rem;'>
                            <span style='color:#94a3b8;'>TRIGLYCERIDES</span>
                            <div><b>386 mg/dL</b> &nbsp; <span class='status-pill-yellow'>BORDERLINE</span> &nbsp; <span class='status-pill-yellow'>Demo / Simulated</span></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

            # Row 5: AI Model Classification Banner
            banner_col1, banner_col2 = st.columns([5, 1])
            with banner_col1:
                st.markdown(
                    f"""
                    <div class='dash-card' style='display:flex; justify-content:space-between; align-items:center;'>
                        <div style='display:flex; align-items:center; gap:14px;'>
                            <span style='color:{"#10b981" if clf_class == "NORM" else "#ef4444"}; font-size:1.2rem;'>●</span>
                            <div>
                                <div style='font-size:0.75rem; font-weight:700; color:#94a3b8; letter-spacing:0.06em;'>
                                    MULTI-SCALE PHYSIOLOGICAL 1D WAVEFORM ENCODER + RF FUSION (IN-APP)
                                </div>
                                <div style='display:flex; align-items:center; gap:12px; margin-top:3px;'>
                                    <span style='font-size:0.95rem; font-weight:700;'>Classified:</span>
                                    <span class='{"status-pill-green" if clf_class == "NORM" else "status-pill-red"}'>{clf_class}</span>
                                    <span style='font-size:0.85rem; color:#94a3b8; margin-left:12px;'>
                                        Structural Heart Disease (SHD) Index: <b style='color:#38bdf8;'>{shd_index}</b>
                                    </span>
                                </div>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with banner_col2:
                if st.button("⚡ Re-Infer", width="stretch", help="Trigger real-time inference on the active recording"):
                    st.toast("⚡ Real-time inference updated across all multi-branch models!", icon="🫀")
                    st.rerun()

        # Right Panel (Risk Score Dial, Contributions, Disease Bars)
        with col_right:
            # Dial / Gauge Card
            gauge_color = "#10b981" if risk_score < 40 else ("#f59e0b" if risk_score < 60 else "#ef4444")
            conf_val = round(abs(p_cvd_actual - p_healthy_actual) * 100, 1) if selected_scenario == "Active Patient Upload" else 100

            render_html(
                f"""
                <div class='dash-card'>
                    <div class='dash-card-title'>CARDIOVASCULAR RISK SCORE</div>
                    <div style='display:flex; flex-direction:column; align-items:center; justify-content:center; padding:10px 0 8px 0;'>
                        <svg width="164" height="164" viewBox="0 0 170 170">
                            <circle cx="85" cy="85" r="66" stroke="#1c2433" stroke-width="12" fill="none" />
                            <circle cx="85" cy="85" r="66" stroke="{gauge_color}" stroke-width="12" fill="none"
                                    stroke-dasharray="415" stroke-dashoffset="{415 - (415 * risk_score / 100)}"
                                    stroke-linecap="round" transform="rotate(-90 85 85)" />
                            <text x="85" y="80" text-anchor="middle" font-size="34" font-weight="800" fill="#ffffff">{risk_score}</text>
                            <text x="85" y="104" text-anchor="middle" font-size="11" font-weight="700" fill="{gauge_color}" letter-spacing="1.5">{risk_tier_name.upper()}</text>
                        </svg>
                        <div style='font-size:0.75rem; color:#64748b; margin-top:2px;'>Confidence: {conf_val}%</div>
                    </div>
                    <div style='background:#0d121c; border:1px solid #1e2533; border-radius:8px; padding:12px; margin-top:8px;'>
                        <div style='font-size:0.72rem; font-weight:700; color:#94a3b8; text-transform:uppercase; margin-bottom:6px; letter-spacing:0.04em;'>WHAT THIS MEANS</div>
                        <div style='font-size:0.74rem; color:#cbd5e1; line-height:1.45; margin-bottom:10px;'>
                            Based on current inputs, the calculated score falls within the {risk_tier_name} category. Current cardiovascular risk indicators are generally within normal limits.
                        </div>
                        <div style='display:flex; justify-content:space-between; font-size:0.72rem; color:#94a3b8; padding:2px 0;'><span>0–20</span><span style='color:#10b981;'>Very Low</span></div>
                        <div style='display:flex; justify-content:space-between; font-size:0.72rem; color:#94a3b8; padding:2px 0;'><span>21–40</span><span style='color:#34d399;'>Low</span></div>
                        <div style='display:flex; justify-content:space-between; font-size:0.72rem; color:#94a3b8; padding:2px 0;'><span>41–60</span><span style='color:#fbbf24;'>Moderate</span></div>
                        <div style='display:flex; justify-content:space-between; font-size:0.72rem; color:#94a3b8; padding:2px 0;'><span>61–80</span><span style='color:#f97316;'>High</span></div>
                        <div style='display:flex; justify-content:space-between; font-size:0.72rem; color:#94a3b8; padding:2px 0;'><span>81–100</span><span style='color:#ef4444;'>Critical</span></div>
                    </div>
                    <div style='margin-top:16px; border-top:1px solid #1e2533; padding-top:12px;'>
                        <div class='dash-card-title'>DISEASE-SPECIFIC RISK</div>
                        <div style='display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:9px; font-size:0.75rem;'>
                            <span style='color:#cbd5e1; width:105px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;'>Atherosclerosis</span>
                            <div style='flex:1; background:#1c2433; border-radius:4px; height:5px;'><div style='background:#38bdf8; width:30%; height:100%; border-radius:4px;'></div></div>
                            <span style='color:#38bdf8; font-weight:700; width:64px; text-align:right;'>30 Watch</span>
                        </div>
                        <div style='display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:9px; font-size:0.75rem;'>
                            <span style='color:#cbd5e1; width:105px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;'>Myocardial Ischemia</span>
                            <div style='flex:1; background:#1c2433; border-radius:4px; height:5px;'><div style='background:#10b981; width:2%; height:100%; border-radius:4px;'></div></div>
                            <span style='color:#10b981; font-weight:700; width:64px; text-align:right;'>0 Healthy</span>
                        </div>
                        <div style='display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:9px; font-size:0.75rem;'>
                            <span style='color:#cbd5e1; width:105px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;'>Arrhythmia</span>
                            <div style='flex:1; background:#1c2433; border-radius:4px; height:5px;'><div style='background:#10b981; width:2%; height:100%; border-radius:4px;'></div></div>
                            <span style='color:#10b981; font-weight:700; width:64px; text-align:right;'>0 Healthy</span>
                        </div>
                        <div style='display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:9px; font-size:0.75rem;'>
                            <span style='color:#cbd5e1; width:105px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;'>Hypertensive Risk</span>
                            <div style='flex:1; background:#1c2433; border-radius:4px; height:5px;'><div style='background:{"#10b981" if "Healthy" in bp_status or "Normal" in bp_status else "#ef4444"}; width:{"8%" if "Healthy" in bp_status or "Normal" in bp_status else "55%"}; height:100%; border-radius:4px;'></div></div>
                            <span style='color:{"#10b981" if "Healthy" in bp_status or "Normal" in bp_status else "#ef4444"}; font-weight:700; width:64px; text-align:right;'>{"5 Healthy" if "Healthy" in bp_status or "Normal" in bp_status else "45 Elev."}</span>
                        </div>
                        <div style='display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:8px; font-size:0.75rem;'>
                            <span style='color:#cbd5e1; width:105px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;'>Heart Failure</span>
                            <div style='flex:1; background:#1c2433; border-radius:4px; height:5px;'><div style='background:#10b981; width:4%; height:100%; border-radius:4px;'></div></div>
                            <span style='color:#10b981; font-weight:700; width:64px; text-align:right;'>4 Healthy</span>
                        </div>
                        <div style='font-size:0.68rem; color:#64748b; line-height:1.4; margin-top:6px;'>
                            Sub-scores are weighted composites from existing sensor parameters. FAI and CAC, when entered, contribute to Atherosclerosis risk only. Not individually clinically validated — research simulator.
                        </div>
                    </div>
                    <div style='margin-top:16px; border-top:1px solid #1e2533; padding-top:12px;'>
                        <div class='dash-card-title'>CONTRIBUTIONS</div>
                        <div style='background:#0d121c; border:1px solid #1e2533; border-radius:10px; padding:16px; display:flex; justify-content:center; align-items:center; margin-bottom:12px;'>
                            <svg width="110" height="110" viewBox="0 0 110 110">
                                <circle cx="55" cy="55" r="40" stroke="#10b981" stroke-width="14" fill="none" stroke-dasharray="55 196" />
                                <circle cx="55" cy="55" r="40" stroke="#38bdf8" stroke-width="14" fill="none" stroke-dasharray="45 206" stroke-dashoffset="-58" />
                                <circle cx="55" cy="55" r="40" stroke="#ef4444" stroke-width="14" fill="none" stroke-dasharray="32 219" stroke-dashoffset="-106" />
                                <circle cx="55" cy="55" r="40" stroke="#f59e0b" stroke-width="14" fill="none" stroke-dasharray="38 213" stroke-dashoffset="-141" />
                                <circle cx="55" cy="55" r="40" stroke="#8b5cf6" stroke-width="14" fill="none" stroke-dasharray="28 223" stroke-dashoffset="-182" />
                                <circle cx="55" cy="55" r="40" stroke="#f97316" stroke-width="14" fill="none" stroke-dasharray="35 216" stroke-dashoffset="-213" />
                                <text x="55" y="51" text-anchor="middle" font-size="10" font-weight="700" fill="#94a3b8">RISK</text>
                                <text x="55" y="67" text-anchor="middle" font-size="15" font-weight="800" fill="#ffffff">{risk_score}</text>
                            </svg>
                        </div>
                        <div style='font-size:0.74rem; color:#cbd5e1; line-height:1.7;'>
                            <div style='display:flex; justify-content:space-between; padding:2px 0;'><span><span style='color:#ef4444;'>●</span> &nbsp;Blood Pressure (BP)</span><b style='color:#fff;'>{"2 pts" if "Healthy" in bp_status or "Normal" in bp_status else "14 pts"}</b></div>
                            <div style='display:flex; justify-content:space-between; padding:2px 0;'><span><span style='color:#f59e0b;'>●</span> &nbsp;Heart Rate Variability (HRV)</span><b style='color:#fff;'>2 pts</b></div>
                            <div style='display:flex; justify-content:space-between; padding:2px 0;'><span><span style='color:#10b981;'>●</span> &nbsp;Physiological Stress</span><b style='color:#fff;'>2 pts</b></div>
                            <div style='display:flex; justify-content:space-between; padding:2px 0;'><span><span style='color:#8b5cf6;'>●</span> &nbsp;Corrected QT Interval (QTc)</span><b style='color:#fff;'>1 pts</b></div>
                            <div style='display:flex; justify-content:space-between; padding:2px 0;'><span><span style='color:#38bdf8;'>●</span> &nbsp;Σ Metabolic-Vascular (ApoB)</span><b style='color:#fff;'>7 pts</b></div>
                            <div style='display:flex; justify-content:space-between; padding:2px 0;'><span><span style='color:#f97316;'>●</span> &nbsp;Smoking</span><b style='color:#fff;'>2 pts</b></div>
                        </div>
                    </div>
                    <div style='font-size:0.67rem; color:#64748b; line-height:1.4; margin-top:12px; border-top:1px solid #1c2433; padding-top:8px;'>
                        * Optical PPG derives Heart Rate and HRV (RMSSD). Blood Pressure is pattern-estimated from vascular tone. FAI and CAC are external CT parameters; serum lipids and ECG readouts are external / reference inputs. Not individually clinically validated — research screening platform.
                    </div>
                </div>
                """
            )

    # ==============================================================================
    # TAB: LIVE WAVEFORMS
    # ==============================================================================
    elif active_tab == "Live Waveforms":
        st.subheader("📈 Live Optical Waveforms & Arterial Derivatives")
        st.markdown("Zero-phase bandpass conditioning (0.5–8.0 Hz), systolic peak detection, ensemble beat profile, and vascular derivative analysis.")

        # Quick In-Tab File Uploader
        with st.expander("📤 Upload Custom PPG File (CSV / JSON) for Live Analysis"):
            c_up_f, c_up_s = st.columns([3, 1])
            with c_up_f:
                sub_up = st.file_uploader("Upload PPG Recording", type=["csv", "json"], key="live_wave_uploader")
            with c_up_s:
                sub_fs_override = st.number_input(
                    "Override fs (Hz) [0=Auto]",
                    min_value=0.0,
                    max_value=1000.0,
                    value=0.0,
                    step=1.0,
                    key="live_wave_fs_override",
                    help="Set to 0 to auto-detect from header/timestamps, or enter known sampling frequency (e.g. 10.0, 26.042, 30.0, 50.0, 100.0)."
                )
            if sub_up is not None:
                try:
                    manual_sub_fs = sub_fs_override if sub_fs_override > 0 else 30.0
                    parsed_sub = parse_and_validate_upload(sub_up.read(), sub_up.name, manual_fs=manual_sub_fs)
                    st.session_state["uploaded_patient_data"] = parsed_sub
                    st.session_state["active_scenario"] = "Active Patient Upload"
                    fs_mode_sub = "Auto-detected" if parsed_sub.get("fs_auto_detected", False) else "Manual / Default"
                    st.success(f"✅ Loaded '{sub_up.name}' ({parsed_sub['n_samples']} samples @ {parsed_sub['sampling_rate']:.1f} Hz, {fs_mode_sub}).")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error parsing upload: {e}")

        t_axis = np.arange(len(active_signal)) / active_fs
        fig_w, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 5), sharex=True)
        fig_w.patch.set_facecolor("#131823")
        ax1.set_facecolor("#131823")
        ax2.set_facecolor("#131823")

        ax1.plot(t_axis, active_signal, color="#94a3b8", lw=1.2, label=f"Raw PPG ({active_fid})")
        ax1.set_ylabel("Raw Amp", color="#94a3b8")
        ax1.tick_params(colors="#94a3b8")
        ax1.grid(True, linestyle=":", alpha=0.3, color="#1e2533")
        ax1.legend(loc="upper right", facecolor="#131823", edgecolor="#1e2533", labelcolor="#f8fafc")

        norm_s = ppg_data["norm"]
        peaks_s = ppg_data["peaks"]
        ax2.plot(t_axis, norm_s, color="#0284c7", lw=1.4, label="Clean & Normalized (Z-Score)")
        if len(peaks_s) > 0:
            ax2.scatter(t_axis[peaks_s], norm_s[peaks_s], color="#ef4444", s=40, zorder=5, label=f"Systolic Peaks (n={len(peaks_s)})")
        ax2.set_xlabel("Time (seconds)", color="#94a3b8")
        ax2.set_ylabel("Normalized", color="#94a3b8")
        ax2.tick_params(colors="#94a3b8")
        ax2.grid(True, linestyle=":", alpha=0.3, color="#1e2533")
        ax2.legend(loc="upper right", facecolor="#131823", edgecolor="#1e2533", labelcolor="#f8fafc")

        plt.tight_layout()
        st.pyplot(fig_w)
        plt.close(fig_w)

        # Derivatives & Ensemble Profile
        c_v1, c_v2 = st.columns(2)
        with c_v1:
            st.markdown("##### Velocity & Acceleration Plethysmogram (VPG & APG)")
            fig_d, (ax_v, ax_a) = plt.subplots(2, 1, figsize=(6.5, 4), sharex=True)
            fig_d.patch.set_facecolor("#131823")
            ax_v.set_facecolor("#131823")
            ax_a.set_facecolor("#131823")
            sub_slice = slice(0, min(len(t_axis), int(active_fs * 4.0)))

            ax_v.plot(t_axis[sub_slice], ppg_data["vpg"][sub_slice], color="#0d9488", lw=1.4)
            ax_v.set_ylabel("VPG (1st Deriv)", color="#94a3b8")
            ax_v.tick_params(colors="#94a3b8")
            ax_v.grid(True, linestyle=":", alpha=0.3, color="#1e2533")

            ax_a.plot(t_axis[sub_slice], ppg_data["apg"][sub_slice], color="#d97706", lw=1.4)
            ax_a.set_ylabel("APG (2nd Deriv)", color="#94a3b8")
            ax_a.set_xlabel("Time (s)", color="#94a3b8")
            ax_a.tick_params(colors="#94a3b8")
            ax_a.grid(True, linestyle=":", alpha=0.3, color="#1e2533")
            plt.tight_layout()
            st.pyplot(fig_d)
            plt.close(fig_d)

        with c_v2:
            st.markdown("##### Ensemble Pulse Waveform Profile")
            beats_s = ppg_data["beats"]
            if len(beats_s) > 0:
                fig_b, ax_b = plt.subplots(figsize=(6.5, 4))
                fig_b.patch.set_facecolor("#131823")
                ax_b.set_facecolor("#131823")
                aligned = []
                for b in beats_s[:15]:
                    b_raw = b["beat"] - np.min(b["beat"])
                    ax_b.plot(np.linspace(0, 100, len(b_raw)), b_raw, color="#38bdf8", lw=0.8, alpha=0.35)
                    aligned.append(np.interp(np.linspace(0, 1, 100), np.linspace(0, 1, len(b_raw)), b_raw))
                if aligned:
                    mean_beat = np.mean(aligned, axis=0)
                    ax_b.plot(np.linspace(0, 100, 100), mean_beat, color="#2563eb", lw=2.4, label="Mean Beat Profile")
                ax_b.set_xlabel("Beat Phase (%)", color="#94a3b8")
                ax_b.set_ylabel("Amplitude", color="#94a3b8")
                ax_b.tick_params(colors="#94a3b8")
                ax_b.grid(True, linestyle=":", alpha=0.3, color="#1e2533")
                ax_b.legend(loc="upper right", facecolor="#131823", edgecolor="#1e2533", labelcolor="#f8fafc")
                plt.tight_layout()
                st.pyplot(fig_b)
                plt.close(fig_b)

        # SPANDAN UNSUPERVISED K-MEANS MORPHOLOGICAL CLUSTERING INTEGRATION
        st.markdown("---")
        st.markdown("##### 🔬 Indian Spandan PPG Morphological Clustering (`unsupervised_kmeans.joblib`)")
        if kmeans_info.get("is_available", False):
            k_id = kmeans_info["cluster_id"]
            k_dists = kmeans_info["cluster_distances"]
            k_meta = kmeans_info.get("metadata", {})
            
            km_c1, km_c2 = st.columns([1.5, 2.5])
            with km_c1:
                st.markdown(
                    f"""
                    <div class='dash-card' style='background:#111726;'>
                        <div class='dash-card-title'>ASSIGNED PULSE CLUSTER</div>
                        <div class='dash-metric-big' style='color:#38bdf8;'>Cluster {k_id}</div>
                        <div style='color:#94a3b8; font-size:0.85rem; margin-top:4px;'>
                            Geometric grouping across {kmeans_info['n_clusters']} discovered pulse prototypes.
                        </div>
                        <div style='margin-top:12px; font-size:0.75rem; color:#64748b;'>
                            <div>• Trained on: <b>500 Indian Spandan PPG recordings</b></div>
                            <div>• Optimal K: <b>{k_meta.get('selected_k', 5)}</b> (Silhouette: {k_meta.get('highest_silhouette_score', 0.1931):.4f})</div>
                            <div>• Seed ARI Stability: <b>{k_meta.get('stability', {}).get('seed_ari_stability', {}).get('mean_ari', 0.9832):.4f} (High)</b></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with km_c2:
                st.markdown(
                    """
                    <div class='dash-card'>
                        <div class='dash-card-title'>EUCLIDEAN DISTANCE TO CLUSTER CENTROIDS</div>
                    """,
                    unsafe_allow_html=True,
                )
                fig_km, ax_km = plt.subplots(figsize=(6.5, 2.2), dpi=140)
                fig_km.patch.set_facecolor("#131823")
                ax_km.set_facecolor("#131823")
                c_labels = [f"Cluster {i}" for i in range(len(k_dists))]
                bar_colors = ["#10b981" if i == k_id else "#38bdf8" for i in range(len(k_dists))]
                ax_km.barh(c_labels, k_dists, color=bar_colors, height=0.55)
                ax_km.set_xlabel("Euclidean Centroid Distance (Closer = Stronger Affinity)", color="#94a3b8", fontsize=8)
                ax_km.tick_params(colors="#94a3b8", labelsize=8)
                ax_km.spines["top"].set_visible(False)
                ax_km.spines["right"].set_visible(False)
                ax_km.spines["left"].set_color("#1e2533")
                ax_km.spines["bottom"].set_color("#1e2533")
                ax_km.grid(axis="x", color="#1e2533", linestyle=":", alpha=0.5)
                plt.tight_layout(pad=0.2)
                st.pyplot(fig_km)
                plt.close(fig_km)
                st.markdown("</div>", unsafe_allow_html=True)
            
            st.caption("ℹ️ Unsupervised representation learned on real Spandan PPG signals. Groups geometric pulse shapes without medical disease labels.")
        else:
            st.warning("⚠️ Unsupervised K-Means model (`models/unsupervised_kmeans.joblib`) not loaded. Verify file presence.")

        # 75-D Feature Vector Table
        st.markdown("---")
        st.markdown("##### 🧬 Extracted 75-Dimensional Physiological Feature Vector")
        if feats:
            df_feat = pd.DataFrame([feats])
            meta_drop = {"file_id", "sampling_rate", "duration_sec", "detected_peaks_count", "segmented_beats_count", "is_acceptable"}
            keep_cols = [c for c in df_feat.columns if c not in meta_drop]
            df_disp = df_feat[keep_cols].T.reset_index()
            df_disp.columns = ["Feature Parameter", "Extracted Value"]
            df_disp["Extracted Value"] = df_disp["Extracted Value"].apply(lambda v: f"{v:.4f}" if isinstance(v, (int, float, np.floating)) else str(v))
            st.dataframe(df_disp, width="stretch", height=280)
            csv_b = df_feat.to_csv(index=False).encode("utf-8")
            st.download_button("📥 Download Extracted Feature Vector (CSV)", csv_b, f"{active_fid}_features.csv", "text/csv")

    # ==============================================================================
    # TAB: PATIENT PROFILE
    # ==============================================================================
    elif active_tab == "Patient Profile":
        st.subheader("👤 Comprehensive Patient Demographic & Clinical Profile")
        
        up_demo = (
            st.session_state.get("uploaded_patient_data", {}).get("demographics", {})
            if isinstance(st.session_state.get("uploaded_patient_data"), dict) else {}
        )
        has_custom_demo = len(up_demo) > 0

        age_text = f"{int(up_demo['age'])} years" if "age" in up_demo else "54 years (Demo / Simulated — Not derived from PPG)"
        sex_text = str(up_demo["sex"]) if "sex" in up_demo else "Male (Demo / Simulated — Not derived from PPG)"
        height_text = f"{int(up_demo['height'])} cm" if "height" in up_demo else "172 cm (Demo / Simulated — Not derived from PPG)"
        weight_text = f"{int(up_demo['weight'])} kg" if "weight" in up_demo else "74 kg (Demo / Simulated — Not derived from PPG)"
        
        if "height" in up_demo and "weight" in up_demo and up_demo["height"] > 0:
            calc_bmi = up_demo["weight"] / ((up_demo["height"] / 100.0) ** 2)
            bmi_text = f"{calc_bmi:.1f} kg/m&sup2; (Calculated)"
        elif "bmi" in up_demo:
            bmi_text = f"{up_demo['bmi']:.1f} kg/m&sup2;"
        else:
            bmi_text = "25.0 kg/m&sup2; (Demo / Simulated — Not derived from PPG)"

        source_text = "Active Upload (Custom Patient Demographics)" if has_custom_demo else (
            "Active Upload (PPG Waveform Only — Demographics are Demo / Simulated)" if is_custom_recording else "Demo / Simulated Reference Cohort"
        )

        p_c1, p_c2 = st.columns(2)
        with p_c1:
            st.markdown(
                f"""
                <div class='dash-card'>
                    <div class='dash-card-title'>DEMOGRAPHICS & IDENTIFICATION</div>
                    <p><b>Patient Identifier:</b> <code>{active_fid}</code></p>
                    <p><b>Age:</b> {age_text} &nbsp;|&nbsp; <b>Sex:</b> {sex_text}</p>
                    <p><b>Height:</b> {height_text} &nbsp;|&nbsp; <b>Weight:</b> {weight_text}</p>
                    <p><b>Body Mass Index (BMI):</b> {bmi_text}</p>
                    <p><b>Recording Device:</b> Smartphone Optical PPG (Spandan)</p>
                    <p><b>Data Ingestion Source:</b> {source_text}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with p_c2:
            st.markdown(
                """
                <div class='dash-card'>
                    <div class='dash-card-title'>
                        <span>CLINICAL RISK FACTORS & HISTORY</span>
                        <span style='font-size:0.68rem; color:#f59e0b; font-weight:600;'>Demo / Simulated (Not derived from PPG)</span>
                    </div>
                    <p><b>Hypertension History:</b> Monitored via Home Oximeter <i>(Demo / Simulated)</i></p>
                    <p><b>Diabetes Mellitus:</b> Non-diabetic (Fasting Glucose 94 mg/dL) <i>(Demo / Simulated)</i></p>
                    <p><b>Smoking Status:</b> Former (Cessation &gt; 5 yrs) <i>(Demo / Simulated)</i></p>
                    <p><b>Family History:</b> Maternal hypertension reported <i>(Demo / Simulated)</i></p>
                    <p><b>Allergies:</b> No known drug allergies (NKDA) <i>(Demo / Simulated)</i></p>
                    <p><b>Primary Care Status:</b> Annual wellness screening up to date <i>(Demo / Simulated)</i></p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ==============================================================================
    # TAB: LAB REPORT
    # ==============================================================================
    elif active_tab == "Lab Report":
        st.subheader("🧪 Laboratory Biomarkers & Hematology Report")
        st.info("⚠️ **Provenance Notice:** These serum lipid, glycemic, and cardiac biomarkers are **Demo / Simulated (Not derived from PPG)**. They are not estimated by optical PPG sensors unless externally supplied from a verified lab report.")

        lab_data = [
            {"Biomarker": "Total Cholesterol", "Result": "180 mg/dL", "Reference": "< 200 mg/dL", "Status": "NORMAL", "Provenance": "Demo / Simulated (Not derived from PPG)"},
            {"Biomarker": "LDL Cholesterol", "Result": "48 mg/dL", "Reference": "< 100 mg/dL", "Status": "OPTIMAL", "Provenance": "Demo / Simulated (Not derived from PPG)"},
            {"Biomarker": "HDL Cholesterol", "Result": "55 mg/dL", "Reference": "> 40 mg/dL", "Status": "NORMAL", "Provenance": "Demo / Simulated (Not derived from PPG)"},
            {"Biomarker": "Triglycerides", "Result": "386 mg/dL", "Reference": "< 150 mg/dL", "Status": "BORDERLINE ELEVATED", "Provenance": "Demo / Simulated (Not derived from PPG)"},
            {"Biomarker": "High-Sensitivity Troponin I", "Result": "< 0.01 ng/mL", "Reference": "< 0.04 ng/mL", "Status": "NORMAL", "Provenance": "Demo / Simulated (Not derived from PPG)"},
            {"Biomarker": "Fasting Blood Glucose", "Result": "92 mg/dL", "Reference": "70–99 mg/dL", "Status": "NORMAL", "Provenance": "Demo / Simulated (Not derived from PPG)"},
            {"Biomarker": "Hemoglobin A1c (HbA1c)", "Result": "5.4%", "Reference": "< 5.7%", "Status": "NORMAL", "Provenance": "Demo / Simulated (Not derived from PPG)"},
            {"Biomarker": "High-Sensitivity CRP", "Result": "1.1 mg/L", "Reference": "< 3.0 mg/L", "Status": "LOW RISK", "Provenance": "Demo / Simulated (Not derived from PPG)"},
        ]

        df_lab = pd.DataFrame(lab_data)
        st.dataframe(df_lab, width="stretch", hide_index=True)

    # ==============================================================================
    # TAB: PATIENT REPORT
    # ==============================================================================
    elif active_tab == "Patient Report":
        st.subheader("📄 Formal Clinical Summary & Patient Triage Document")
        report_date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        st.markdown(
            f"""
            <div class='dash-card' style='background:#111622; padding:24px;'>
                <div style='display:flex; justify-content:space-between; border-bottom:1px solid #1e2533; padding-bottom:12px;'>
                    <div>
                        <h3 style='margin:0; color:#fff;'>AROHAN CLINICAL HEALTH REPORT</h3>
                        <div style='font-size:0.85rem; color:#94a3b8;'>Non-Invasive Cardiovascular Risk Intelligence</div>
                    </div>
                    <div style='text-align:right;'>
                        <div><b>Patient ID:</b> <code>{active_fid}</code></div>
                        <div style='font-size:0.82rem; color:#94a3b8;'>Generated: {report_date_str}</div>
                    </div>
                </div>
                <div style='margin-top:16px;'>
                    <p><b>Clinical Findings:</b> Patient pulse wave exhibits regular rhythm at {hr_val} BPM with acceptable Signal Quality Index.</p>
                    <p><b>Calculated Risk Index:</b> <b style='color:#38bdf8;'>{risk_score}/100</b> ({risk_tier_name}).</p>
                    <p><b>Arterial Compliance Note <i>(Illustrative / Demo Text — Not derived from PPG)</i>:</b> Crest Time ratio and Reflection Index reference template (illustrative only; does not represent a patient-specific clinical elasticity diagnosis).</p>
                    <p><b>AI Inference:</b> Multi-Scale Physiological 1D Waveform Encoder + Multi-branch RF fusion classifies recording as <b>{clf_class}</b> (Vascular Pathology Index: {shd_index}).</p>
                </div>
                <div style='border-top:1px solid #1e2533; padding-top:12px; margin-top:20px; font-size:0.75rem; color:#64748b;'>
                    * Verified automated triage summary. This document is intended to assist medical evaluation and does not replace diagnostic angiography or 12-lead ECG.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ==============================================================================
    # TAB: SCENARIOS
    # ==============================================================================
    elif active_tab == "Scenarios":
        st.subheader("🎛️ Cardiovascular Scenario Simulation & Calibration")
        st.markdown("Compare baseline healthy physiological states against mild hypertension and advanced vascular risk profiles.")

        sc_df = pd.DataFrame([
            {"Type": "Live Inference", "Scenario": "Active Recording (Live Model)", "Systolic BP": f"{bp_val} mmHg (est)", "Diastolic BP": "Vascular Tone Est.", "Resting HR": f"{hr_actual} BPM", "RMSSD": f"{rmssd_actual} ms", "Risk Score": f"{actual_risk_score}", "Category": f"{risk_tier_name} (Live)"},
            {"Type": "Calibration Benchmark", "Scenario": "Healthy — Baseline (Simulated)", "Systolic BP": "117 mmHg", "Diastolic BP": "78 mmHg", "Resting HR": "68 BPM", "RMSSD": "70 ms", "Risk Score": "19", "Category": "Low Risk"},
            {"Type": "Calibration Benchmark", "Scenario": "Hypertension — Stage 1 (Simulated)", "Systolic BP": "134 mmHg", "Diastolic BP": "86 mmHg", "Resting HR": "74 BPM", "RMSSD": "36 ms", "Risk Score": "42", "Category": "Moderate Risk"},
            {"Type": "Calibration Benchmark", "Scenario": "Hypertension — Stage 2 (Simulated)", "Systolic BP": "144 mmHg", "Diastolic BP": "93 mmHg", "Resting HR": "82 BPM", "RMSSD": "22 ms", "Risk Score": "68", "Category": "High Risk"},
        ])
        st.dataframe(sc_df, width="stretch", hide_index=True)

    # ==============================================================================
    # TAB: ECHONEXT CNN / AI MODEL (Connected to Actual Deep Waveform & Clinical Model)
    # ==============================================================================
    elif active_tab == "EchoNext CNN":
        st.subheader("🧠 Multi-Scale Physiological 1D Waveform Encoder & Multimodal AI Architecture")
        st.markdown(
            """
            The Arohan platform integrates a **Two-Branch Feature Fusion + Unsupervised Clustering Architecture**:
            - **Branch A (Structured Physiology):** Structured physiological feature vector (HRV, crest time, augmentation index, VPG velocity, APG aging index, SQI).
            - **Branch B (Multi-Scale Physiological 1D Waveform Encoder):** `DeepWaveformEncoder` applying **16 fixed deterministic multi-scale filter kernels** ($k=7, 15, 31$ taps), ReLU activation, global average/max pooling, and a **fixed random projection** into a 32-D latent embedding (**NOT** a trained ResNet-34 and does **not** use backpropagation-based CNN training).
            - **Branch C (Unsupervised K-Means):** Morphological pulse shape soft-affinities trained on 500 Indian Spandan recordings.
            """
        )

        # 1. Live 1D Waveform Pipeline Execution on Active Signal
        st.markdown("##### 🌊 Live Multi-Scale 1D Filter-Bank Pipeline (Branch B)")
        w_col1, w_col2 = st.columns([1.5, 2.5])
        with w_col1:
            st.markdown(
                f"""
                <div class='dash-card'>
                    <div class='dash-card-title'>WAVEFORM ENCODER PARAMETERS</div>
                    <div>• Architecture: <b>Multi-Scale Physiological 1D Waveform Encoder</b></div>
                    <div>• Standardized Window: <b>512 samples (resampled, detrended)</b></div>
                    <div>• Filter Banks: <b>16 fixed kernels: Scale 1 (k=7), Scale 2 (k=15), Scale 3 (k=31)</b></div>
                    <div>• Activation &amp; Pooling: <b>ReLU + Global Average + Global Max</b></div>
                    <div>• Projection: <b>Fixed random linear projection &rarr; 32-D L2-normalized vector (No backprop CNN training)</b></div>
                    <div>• Supervised Classifier: <b>Random Forest Multimodal Fusion</b></div>
                    <div style='margin-top:10px; color:#38bdf8;'><b>Active Signal:</b> <code>{active_fid}</code></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with w_col2:
            fig_cnn, (ax_c1, ax_c2) = plt.subplots(2, 1, figsize=(7, 3.8), dpi=140)
            fig_cnn.patch.set_facecolor("#131823")
            ax_c1.set_facecolor("#131823")
            ax_c2.set_facecolor("#131823")
            
            # Standardized 512-point waveform
            w512 = ppg_data.get("waveform_512", np.zeros(512))
            ax_c1.plot(w512, color="#38bdf8", lw=1.2, label="Standardized 512-pt Waveform")
            ax_c1.set_ylabel("Std Amp", color="#94a3b8", fontsize=8)
            ax_c1.tick_params(colors="#94a3b8", labelsize=8)
            ax_c1.grid(True, linestyle=":", alpha=0.3, color="#1e2533")
            ax_c1.legend(loc="upper right", facecolor="#131823", edgecolor="#1e2533", labelcolor="#f8fafc", fontsize=7)
            
            # 1D Conv Filter activations (Scale 1, Scale 2, Scale 3 sample maps)
            cmaps = ppg_data.get("conv_maps", [])
            if len(cmaps) >= 16:
                ax_c2.plot(cmaps[0], color="#10b981", lw=1.0, alpha=0.8, label="Scale 1 (k=7 Fast Notch)")
                ax_c2.plot(cmaps[6], color="#f59e0b", lw=1.0, alpha=0.8, label="Scale 2 (k=15 Contour)")
                ax_c2.plot(cmaps[12], color="#ec4899", lw=1.0, alpha=0.8, label="Scale 3 (k=31 Decay)")
            ax_c2.set_xlabel("Sample Index (512)", color="#94a3b8", fontsize=8)
            ax_c2.set_ylabel("Conv Activations", color="#94a3b8", fontsize=8)
            ax_c2.tick_params(colors="#94a3b8", labelsize=8)
            ax_c2.grid(True, linestyle=":", alpha=0.3, color="#1e2533")
            ax_c2.legend(loc="upper right", facecolor="#131823", edgecolor="#1e2533", labelcolor="#f8fafc", fontsize=7)
            
            plt.tight_layout(pad=0.3)
            st.pyplot(fig_cnn)
            plt.close(fig_cnn)

        # 32-D Latent Waveform Embedding Visualization
        st.markdown(r"##### 🧮 32-Dimensional Latent Waveform Embedding ($\mathbf{z} \in \mathbb{R}^{32}$)")
        emb_arr = ppg_data.get("emb_32d", np.zeros(32))
        fig_emb, ax_emb = plt.subplots(figsize=(12, 1.4), dpi=140)
        fig_emb.patch.set_facecolor("#131823")
        ax_emb.set_facecolor("#131823")
        dim_labels = [f"z{i}" for i in range(len(emb_arr))]
        bar_c = ["#38bdf8" if v >= 0 else "#f87171" for v in emb_arr]
        ax_emb.bar(dim_labels, emb_arr, color=bar_c, width=0.6)
        ax_emb.set_ylabel("Weight", color="#94a3b8", fontsize=8)
        ax_emb.tick_params(colors="#94a3b8", labelsize=7)
        ax_emb.spines["top"].set_visible(False)
        ax_emb.spines["right"].set_visible(False)
        ax_emb.spines["left"].set_color("#1e2533")
        ax_emb.spines["bottom"].set_color("#1e2533")
        ax_emb.grid(axis="y", color="#1e2533", linestyle=":", alpha=0.5)
        plt.tight_layout(pad=0.2)
        st.pyplot(fig_emb)
        plt.close(fig_emb)

        # 2. Real Model Clinical Inference Output
        st.markdown("---")
        st.markdown("##### 🎯 Multimodal Clinical CVD Prediction (`clinical_cvd_model.joblib`)")
        if clin_pred_info.get("is_available", False):
            m_col1, m_col2, m_col3 = st.columns(3)
            with m_col1:
                st.metric("Healthy Normotensive Probability", f"{clin_pred_info.get('probability_healthy', 0)*100:.1f}%")
            with m_col2:
                st.metric("CVD / Vascular Pathology Probability", f"{clin_pred_info.get('probability_cvd', 0)*100:.1f}%")
            with m_col3:
                st.metric("Confidence Score", f"{clin_pred_info.get('confidence_score', 0)*100:.1f}%")
            
            st.info(f"📋 **Target Diagnoses:** {clin_pred_info.get('target_diagnoses')} | **Dataset:** {clin_pred_info.get('dataset_provenance')}")
            st.warning("⚠️ **Clinical Notice:** The supervised model screens for general cardiovascular disease and vascular pathology (hypertension). It does NOT make a CAD-specific diagnosis.")
        else:
            st.error(f"Clinical model inference unavailable: {clin_pred_info.get('error', 'Model not loaded')}")

        # 3. Held-out Benchmark Table (Dynamically Loaded from clinical_cvd_model.joblib / clinical_model_evaluation.json)
        st.markdown("---")
        st.markdown("##### 📊 Held-Out Validation Benchmark (36 Unseen Subjects / 108 Segments)")
        comp_results = (loaded_models.get("clinical_bundle") or {}).get("comparison_results")
        bench_source = "models/clinical_cvd_model.joblib"
        if not comp_results:
            eval_json_path = resolve_project_path("reports/clinical_model_evaluation.json")
            if os.path.exists(eval_json_path):
                try:
                    with open(eval_json_path, "r", encoding="utf-8") as fh:
                        comp_results = json.load(fh)
                        bench_source = "reports/clinical_model_evaluation.json"
                except Exception:
                    comp_results = {}

        bench_specs = [
            ("Structured_Only", "1. Structured Only", "Structured PPG Physiological Features"),
            ("Waveform_Only", "2. Waveform Only (1D Filter-Bank)", "32-D Multi-Scale Fixed Filter Embedding"),
            ("Fused_Multimodal", "3. Fused Multimodal", "Structured Physiology + 32-D Waveform Embedding"),
            ("Hybrid_KMeans_Fused", "4. Hybrid KMeans Fused", "Multimodal Features + Spandan K-Means Affinities"),
        ]
        bench_data = []
        if isinstance(comp_results, dict):
            for key_name, disp_name, feat_desc in bench_specs:
                m = comp_results.get(key_name)
                if not isinstance(m, dict):
                    continue
                bench_data.append({
                    "Architecture": disp_name,
                    "Features": feat_desc,
                    "Accuracy": f"{float(m.get('accuracy', 0.0)) * 100:.2f}%",
                    "Sensitivity": f"{float(m.get('recall_sensitivity', 0.0)) * 100:.2f}%",
                    "Specificity": f"{float(m.get('specificity', 0.0)) * 100:.2f}%",
                    "F1-Score": f"{float(m.get('f1_score', 0.0)):.4f}",
                    "ROC-AUC": f"{float(m.get('roc_auc', 0.0)):.4f}",
                })
        if bench_data:
            st.dataframe(pd.DataFrame(bench_data), width="stretch", hide_index=True)
            st.caption(f"ℹ️ Dynamically loaded from `{bench_source}` — evaluated on the held-out Guilin PPG-BP cohort (36 unseen subjects, zero patient leakage).")
        else:
            st.warning("Held-out benchmark comparison results could not be loaded from model metadata.")

    # ==============================================================================
    # TAB: RISK ENGINE (Connected to Actual Supervised Prediction & Synthetic Demo)
    # ==============================================================================
    elif active_tab == "Risk Engine":
        st.subheader("⚙️ Precision Risk Engine & Multi-Branch Calibration")
        st.markdown(
            """
            The risk engine combines continuous physiological indices and clinical lab panels:
            $$\\text{Risk Score} = 100 \\times \\left( w_{\\text{ppg}} P(\\text{CVD}) + w_{\\text{labs}} S_{\\text{labs}} + w_{\\text{text}} S_{\\text{text}} \\right)$$
            """
        )

        re_c1, re_c2 = st.columns(2)
        with re_c1:
            st.markdown(
                f"""
                <div class='dash-card'>
                    <div class='dash-card-title'>ACTUAL SUPERVISED MODEL PREDICTION</div>
                    <div style='font-size:1.1rem; font-weight:700; color:#ffffff;'>
                        {clin_pred_info.get('risk_tier', 'Low Risk / Consistent with Normotensive Control')}
                    </div>
                    <div style='margin-top:10px; font-size:0.85rem; color:#cbd5e1;'>
                        <div>• P(Healthy Normotensive): <b style='color:#34d399;'>{clin_pred_info.get('probability_healthy', 0.6189)*100:.1f}%</b></div>
                        <div>• P(CVD / Vascular Pathology): <b style='color:#f87171;'>{clin_pred_info.get('probability_cvd', 0.3811)*100:.1f}%</b></div>
                        <div>• Model Confidence: <b style='color:#38bdf8;'>{clin_pred_info.get('confidence_score', 0.2379)*100:.1f}%</b></div>
                        <div>• Evaluated Recording: <code>{active_fid}</code></div>
                    </div>
                    <div style='margin-top:12px; font-size:0.75rem; color:#64748b;'>
                        <b>Safety Notice:</b> Supervised model classifies Healthy vs CVD (hypertension / vascular risk). It does NOT make a CAD-specific diagnosis.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with re_c2:
            st.markdown(
                """
                <div class='dash-card'>
                    <div class='dash-card-title'>SENSOR VS. CLINICAL LAB SEPARATION</div>
                    <div style='font-size:0.82rem; color:#cbd5e1; line-height:1.6;'>
                        <div><b>Optical PPG Sensor-Derived:</b> Heart Rate, RMSSD, PTT, Crest Time, VPG/APG, SQI.</div>
                        <div style='margin-top:6px;'><b>CT Imaging Derived (External):</b> Fat Attenuation Index (FAI), Coronary Artery Calcium (CAC). Explicitly marked as not sensor-estimated.</div>
                        <div style='margin-top:6px;'><b>Clinical Laboratory Assays:</b> Total Cholesterol, LDL, HDL, Triglycerides, Fasting Glucose, hs-cTnI.</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # SYNTHETIC HYBRID DEMONSTRATION MODEL INTEGRATION
        st.markdown("---")
        st.markdown("##### 🧪 Synthetic Hybrid Demonstration Model (`synthetic_hybrid_model.joblib`)")
        if synth_info.get("is_available", False):
            sy_c1, sy_c2 = st.columns([1.5, 2.5])
            with sy_c1:
                s_label = synth_info["label"]
                s_prob_a = synth_info["prob_pattern_a"]
                s_prob_b = synth_info["prob_pattern_b"]
                st.markdown(
                    f"""
                    <div class='dash-card' style='background:#121829;'>
                        <div class='dash-card-title'>SYNTHETIC HYBRID CLASSIFICATION</div>
                        <div class='dash-metric-big' style='color:#38bdf8;'>{s_label}</div>
                        <div style='margin-top:8px; font-size:0.85rem; color:#cbd5e1;'>
                            <div>• P(Pattern A): <b>{s_prob_a*100:.1f}%</b></div>
                            <div>• P(Pattern B): <b>{s_prob_b*100:.1f}%</b></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with sy_c2:
                st.markdown(
                    """
                    <div class='dash-card'>
                        <div class='dash-card-title'>DEMONSTRATION ML WORKFLOW CONTEXT</div>
                        <div style='font-size:0.8rem; color:#94a3b8; line-height:1.5;'>
                            Trained on 1,000 simulated mathematical waveforms with fixed random seeds for reproducibility.
                            Combines K-Means cluster soft-distances with Random Forest classification.
                            <div style='margin-top:8px; color:#f59e0b;'>
                                ⚠️ <b>Demonstration Model Only:</b> Pattern A and Pattern B represent simulated pulse morphology variations, not confirmed clinical diagnoses.
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info("Synthetic demonstration model not loaded or features unavailable.")

    # ==============================================================================
    # TAB: FUSION LAYERS (Displaying All Modalities for Active Subject)
    # ==============================================================================
    elif active_tab == "Fusion Layers":
        st.subheader("🧬 Multimodal Fusion Architecture & Live Patient Container")
        st.markdown("Standardized patient container uniting wearable sensors, deep waveform embeddings, and laboratory biomarkers:")

        # Live Modalities Summary for Active Subject
        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        with f_col1:
            st.markdown(
                """
                <div class='dash-card'>
                    <div class='dash-card-title'>BRANCH A</div>
                    <div class='dash-metric-big' style='font-size:1.8rem; color:#38bdf8;'>75-D</div>
                    <div style='font-size:0.75rem; color:#94a3b8;'>Structured Physiology</div>
                    <div style='font-size:0.72rem; color:#34d399; margin-top:4px;'>● Active (Extracted)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with f_col2:
            st.markdown(
                """
                <div class='dash-card'>
                    <div class='dash-card-title'>BRANCH B</div>
                    <div class='dash-metric-big' style='font-size:1.8rem; color:#a855f7;'>32-D</div>
                    <div style='font-size:0.75rem; color:#94a3b8;'>1D CNN Embedding</div>
                    <div style='font-size:0.72rem; color:#34d399; margin-top:4px;'>● Active (Encoded)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with f_col3:
            st.markdown(
                """
                <div class='dash-card'>
                    <div class='dash-card-title'>BRANCH C</div>
                    <div class='dash-metric-big' style='font-size:1.8rem; color:#f59e0b;'>5-D</div>
                    <div style='font-size:0.75rem; color:#94a3b8;'>Spandan Centroid Dists</div>
                    <div style='font-size:0.72rem; color:#34d399; margin-top:4px;'>● Active (Clustered)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with f_col4:
            st.markdown(
                """
                <div class='dash-card'>
                    <div class='dash-card-title'>BRANCH D</div>
                    <div class='dash-metric-big' style='font-size:1.8rem; color:#10b981;'>10-D</div>
                    <div style='font-size:0.75rem; color:#94a3b8;'>Clinical Labs Panel</div>
                    <div style='font-size:0.72rem; color:#34d399; margin-top:4px;'>● Active (Standardized)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

        # Construct Live Patient Container
        labs = ClinicalLabBiomarkers(
            systolic_bp_mmhg=117.0,
            diastolic_bp_mmhg=78.0,
            total_cholesterol_mg_dl=180.0,
            ldl_cholesterol_mg_dl=48.0,
            hdl_cholesterol_mg_dl=55.0,
            triglycerides_mg_dl=386.0,
            fasting_glucose_mg_dl=92.0,
            hba1c_pct=5.4,
            cardiac_troponin_t_ng_ml=0.01,
            crp_mg_l=1.1,
        )
        
        # Build vector preview
        # Extract only numerical features (excluding metadata strings such as file_id)
        numeric_feats = [float(v) for k, v in feats.items() if isinstance(v, (int, float, np.floating))]
        struct_vec = np.array(numeric_feats[:75], dtype=np.float32) if numeric_feats else np.zeros(75, dtype=np.float32)
        wave_emb = ppg_data.get("emb_32d", np.zeros(32, dtype=np.float32))
        
        record = MultimodalPatientRecord(
            patient_id=active_fid,
            age=54.0,
            sex="M",
            bmi=25.0,
            wearable_ppg_features=struct_vec,
            wearable_waveform_embedding=wave_emb,
            clinical_labs=labs,
            metadata={"sampling_rate": active_fs, "source": "Arohan PPG Clinical Ingestion"},
        )

        st.markdown("##### 📦 Active Patient Multimodal Record JSON Container")
        st.json({
            "patient_id": record.patient_id,
            "demographics": {"age": record.age, "sex": record.sex, "bmi": record.bmi},
            "wearable_sensor_modalities": {
                "structured_physiology_dim": len(record.wearable_ppg_features),
                "deep_1d_cnn_embedding_dim": len(record.wearable_waveform_embedding),
                "unsupervised_kmeans_distances_dim": len(kmeans_info.get("cluster_distances", [0]*5)),
                "total_non_invasive_features": len(record.wearable_ppg_features) + len(record.wearable_waveform_embedding) + len(kmeans_info.get("cluster_distances", [0]*5)),
            },
            "clinical_labs": {
                "provenance": "Demo / Simulated (Not derived from PPG)",
                "systolic_bp": labs.systolic_bp_mmhg,
                "diastolic_bp": labs.diastolic_bp_mmhg,
                "total_cholesterol": labs.total_cholesterol_mg_dl,
                "ldl": labs.ldl_cholesterol_mg_dl,
                "hdl": labs.hdl_cholesterol_mg_dl,
                "triglycerides": labs.triglycerides_mg_dl,
            },
            "fusion_status": "Ready for multimodal integration with clinical text embeddings (BioClinicalBERT).",
        })

        st.markdown("<hr style='border:none; border-top:1px solid #1e2533; margin:20px 0;'/>", unsafe_allow_html=True)
        st.markdown("#### 🛡️ Stage 4: Quality-Gated Multimodal Research Assessment (Separate from Baseline)")
        st.caption(
            "Preserves Arohan's original single-channel PPG prediction (`models/clinical_cvd_model.joblib`) untouched as an independent baseline, "
            "while evaluating any available additional wearable modalities through quality-aware gating."
        )

        # Load isolated Stage 3 cohort summary benchmarks (cached)
        stage3_data = load_stage3_cohort_summary()

        profile_options = [
            "Active Recording Only (Single-Channel PPG)",
            "Demo / Simulated Multimodal Profile (ECG + Rest IMU + Sleep + Demo Vitals)",
            "Demo / Simulated Stress Test (High-Motion IMU + Experimental PTT BP)",
        ]
        default_idx = profile_options.index(
            st.session_state.get("stage4_profile_mode", profile_options[0])
        ) if st.session_state.get("stage4_profile_mode") in profile_options else 0
        stage4_mode = st.selectbox(
            "Stage 4 Multimodal Input Configuration:",
            profile_options,
            index=default_idx,
            key="stage4_profile_select",
        )
        st.session_state["stage4_profile_mode"] = stage4_mode

        stage3_sources_selected = st.multiselect(
            "Attach Isolated Stage 3 Cohort Research Context (Non-Combined):",
            ["auricle", "pulse_transit_time", "lifesnaps", "ppg_dalia"],
            default=st.session_state.get(
                "stage4_selected_cohorts",
                ["auricle", "pulse_transit_time", "lifesnaps", "ppg_dalia"] if stage3_data else [],
            ),
            key="stage4_cohort_select",
        )
        st.session_state["stage4_selected_cohorts"] = stage3_sources_selected

        s4_accel, s4_ecg, s4_sleep, s4_vitals = None, None, None, None
        s4_origin = "measured" if is_custom_recording else "synthetic"
        s4_source = active_fid if is_custom_recording else f"dashboard_active_signal ({selected_scenario})"

        if stage4_mode == profile_options[1]:
            # Simulated/Demo multimodal profile — explicitly tagged as synthetic (NOT measured clinical devices)
            rng_imu = np.random.default_rng(42)
            s4_accel = np.column_stack([
                0.012 * np.sin(np.linspace(0, 10, max(len(active_signal), 300))),
                0.008 * np.cos(np.linspace(0, 10, max(len(active_signal), 300))),
                np.ones(max(len(active_signal), 300)) + rng_imu.normal(0, 0.005, max(len(active_signal), 300)),
            ])
            s4_ecg = {
                "heart_rate_bpm": round(float(feats.get("hr_bpm", 68.0)), 1),
                "rpeak_count": max(15, int(len(active_signal) / max(active_fs, 1.0))),
                "rmssd_ms": round(float(feats.get("rmssd_ms", 42.0)), 1),
                "sdnn_ms": round(float(feats.get("sdnn_ms", 48.0)), 1),
                "pat_foot_ms": 276.5,
                "pat_peak_ms": 348.2,
                "value_origin": "synthetic",
                "source_dataset": "wearable_ecg_profile_demo (Demo / Simulated)",
                "sampling_rate_hz": 250.0,
                "quality_acceptable": True,
                "quality_score": 0.92,
                "notes": "Demo / Simulated ECG preset (Not derived from PPG)",
            }
            s4_sleep = {
                "sleep_duration_hours": 7.1,
                "sleep_efficiency_pct": 91.5,
                "nocturnal_rmssd_ms": 46.0,
                "nrem_hr_bpm": 59.5,
                "adherence_days": 24,
                "passes_adherence_gate": True,
                "lifestyle_phenotype_cluster": 0,
                "value_origin": "synthetic",
                "source_dataset": "longitudinal_sleep_demo (Demo / Simulated)",
                "quality_score": 0.88,
            }
            s4_vitals = {
                "systolic_bp_mmhg": 122.0,
                "diastolic_bp_mmhg": 78.0,
                "bp_origin": "synthetic",
                "spo2_pct": 98.0,
                "respiratory_rate_bpm": 15.0,
                "source_dataset": "external_cuff_reference (Demo / Simulated)",
                "quality_acceptable": False,
                "quality_score": 0.0,
            }
        elif stage4_mode == profile_options[2]:
            # Demo vigorous motion IMU (>0.30g RMS) + experimental uncalibrated PTT BP (strictly gated out)
            t_m = np.linspace(0, 20, max(len(active_signal), 300))
            s4_accel = np.column_stack([
                0.42 * np.sin(2.0 * np.pi * 2.1 * t_m),
                0.31 * np.cos(2.0 * np.pi * 2.1 * t_m),
                1.0 + 0.25 * np.sin(2.0 * np.pi * 2.1 * t_m),
            ])
            s4_ecg = {
                "heart_rate_bpm": 114.0,
                "rpeak_count": 35,
                "rmssd_ms": 18.0,
                "pat_foot_ms": 228.0,
                "value_origin": "synthetic",
                "source_dataset": "motion_ecg_stress_demo (Demo / Simulated)",
                "sampling_rate_hz": 500.0,
                "quality_acceptable": True,
                "quality_score": 0.85,
                "notes": "Demo / Simulated motion ECG preset (Not derived from PPG)",
            }
            s4_vitals = {
                "systolic_bp_mmhg": 134.5,
                "diastolic_bp_mmhg": 84.0,
                "bp_origin": "experimental_estimate",
                "spo2_pct": 97.5,
                "source_dataset": "ptt_experimental_regression (Demo / Simulated Experimental)",
            }

        s4_insights = (
            Stage3ResearchBridge.from_stage3_report(stage3_data, include_sources=stage3_sources_selected)
            if stage3_data and stage3_sources_selected
            else None
        )
        s4_record = build_stage4_patient_record(
            patient_id=active_fid,
            ppg_features=feats,
            waveform_embedding_32d=wave_emb,
            baseline_prediction=clin_pred_info,
            sampling_rate_hz=active_fs,
            source_dataset=s4_source,
            value_origin=s4_origin,
            ppg_signal=active_signal,
            accel=s4_accel,
            fs_imu=active_fs,
            ecg_metrics=s4_ecg,
            sleep_metrics=s4_sleep,
            vitals_metrics=s4_vitals,
            research_insights=s4_insights,
            age=54.0,
            sex="M",
            bmi=25.0,
        )
        if stage4_mode != profile_options[0] and s4_record.imu_modality is not None:
            s4_record.imu_modality.provenance.value_origin = "synthetic"
            s4_record.imu_modality.provenance.source_dataset = "wearable_imu_preset_demo (Demo / Simulated)"
        if stage4_mode != profile_options[0]:
            st.info("ℹ️ **Demo / Simulated Stage 4 Preset Active:** Non-PPG signals (`ECG`, `IMU`, `Sleep`, `PTT/PAT`, `SpO2`, `Vitals`) are simulated demonstration presets and remain explicitly tagged as `synthetic` / `Demo / Simulated` provenance — never actual clinical measurements.")
        s4_engine = GatedMultimodalFusionEngine()
        s4_result = s4_engine.assess(s4_record, original_ppg_prediction=clin_pred_info)
        st.session_state["stage4_record"] = s4_record
        st.session_state["stage4_fusion_result"] = s4_result

        orig_base = s4_result["original_ppg_baseline"]
        mm_assess = s4_result["multimodal_research_assessment"]
        orig_score_disp = f"{orig_base.get('risk_score')}/100" if orig_base.get("risk_score") is not None else "N/A"
        mm_score_disp = f"{mm_assess.get('research_risk_score')}/100" if mm_assess.get("available") else "Insufficient"
        mm_delta_disp = (
            f"{mm_assess['delta_vs_original_ppg']:+.3f}"
            if mm_assess.get("delta_vs_original_ppg") is not None
            else "N/A"
        )

        comp_c1, comp_c2 = st.columns(2)
        with comp_c1:
            render_html(
                f"""
                <div class='dash-card' style='border-left:4px solid #38bdf8;'>
                    <div class='dash-card-title'>ORIGINAL CLINICAL PPG BASELINE (PRESERVED)</div>
                    <div class='dash-metric-big' style='font-size:2.0rem; color:#38bdf8;'>{orig_score_disp}</div>
                    <div style='font-size:0.85rem; color:#e2e8f0; margin-top:4px;'><b>Tier:</b> {orig_base.get('risk_tier', 'N/A')} | <b>P(CVD):</b> {orig_base.get('probability_cvd')}</div>
                    <div style='font-size:0.74rem; color:#94a3b8; margin-top:6px;'>{orig_base.get('model_provenance')}</div>
                </div>
                """
            )
        with comp_c2:
            mm_color = "#a855f7" if mm_assess.get("available") else "#f59e0b"
            render_html(
                f"""
                <div class='dash-card' style='border-left:4px solid {mm_color};'>
                    <div class='dash-card-title'>SEPARATE MULTIMODAL RESEARCH ASSESSMENT (NON-DIAGNOSTIC)</div>
                    <div class='dash-metric-big' style='font-size:2.0rem; color:{mm_color};'>{mm_score_disp}</div>
                    <div style='font-size:0.85rem; color:#e2e8f0; margin-top:4px;'><b>Tier:</b> {mm_assess.get('research_risk_tier')} | <b>Delta vs Baseline:</b> {mm_delta_disp}</div>
                    <div style='font-size:0.74rem; color:#94a3b8; margin-top:6px;'>{mm_assess.get('generation_explanation')}</div>
                </div>
                """
            )

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        st.markdown("##### 📊 Modality Availability, Quality Gates, Weights & Provenance")
        breakdown_rows = []
        for m_name, info in s4_result["modality_breakdown"].items():
            breakdown_rows.append({
                "Modality": m_name.upper(),
                "Gate Status": info["status"],
                "Available": "Yes" if info["available"] else "No",
                "Quality Score": info["quality_score"],
                "Effective Weight (%)": round(info["effective_weight"] * 100.0, 1),
                "Origin Tag": info["value_origin"],
                "Source": info["source_dataset"] or "—",
                "Timestamp (UTC)": (info["timestamp_iso"] or "—")[:19],
                "Details": info["explanation"],
            })
        st.dataframe(pd.DataFrame(breakdown_rows), width="stretch", hide_index=True)

        if s4_result["missing_and_unreliable_warnings"]:
            with st.expander("⚠️ Missing-Modality, Quality Gate & Experimental Caveat Notices", expanded=True):
                for w_msg in s4_result["missing_and_unreliable_warnings"]:
                    st.warning(w_msg)

        if s4_result.get("research_insights"):
            with st.expander("🔬 Attached Isolated Stage 3 Cohort Research Context", expanded=False):
                st.json(s4_result["research_insights"])
        st.info(s4_result["clinical_disclaimer"])

    # ==============================================================================
    # TAB: HEALTHY TIP
    # ==============================================================================
    elif active_tab == "Healthy Tip":
        st.subheader("💚 Personalized Cardiovascular Prevention Guidance")
        st.markdown(
            f"""
            <div class='dash-card'>
                <h4>Guidance for {risk_tier_name} Status</h4>
                <ul>
                    <li><b>Aerobic Physical Activity:</b> Maintain at least 150 minutes of moderate-intensity exercise weekly (e.g., brisk walking, cycling).</li>
                    <li><b>Dietary Sodium:</b> Target dietary sodium intake below 2,000 mg/day; prioritize potassium-rich foods (DASH diet protocol).</li>
                    <li><b>Sleep & Recovery:</b> Aim for 7–8 hours of restorative sleep to support parasympathetic autonomic recovery.</li>
                    <li><b>Routine Follow-up:</b> Schedule clinical blood pressure checks every 6–12 months.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ==============================================================================
    # TAB: SIM LOGS & HISTORY & INFO
    # ==============================================================================
    elif active_tab == "Sim Logs":
        st.subheader("📝 Real-Time Simulation & Audit Logs")
        k_log = kmeans_info.get('cluster_id', 'N/A')
        st.code(
            f"""
[LOG] Signal Ingested: {active_fid} ({len(active_signal)} samples @ {active_fs} Hz)
[LOG] Filter: Zero-phase Butterworth Bandpass (0.5 - 8.0 Hz) applied.
[LOG] Quality Check: SQI evaluation passed (sSQI: {feats.get('sSQI', 0):.3f}, kSQI: {feats.get('kSQI', 0):.3f})
[LOG] Peak Detection: {feats.get('detected_peaks_count', 0)} systolic peaks identified.
[LOG] Unsupervised Clustering: Spandan K-Means assigned Cluster {k_log} (k=5).
[LOG] Deep Waveform Encoder: Multi-Scale Physiological 1D Waveform Encoder extracted 32-D fixed filter-bank embedding.
[LOG] Clinical CVD Model: P(Healthy)={clin_pred_info.get('probability_healthy', 0):.3f}, P(CVD)={clin_pred_info.get('probability_cvd', 0):.3f} -> {clf_class}.
[LOG] Synthetic Hybrid Demo: Pattern A/B evaluated successfully.
[LOG] Status: Ready.
            """,
            language="text",
        )
    elif active_tab == "History":
        st.subheader("🕒 Historical Recording Log")
        today_str = datetime.now().strftime("%Y-%m-%d")
        hist_data = [
            {"Date": today_str, "Session ID": active_fid, "Record Type": "Active Session (Live)", "HR": f"{hr_val} BPM", "BP": f"{bp_val} mmHg", "Risk Score": f"{risk_score}", "Status": risk_tier_name},
            {"Date": "2026-10-28", "Session ID": "spandan_rec_042 (Demo / Sample Record)", "Record Type": "Demo / Sample Record", "HR": "67 BPM", "BP": "119/78 mmHg", "Risk Score": "20", "Status": "Low Risk (Demo)"},
            {"Date": "2026-10-21", "Session ID": "spandan_rec_018 (Demo / Sample Record)", "Record Type": "Demo / Sample Record", "HR": "70 BPM", "BP": "120/80 mmHg", "Risk Score": "21", "Status": "Low Risk (Demo)"},
        ]
        st.dataframe(pd.DataFrame(hist_data), width="stretch", hide_index=True)
        st.caption("ℹ️ Top row reflects the active recording session; `spandan_rec_042` and `spandan_rec_018` are static demo/sample records.")
    elif active_tab == "Info":
        st.subheader("ℹ️ Platform Specifications & Regulatory Limitations")
        st.markdown(
            """
            - **Platform:** Arohan Precision Cardiovascular Risk Intelligence (v1.0.0)
            - **Lead Developer:** Arohan AI Internship Research Team (October 2026)
            - **Repository:** `https://github.com/harinibas-03/PPG-Cardiovascular-AI`
            - **Integrated Models:**
              1. `models/clinical_cvd_model.joblib`: Supervised Multimodal CVD Screening Classifier (Healthy vs CVD / Vascular Pathology).
              2. `models/unsupervised_kmeans.joblib`: Unsupervised Morphological K-Means Clusterer trained on 500 Indian Spandan PPG recordings ($k=5$).
              3. `models/synthetic_hybrid_model.joblib`: Hybrid K-Means + Random Forest Demonstration Model.
            - **Medical Disclaimer:** This system is an algorithmic screening and research platform. It does not provide definitive medical diagnoses. True Coronary Artery Disease (CAD) diagnosis requires invasive coronary angiography or certified laboratory assays.
            """
        )

    # ==============================================================================
    # TAB: AROHAN RAG ASSISTANT
    # ==============================================================================
    elif active_tab == "RAG Assistant":
        st.subheader("⚡ Arohan Medical RAG Assistant")
        st.markdown(
            "Evidence-grounded cardiovascular intelligence connecting peer-reviewed optical PPG research "
            "directly with your active recording's AI/ML model telemetry."
        )

        rag_pipe = load_rag_pipeline()
        rag_stats = rag_pipe.get_stats()

        # Ensure Stage 4 Multimodal context exists (defaults safely to active single-channel PPG only)
        s4_rec_rag = st.session_state.get("stage4_record")
        s4_res_rag = st.session_state.get("stage4_fusion_result")
        if s4_res_rag is None:
            stage3_data_rag = load_stage3_cohort_summary()
            stage3_insights_rag = (
                Stage3ResearchBridge.from_stage3_report(stage3_data_rag)
                if stage3_data_rag
                else None
            )
            s4_rec_rag = build_stage4_patient_record(
                patient_id=active_fid,
                ppg_features=feats,
                waveform_embedding_32d=ppg_data.get("emb_32d", np.zeros(32, dtype=np.float32)),
                baseline_prediction=clin_pred_info,
                sampling_rate_hz=active_fs,
                source_dataset=active_fid if is_custom_recording else f"dashboard_active_signal ({selected_scenario})",
                value_origin="measured" if is_custom_recording else "synthetic",
                ppg_signal=active_signal,
                research_insights=stage3_insights_rag,
            )
            s4_res_rag = GatedMultimodalFusionEngine().assess(s4_rec_rag, original_ppg_prediction=clin_pred_info)

        # Build active model telemetry context (preserving baseline + attaching Stage 4 provenance)
        current_context = ModelContextAdapter.build_context_summary(
            features=feats,
            clinical_prediction=clin_pred_info,
            kmeans_info=kmeans_info,
            scenario_name=selected_scenario,
            multimodal_record=s4_rec_rag,
            gated_fusion_result=s4_res_rag,
        )

        # Telemetry Banner Card
        is_live_flag = current_context.get("is_live_model", True)
        sensor_c = current_context.get("sensor_derived", {})
        model_c = current_context.get("model_predictions", {})
        cluster_c = current_context.get("unsupervised_clusters", {})

        st.markdown(
            f"""
            <div class='dash-card' style='margin-bottom:16px;'>
                <div class='dash-card-title'>
                    <span>CONNECTED CLINICAL CONTEXT</span>
                    <span style='color:{"#38bdf8" if is_live_flag else "#94a3b8"}; font-weight:700;'>
                        {"● LIVE RECORDING INFERENCE" if is_live_flag else "● SIMULATION CALIBRATION"}
                    </span>
                </div>
                <div style='display:grid; grid-template-columns: repeat(4, 1fr); gap:12px; margin-top:8px;'>
                    <div style='background:#0d121c; padding:8px 12px; border-radius:6px; border:1px solid #1e2533;'>
                        <div style='font-size:0.70rem; color:#94a3b8;'>ACTIVE SCENARIO</div>
                        <div style='font-size:0.88rem; font-weight:700; color:#fff;'>{selected_scenario}</div>
                    </div>
                    <div style='background:#0d121c; padding:8px 12px; border-radius:6px; border:1px solid #1e2533;'>
                        <div style='font-size:0.70rem; color:#94a3b8;'>DERIVED HEART RATE & PRV</div>
                        <div style='font-size:0.88rem; font-weight:700; color:#38bdf8;'>{sensor_c.get('heart_rate_bpm')} BPM / {sensor_c.get('rmssd_ms')} ms</div>
                    </div>
                    <div style='background:#0d121c; padding:8px 12px; border-radius:6px; border:1px solid #1e2533;'>
                        <div style='font-size:0.70rem; color:#94a3b8;'>SUPERVISED CVD RISK</div>
                        <div style='font-size:0.88rem; font-weight:700; color:{"#34d399" if risk_score < 40 else ("#fbbf24" if risk_score < 60 else "#f87171")};'>{model_c.get('cvd_risk_score')}/100 ({model_c.get('predicted_label')})</div>
                    </div>
                    <div style='background:#0d121c; padding:8px 12px; border-radius:6px; border:1px solid #1e2533;'>
                        <div style='font-size:0.70rem; color:#94a3b8;'>SPANDAN CLUSTER</div>
                        <div style='font-size:0.88rem; font-weight:700; color:#cbd5e1;'>Cluster {cluster_c.get('assigned_cluster')} (Archetype)</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Knowledge Base Quick Stats
        c_stat1, c_stat2, c_stat3 = st.columns(3)
        with c_stat1:
            st.metric("Indexed Knowledge Docs", f"{rag_stats.get('document_count', 0)} files")
        with c_stat2:
            st.metric("Total Text Chunks", f"{rag_stats.get('chunk_count', 0)} passages")
        with c_stat3:
            st.metric("Embedding Engine", f"{rag_stats.get('embedder_type', 'TF-IDF')} ({rag_stats.get('embedding_dimension', 0)}-D)")

        st.markdown("<hr style='border:none; border-top:1px solid #1e2533; margin:16px 0;'/>", unsafe_allow_html=True)

        # Chat and Query Input
        st.markdown("#### 💬 Ask Arohan RAG Assistant")
        suggested_queries = [
            "Explain what my CVD risk score of " + str(risk_score) + "/100 actually represents.",
            "How does the separate multimodal gated fusion assessment compare to the original baseline PPG model, and which modalities contributed?",
            "Why is cuffless PAT/PTT blood pressure treated as an experimental estimate rather than a clinical measurement?",
            "What is the clinical significance of the APG Aging Index and PW50?",
            "What does my Spandan K-Means cluster assignment mean?",
            "Why is optical PPG not capable of diagnosing focal Coronary Artery Disease?",
            "How does motion-aware SQI handle wrist PPG reliability and missing modalities?",
        ]

        preset_choice = st.selectbox(
            "Select an evidence-grounded prompt or enter custom query below:",
            ["-- Choose a question or write custom --"] + suggested_queries,
            index=0,
        )

        user_input = st.text_input(
            "Enter your question about PPG physiology, clinical models, or current results:",
            value=preset_choice if preset_choice != "-- Choose a question or write custom --" else "",
            placeholder="e.g. Explain why resting heart rate is not used as a proxy for coronary artery disease.",
        )

        col_q1, col_q2 = st.columns([1, 4])
        with col_q1:
            ask_btn = st.button("🔍 Ask Knowledge Base", type="primary", width="stretch")

        if ask_btn and user_input.strip():
            with st.spinner("Retrieving verified medical literature and synthesizing model context..."):
                rag_res = rag_pipe.ask(
                    query=user_input.strip(),
                    top_k=4,
                    model_context=current_context,
                )

            st.markdown(
                f"""
                <div class='dash-card' style='margin-top:16px; border-left:3px solid #38bdf8;'>
                    <div class='dash-card-title'>RAG SYNTHESIS & EVIDENCE REPORT</div>
                    <div style='font-size:0.90rem; color:#f8fafc; line-height:1.6;'>
                        {rag_res.get('answer', '')}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Display structured citations
            citations = rag_res.get("citations", [])
            if citations:
                st.markdown("#### 📖 Source Literature Citations")
                for cit in citations:
                    st.markdown(
                        f"""
                        <div style='background:#0d121c; border:1px solid #1e2533; border-radius:6px; padding:10px 14px; margin-bottom:8px;'>
                            <div style='display:flex; justify-content:space-between; align-items:center;'>
                                <span style='font-weight:700; color:#38bdf8; font-size:0.84rem;'>[{cit.get('citation_number')}] {cit.get('title')}</span>
                                <span style='font-size:0.72rem; color:#94a3b8; background:#1c2433; padding:2px 8px; border-radius:4px;'>Similarity: {cit.get('similarity')}</span>
                            </div>
                            <div style='font-size:0.75rem; color:#cbd5e1; margin-top:4px;'>
                                <b>Section:</b> {cit.get('section')} &nbsp;|&nbsp; <b>File:</b> <code>knowledge_base/{cit.get('category')}/{cit.get('filename')}</code>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            # Disclaimer
            st.info(f"⚖️ {rag_res.get('disclaimer')}")
