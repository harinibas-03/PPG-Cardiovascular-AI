"""
Reproducible Runner for Stage 3: Cohort-Specific Risk & Physiological Analysis
==============================================================================
Executes all four independent cohort modules (Auricle, PulseTransitTime,
LifeSnaps, PPG-DaLiA) using subject-grouped cross-validation without modifying
any existing Arohan models or dashboard code.
"""

import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arohan_ppg_cvd.cohort_analysis import (
    AuricleHeartFailureAnalyzer,
    PTTVascularAnalyzer,
    LifeSnapsLifestyleAnalyzer,
    PPGDaliaActivityAnalyzer,
)


def _json_safe(obj):
    if isinstance(obj, pd.DataFrame):
        return obj.where(pd.notna(obj), None).to_dict(orient="records")
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def main():
    t0 = time.time()
    all_results = {}

    print("=== 1. AURICLE HEART FAILURE COHORT ANALYSIS ===", flush=True)
    aur = AuricleHeartFailureAnalyzer()
    aur_df = aur.build_feature_table(windows_per_session=8, window_sec=30.0)
    aur_res = aur.run_experiments(df_features=aur_df, n_splits=5)
    all_results["auricle"] = aur_res
    print("Auricle cohort balance:", aur_res["cohort_balance"], flush=True)
    print("Auricle age-matched balance:", aur_res["age_matched_balance"], flush=True)
    for k, v in aur_res["experiments"].items():
        print(f"  {k}: subj={v['subject_level']}", flush=True)

    print("\n=== 2. PULSE TRANSIT TIME VASCULAR ANALYSIS ===", flush=True)
    ptt = PTTVascularAnalyzer()
    ptt_df = ptt.build_feature_table(window_sec=30.0, resample_uniform=True)
    ptt_res = ptt.run_experiments(df_features=ptt_df, n_splits=5)
    all_results["pulse_transit_time"] = ptt_res
    for k, v in ptt_res["bp_experiments"].items():
        print(f"  {k}: win={v['window_level']} | subj={v['subject_level']}", flush=True)
    print("  Within-record delta SBP vs delta PAT:", ptt_res["within_record_delta_sbp_vs_delta_pat_corr"], flush=True)

    print("\n=== 3. LIFESNAPS SLEEP & LIFESTYLE ANALYSIS ===", flush=True)
    ls = LifeSnapsLifestyleAnalyzer()
    ls_res = ls.run_experiments(window_days=14, min_valid_days=14, n_splits=5)
    all_results["lifesnaps"] = ls_res
    print("  Adherence:", ls_res["adherence_summary"], flush=True)
    print("  Next-day RHR:", ls_res["next_day_resting_hr_experiments"], flush=True)
    print("  Next-day Stress:", ls_res["next_day_stress_experiments"], flush=True)
    print("  Lifestyle clusters:", ls_res["lifestyle_clustering"], flush=True)

    print("\n=== 4. PPG-DALIA ACTIVITY & RELIABILITY ANALYSIS ===", flush=True)
    dal = PPGDaliaActivityAnalyzer()
    dal_df = dal.build_feature_table(window_sec=30.0)
    dal_res = dal.run_experiments(df_features=dal_df)
    all_results["ppg_dalia"] = dal_res
    print("  Reliability LOSO:", dal_res["reliability_classification_loso"], flush=True)
    print("  HR error regression LOSO:", dal_res["hr_error_regression_loso"], flush=True)
    print("  Activity recognition LOSO:", dal_res["activity_recognition_loso"], flush=True)

    out_path = PROJECT_ROOT / "reports" / "stage3_cohort_results.json"
    out_path.write_text(json.dumps(_json_safe(all_results), indent=2), encoding="utf-8")
    print(f"\nSaved full Stage 3 results to {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
