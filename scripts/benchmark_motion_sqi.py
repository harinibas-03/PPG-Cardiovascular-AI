"""
Stage 2 Benchmark: Motion-Aware SQI & Signal Validation Against ECG Ground Truth
================================================================================
Evaluates Arohan PPG preprocessing, HR, PRV (RMSSD/SDNN), and Motion-Aware SQI
on PPG-DaLiA (15 subjects) and Pulse Transit Time PPG (22 subjects, 66 records).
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

from arohan_ppg_cvd.adapters import PPGDaliaAdapter, PulseTransitTimeAdapter
from arohan_ppg_cvd.preprocessing.filters import clean_ppg_signal
from arohan_ppg_cvd.preprocessing.normalization import normalize_signal
from arohan_ppg_cvd.preprocessing.segmentation import detect_systolic_peaks
from arohan_ppg_cvd.preprocessing.sqi import evaluate_signal_quality, evaluate_motion_aware_quality
from arohan_ppg_cvd.features.hrv_stats import extract_hrv_features


def evaluate_window(
    ppg_seg: np.ndarray,
    fs_ppg: float,
    ecg_rpeaks_local: np.ndarray,
    fs_ecg: float,
    accel_seg: np.ndarray = None,
    gyro_seg: np.ndarray = None,
    fs_imu: float = None,
):
    clean = clean_ppg_signal(ppg_seg, fs=fs_ppg)
    norm = normalize_signal(clean, method="z_score")
    opt_ok, opt_sqi = evaluate_signal_quality(norm, fs=fs_ppg)
    mot_ok, mot_sqi = evaluate_motion_aware_quality(
        norm,
        fs=fs_ppg,
        accel=accel_seg,
        gyro=gyro_seg,
        fs_imu=fs_imu,
        max_motion_rms_g=0.15,
        max_gyro_rms_dps=0.60,
    )
    peaks, _ = detect_systolic_peaks(norm, fs=fs_ppg)
    ppg_hrv = extract_hrv_features(peaks, fs=fs_ppg)
    ecg_hrv = extract_hrv_features(ecg_rpeaks_local, fs=fs_ecg)
    return opt_ok, opt_sqi, mot_ok, mot_sqi, ppg_hrv, ecg_hrv


def run_benchmark():
    t0 = time.time()
    dalia = PPGDaliaAdapter()
    dalia_rows = []
    for sid in dalia.list_subjects():
        rec = dalia.load_subject(sid)
        bvp = rec["signals"]["wrist_bvp"]
        acc = rec["signals"]["wrist_acc"]
        act = rec["labels"]["activity_codes"]
        rpeaks = rec["labels"]["rpeaks_ecg_indices"]
        act_map = rec["labels"]["activity_map"]
        fs_bvp, fs_acc, fs_ecg, fs_act = 64.0, 32.0, 700.0, 4.0

        win_sec = 30.0
        for w in range(int(rec["duration_sec"] // win_sec)):
            ts, te = w * win_sec, (w + 1) * win_sec
            b0, b1 = int(ts * fs_bvp), int(te * fs_bvp)
            a0, a1 = int(ts * fs_acc), int(te * fs_acc)
            c0, c1 = int(ts * fs_act), int(te * fs_act)
            e0, e1 = int(ts * fs_ecg), int(te * fs_ecg)
            rp_loc = rpeaks[(rpeaks >= e0) & (rpeaks < e1)] - e0
            if len(rp_loc) < 10:
                continue

            opt_ok, _, mot_ok, mot_sqi, ph, eh = evaluate_window(
                bvp[b0:b1], fs_bvp, rp_loc, fs_ecg, accel_seg=acc[a0:a1], fs_imu=fs_acc
            )
            act_slice = act[c0:c1]
            acode = int(np.bincount(act_slice).argmax()) if len(act_slice) else 0
            dalia_rows.append({
                "subject": sid,
                "activity": act_map.get(acode, "unknown"),
                "opt_ok": opt_ok,
                "mot_ok": mot_ok,
                "acc_dyn_rms_g": mot_sqi["acc_dyn_rms_g"],
                "motion_regime": mot_sqi["motion_regime"],
                "coherence": mot_sqi["ppg_acc_spectral_coherence"],
                "motion_sqi_score": mot_sqi["motion_sqi_score"],
                "pSQI": mot_sqi["pSQI"],
                "hr_abs_err": abs(ph["hr_bpm"] - eh["hr_bpm"]),
                "rmssd_abs_err": abs(ph["rmssd_ms"] - eh["rmssd_ms"]),
            })

    df_d = pd.DataFrame(dalia_rows)

    ptt = PulseTransitTimeAdapter()
    ptt_rows = []
    for rid in ptt.list_records():
        rec = ptt.load_record(rid, ppg_channel="pleth_1", resample_uniform=True)
        sig_ir = rec["ppg_channels"]["pleth_1"]
        sig_grn = rec["ppg_channels"]["pleth_3"]
        imu_arr = rec["imu"]
        lc = rec["load_cells"]
        rpeaks = rec["ecg_rpeak_indices"]
        fs = rec["sampling_rate"]

        win_samp = int(30.0 * fs)
        for w in range(len(sig_ir) // win_samp):
            i0, i1 = w * win_samp, (w + 1) * win_samp
            rp_loc = rpeaks[(rpeaks >= i0) & (rpeaks < i1)] - i0
            if len(rp_loc) < 10:
                continue

            opt_ir, _, mot_ir, sqi_ir, ph_ir, eh = evaluate_window(
                sig_ir[i0:i1], fs, rp_loc, fs,
                accel_seg=imu_arr[i0:i1, :3], gyro_seg=imu_arr[i0:i1, 3:6], fs_imu=fs
            )
            opt_grn, _, mot_grn, sqi_grn, ph_grn, _ = evaluate_window(
                sig_grn[i0:i1], fs, rp_loc, fs,
                accel_seg=imu_arr[i0:i1, :3], gyro_seg=imu_arr[i0:i1, 3:6], fs_imu=fs
            )
            ptt_rows.append({
                "record": rid,
                "activity": rec["activity"],
                "opt_ir": opt_ir,
                "mot_ir": mot_ir,
                "opt_grn": opt_grn,
                "mot_grn": mot_grn,
                "acc_dyn_rms_g": sqi_ir["acc_dyn_rms_g"],
                "gyro_rms_dps": sqi_ir["gyro_rms_dps"],
                "lc1_mean": float(np.mean(lc[i0:i1, 0])),
                "hr_err_ir": abs(ph_ir["hr_bpm"] - eh["hr_bpm"]),
                "hr_err_grn": abs(ph_grn["hr_bpm"] - eh["hr_bpm"]),
                "rmssd_err_ir": abs(ph_ir["rmssd_ms"] - eh["rmssd_ms"]),
                "rmssd_err_grn": abs(ph_grn["rmssd_ms"] - eh["rmssd_ms"]),
            })

    df_p = pd.DataFrame(ptt_rows)

    summary = {
        "dalia_windows": int(len(df_d)),
        "dalia_optical_pass_pct": round(100.0 * df_d["opt_ok"].mean(), 2),
        "dalia_optical_accepted_hr_mae": round(float(df_d.loc[df_d["opt_ok"], "hr_abs_err"].mean()), 2),
        "dalia_optical_accepted_rmssd_mae": round(float(df_d.loc[df_d["opt_ok"], "rmssd_abs_err"].mean()), 2),
        "dalia_motion_pass_pct": round(100.0 * df_d["mot_ok"].mean(), 2),
        "dalia_motion_accepted_hr_mae": round(float(df_d.loc[df_d["mot_ok"], "hr_abs_err"].mean()), 2),
        "dalia_motion_accepted_rmssd_mae": round(float(df_d.loc[df_d["mot_ok"], "rmssd_abs_err"].mean()), 2),
        "dalia_motion_rejected_hr_mae": round(float(df_d.loc[~df_d["mot_ok"], "hr_abs_err"].mean()), 2),
        "ptt_windows": int(len(df_p)),
        "ptt_ir_optical_pass_pct": round(100.0 * df_p["opt_ir"].mean(), 2),
        "ptt_ir_optical_accepted_hr_mae": round(float(df_p.loc[df_p["opt_ir"], "hr_err_ir"].mean()), 2),
        "ptt_ir_motion_pass_pct": round(100.0 * df_p["mot_ir"].mean(), 2),
        "ptt_ir_motion_accepted_hr_mae": round(float(df_p.loc[df_p["mot_ir"], "hr_err_ir"].mean()), 2),
        "ptt_grn_motion_accepted_hr_mae": round(float(df_p.loc[df_p["mot_grn"], "hr_err_grn"].mean()), 2),
        "ptt_grn_motion_accepted_rmssd_mae": round(float(df_p.loc[df_p["mot_grn"], "rmssd_err_grn"].mean()), 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }

    print(json.dumps(summary, indent=2))
    out_path = PROJECT_ROOT / "reports" / "motion_sqi_benchmark_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run_benchmark()
