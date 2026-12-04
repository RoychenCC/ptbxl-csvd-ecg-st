# -*- coding: utf-8 -*-
"""
SAP v2 Signal Harmonization & Deterministic R-Peak Median-Beat Caching:
  1) Per-record 0.5-45 Hz 4th-order zero-phase Butterworth bandpass + per-record median centering.
     (Zero dataset/label statistics used; strictly per-record.)
  2) Deterministic R-peak detection on (I, II, V2) [leads 0, 1, 7] 5-20 Hz QRS RMS envelope,
     extracting median beat in [-240 ms, +560 ms] (400 samples @ 500 Hz, R-peak at index 120).
     Because (I, II, V2) are shared across 12L, 6L, and 3L subsets, beat alignment is identical.
  3) Generates D:\\Cby\\AI_public_data\\labels\\ptbxl_labels_v2.csv adding fine-grained physical ST
     targets [STD_, STE_INJ, ST_dev, STTC_form] from ptbxl_database.csv.
"""
import ast
import os
import time

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks

PTBXL_ROOT = (r"D:\Cby\AI_public_data\PTBXL\ptb-xl-1.0.3"
              r"\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
LABELS = r"D:\Cby\AI_public_data\labels"
CACHE = r"D:\Cby\AI_public_data\cache"

QRS_LEADS = (0, 1, 7)  # I, II, V2 (present in all 12L, 6L, 3L)


def build_ptbxl_v2_labels():
    db = pd.read_csv(os.path.join(PTBXL_ROOT, "ptbxl_database.csv"))
    lab = pd.read_csv(os.path.join(LABELS, "ptbxl_labels.csv"))
    assert len(db) == len(lab) and (db["ecg_id"].values == lab["ecg_id"].values).all()
    inj = {"INJAS", "INJAL", "INJIN", "INJLA", "INJIL"}
    std_l, ste_l, stdev_l, form_l = [], [], [], []
    for i, s in enumerate(db["scp_codes"]):
        d = ast.literal_eval(s) if isinstance(s, str) else {}
        std = int("STD_" in d)
        ste_inj = int(("STE_" in d) or any(c in d for c in inj))
        st_dev = int(std or ste_inj or ("NST_" in d))
        sttc_form = int((lab.loc[i, "STTC"] == 1) or ("STD_" in d) or ("STE_" in d))
        std_l.append(std)
        ste_l.append(ste_inj)
        stdev_l.append(st_dev)
        form_l.append(sttc_form)
    out = lab.copy()
    out["STD_"] = std_l
    out["STE_INJ"] = ste_l
    out["ST_dev"] = stdev_l
    out["STTC_form"] = form_l
    p = os.path.join(LABELS, "ptbxl_labels_v2.csv")
    out.to_csv(p, index=False)
    print(f"Saved {p}: STD_={sum(std_l)}, STE_INJ={sum(ste_l)}, ST_dev={sum(stdev_l)}, STTC_form={sum(form_l)}",
          flush=True)


def process_array(name, X_raw, win_pre=120, win_post=280, chunk=2000):
    N, L, T = X_raw.shape
    sos_bp = butter(4, [0.5, 45.0], btype="bandpass", fs=500.0, output="sos")
    sos_qrs = butter(2, [5.0, 20.0], btype="bandpass", fs=500.0, output="sos")
    ker = np.ones(15, dtype=np.float32) / 15.0

    X_bp = np.zeros((N, L, T), dtype=np.float16)
    B_med = np.zeros((N, L, win_pre + win_post), dtype=np.float16)
    fallback = 0
    peaks_counts = []
    t0 = time.time()

    for s in range(0, N, chunk):
        e_idx = min(N, s + chunk)
        x = np.array(X_raw[s:e_idx], dtype=np.float32)
        xf = sosfiltfilt(sos_bp, x, axis=2)
        xf = xf - np.median(xf, axis=2, keepdims=True)
        X_bp[s:e_idx] = xf.astype(np.float16)

        qrs = sosfiltfilt(sos_qrs, xf[:, QRS_LEADS, :], axis=2)
        env = np.sqrt((qrs ** 2).mean(axis=1))
        for j in range(len(xf)):
            ev = np.convolve(env[j], ker, mode="same")
            thr = max(0.35 * float(np.percentile(ev, 98)), 0.03)
            pks, _ = find_peaks(ev, height=thr, distance=125)
            sig_ref = np.abs(xf[j, 1])  # Lead II
            valid = []
            for p in pks:
                lo, hi = max(0, p - 12), min(T, p + 13)
                pr = lo + int(np.argmax(sig_ref[lo:hi]))
                if win_pre <= pr <= T - win_post:
                    valid.append(pr)
            peaks_counts.append(len(valid))
            if len(valid) >= 2:
                arr = np.stack([xf[j, :, pr - win_pre:pr + win_post] for pr in valid], axis=0)
                B_med[s + j] = np.median(arr, axis=0).astype(np.float16)
            elif len(valid) == 1:
                pr = valid[0]
                B_med[s + j] = xf[j, :, pr - win_pre:pr + win_post].astype(np.float16)
            else:
                fallback += 1
                B_med[s + j] = xf[j, :, 1000:1000 + win_pre + win_post].astype(np.float16)
        print(f"  {name}: {e_idx}/{N} ({time.time()-t0:.1f}s)", flush=True)

    np.save(os.path.join(CACHE, f"{name}_X_bp.npy"), X_bp)
    np.save(os.path.join(CACHE, f"{name}_B_med.npy"), B_med)
    print(f"Saved {name}_X_bp {X_bp.shape} & {name}_B_med {B_med.shape} | "
          f"fallback={fallback}/{N}, peaks med={np.median(peaks_counts):.1f} "
          f"(min={min(peaks_counts)}, max={max(peaks_counts)})", flush=True)


def main():
    build_ptbxl_v2_labels()
    Xp = np.load(os.path.join(CACHE, "ptbxl_X.npy"), mmap_mode="r")
    Xc = np.load(os.path.join(CACHE, "cpsc_X.npy"), mmap_mode="r")
    process_array("ptbxl", Xp)
    process_array("cpsc", Xc)


if __name__ == "__main__":
    main()
