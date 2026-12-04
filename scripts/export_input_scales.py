# -*- coding: utf-8 -*-
"""
Export the per-lead input scaling vectors used by the trained models.

Reproduces exactly the computation in train_eval.py (M0, unfiltered signal) and
train_eval_v2.py (M1-M3, 0.5-45 Hz filtered signal and median beat):

    sub   = tr[:: max(1, len(tr) // 2000)]          # PTB-XL folds 1-8 only
    scale = X[sub].float().std(dim=(0, 2)).clamp_min(1e-3)   # per lead

Scales are computed per lead, so the 6-lead and 3-lead vectors are the
corresponding entries of the 12-lead vector; all three are exported anyway.

Outputs (written to OUT_DIR):
    input_scales.npz  keys: m0_raw_12, m0_raw_6, m0_raw_3,
                            v2_bp_12, v2_bp_6, v2_bp_3,
                            v2_med_12, v2_med_6, v2_med_3
    input_scales.csv  human-readable table
"""
import os

import numpy as np
import pandas as pd

LABELS = r"D:\Cby\AI_public_data\labels"
CACHE = r"D:\Cby\AI_public_data\cache"
OUT_DIR = r"C:\Users\Roy.chen\ptbxl_cpsc_weights"

LEAD_IDX = {12: list(range(12)), 6: [0, 1, 6, 7, 9, 10], 3: [0, 1, 7]}
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def scale_from(X, sub, idx):
    # Same arithmetic as the training scripts: float32 std over (records, time), clamp at 1e-3
    x = np.ascontiguousarray(X[sub][:, idx, :]).astype(np.float32)
    s = x.std(axis=(0, 2))
    return np.clip(s, 1e-3, None)


def main():
    lab = pd.read_csv(os.path.join(LABELS, "ptbxl_labels_v2.csv"))
    tr = np.where(lab["strat_fold"].values <= 8)[0]
    sub = tr[:: max(1, len(tr) // 2000)]
    print("training folds 1-8:", len(tr), "records; subsample:", len(sub))

    X_raw = np.load(os.path.join(CACHE, "ptbxl_X.npy"), mmap_mode="r")
    X_bp = np.load(os.path.join(CACHE, "ptbxl_X_bp.npy"), mmap_mode="r")
    B_med = np.load(os.path.join(CACHE, "ptbxl_B_med.npy"), mmap_mode="r")

    out = {}
    for L, idx in LEAD_IDX.items():
        out[f"m0_raw_{L}"] = scale_from(X_raw, sub, idx)
        out[f"v2_bp_{L}"] = scale_from(X_bp, sub, idx)
        out[f"v2_med_{L}"] = scale_from(B_med, sub, idx)
        print("12/6/3 done:", L)

    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez(os.path.join(OUT_DIR, "input_scales.npz"), **out)

    rows = []
    for L, idx in LEAD_IDX.items():
        for j, i in enumerate(idx):
            rows.append(dict(config=f"{L}L", lead=LEAD_NAMES[i], lead_index=i,
                             m0_raw=float(out[f"m0_raw_{L}"][j]),
                             v2_bp=float(out[f"v2_bp_{L}"][j]),
                             v2_med=float(out[f"v2_med_{L}"][j])))
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "input_scales.csv"), index=False, encoding="utf-8")
    print("written", OUT_DIR)


if __name__ == "__main__":
    main()
