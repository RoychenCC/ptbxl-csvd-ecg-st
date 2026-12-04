# -*- coding: utf-8 -*-
"""
Cache ECG signals to float16 .npy for fast training.
  - PTB-XL 1.0.3: 500 Hz, 10 s (5000 samples), lead order I II III aVR aVL aVF V1-V6
  - CPSC2018: 500 Hz; first 5000 samples (10 s); records shorter than 10 s are zero-padded at the end
Row order matches the label tables produced by build_labels.py.
Outputs under D:\\Cby\\AI_public_data\\cache\\
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import wfdb

PTBXL_ROOT = (r"D:\Cby\AI_public_data\PTBXL\ptb-xl-1.0.3"
              r"\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
CPSC_ROOT = r"D:\Cby\AI_public_data\CPSC2018"
LABELS = r"D:\Cby\AI_public_data\labels"
CACHE = r"D:\Cby\AI_public_data\cache"
N_SAMP = 5000
N_LEAD = 12


def cache_ptbxl():
    lab = pd.read_csv(os.path.join(LABELS, "ptbxl_labels.csv"))
    db = pd.read_csv(os.path.join(PTBXL_ROOT, "ptbxl_database.csv"), index_col="ecg_id")
    X = np.zeros((len(lab), N_LEAD, N_SAMP), dtype=np.float16)
    t0 = time.time()
    for i, ecg_id in enumerate(lab["ecg_id"].values):
        fn = db.loc[ecg_id, "filename_hr"]
        rec = wfdb.rdrecord(os.path.join(PTBXL_ROOT, fn))
        sig = rec.p_signal[:N_SAMP].T  # (12, n)
        X[i, :, : sig.shape[1]] = sig
        if i % 2000 == 0:
            print(f"ptbxl {i}/{len(lab)} {time.time()-t0:.0f}s", flush=True)
    np.save(os.path.join(CACHE, "ptbxl_X.npy"), X)
    print("saved ptbxl_X", X.shape, flush=True)


def cache_cpsc():
    lab = pd.read_csv(os.path.join(LABELS, "cpsc_labels.csv"))
    X = np.zeros((len(lab), N_LEAD, N_SAMP), dtype=np.float16)
    meta = []
    t0 = time.time()
    for i, rec_name in enumerate(lab["rec"].values):
        g = None
        # locate the record folder (g1..g7)
        for k in range(1, 8):
            p = os.path.join(CPSC_ROOT, f"g{k}", rec_name + ".hea")
            if os.path.exists(p):
                g = k
                break
        rec = wfdb.rdrecord(os.path.join(CPSC_ROOT, f"g{g}", rec_name))
        orig_len = rec.p_signal.shape[0]
        sig = rec.p_signal[:N_SAMP].T
        X[i, :, : sig.shape[1]] = sig
        meta.append({"rec": rec_name, "orig_len": orig_len, "padded": int(orig_len < N_SAMP)})
        if i % 1000 == 0:
            print(f"cpsc {i}/{len(lab)} {time.time()-t0:.0f}s", flush=True)
    np.save(os.path.join(CACHE, "cpsc_X.npy"), X)
    pd.DataFrame(meta).to_csv(os.path.join(CACHE, "cpsc_len.csv"), index=False)
    print("saved cpsc_X", X.shape, "padded:", sum(m["padded"] for m in meta), flush=True)


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("both", "cpsc"):
        cache_cpsc()
    if which in ("both", "ptbxl"):
        cache_ptbxl()
