# -*- coding: utf-8 -*-
"""
Post-hoc audit (added 2026-12-04 after discovering site-specific label coding in ecg-arrhythmia 1.0.0):
  - Ningbo subset has 0 records with AF code 164889003 but 7,615 with atrial flutter 164890007 (any position).
  - Ningbo subset has 0 records with STE code 164931005.
This script stratifies the existing ensemble predictions (no retraining, no new thresholds) by subcohort
and reports within-site AUROCs. It is an AUDIT, not a pre-specified endpoint.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RES = r"D:\Cby\AI_public_data\results_v2"
LBL = r"D:\Cby\AI_public_data\labels\chapman_labels.csv"

df = pd.read_csv(LBL, dtype={"rec_id": str})
dx = df["dx_codes"].fillna("")
df["AFL"] = dx.str.contains("164890007").astype(int)
df["STE_code"] = dx.str.contains("164931005").astype(int)
chap = (df["subcohort"] == "Chapman").values
ning = ~chap

print("Counts:")
print(df.groupby("subcohort")[["AF", "AFL", "STE_code", "STD", "STE", "NORM"]].sum().to_string())


def auc(y, s):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def report(var, L):
    z = np.load(f"{RES}\\chapman_ens_{var}_{L}L.npz")
    p = z["prob_all"]
    # M3 head order (10): NORM, MI, STTC, CD, HYP, AF, STD_, STE_INJ, ST_dev, STTC_form
    # M0 head order (6): NORM, MI, STTC, CD, HYP, AF
    p_norm, p_af = p[:, 0], p[:, 5]
    p_st = p[:, 6] if p.shape[1] > 6 else p[:, 2]  # STD head if M3 else STTC head
    p_ste = p[:, 7] if p.shape[1] > 6 else None
    out = {}
    # AF within Chapman (AF vs all other Chapman records)
    out["AF_vs_all_Chapman"] = auc(df.loc[chap, "AF"], p_af[chap])
    # AF within Chapman, excluding flutter-coded records from negatives
    keep = chap & ((df["AFL"] == 0).values | (df["AF"] == 1).values)
    out["AF_vs_nonFlutter_Chapman"] = auc(df.loc[keep, "AF"], p_af[keep])
    # Ningbo: AF-head score separating flutter-coded records from NORM-coded records
    nm = ning & (df["NORM"] == 1).values
    fl = ning & (df["AFL"] == 1).values
    sel = nm | fl
    out["Ningbo_AFL_vs_NORM_AFhead"] = auc(df.loc[sel, "AFL"], p_af[sel])
    # Pooled AF (as in the pre-registered pooled readout)
    out["AF_pooled_all"] = auc(df["AF"], p_af)
    # NORM pooled and within site
    out["NORM_pooled"] = auc(df["NORM"], p_norm)
    out["NORM_Chapman"] = auc(df.loc[chap, "NORM"], p_norm[chap])
    out["NORM_Ningbo"] = auc(df.loc[ning, "NORM"], p_norm[ning])
    # STD vs non-STD within site
    out["STD_pooled"] = auc(df["STD"], p_st)
    out["STD_Chapman"] = auc(df.loc[chap, "STD"], p_st[chap])
    out["STD_Ningbo"] = auc(df.loc[ning, "STD"], p_st[ning])
    if p_ste is not None:
        out["STE_Chapman_vs_nonSTD_STE_head"] = auc(df.loc[chap, "STE"], p_ste[chap])
    return out


rows = []
for var, L in [("M0_RawBase", 12), ("M3_BeatODVRep", 12), ("M3_BeatODVRep", 6), ("M3_BeatODVRep", 3)]:
    try:
        o = report(var, L)
    except FileNotFoundError:
        continue
    o["variant"] = f"{var}_{L}L"
    rows.append(o)

res = pd.DataFrame(rows).set_index("variant").T
print("\nEnsemble (3-seed mean probabilities) audit AUROCs:")
print(res.round(4).to_string())
res.to_csv(rf"{RES}\audit_chapman_subcohort.csv", encoding="utf-8-sig")
