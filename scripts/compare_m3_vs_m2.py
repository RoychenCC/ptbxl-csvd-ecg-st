# -*- coding: utf-8 -*-
"""
Post hoc check (2026-12-04): does BeatOD-VRep (M3) beat the fine-grained-ST model without beat streams (M2)?
 - CPSC2018: aligned readouts (ST_union for M2 and M3), 3-seed mean probabilities, paired record bootstrap.
 - ecg-arrhythmia: ensemble (3-seed mean) strict macro-4 and ST_strict, paired record bootstrap.
No retraining, no threshold change. Also verifies the ensemble ST_strict values quoted in the abstract.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

RES = r"D:\Cby\AI_public_data\results_v2"
LBL = r"D:\Cby\AI_public_data\labels\chapman_labels.csv"
N_BOOT = 2000
rng = np.random.default_rng(1)


def fast_auc(y, s):
    y = np.asarray(y).astype(int)
    npos = y.sum()
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def boot_diff(fn_b, fn_a, n, seed_idx):
    """fn_x(idx) returns metric vector; diff = A - B (A = M3, B = M2)."""
    base = fn_a(np.arange(n)) - fn_b(np.arange(n))
    ds = []
    for _ in range(N_BOOT):
        ii = rng.integers(0, n, n)
        ds.append(fn_a(ii) - fn_b(ii))
    ds = np.array(ds)
    return base, np.percentile(ds, 2.5, axis=0), np.percentile(ds, 97.5, axis=0)


# ---------- CPSC2018 ----------
cy = None
cp = {"M2": [], "M3": []}
for var, key in [("M2_FineST", "M2"), ("M3_BeatODVRep", "M3")]:
    for s in range(3):
        z = np.load(f"{RES}\\{var}_12L_seed{s}_preds.npz")
        cp[key].append(z["cpsc_prob_aligned"])
        if cy is None:
            cy = z["cpsc_y"]
p2 = np.mean(cp["M2"], axis=0)
p3 = np.mean(cp["M3"], axis=0)
# cpsc_y columns: NORM, STTC, CD, AF (aligned)
print("CPSC cols check: y mean", cy.mean(axis=0).round(3))


def cpsc_metrics(ii, p):
    y = cy[ii]
    pp = p[ii]
    return np.array([fast_auc(y[:, 0], pp[:, 0]), fast_auc(y[:, 1], pp[:, 1]),
                     fast_auc(y[:, 2], pp[:, 2]), fast_auc(y[:, 3], pp[:, 3])])


def cpsc_macro(ii):
    return cpsc_metrics(ii, p3).mean()


def cpsc_macro_m2(ii):
    return cpsc_metrics(ii, p2).mean()


n_c = len(cy)
m2_macro = cpsc_metrics(np.arange(n_c), p2)
m3_macro = cpsc_metrics(np.arange(n_c), p3)
print("CPSC ensemble per-class M2:", m2_macro.round(4), "macro", m2_macro.mean().round(4))
print("CPSC ensemble per-class M3:", m3_macro.round(4), "macro", m3_macro.mean().round(4))

diffs = []
for _ in range(N_BOOT):
    ii = rng.integers(0, n_c, n_c)
    diffs.append(cpsc_metrics(ii, p3).mean() - cpsc_metrics(ii, p2).mean())
diffs = np.array(diffs)
print(f"CPSC macro-4 M3 - M2 (ensemble, aligned): {m3_macro.mean()-m2_macro.mean():+.4f} "
      f"[{np.percentile(diffs,2.5):+.4f}, {np.percentile(diffs,97.5):+.4f}]")
st_d = []
for _ in range(N_BOOT):
    ii = rng.integers(0, n_c, n_c)
    st_d.append(fast_auc(cy[ii, 1], p3[ii, 1]) - fast_auc(cy[ii, 1], p2[ii, 1]))
st_d = np.array(st_d)
print(f"CPSC ST-T readout M3 - M2: {fast_auc(cy[:,1],p3[:,1])-fast_auc(cy[:,1],p2[:,1]):+.4f} "
      f"[{np.percentile(st_d,2.5):+.4f}, {np.percentile(st_d,97.5):+.4f}]")

# ---------- ecg-arrhythmia ----------
df = pd.read_csv(LBL, dtype={"rec_id": str})
ys = np.column_stack([df["NORM"], df["ST_strict"], df["CD"], df["AF"]])
e2 = np.load(f"{RES}\\chapman_ens_M2_FineST_12L.npz")["prob_strict4"]
e3 = np.load(f"{RES}\\chapman_ens_M3_BeatODVRep_12L.npz")["prob_strict4"]
e0 = np.load(f"{RES}\\chapman_ens_M0_RawBase_12L.npz")["prob_strict4"]
print("\nEcg-arrhythmia ensemble ST_strict: M0 %.4f  M2 %.4f  M3 %.4f" % (
    fast_auc(ys[:, 1], e0[:, 1]), fast_auc(ys[:, 1], e2[:, 1]), fast_auc(ys[:, 1], e3[:, 1])))
n_e = len(ys)


def ecg_metrics(ii, p):
    y = ys[ii]
    pp = p[ii]
    return np.array([fast_auc(y[:, k], pp[:, k]) for k in range(4)])


m2e = ecg_metrics(np.arange(n_e), e2)
m3e = ecg_metrics(np.arange(n_e), e3)
print("Ecg ensemble macro-4 M2 %.4f  M3 %.4f" % (m2e.mean(), m3e.mean()))
dm, dst = [], []
for _ in range(N_BOOT):
    ii = rng.integers(0, n_e, n_e)
    a = ecg_metrics(ii, e3)
    b = ecg_metrics(ii, e2)
    dm.append(a.mean() - b.mean())
    dst.append(a[1] - b[1])
dm = np.array(dm)
dst = np.array(dst)
print(f"Ecg macro-4 M3 - M2: {m3e.mean()-m2e.mean():+.4f} [{np.percentile(dm,2.5):+.4f}, {np.percentile(dm,97.5):+.4f}]")
print(f"Ecg ST_strict M3 - M2: {m3e[1]-m2e[1]:+.4f} [{np.percentile(dst,2.5):+.4f}, {np.percentile(dst,97.5):+.4f}]")
