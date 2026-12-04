# -*- coding: utf-8 -*-
"""
Sensitivity analysis (post hoc, added 2026-12-04 after site-coding audit):
  Primary pooled endpoint kept as pre-specified (AF = 164889003 only; macro-4 = NORM, ST_strict, CD, AF).
  Here AF is redefined as AF-or-atrial-flutter (164889003 or 164890007) to account for the
  Ningbo subset, which has no AF code but 7,615 flutter-coded records.
  No retraining, no threshold change. Paired record-level bootstrap (2,000 resamples).
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

RES = r"D:\Cby\AI_public_data\results_v2"
LBL = r"D:\Cby\AI_public_data\labels\chapman_labels.csv"
N_BOOT = 2000


def fast_auc(y, s):
    y = np.asarray(y).astype(int)
    npos = y.sum()
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


df = pd.read_csv(LBL, dtype={"rec_id": str})
dx = df["dx_codes"].fillna("")
af_or_fl = ((df["AF"] == 1) | dx.str.contains("164890007")).astype(int).values
chap = (df["subcohort"] == "Chapman").values
ning = ~chap
y_norm = df["NORM"].values
y_st = df["ST_strict"].values
y_cd = df["CD"].values
y_af = df["AF"].values

rows = []
boot_store = {}
rng = np.random.default_rng(0)
n = len(df)
idx_boot = [rng.integers(0, n, n) for _ in range(N_BOOT)]

for var, L in [("M0_RawBase", 12), ("M3_BeatODVRep", 12), ("M3_BeatODVRep", 6), ("M3_BeatODVRep", 3)]:
    z = np.load(f"{RES}\\chapman_ens_{var}_{L}L.npz")
    ps = z["prob_strict4"]  # [NORM, ST_strict, CD, AF]
    pall = z["prob_all"]
    p_af = pall[:, 5]
    name = f"{var}_{L}L"

    def macro(idx_or_none, af_label, sc):
        # sc: 'pre' uses AF label; 'fl' uses AF-or-flutter label
        ylab = af_label
        if idx_or_none is None:
            a = [fast_auc(y_norm, ps[:, 0]), fast_auc(y_st, ps[:, 1]), fast_auc(y_cd, ps[:, 2]), fast_auc(ylab, p_af)]
        else:
            i = idx_or_none
            a = [fast_auc(y_norm[i], ps[i, 0]), fast_auc(y_st[i], ps[i, 1]), fast_auc(y_cd[i], ps[i, 2]), fast_auc(ylab[i], p_af[i])]
        return float(np.mean(a)), a

    m_pre, a_pre = macro(None, y_af, "pre")
    m_fl, a_fl = macro(None, af_or_fl, "fl")
    # AF-or-flutter pooled AUROC and within-site
    af_fl_chap = fast_auc(af_or_fl[chap], p_af[chap])
    af_fl_ning = fast_auc(af_or_fl[ning], p_af[ning])
    # paired bootstrap of delta vs baseline is done below for M3 only
    rows.append(dict(variant=name, macro4_pre=m_pre, macro4_AFflutter=m_fl,
                     AF_pre=a_pre[3], AF_flutter_pooled=a_fl[3],
                     AF_flutter_Chapman=af_fl_chap, AF_flutter_Ningbo=af_fl_ning))
    boot_store[name] = (ps, p_af)

res = pd.DataFrame(rows).set_index("variant")
print(res.round(4).to_string())

# Paired bootstrap of delta(M3 - M0) at same leads, macro-4 with AF-or-flutter
def boot_delta(name_a, name_b, label):
    pa, fa = boot_store[name_a]
    pb, fb = boot_store[name_b]
    deltas = []
    for ii in idx_boot:
        def mac(p_st_arr, p_af_arr):
            return np.mean([
                fast_auc(y_norm[ii], p_st_arr[ii, 0]),
                fast_auc(y_st[ii], p_st_arr[ii, 1]),
                fast_auc(y_cd[ii], p_st_arr[ii, 2]),
                fast_auc(label[ii], p_af_arr[ii]),
            ])
        deltas.append(mac(pb, fb) - mac(pa, fa))
    d = np.array(deltas)
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

print("\nPaired bootstrap (M3 - M0 same lead), macro-4:")
for L in [12]:
    m, lo, hi = boot_delta("M0_RawBase_12L", "M3_BeatODVRep_12L", af_or_fl)
    print(f"  AF-or-flutter label, 12 L: mean {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    m2, lo2, hi2 = boot_delta("M0_RawBase_12L", "M3_BeatODVRep_12L", y_af)
    print(f"  AF-only label (pre-specified), 12 L: mean {m2:+.4f} [{lo2:+.4f}, {hi2:+.4f}]")

res.to_csv(rf"{RES}\sensitivity_af_flutter.csv", encoding="utf-8-sig")
print("saved", rf"{RES}\sensitivity_af_flutter.csv")
