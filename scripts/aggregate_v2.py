# -*- coding: utf-8 -*-
"""Aggregate SAP v2 runs (D:\\Cby\\AI_public_data\\results_v2\\) and compare paired bootstrap vs SAP v1 M0."""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

OUT_V1 = r"D:\Cby\AI_public_data\results"
OUT_V2 = r"D:\Cby\AI_public_data\results_v2"
COMMON = ["NORM", "STTC", "CD", "AF"]
MAIN6 = ["NORM", "MI", "STTC", "CD", "HYP", "AF"]
N_BOOT = 2000


def fast_auc(y, p):
    n1 = int(np.sum(y))
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        raise ValueError("single class")
    r = rankdata(p)
    return float((np.sum(r[y == 1]) - n1 * (n1 + 1) * 0.5) / (n1 * n0))


def paired_record_boot(y4, p_new4, p_old4, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y4)
    d_macro, d_st = [], []
    for _ in range(N_BOOT):
        ii = rng.integers(0, n, n)
        yy = y4[ii]
        try:
            a_new = [fast_auc(yy[:, k], p_new4[ii, k]) for k in range(4)]
            a_old = [fast_auc(yy[:, k], p_old4[ii, k]) for k in range(4)]
        except ValueError:
            continue
        d_macro.append(np.mean(a_new) - np.mean(a_old))
        d_st.append(a_new[1] - a_old[1])
    return dict(
        delta_macro_mean=float(np.mean(d_macro)),
        delta_macro_CI95=[float(x) for x in np.percentile(d_macro, [2.5, 97.5])],
        delta_sttc_mean=float(np.mean(d_st)),
        delta_sttc_CI95=[float(x) for x in np.percentile(d_st, [2.5, 97.5])],
    )


def paired_patient_boot(y4, p_new4, p_old4, groups, seed=42):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    grp_idx = [np.where(groups == g)[0] for g in ug]
    nu = len(ug)
    d_macro, d_st = [], []
    for _ in range(N_BOOT):
        samp = rng.integers(0, nu, nu)
        ii = np.concatenate([grp_idx[g] for g in samp])
        yy = y4[ii]
        try:
            a_new = [fast_auc(yy[:, k], p_new4[ii, k]) for k in range(4)]
            a_old = [fast_auc(yy[:, k], p_old4[ii, k]) for k in range(4)]
        except ValueError:
            continue
        d_macro.append(np.mean(a_new) - np.mean(a_old))
        d_st.append(a_new[1] - a_old[1])
    return dict(
        delta_macro_mean=float(np.mean(d_macro)),
        delta_macro_CI95=[float(x) for x in np.percentile(d_macro, [2.5, 97.5])],
        delta_sttc_mean=float(np.mean(d_st)),
        delta_sttc_CI95=[float(x) for x in np.percentile(d_st, [2.5, 97.5])],
    )


def ms(vals):
    return f"{np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f}" if len(vals) > 1 else f"{vals[0]:.4f}"


def main():
    runs = [
        ("M1_SpecHarm", 12),
        ("M2_FineST", 12),
        ("M3_BeatODVRep", 12),
        ("M3_BeatODVRep", 6),
        ("M3_BeatODVRep", 3),
    ]
    rows = []
    # Also include M0 from OUT_V1
    for L in (12, 6, 3):
        recs = []
        for s in (0, 1, 2):
            p = os.path.join(OUT_V1, f"{L}L_seed{s}.json")
            if os.path.exists(p):
                with open(p, "r", encoding="utf-8") as f:
                    recs.append(json.load(f))
        if recs:
            rows.append(("M0_RawBase", L, recs, None))

    for var, L in runs:
        recs, npzs = [], []
        for s in (0, 1, 2):
            jp = os.path.join(OUT_V2, f"{var}_{L}L_seed{s}.json")
            npzp = os.path.join(OUT_V2, f"{var}_{L}L_seed{s}_preds.npz")
            if os.path.exists(jp):
                with open(jp, "r", encoding="utf-8") as f:
                    recs.append(json.load(f))
                npzs.append(np.load(npzp))
        if recs:
            rows.append((var, L, recs, npzs))

    lines = ["# SAP v2 Formal Results Summary (PTB-XL Fold 10 & CPSC2018)\n"]
    lines.append("## 1. Overall 3-Seed Mean ± SD\n")
    lines.append("| Variant | Leads | Params | PTB Fold10 Macro4 | CPSC Macro4 (Legacy STTC) | CPSC Macro4 (Aligned ST_union) | CPSC STTC_head | CPSC ST_union | CPSC ST_dev | GPU ms | CPU ms |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for var, L, recs, _ in rows:
        params = recs[0]["params"]
        gpu_ms = np.mean([r["latency_gpu_ms_b1"] for r in recs])
        cpu_ms = np.mean([r["latency_cpu_ms_b1"] for r in recs])
        if var == "M0_RawBase":
            ptb = ms([r["ptbxl_test_common_macro_auc"] for r in recs])
            c_leg = ms([r["cpsc_common_macro_auc"] for r in recs])
            c_st = ms([r["cpsc_common_auc"]["STTC"] for r in recs])
            lines.append(f"| `{var}` | {L} | {params:,} | {ptb} | {c_leg} | {c_leg} (same) | {c_st} | {c_st} | - | {gpu_ms:.2f} | {cpu_ms:.2f} |")
        else:
            ptb = ms([r["ptbxl_test_common_macro_auc"] for r in recs])
            c_leg = ms([r["cpsc_legacy_macro_auc"] for r in recs])
            c_al = ms([r["cpsc_aligned_macro_auc"] for r in recs])
            c_st_h = ms([r["cpsc_legacy_auc"]["STTC"] for r in recs])
            c_st_u = ms([r["cpsc_aligned_auc"]["STTC"] for r in recs])
            c_st_d = ms([r["cpsc_stdev_auc"]["STTC"] for r in recs]) if "cpsc_stdev_auc" in recs[0] else "-"
            lines.append(f"| `{var}` | {L} | {params:,} | {ptb} | {c_leg} | {c_al} | {c_st_h} | {c_st_u} | {c_st_d} | {gpu_ms:.2f} | {cpu_ms:.2f} |")

    clab = pd.read_csv(r"D:\Cby\AI_public_data\labels\cpsc_labels.csv")
    dx = clab["dx_codes"].fillna("").astype(str)
    is_std = dx.str.contains("429622005").values
    is_ste = dx.str.contains("164931005").values
    is_sttc = (clab["STTC"].values == 1)
    is_af = (clab["AF"].values == 1)
    is_norm = (clab["NORM"].values == 1)
    is_cd = (clab["CD"].values == 1)
    m_3c = is_norm | is_sttc | is_cd
    m_std_only = (~is_sttc) | is_std
    m_ste_only = (~is_sttc) | is_ste
    af_no_st = is_af & (~is_sttc)

    def audit_vec(p_st):
        return dict(
            all=float(roc_auc_score(is_sttc, p_st)),
            STD_vs_nonSTTC=float(roc_auc_score(is_std[m_std_only], p_st[m_std_only])),
            STE_vs_nonSTTC=float(roc_auc_score(is_ste[m_ste_only], p_st[m_ste_only])),
            NORM_vs_STD=float(roc_auc_score(is_std[is_norm | is_std], p_st[is_norm | is_std])),
            NORM_vs_STE=float(roc_auc_score(is_ste[is_norm | is_ste], p_st[is_norm | is_ste])),
            no_AF=float(roc_auc_score(is_sttc[~is_af], p_st[~is_af])),
            subset_3class=float(roc_auc_score(is_sttc[m_3c], p_st[m_3c])),
            mean_p_AF_noSTTC=float(p_st[af_no_st].mean()),
            mean_p_NORM=float(p_st[is_norm].mean()),
            gap_AF_noSTTC_vs_NORM=float(p_st[af_no_st].mean() - p_st[is_norm].mean()),
        )

    lines.append("\n## 2. CPSC2018 Subgroup ST Audit (3-Seed Mean ± SD)\n")
    lines.append("| Variant | Leads | Readout | ALL STTC | STD vs nonSTTC | STE vs nonSTTC | NORM vs STD | NORM vs STE | no_AF | 3-Class Subset | AF&~STTC mean p | NORM mean p | Gap(AF-~STTC - NORM) |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for var, L, recs, _ in rows:
        if var == "M0_RawBase":
            au = [audit_vec(np.load(os.path.join(OUT_V1, f"{L}L_seed{s}_preds.npz"))["cpsc_prob"][:, 1]) for s in (0, 1, 2)]
            lines.append(
                f"| `{var}` | {L} | `STTC_head` | "
                f"{ms([a['all'] for a in au])} | "
                f"{ms([a['STD_vs_nonSTTC'] for a in au])} | "
                f"{ms([a['STE_vs_nonSTTC'] for a in au])} | "
                f"{ms([a['NORM_vs_STD'] for a in au])} | "
                f"{ms([a['NORM_vs_STE'] for a in au])} | "
                f"{ms([a['no_AF'] for a in au])} | "
                f"{ms([a['subset_3class'] for a in au])} | "
                f"{ms([a['mean_p_AF_noSTTC'] for a in au])} | "
                f"{ms([a['mean_p_NORM'] for a in au])} | "
                f"{ms([a['gap_AF_noSTTC_vs_NORM'] for a in au])} |"
            )
            continue
        readouts = ["STTC_head"] if var == "M1_SpecHarm" else ["STTC_head", "ST_union", "ST_dev"]
        for ro in readouts:
            au = [r["cpsc_st_audits"][ro] for r in recs]
            lines.append(
                f"| `{var}` | {L} | `{ro}` | "
                f"{ms([a['all'] for a in au])} | "
                f"{ms([a['STD_vs_nonSTTC'] for a in au])} | "
                f"{ms([a['STE_vs_nonSTTC'] for a in au])} | "
                f"{ms([a['NORM_vs_STD'] for a in au])} | "
                f"{ms([a['NORM_vs_STE'] for a in au])} | "
                f"{ms([a['no_AF'] for a in au])} | "
                f"{ms([a['subset_3class'] for a in au])} | "
                f"{ms([a['mean_p_AF_noSTTC'] for a in au])} | "
                f"{ms([a['mean_p_NORM'] for a in au])} | "
                f"{ms([a['gap_AF_noSTTC_vs_NORM'] for a in au])} |"
            )

    lines.append("\n## 3. Paired Bootstrap (2,000 resamples) vs SAP v1 `M0_RawBase` (Ensemble-averaged 3-seed Probabilities)\n")
    lines.append("| Comparison | PTB Fold10 ΔMacro4 (95% CI) | PTB Fold10 ΔSTTC (95% CI) | CPSC ΔMacro4 Aligned (95% CI) | CPSC ΔST Aligned (95% CI) | CPSC ΔMacro4 Legacy (95% CI) |")
    lines.append("|---|---|---|---|---|---|")

    m0_cache = {}
    for L in (12, 6, 3):
        arrs = [np.load(os.path.join(OUT_V1, f"{L}L_seed{s}_preds.npz")) for s in (0, 1, 2)]
        p_ptb = np.mean([a["ptbxl_te_prob"][:, [0, 2, 3, 5]] for a in arrs], axis=0)
        y_ptb = arrs[0]["ptbxl_te_y"][:, [0, 2, 3, 5]]
        p_cp = np.mean([a["cpsc_prob"] for a in arrs], axis=0)
        y_cp = arrs[0]["cpsc_y"]
        te_grp = arrs[0]["ptbxl_te_group"]
        m0_cache[L] = (y_ptb, p_ptb, te_grp, y_cp, p_cp)

    for var, L, recs, npzs in rows:
        if var == "M0_RawBase" or npzs is None:
            continue
        if len(npzs) < 3:
            continue
        y_ptb, p_ptb0, te_grp, y_cp, p_cp0 = m0_cache[L]
        # Verify alignment
        assert np.array_equal(y_cp, npzs[0]["cpsc_y"])
        assert np.array_equal(te_grp, npzs[0]["ptbxl_te_group"])
        p_ptb_new = np.mean([n["ptbxl_te_prob"][:, [0, 2, 3, 5]] for n in npzs], axis=0)
        p_cp_al = np.mean([n["cpsc_prob_aligned"] for n in npzs], axis=0)
        p_cp_leg = np.mean([n["cpsc_prob_legacy"] for n in npzs], axis=0)

        b_ptb = paired_patient_boot(y_ptb, p_ptb_new, p_ptb0, te_grp)
        b_al = paired_record_boot(y_cp, p_cp_al, p_cp0)
        b_leg = paired_record_boot(y_cp, p_cp_leg, p_cp0)
        lines.append(
            f"| `{var}_{L}L` vs `M0_{L}L` | "
            f"{b_ptb['delta_macro_mean']:+.4f} [{b_ptb['delta_macro_CI95'][0]:+.4f}, {b_ptb['delta_macro_CI95'][1]:+.4f}] | "
            f"{b_ptb['delta_sttc_mean']:+.4f} [{b_ptb['delta_sttc_CI95'][0]:+.4f}, {b_ptb['delta_sttc_CI95'][1]:+.4f}] | "
            f"{b_al['delta_macro_mean']:+.4f} [{b_al['delta_macro_CI95'][0]:+.4f}, {b_al['delta_macro_CI95'][1]:+.4f}] | "
            f"{b_al['delta_sttc_mean']:+.4f} [{b_al['delta_sttc_CI95'][0]:+.4f}, {b_al['delta_sttc_CI95'][1]:+.4f}] | "
            f"{b_leg['delta_macro_mean']:+.4f} [{b_leg['delta_macro_CI95'][0]:+.4f}, {b_leg['delta_macro_CI95'][1]:+.4f}] |"
        )

    lines.append("\n## 4. CPSC2018 Per-Class AUROC & Sensitivity/Specificity (Fold-9 Youden Thresholds, 3-Seed Mean)\n")
    lines.append("| Variant | Leads | NORM | STTC (Legacy / Aligned) | CD | AF | ST Aligned Sens | ST Aligned Spec | CPSC Unpadded | CPSC >=1 Label |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for var, L, recs, _ in rows:
        if var == "M0_RawBase":
            au_norm = ms([r["cpsc_common_auc"]["NORM"] for r in recs])
            au_st = ms([r["cpsc_common_auc"]["STTC"] for r in recs])
            au_cd = ms([r["cpsc_common_auc"]["CD"] for r in recs])
            au_af = ms([r["cpsc_common_auc"]["AF"] for r in recs])
            sens = ms([r["cpsc_operating_point_fold9_thresholds"]["STTC"]["sens"] for r in recs])
            spec = ms([r["cpsc_operating_point_fold9_thresholds"]["STTC"]["spec"] for r in recs])
            unpad = ms([r["cpsc_unpadded_common_macro_auc"] for r in recs])
            has_lbl_m = m_has_lbl = (clab[COMMON].values.sum(1) > 0)
            hasl = ms([np.mean([roc_auc_score(clab[COMMON].values[m_has_lbl, k],
                                              np.load(os.path.join(OUT_V1, f"{L}L_seed{s}_preds.npz"))["cpsc_prob"][m_has_lbl, k])
                                for k in range(4)]) for s in (0, 1, 2)])
            lines.append(f"| `{var}` | {L} | {au_norm} | {au_st} | {au_cd} | {au_af} | {sens} | {spec} | {unpad} | {hasl} |")
            continue
        au_norm = ms([r["cpsc_aligned_auc"]["NORM"] for r in recs])
        au_st_leg = ms([r["cpsc_legacy_auc"]["STTC"] for r in recs])
        au_st_al = ms([r["cpsc_aligned_auc"]["STTC"] for r in recs])
        au_cd = ms([r["cpsc_aligned_auc"]["CD"] for r in recs])
        au_af = ms([r["cpsc_aligned_auc"]["AF"] for r in recs])
        sens = ms([r["cpsc_op_aligned"]["STTC"]["sens"] for r in recs])
        spec = ms([r["cpsc_op_aligned"]["STTC"]["spec"] for r in recs])
        unpad = ms([r["cpsc_aligned_unpadded_macro_auc"] for r in recs])
        hasl = ms([r["cpsc_aligned_haslabel_macro_auc"] for r in recs])
        lines.append(f"| `{var}` | {L} | {au_norm} | {au_st_leg} / {au_st_al} | {au_cd} | {au_af} | {sens} | {spec} | {unpad} | {hasl} |")

    lines.append("\n## 5. PTB-XL Fold 10 Detailed All-Head AUROC (3-Seed Mean ± SD)\n")
    cols5 = ["NORM", "MI", "STTC", "CD", "HYP", "AF", "STD_", "STE_INJ", "ST_dev", "STTC_form", "ST_spec_by_union"]
    lines.append("| Variant | Leads | " + " | ".join(cols5) + " |")
    lines.append("|---|---:|" + "---:|" * len(cols5))
    for var, L, recs, _ in rows:
        if var == "M0_RawBase":
            vals = [ms([r["ptbxl_test_all6_auc"][c] for r in recs]) if c in recs[0]["ptbxl_test_all6_auc"] else "-" for c in cols5]
        else:
            vals = [ms([r["ptbxl_test_all_auc"][c] for r in recs]) if c in recs[0]["ptbxl_test_all_auc"] else "-" for c in cols5]
        lines.append(f"| `{var}` | {L} | " + " | ".join(vals) + " |")

    lines.append("\n## 6. CPSC2018 STD (n=869) vs STE (n=220) Head-Level Ensemble Decomposition\n")
    lines.append("| Variant | Leads | Head | STD vs nonSTTC | STE vs nonSTTC | NORM vs STE | mean_p(STE) | mean_p(NORM) |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
    for var, L, recs, npzs in rows:
        if var == "M0_RawBase" or npzs is None:
            continue
        ps = np.mean([n["cpsc_prob_all"] for n in npzs], axis=0)
        head_map = [("NORM", 0), ("MI", 1), ("STTC", 2)]
        if ps.shape[1] > 7:
            head_map += [("STD_", 6), ("STE_INJ", 7), ("ST_dev", 8)]
        for hname, hidx in head_map:
            vec = ps[:, hidx]
            lines.append(
                f"| `{var}` | {L} | `{hname}` | "
                f"{roc_auc_score(is_std[m_std_only], vec[m_std_only]):.4f} | "
                f"{roc_auc_score(is_ste[m_ste_only], vec[m_ste_only]):.4f} | "
                f"{roc_auc_score(is_ste[is_norm | is_ste], vec[is_norm | is_ste]):.4f} | "
                f"{vec[is_ste].mean():.4f} | {vec[is_norm].mean():.4f} |"
            )
        if ps.shape[1] > 7:
            pu = 1.0 - (1.0 - ps[:, 6]) * (1.0 - ps[:, 7])
            lines.append(
                f"| `{var}` | {L} | `ST_union` | "
                f"{roc_auc_score(is_std[m_std_only], pu[m_std_only]):.4f} | "
                f"{roc_auc_score(is_ste[m_ste_only], pu[m_ste_only]):.4f} | "
                f"{roc_auc_score(is_ste[is_norm | is_ste], pu[is_norm | is_ste]):.4f} | "
                f"{pu[is_ste].mean():.4f} | {pu[is_norm].mean():.4f} |"
            )

    md = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_V2, "summary_v2.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md, flush=True)


if __name__ == "__main__":
    main()
