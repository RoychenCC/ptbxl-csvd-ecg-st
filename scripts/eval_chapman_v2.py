# -*- coding: utf-8 -*-
"""
SAP v2-Ext: Zero-shot evaluation of all 24 trained checkpoints (M0 12/6/3L, M1 12L, M2 12L, M3 12/6/3L x 3 seeds)
on the second independent multi-label cohort ecg-arrhythmia 1.0.0 (Chapman-Shaoxing + Ningbo, n=45,150).

Strictly zero retraining, zero fine-tuning, zero external threshold selection.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_eval_v2 import BeatODVRepResNet1D, LEAD_IDX, ResNet1D

LABELS = r"D:\Cby\AI_public_data\labels"
CACHE = r"D:\Cby\AI_public_data\cache"
OUT_V1 = r"D:\Cby\AI_public_data\results"
OUT_V2 = r"D:\Cby\AI_public_data\results_v2"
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
        delta_st_mean=float(np.mean(d_st)),
        delta_st_CI95=[float(x) for x in np.percentile(d_st, [2.5, 97.5])],
    )


def ms(vals):
    return f"{np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f}" if len(vals) > 1 else f"{vals[0]:.4f}"


def compute_scales(device):
    lab = pd.read_csv(os.path.join(LABELS, "ptbxl_labels_v2.csv"))
    tr = np.where(lab["strat_fold"].values <= 8)[0]
    te = np.where(lab["strat_fold"].values == 10)[0]
    sub = tr[:: max(1, len(tr) // 2000)]

    Xp_raw = np.load(os.path.join(CACHE, "ptbxl_X.npy"), mmap_mode="r")
    Xp_bp = np.load(os.path.join(CACHE, "ptbxl_X_bp.npy"), mmap_mode="r")
    Bp_med = np.load(os.path.join(CACHE, "ptbxl_B_med.npy"), mmap_mode="r")

    sc = {}
    for L in (12, 6, 3):
        idx = LEAD_IDX[L]
        sc[("raw", L)] = torch.from_numpy(np.ascontiguousarray(Xp_raw[sub][:, idx, :])).to(device).float().std(dim=(0, 2), keepdim=True).clamp_min(1e-3)
        sc[("bp", L)] = torch.from_numpy(np.ascontiguousarray(Xp_bp[sub][:, idx, :])).to(device).float().std(dim=(0, 2), keepdim=True).clamp_min(1e-3)
        sc[("med", L)] = torch.from_numpy(np.ascontiguousarray(Bp_med[sub][:, idx, :])).to(device).float().std(dim=(0, 2), keepdim=True).clamp_min(1e-3)
    return sc, Xp_raw, Xp_bp, Bp_med, te


@torch.no_grad()
def predict_mmap(model, X_mm, B_mm, sc_x, sc_b, idx, is_m3, device, bs=1024, limit=None):
    model.eval()
    N = X_mm.shape[0] if limit is None else min(limit, X_mm.shape[0])
    out = []
    for i in range(0, N, bs):
        e = min(N, i + bs)
        xb = torch.from_numpy(np.ascontiguousarray(X_mm[i:e][:, idx, :])).to(device).float() / sc_x
        if is_m3:
            bb = torch.from_numpy(np.ascontiguousarray(B_mm[i:e][:, idx, :])).to(device).float() / sc_b
            vb = bb[:, :, 85:360]
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(xb, bb, vb)
        else:
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(xb)
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out, 0)


def st_strict_audit(p_st, df):
    y_st = df["ST_strict"].values == 1
    is_std = df["STD"].values == 1
    is_ste = df["STE"].values == 1
    is_af = df["AF"].values == 1
    is_norm = df["NORM"].values == 1
    is_cd = df["CD"].values == 1
    m_3c = is_norm | y_st | is_cd
    m_std = (~y_st) | is_std
    m_ste = (~y_st) | is_ste
    af_no_st = is_af & (~y_st)
    return dict(
        all=float(roc_auc_score(y_st, p_st)),
        STD_vs_non=float(roc_auc_score(is_std[m_std], p_st[m_std])),
        STE_vs_non=float(roc_auc_score(is_ste[m_ste], p_st[m_ste])),
        NORM_vs_STD=float(roc_auc_score(is_std[is_norm | is_std], p_st[is_norm | is_std])),
        NORM_vs_STE=float(roc_auc_score(is_ste[is_norm | is_ste], p_st[is_norm | is_ste])),
        no_AF=float(roc_auc_score(y_st[~is_af], p_st[~is_af])),
        subset_3class=float(roc_auc_score(y_st[m_3c], p_st[m_3c])),
        mean_p_AF_noST=float(p_st[af_no_st].mean()),
        mean_p_NORM=float(p_st[is_norm].mean()),
        gap_AF_noST_vs_NORM=float(p_st[af_no_st].mean() - p_st[is_norm].mean()),
    )


def sens_spec_1d(y, p, thr):
    pred = p >= thr
    tp = int(np.sum(pred & (y == 1)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    fp = int(np.sum(pred & (y == 0)))
    return dict(sens=float(tp / max(tp + fn, 1)), spec=float(tn / max(tn + fp, 1)))


def main():
    device = torch.device("cuda")
    df = pd.read_csv(os.path.join(LABELS, "chapman_labels.csv"))
    N = len(df)
    print(f"Loaded chapman_labels: N={N}", flush=True)

    sc, Xp_raw, Xp_bp, Bp_med, ptb_te = compute_scales(device)
    Xc_raw = np.load(os.path.join(CACHE, "chapman_X.npy"), mmap_mode="r")
    Xc_bp = np.load(os.path.join(CACHE, "chapman_X_bp.npy"), mmap_mode="r")
    Bc_med = np.load(os.path.join(CACHE, "chapman_B_med.npy"), mmap_mode="r")

    # Sanity check: verify weight loading matches saved fold-10 predictions exactly
    for chk_name, is_v1 in [("12L_seed0", True), ("M3_BeatODVRep_12L_seed0", False)]:
        idx = LEAD_IDX[12]
        if is_v1:
            m = ResNet1D(12, 6).to(device)
            m.load_state_dict(torch.load(os.path.join(OUT_V1, f"{chk_name}.pt"), map_location=device))
            p_chk = predict_mmap(m, Xp_raw[ptb_te[:256]], None, sc[("raw", 12)], None, idx, False, device, bs=256)
            ref = np.load(os.path.join(OUT_V1, f"{chk_name}_preds.npz"))["ptbxl_te_prob"][:256]
        else:
            m = BeatODVRepResNet1D(12, detach_phys=True).to(device)
            m.load_state_dict(torch.load(os.path.join(OUT_V2, f"{chk_name}.pt"), map_location=device))
            p_chk = predict_mmap(m, Xp_bp[ptb_te[:256]], Bp_med[ptb_te[:256]], sc[("bp", 12)], sc[("med", 12)], idx, True, device, bs=256)
            ref = np.load(os.path.join(OUT_V2, f"{chk_name}_preds.npz"))["ptbxl_te_prob"][:256]
        diff = float(np.max(np.abs(p_chk - ref)))
        print(f"Weight alignment self-check [{chk_name}]: max_abs_diff = {diff:.6f}", flush=True)
        assert diff < 1e-3, f"Alignment mismatch {diff}"

    configs = [
        ("M0_RawBase", 12), ("M0_RawBase", 6), ("M0_RawBase", 3),
        ("M1_SpecHarm", 12), ("M2_FineST", 12),
        ("M3_BeatODVRep", 12), ("M3_BeatODVRep", 6), ("M3_BeatODVRep", 3),
    ]

    y_strict4 = df[["NORM", "ST_strict", "CD", "AF"]].values.astype(np.float32)
    y_broad4 = df[["NORM", "ST_broad_all", "CD", "AF"]].values.astype(np.float32)
    no_flat = (df["flat_lead_cnt"].values == 0)
    no_pm = (df["pacemaker"].values == 0)
    is_chap = (df["subcohort"].values == "Chapman")
    is_ning = (df["subcohort"].values == "Ningbo")
    y_norm_sr = df["NORM_pure_sr"].values
    y_cd_cpsc = df["CD_cpsc"].values
    y_mi = df["MI"].values
    y_hyp = df["HYP"].values

    ens_strict = {}
    ens_broad = {}
    all_seed_res = {}

    for var, L in configs:
        idx = LEAD_IDX[L]
        n_leads = len(idx)
        seed_recs = []
        p_strict_seeds, p_broad_seeds, p_all_seeds = [], [], []
        t0 = time.time()
        for s in (0, 1, 2):
            if var == "M0_RawBase":
                m = ResNet1D(n_leads, 6).to(device)
                m.load_state_dict(torch.load(os.path.join(OUT_V1, f"{L}L_seed{s}.pt"), map_location=device))
                p = predict_mmap(m, Xc_raw, None, sc[("raw", L)], None, idx, False, device)
                with open(os.path.join(OUT_V1, f"{L}L_seed{s}.json"), encoding="utf-8") as f:
                    thr_st = json.load(f)["cpsc_operating_point_fold9_thresholds"]["STTC"]["threshold"]
            else:
                n_out = 6 if var == "M1_SpecHarm" else 10
                is_m3 = (var == "M3_BeatODVRep")
                m = (BeatODVRepResNet1D(n_leads, True) if is_m3 else ResNet1D(n_leads, n_out)).to(device)
                m.load_state_dict(torch.load(os.path.join(OUT_V2, f"{var}_{L}L_seed{s}.pt"), map_location=device))
                p = predict_mmap(m, Xc_bp, Bc_med, sc[("bp", L)], sc[("med", L)], idx, is_m3, device)
                with open(os.path.join(OUT_V2, f"{var}_{L}L_seed{s}.json"), encoding="utf-8") as f:
                    thr_st = json.load(f)["cpsc_op_aligned"]["STTC"]["threshold"]

            has_aux = (p.shape[1] == 10)
            p_union = (1.0 - (1.0 - p[:, 6]) * (1.0 - p[:, 7])) if has_aux else p[:, 2]
            p_sttc = p[:, 2]
            p_form = p[:, 9] if has_aux else p[:, 2]
            p_stdev = p[:, 8] if has_aux else p[:, 2]

            p_s4 = np.column_stack([p[:, 0], p_union, p[:, 3], p[:, 5]])
            p_b4 = np.column_stack([p[:, 0], p_sttc, p[:, 3], p[:, 5]])
            p_strict_seeds.append(p_s4)
            p_broad_seeds.append(p_b4)
            p_all_seeds.append(p)

            auc_s4 = [fast_auc(y_strict4[:, k], p_s4[:, k]) for k in range(4)]
            auc_b4 = [fast_auc(y_broad4[:, k], p_b4[:, k]) for k in range(4)]
            op_st = sens_spec_1d(y_strict4[:, 1], p_union, thr_st)

            rec = dict(
                macro4_strict=float(np.mean(auc_s4)),
                strict_per_class=dict(NORM=auc_s4[0], ST_strict=auc_s4[1], CD=auc_s4[2], AF=auc_s4[3]),
                macro4_broad=float(np.mean(auc_b4)),
                broad_ST_by_STTC=auc_b4[1],
                broad_ST_by_form=fast_auc(y_broad4[:, 1], p_form),
                broad_ST_by_union=fast_auc(y_broad4[:, 1], p_union),
                strict_ST_by_STTC=fast_auc(y_strict4[:, 1], p_sttc),
                strict_ST_by_stdev=fast_auc(y_strict4[:, 1], p_stdev),
                strict_audit=st_strict_audit(p_union, df),
                strict_audit_STTC=st_strict_audit(p_sttc, df),
                op_strict=op_st,
                sens_no_flat=float(np.mean([fast_auc(y_strict4[no_flat, k], p_s4[no_flat, k]) for k in range(4)])),
                sens_no_pm=float(np.mean([fast_auc(y_strict4[no_pm, k], p_s4[no_pm, k]) for k in range(4)])),
                sens_pure_sr=fast_auc(y_norm_sr, p[:, 0]),
                sens_cd_cpsc=fast_auc(y_cd_cpsc, p[:, 3]),
                chapman_strict_ST=fast_auc(y_strict4[is_chap, 1], p_union[is_chap]),
                ningbo_STD=fast_auc(df["STD"].values[is_ning], p_union[is_ning]),
                mi_auc=fast_auc(y_mi, p[:, 1]),
                hyp_auc=fast_auc(y_hyp, p[:, 4]),
            )
            seed_recs.append(rec)

        ens_strict[(var, L)] = np.mean(p_strict_seeds, axis=0)
        ens_broad[(var, L)] = np.mean(p_broad_seeds, axis=0)
        p_all_ens = np.mean(p_all_seeds, axis=0)
        np.savez_compressed(os.path.join(OUT_V2, f"chapman_ens_{var}_{L}L.npz"),
                            prob_all=p_all_ens, prob_strict4=ens_strict[(var, L)], prob_broad4=ens_broad[(var, L)])
        all_seed_res[f"{var}_{L}L"] = seed_recs
        print(f"DONE {var}_{L}L ({time.time()-t0:.1f}s): strict_M4={np.mean([r['macro4_strict'] for r in seed_recs]):.4f} "
              f"ST_strict={np.mean([r['strict_per_class']['ST_strict'] for r in seed_recs]):.4f} "
              f"broad_ST={np.mean([r['broad_ST_by_STTC'] for r in seed_recs]):.4f}", flush=True)

    # Paired bootstrap vs same-lead M0
    boot_rows = []
    for var, L in configs:
        if var == "M0_RawBase":
            continue
        bs = paired_record_boot(y_strict4, ens_strict[(var, L)], ens_strict[("M0_RawBase", L)])
        bb = paired_record_boot(y_broad4, ens_broad[(var, L)], ens_broad[("M0_RawBase", L)])
        boot_rows.append((var, L, bs, bb))

    with open(os.path.join(OUT_V2, "chapman_summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(N=N, per_config=all_seed_res,
                       paired_boot=[(v, L, bs, bb) for v, L, bs, bb in boot_rows]),
                  f, ensure_ascii=False, indent=2)

    # Markdown report
    md = [f"# SAP v2-Ext Second External Cohort Summary (`ecg-arrhythmia 1.0.0`, N={N:,})\n"]
    md.append("## 1. Endpoint A (Strict ST `STD ∪ STE`, n=1,809) & Endpoint B (Broad ST-T, n=13,218) — 3-Seed Mean ± SD\n")
    md.append("| Variant | Leads | Macro4 (Strict ST) | NORM | ST_strict (`ST_union` / `M0 STTC`) | CD | AF | Macro4 (Broad ST-T) | ST_broad (`STTC_head`) | ST_strict Sens / Spec |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for var, L in configs:
        rs = all_seed_res[f"{var}_{L}L"]
        md.append(
            f"| `{var}` | {L} | {ms([r['macro4_strict'] for r in rs])} | "
            f"{ms([r['strict_per_class']['NORM'] for r in rs])} | "
            f"{ms([r['strict_per_class']['ST_strict'] for r in rs])} | "
            f"{ms([r['strict_per_class']['CD'] for r in rs])} | "
            f"{ms([r['strict_per_class']['AF'] for r in rs])} | "
            f"{ms([r['macro4_broad'] for r in rs])} | "
            f"{ms([r['broad_ST_by_STTC'] for r in rs])} | "
            f"{np.mean([r['op_strict']['sens'] for r in rs]):.3f} / {np.mean([r['op_strict']['spec'] for r in rs]):.3f} |"
        )

    md.append("\n## 2. Strict ST Subgroup & AF-Confounding Audit (3-Seed Mean ± SD)\n")
    md.append("| Variant | Leads | Readout | ST_strict | STD vs non | STE vs non | NORM vs STD | NORM vs STE | no_AF | 3-Class Subset | AF&~ST mean p | NORM mean p | Gap(AF-~ST - NORM) |")
    md.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for var, L in configs:
        rs = all_seed_res[f"{var}_{L}L"]
        ro = "STTC_head" if var in ("M0_RawBase", "M1_SpecHarm") else "ST_union"
        au = [r["strict_audit"] for r in rs]
        md.append(
            f"| `{var}` | {L} | `{ro}` | "
            f"{ms([a['all'] for a in au])} | {ms([a['STD_vs_non'] for a in au])} | "
            f"{ms([a['STE_vs_non'] for a in au])} | {ms([a['NORM_vs_STD'] for a in au])} | "
            f"{ms([a['NORM_vs_STE'] for a in au])} | {ms([a['no_AF'] for a in au])} | "
            f"{ms([a['subset_3class'] for a in au])} | {ms([a['mean_p_AF_noST'] for a in au])} | "
            f"{ms([a['mean_p_NORM'] for a in au])} | {ms([a['gap_AF_noST_vs_NORM'] for a in au])} |"
        )

    md.append("\n## 3. Paired Bootstrap (2,000 resamples) vs Same-Lead `M0_RawBase`\n")
    md.append("| Comparison | Strict ΔMacro4 (95% CI) | Strict ΔST (95% CI) | Broad ΔMacro4 (95% CI) | Broad ΔSTTC (95% CI) |")
    md.append("|---|---|---|---|---|")
    for var, L, bs, bb in boot_rows:
        md.append(
            f"| `{var}_{L}L` vs `M0_{L}L` | "
            f"{bs['delta_macro_mean']:+.4f} [{bs['delta_macro_CI95'][0]:+.4f}, {bs['delta_macro_CI95'][1]:+.4f}] | "
            f"{bs['delta_st_mean']:+.4f} [{bs['delta_st_CI95'][0]:+.4f}, {bs['delta_st_CI95'][1]:+.4f}] | "
            f"{bb['delta_macro_mean']:+.4f} [{bb['delta_macro_CI95'][0]:+.4f}, {bb['delta_macro_CI95'][1]:+.4f}] | "
            f"{bb['delta_st_mean']:+.4f} [{bb['delta_st_CI95'][0]:+.4f}, {bb['delta_st_CI95'][1]:+.4f}] |"
        )

    md.append("\n## 4. Sensitivity Analyses (No Flat-Lead, No Pacemaker, Pure-SR, CD-CPSC, Chapman vs Ningbo, MI/HYP)\n")
    md.append("| Variant | Leads | No-Flat Macro4 | No-PM Macro4 | Pure-SR (`n=5,908`) | CD-CPSC (`n=3,183`) | Chapman ST_strict | Ningbo STD | MI | HYP |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for var, L in configs:
        rs = all_seed_res[f"{var}_{L}L"]
        md.append(
            f"| `{var}` | {L} | {ms([r['sens_no_flat'] for r in rs])} | {ms([r['sens_no_pm'] for r in rs])} | "
            f"{ms([r['sens_pure_sr'] for r in rs])} | {ms([r['sens_cd_cpsc'] for r in rs])} | "
            f"{ms([r['chapman_strict_ST'] for r in rs])} | {ms([r['ningbo_STD'] for r in rs])} | "
            f"{ms([r['mi_auc'] for r in rs])} | {ms([r['hyp_auc'] for r in rs])} |"
        )

    out_md = "\n".join(md) + "\n"
    with open(os.path.join(OUT_V2, "summary_chapman_v2.md"), "w", encoding="utf-8") as f:
        f.write(out_md)
    print(out_md, flush=True)


if __name__ == "__main__":
    main()
