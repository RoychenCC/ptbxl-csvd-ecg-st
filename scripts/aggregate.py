# -*- coding: utf-8 -*-
"""Aggregate per-run JSON/NPZ results into a summary table (Markdown + CSV)."""
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUT = r"D:\Cby\AI_public_data\results"
COMMON = ["NORM", "STTC", "CD", "AF"]


def main():
    rows, per_class = [], []
    for f in sorted(glob.glob(os.path.join(OUT, "*L_seed*.json"))):
        r = json.load(open(f, encoding="utf-8"))
        tag = os.path.basename(f).replace(".json", "")
        npz = np.load(os.path.join(OUT, tag + "_preds.npz"))
        y_c, p_c, pad = npz["cpsc_y"], npz["cpsc_prob"], npz["cpsc_padded"]
        # sensitivity 1: drop records without any common label
        has = y_c.sum(1) > 0
        auc_has = np.mean([roc_auc_score(y_c[has, j], p_c[has, j]) for j in range(4)])
        rows.append(dict(
            leads=r["leads"], seed=r["seed"], epochs=r["epochs_run"],
            ptbxl_macro=r["ptbxl_test_common_macro_auc"],
            ptbxl_ci_lo=r["ptbxl_test_common_macro_auc_CI95"][0],
            ptbxl_ci_hi=r["ptbxl_test_common_macro_auc_CI95"][1],
            cpsc_macro=r["cpsc_common_macro_auc"],
            cpsc_ci_lo=r["cpsc_common_macro_auc_CI95"][0],
            cpsc_ci_hi=r["cpsc_common_macro_auc_CI95"][1],
            cpsc_unpadded_macro=r["cpsc_unpadded_common_macro_auc"],
            cpsc_with_common_label_macro=auc_has,
            params=r["params"], lat_gpu_ms=r["latency_gpu_ms_b1"], lat_cpu_ms=r["latency_cpu_ms_b1"],
        ))
        for c in COMMON:
            per_class.append(dict(leads=r["leads"], seed=r["seed"], label=c,
                                  ptbxl_auc=r["ptbxl_test_common_auc"][c],
                                  cpsc_auc=r["cpsc_common_auc"][c],
                                  cpsc_sens=r["cpsc_operating_point_fold9_thresholds"][c]["sens"],
                                  cpsc_spec=r["cpsc_operating_point_fold9_thresholds"][c]["spec"]))
    df = pd.DataFrame(rows).sort_values(["leads", "seed"], ascending=[False, True])
    pc = pd.DataFrame(per_class)
    df.to_csv(os.path.join(OUT, "summary_runs.csv"), index=False, encoding="utf-8-sig")
    pc.to_csv(os.path.join(OUT, "summary_per_class.csv"), index=False, encoding="utf-8-sig")

    # mean ± SD across seeds
    g = df.groupby("leads")
    agg = g.agg(n=("seed", "count"),
                ptbxl_mean=("ptbxl_macro", "mean"), ptbxl_sd=("ptbxl_macro", "std"),
                cpsc_mean=("cpsc_macro", "mean"), cpsc_sd=("cpsc_macro", "std"),
                cpsc_unpad_mean=("cpsc_unpadded_macro", "mean"),
                cpsc_haslabel_mean=("cpsc_with_common_label_macro", "mean"),
                params=("params", "first"), lat_gpu_ms=("lat_gpu_ms", "median"),
                lat_cpu_ms=("lat_cpu_ms", "median")).reset_index()

    # paired degradation vs 12 leads (same seed)
    base = df[df.leads == 12].set_index("seed")
    deg_lines = []
    for L in sorted(df.leads.unique(), reverse=True):
        if L == 12:
            continue
        sub = df[df.leads == L].set_index("seed")
        common_seeds = sub.index.intersection(base.index)
        d_ext = sub.loc[common_seeds, "cpsc_macro"] - base.loc[common_seeds, "cpsc_macro"]
        d_int = sub.loc[common_seeds, "ptbxl_macro"] - base.loc[common_seeds, "ptbxl_macro"]
        deg_lines.append(f"- {L} 导联 vs 12 导联（配对，n={len(common_seeds)}）："
                         f"CPSC 差值 {d_ext.mean():+.4f} ± {d_ext.std():.4f}；"
                         f"PTB-XL 差值 {d_int.mean():+.4f} ± {d_int.std():.4f}")

    lines = ["# 实验汇总（自动生成）", "", "## 按导联配置（均值 ± SD，跨种子）", "",
             "| 导联 | n | PTB-XL 第10折 macro AUROC | CPSC2018 macro AUROC | CPSC 仅10s未补零 | CPSC 仅含共同标签 | 参数量 | GPU延迟(ms,b=1) | CPU延迟(ms,b=1) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        lines.append(f"| {int(r.leads)} | {int(r.n)} | {r.ptbxl_mean:.4f} ± {r.ptbxl_sd:.4f} | "
                     f"{r.cpsc_mean:.4f} ± {r.cpsc_sd:.4f} | {r.cpsc_unpad_mean:.4f} | "
                     f"{r.cpsc_haslabel_mean:.4f} | {int(r.params):,} | {r.lat_gpu_ms:.2f} | {r.lat_cpu_ms:.2f} |")
    lines += ["", "## 导联衰减（配对差值）", ""] + deg_lines
    lines += ["", "## 每类 AUROC（均值，跨种子）", "",
              "| 导联 | 类别 | PTB-XL 第10折 | CPSC2018 | CPSC 灵敏度(第9折阈值) | CPSC 特异度 |",
              "|---|---|---|---|---|---|"]
    pcg = pc.groupby(["leads", "label"]).agg(p=("ptbxl_auc", "mean"), c=("cpsc_auc", "mean"),
                                             s=("cpsc_sens", "mean"), sp=("cpsc_spec", "mean")).reset_index()
    for _, r in pcg.iterrows():
        lines.append(f"| {int(r.leads)} | {r.label} | {r.p:.4f} | {r.c:.4f} | {r.s:.3f} | {r.sp:.3f} |")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
