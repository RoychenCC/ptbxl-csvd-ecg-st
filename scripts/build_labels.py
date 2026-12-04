# -*- coding: utf-8 -*-
"""
Build label tables for:
  - PTB-XL 1.0.3 (training / internal test): superclass labels NORM, MI, STTC, CD, HYP + rhythm AF (AFIB)
  - CPSC2018 (external validation): SNOMED codes from header line '# Dx:'
Outputs (under D:\\Cby\\AI_public_data\\labels\\):
  ptbxl_labels.csv, cpsc_labels.csv, label_mapping_report.txt
"""
import ast
import glob
import os
import re
import collections

import pandas as pd

PTBXL_ROOT = (r"D:\Cby\AI_public_data\PTBXL\ptb-xl-1.0.3"
              r"\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
CPSC_ROOT = r"D:\Cby\AI_public_data\CPSC2018"
OUT = r"D:\Cby\AI_public_data\labels"

# CPSC2018 SNOMED-CT codes (from '# Dx:' header line) -> common label set
CPSC_SNOMED = {
    "426783006": "NORM",   # Normal sinus rhythm
    "164889003": "AF",     # Atrial fibrillation
    "270492004": "CD",     # First-degree AV block (I-AVB)
    "164909002": "CD",     # Left bundle branch block (LBBB)
    "59118001": "CD",      # Right bundle branch block (RBBB)
    "284470004": "PAC",    # Premature atrial contraction (not in PTB-XL common set)
    "164884008": "PVC",    # Premature ventricular contraction (not in PTB-XL common set)
    "429622005": "STTC",   # ST depression
    "164931005": "STTC",   # ST elevation
}
COMMON_LABELS = ["NORM", "STTC", "CD", "AF"]
PTBXL_SUPER = ["NORM", "MI", "STTC", "CD", "HYP"]


def build_ptbxl():
    sc = pd.read_csv(os.path.join(PTBXL_ROOT, "scp_statements.csv"), index_col=0)
    db = pd.read_csv(os.path.join(PTBXL_ROOT, "ptbxl_database.csv"), index_col="ecg_id")
    afib_codes = set(sc[(sc["rhythm"] == 1)].index) & {"AFIB"}
    diag_map = sc[sc["diagnostic"] == 1]["diagnostic_class"].to_dict()

    rows = []
    for ecg_id, r in db.iterrows():
        codes = ast.literal_eval(r["scp_codes"]) if isinstance(r["scp_codes"], str) else {}
        row = {"ecg_id": ecg_id, "strat_fold": int(r["strat_fold"]),
               "age": r["age"], "sex": r["sex"]}
        for s in PTBXL_SUPER:
            row[s] = 0
        row["AF"] = 0
        for code in codes:
            if code in diag_map and isinstance(diag_map[code], str):
                row[diag_map[code]] = 1
            if code in afib_codes:
                row["AF"] = 1
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "ptbxl_labels.csv"), index=False)
    return out


def build_cpsc():
    rows, raw_counter = [], collections.Counter()
    for f in sorted(glob.glob(os.path.join(CPSC_ROOT, "g*", "*.hea"))):
        rec = os.path.splitext(os.path.basename(f))[0]
        text = open(f, encoding="utf-8", errors="ignore").read()
        m = re.search(r"#\s*Dx:\s*(.*)", text)
        codes = [c.strip() for c in m.group(1).split(",")] if m else []
        for c in codes:
            raw_counter[c] += 1
        age = re.search(r"#\s*Age:\s*(\S+)", text)
        sex = re.search(r"#\s*Sex:\s*(\S+)", text)
        row = {"rec": rec, "dx_codes": ",".join(codes),
               "age": age.group(1) if age else "", "sex": sex.group(1) if sex else ""}
        for lab in COMMON_LABELS + ["PAC", "PVC"]:
            row[lab] = 0
        for c in codes:
            if c in CPSC_SNOMED:
                row[CPSC_SNOMED[c]] = 1
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "cpsc_labels.csv"), index=False)
    return out, raw_counter


def main():
    os.makedirs(OUT, exist_ok=True)
    p = build_ptbxl()
    c, raw = build_cpsc()

    lines = []
    lines.append(f"PTB-XL records: {len(p)}; folds: {p['strat_fold'].value_counts().sort_index().to_dict()}")
    lines.append("PTB-XL label prevalence (n, %):")
    for lab in PTBXL_SUPER + ["AF"]:
        n = int(p[lab].sum())
        lines.append(f"  {lab}: {n} ({100*n/len(p):.1f}%)")
    lines.append("")
    lines.append(f"CPSC2018 records: {len(c)}")
    lines.append("CPSC raw SNOMED codes in '# Dx' (count of occurrences):")
    for code, n in raw.most_common():
        mapped = CPSC_SNOMED.get(code, "-- unmapped (not in common set)")
        lines.append(f"  {code}: {n}  -> {mapped}")
    lines.append("CPSC common-label prevalence (n, %):")
    for lab in COMMON_LABELS:
        n = int(c[lab].sum())
        lines.append(f"  {lab}: {n} ({100*n/len(c):.1f}%)")
    lines.append("")
    lines.append(f"Common label set for external evaluation: {COMMON_LABELS}")
    lines.append(f"CPSC records with zero common labels: {int((c[COMMON_LABELS].sum(axis=1)==0).sum())}")
    text = "\n".join(lines)
    with open(os.path.join(OUT, "label_mapping_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
