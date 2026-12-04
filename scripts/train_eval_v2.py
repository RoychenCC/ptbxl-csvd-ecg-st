# -*- coding: utf-8 -*-
"""
SAP v2 Formal Training & Evaluation Script (strictly following Section 12 of 10_AI公开数据集方法研究_PTBXL.md).
Does NOT modify D:\\Cby\\AI_public_data\\results\\ (SAP v1 baseline). Writes to D:\\Cby\\AI_public_data\\results_v2\\.

Variants:
  - M1_SpecHarm  (12L, seeds 0..2): 0.5-45 Hz filtered ResNet1D (6 heads)
  - M2_FineST    (12L, seeds 0..2): 0.5-45 Hz filtered ResNet1D (10 heads: 6 main + [STD_, STE_INJ, ST_dev, STTC_form])
  - M3_BeatODVRep (12L, 6L, 3L, seeds 0..2): 3-stream BeatOD-VRep (Strip + MedianBeat + P-wave/RR-free Ventricle stream)
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

PTBXL_ROOT = (r"D:\Cby\AI_public_data\PTBXL\ptb-xl-1.0.3"
              r"\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
LABELS = r"D:\Cby\AI_public_data\labels"
CACHE = r"D:\Cby\AI_public_data\cache"
OUT_V2 = r"D:\Cby\AI_public_data\results_v2"

LEAD_IDX = {
    12: list(range(12)),
    6: [0, 1, 6, 7, 9, 10],
    3: [0, 1, 7],
}
MAIN_COLS = ["NORM", "MI", "STTC", "CD", "HYP", "AF"]
AUX_COLS = ["STD_", "STE_INJ", "ST_dev", "STTC_form"]
ALL10_COLS = MAIN_COLS + AUX_COLS
COMMON = ["NORM", "STTC", "CD", "AF"]
N_BOOT = 2000


class Block(nn.Module):
    def __init__(self, cin, cout, k, stride):
        super().__init__()
        pad = k // 2
        self.c1 = nn.Conv1d(cin, cout, k, stride, pad, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, 1, pad, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))
        else:
            self.sc = nn.Identity()

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.sc(x))


class ResNet1D(nn.Module):
    def __init__(self, cin, n_out, widths=(32, 64, 128, 128)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(cin, widths[0], 15, 2, 7, bias=False),
                                  nn.BatchNorm1d(widths[0]), nn.ReLU())
        layers, c = [], widths[0]
        for w in widths:
            layers.append(Block(c, w, 7, 2))
            c = w
        self.body = nn.Sequential(*layers)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(c, n_out)

    def forward(self, x, xb=None, xv=None):
        h = self.drop(self.body(self.stem(x)).mean(-1))
        return self.fc(h)


class BeatODVRepResNet1D(nn.Module):
    def __init__(self, cin=12, detach_phys=True):
        super().__init__()
        self.detach_phys = detach_phys
        sw = (24, 48, 96, 128)
        self.s_stem = nn.Sequential(nn.Conv1d(cin, sw[0], 15, 2, 7, bias=False),
                                    nn.BatchNorm1d(sw[0]), nn.ReLU())
        sl, c = [], sw[0]
        for w in sw:
            sl.append(Block(c, w, 7, 2))
            c = w
        self.s_body = nn.Sequential(*sl)

        bw = (24, 48, 64, 96)
        self.b_stem = nn.Sequential(nn.Conv1d(cin, bw[0], 7, 1, 3, bias=False),
                                    nn.BatchNorm1d(bw[0]), nn.ReLU())
        bl, c2 = [], bw[0]
        for w in bw:
            bl.append(Block(c2, w, 5, 2))
            c2 = w
        self.b_body = nn.Sequential(*bl)

        vw = (24, 48, 64, 96)
        self.v_stem = nn.Sequential(nn.Conv1d(cin, vw[0], 7, 1, 3, bias=False),
                                    nn.BatchNorm1d(vw[0]), nn.ReLU())
        vl, c3 = [], vw[0]
        for w in vw:
            vl.append(Block(c3, w, 5, 2))
            c3 = w
        self.v_body = nn.Sequential(*vl)

        self.drop = nn.Dropout(0.2)
        self.proj_rhy = nn.Linear(c, 48)
        self.proj_scond = nn.Linear(c, 48)
        self.proj_dep = nn.Linear(c2, 48)
        self.proj_sttc = nn.Linear(c2, 48)
        self.proj_phys = nn.Linear(c3, 48)

        self.head_af = nn.Linear(48, 1)
        self.head_cdhyp = nn.Linear(96, 2)
        self.head_sttc = nn.Linear(96, 3)  # MI, STTC, STTC_form
        self.head_phys = nn.Linear(48, 3)  # STD_, STE_INJ, ST_dev
        self.head_norm = nn.Linear(48 * 5, 1)

    def forward(self, x, xb, xv=None, return_latents=False):
        if xv is None:
            xv = xb[:, :, 85:360]
        hs = self.drop(self.s_body(self.s_stem(x)).mean(-1))
        hb = self.drop(self.b_body(self.b_stem(xb)).mean(-1))
        hv = self.drop(self.v_body(self.v_stem(xv)).mean(-1))
        z_rhy = F.relu(self.proj_rhy(hs))
        z_scond = F.relu(self.proj_scond(hs))
        z_dep = F.relu(self.proj_dep(hb))
        z_sttc = F.relu(self.proj_sttc(hb))
        z_phys = F.relu(self.proj_phys(hv))

        zp_det = z_phys.detach() if self.detach_phys else z_phys
        laf = self.head_af(z_rhy)
        lcdhyp = self.head_cdhyp(torch.cat([z_scond, z_dep], dim=1))
        lp = self.head_phys(z_phys)
        ls = self.head_sttc(torch.cat([z_sttc, zp_det], dim=1))
        lnorm = self.head_norm(torch.cat([z_rhy, z_scond, z_dep, z_sttc, zp_det], dim=1))
        logits = torch.cat([lnorm, ls[:, 0:2], lcdhyp, laf, lp, ls[:, 2:3]], dim=1)
        if return_latents:
            return logits, z_rhy, z_phys
        return logits


def ortho_loss(z1, z2):
    z1c = z1 - z1.mean(0, keepdim=True)
    z2c = z2 - z2.mean(0, keepdim=True)
    z1n = z1c / (z1c.norm(dim=0, keepdim=True) + 1e-6)
    z2n = z2c / (z2c.norm(dim=0, keepdim=True) + 1e-6)
    return ((z1n.T @ z2n) ** 2).mean()


def cond_af_loss(z_phys, y_af, y_st_dev):
    m = (y_st_dev < 0.5)
    if m.sum() < 16 or y_af[m].sum() < 2 or (1 - y_af[m]).sum() < 2:
        return z_phys.new_zeros(())
    zp = z_phys[m]
    ya = y_af[m].unsqueeze(1)
    zp = zp - zp.mean(0, keepdim=True)
    ya = ya - ya.mean(0, keepdim=True)
    zp_n = zp / (zp.norm(dim=0, keepdim=True) + 1e-6)
    ya_n = ya / (ya.norm(dim=0, keepdim=True) + 1e-6)
    return ((zp_n.T @ ya_n) ** 2).mean()


def load_data(leads, device):
    lab = pd.read_csv(os.path.join(LABELS, "ptbxl_labels_v2.csv"))
    db = pd.read_csv(os.path.join(PTBXL_ROOT, "ptbxl_database.csv"), usecols=["ecg_id", "patient_id"])
    lab = lab.merge(db, on="ecg_id", how="left", validate="one_to_one")
    assert lab["patient_id"].notna().all()
    clab = pd.read_csv(os.path.join(LABELS, "cpsc_labels.csv"))
    clen = pd.read_csv(os.path.join(CACHE, "cpsc_len.csv"))
    assert (clen["rec"].values == clab["rec"].values).all()

    idx = LEAD_IDX[leads]
    Xp = np.load(os.path.join(CACHE, "ptbxl_X_bp.npy"), mmap_mode="r")
    Xc = np.load(os.path.join(CACHE, "cpsc_X_bp.npy"), mmap_mode="r")
    Bp = np.load(os.path.join(CACHE, "ptbxl_B_med.npy"), mmap_mode="r")
    Bc = np.load(os.path.join(CACHE, "cpsc_B_med.npy"), mmap_mode="r")

    Xp_t = torch.from_numpy(np.ascontiguousarray(Xp[:, idx, :])).to(device)
    Xc_t = torch.from_numpy(np.ascontiguousarray(Xc[:, idx, :])).to(device)
    Bp_t = torch.from_numpy(np.ascontiguousarray(Bp[:, idx, :])).to(device)
    Bc_t = torch.from_numpy(np.ascontiguousarray(Bc[:, idx, :])).to(device)

    tr = np.where(lab["strat_fold"].values <= 8)[0]
    va = np.where(lab["strat_fold"].values == 9)[0]
    te = np.where(lab["strat_fold"].values == 10)[0]

    sub = tr[:: max(1, len(tr) // 2000)]
    sc_x = Xp_t[sub].float().std(dim=(0, 2), keepdim=True).clamp_min(1e-3)
    sc_b = Bp_t[sub].float().std(dim=(0, 2), keepdim=True).clamp_min(1e-3)
    Y10 = torch.tensor(lab[ALL10_COLS].values, dtype=torch.float32, device=device)
    return dict(lab=lab, clab=clab, clen=clen, Xp=Xp_t, Xc=Xc_t, Bp=Bp_t, Bc=Bc_t,
                sc_x=sc_x, sc_b=sc_b, Y10=Y10, tr=tr, va=va, te=te)


@torch.no_grad()
def predict(model, X, B, sc_x, sc_b, variant, bs=512):
    model.eval()
    out = []
    for i in range(0, X.shape[0], bs):
        xb = X[i:i + bs].float() / sc_x
        if variant == "M3_BeatODVRep":
            bb = B[i:i + bs].float() / sc_b
            vb = bb[:, :, 85:360]
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(xb, bb, vb)
        else:
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(xb)
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out, 0)


def youden_thr(y_1d, p_1d):
    fpr, tpr, t = roc_curve(y_1d, p_1d)
    return float(t[np.argmax(tpr - fpr)])


def sens_spec_1d(y_1d, p_1d, thr):
    pred = p_1d >= thr
    tp = int(np.sum(pred & (y_1d == 1)))
    fn = int(np.sum(~pred & (y_1d == 1)))
    tn = int(np.sum(~pred & (y_1d == 0)))
    fp = int(np.sum(pred & (y_1d == 0)))
    return dict(sens=float(tp / max(tp + fn, 1)), spec=float(tn / max(tn + fp, 1)), threshold=float(thr))


def patient_bootstrap_4(y4, p4, groups, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    grp_idx = {g: np.where(groups == g)[0] for g in ug}
    stats = []
    for _ in range(n_boot):
        samp = rng.choice(ug, size=len(ug), replace=True)
        ii = np.concatenate([grp_idx[g] for g in samp])
        yy, pp = y4[ii], p4[ii]
        try:
            stats.append(np.mean([roc_auc_score(yy[:, j], pp[:, j]) for j in range(4)]))
        except ValueError:
            continue
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return [float(lo), float(hi)]


def record_bootstrap_4(y4, p4, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y4)
    stats = []
    for _ in range(n_boot):
        ii = rng.integers(0, n, n)
        try:
            stats.append(np.mean([roc_auc_score(y4[ii, j], p4[ii, j]) for j in range(4)]))
        except ValueError:
            continue
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return [float(lo), float(hi)]


def build_model(variant, n_leads, device):
    if variant == "M1_SpecHarm":
        return ResNet1D(n_leads, 6).to(device)
    if variant == "M2_FineST":
        return ResNet1D(n_leads, 10).to(device)
    if variant == "M3_BeatODVRep":
        return BeatODVRepResNet1D(n_leads, detach_phys=True).to(device)
    raise ValueError(variant)


def train_one(data, variant, leads, seed, device, epochs=30, patience=7, bs=128, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_leads = len(LEAD_IDX[leads])
    model = build_model(variant, n_leads, device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps_per_ep = int(np.ceil(len(data["tr"]) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_ep)
    scaler = torch.cuda.amp.GradScaler()

    y_cols = slice(0, 6) if variant == "M1_SpecHarm" else slice(0, 10)
    Y_tr = data["Y10"][data["tr"], y_cols]
    y_va = data["Y10"][data["va"]].cpu().numpy()
    common_idx = [ALL10_COLS.index(c) for c in COMMON]

    best, best_state, bad, hist = -1, None, 0, []
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(data["tr"])
        t0, tot = time.time(), 0.0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            g = torch.empty(len(b), 1, 1, device=device).uniform_(0.8, 1.2)
            xb = (data["Xp"][b].float() / data["sc_x"]) * g + 0.01 * torch.randn(len(b), n_leads, 5000, device=device)
            yb = data["Y10"][b, y_cols]
            with torch.autocast("cuda", dtype=torch.float16):
                if variant == "M3_BeatODVRep":
                    bb = (data["Bp"][b].float() / data["sc_b"]) * g + 0.005 * torch.randn(len(b), n_leads, 400, device=device)
                    vb = bb[:, :, 85:360]
                    logits, z_rhy, z_phys = model(xb, bb, vb, return_latents=True)
                    loss = (F.binary_cross_entropy_with_logits(logits.float(), yb)
                            + 0.1 * ortho_loss(z_rhy.float(), z_phys.float())
                            + 1.0 * cond_af_loss(z_phys.float(), yb[:, 5], yb[:, 8]))
                else:
                    logits = model(xb)
                    loss = F.binary_cross_entropy_with_logits(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(b)

        p_va = predict(model, data["Xp"][data["va"]], data["Bp"][data["va"]], data["sc_x"], data["sc_b"], variant)
        val_auc = float(np.mean([roc_auc_score(y_va[:, j], p_va[:, j]) for j in common_idx]))
        hist.append(dict(epoch=ep + 1, train_loss=tot / len(perm), val_macro_auc_common=val_auc))
        print(f"[{variant} {leads}L s{seed}] ep{ep+1:02d} loss={tot/len(perm):.4f} val_common_AUC={val_auc:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        if val_auc > best:
            best, bad = val_auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, hist, best


def cpsc_st_audit(p_st, clab):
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
    return dict(
        all=float(roc_auc_score(is_sttc, p_st)),
        STD_vs_nonSTTC=float(roc_auc_score(is_std[m_std_only], p_st[m_std_only])),
        STE_vs_nonSTTC=float(roc_auc_score(is_ste[m_ste_only], p_st[m_ste_only])),
        NORM_vs_STD=float(roc_auc_score(is_std[is_norm | is_std], p_st[is_norm | is_std])),
        NORM_vs_STE=float(roc_auc_score(is_ste[is_norm | is_ste], p_st[is_norm | is_ste])),
        no_AF=float(roc_auc_score(is_sttc[~is_af], p_st[~is_af])),
        subset_3class=float(roc_auc_score(is_sttc[m_3c], p_st[m_3c])),
        mean_p_ALL=float(p_st.mean()),
        mean_p_STD=float(p_st[is_std].mean()),
        mean_p_STE=float(p_st[is_ste].mean()),
        mean_p_AF_noSTTC=float(p_st[af_no_st].mean()),
        mean_p_NORM=float(p_st[is_norm].mean()),
        gap_AF_noSTTC_vs_NORM=float(p_st[af_no_st].mean() - p_st[is_norm].mean()),
    )


def eval_and_save(data, variant, leads, seed, device, epochs=30):
    os.makedirs(OUT_V2, exist_ok=True)
    tag = f"{variant}_{leads}L_seed{seed}"
    model, hist, best_val = train_one(data, variant, leads, seed, device, epochs=epochs)
    has_aux = (variant in ("M2_FineST", "M3_BeatODVRep"))
    common_idx = [ALL10_COLS.index(c) for c in COMMON]

    # Fold 9 thresholds ONLY
    p_va = predict(model, data["Xp"][data["va"]], data["Bp"][data["va"]], data["sc_x"], data["sc_b"], variant)
    y_va = data["Y10"][data["va"]].cpu().numpy()
    thr_legacy = {c: youden_thr(y_va[:, ALL10_COLS.index(c)], p_va[:, ALL10_COLS.index(c)]) for c in COMMON}
    if has_aux:
        p_va_union = 1.0 - (1.0 - p_va[:, 6]) * (1.0 - p_va[:, 7])
        y_va_spec = ((y_va[:, 6] == 1) | (y_va[:, 7] == 1)).astype(int)
        thr_union = youden_thr(y_va_spec, p_va_union)
        thr_stdev = youden_thr(y_va[:, 8], p_va[:, 8])
    else:
        thr_union = thr_legacy["STTC"]
        thr_stdev = thr_legacy["STTC"]

    # PTB-XL fold 10 (evaluated once)
    p_te = predict(model, data["Xp"][data["te"]], data["Bp"][data["te"]], data["sc_x"], data["sc_b"], variant)
    y_te = data["Y10"][data["te"]].cpu().numpy()
    grp_te = data["lab"]["patient_id"].values[data["te"]]

    y_te_leg = y_te[:, common_idx]
    p_te_leg = p_te[:, common_idx]
    ptb_leg_aucs = {c: float(roc_auc_score(y_te[:, ALL10_COLS.index(c)], p_te[:, ALL10_COLS.index(c)])) for c in COMMON}
    ptb_leg_macro = float(np.mean(list(ptb_leg_aucs.values())))
    ptb_leg_ci = patient_bootstrap_4(y_te_leg, p_te_leg, grp_te, seed=seed)
    ptb_all_auc = {c: float(roc_auc_score(y_te[:, j], p_te[:, j])) for j, c in enumerate(ALL10_COLS[:p_te.shape[1]])}
    if has_aux:
        p_te_union = 1.0 - (1.0 - p_te[:, 6]) * (1.0 - p_te[:, 7])
        y_te_spec = ((y_te[:, 6] == 1) | (y_te[:, 7] == 1)).astype(int)
        ptb_all_auc["ST_spec_by_union"] = float(roc_auc_score(y_te_spec, p_te_union))
        ptb_all_auc["ST_spec_by_STTC"] = float(roc_auc_score(y_te_spec, p_te[:, 2]))

    # CPSC2018 (evaluated once)
    p_c = predict(model, data["Xc"], data["Bc"], data["sc_x"], data["sc_b"], variant)
    clab = data["clab"]
    y_c4 = clab[COMMON].values.astype(np.float32)  # [NORM, STTC, CD, AF]
    p_c_leg = p_c[:, common_idx]
    unpad = data["clen"]["padded"].values == 0
    has_lbl = y_c4.sum(1) > 0

    cpsc_leg_aucs = {COMMON[k]: float(roc_auc_score(y_c4[:, k], p_c_leg[:, k])) for k in range(4)}
    cpsc_leg_macro = float(np.mean(list(cpsc_leg_aucs.values())))
    cpsc_leg_ci = record_bootstrap_4(y_c4, p_c_leg, seed=seed)

    if has_aux:
        p_c_union = 1.0 - (1.0 - p_c[:, 6]) * (1.0 - p_c[:, 7])
        p_c_stdev = p_c[:, 8]
    else:
        p_c_union = p_c[:, 2]
        p_c_stdev = p_c[:, 2]

    p_c_aligned = np.column_stack([p_c[:, 0], p_c_union, p_c[:, 3], p_c[:, 5]])
    p_c_stdev_4 = np.column_stack([p_c[:, 0], p_c_stdev, p_c[:, 3], p_c[:, 5]])

    cpsc_al_aucs = {COMMON[k]: float(roc_auc_score(y_c4[:, k], p_c_aligned[:, k])) for k in range(4)}
    cpsc_al_macro = float(np.mean(list(cpsc_al_aucs.values())))
    cpsc_al_ci = record_bootstrap_4(y_c4, p_c_aligned, seed=seed)
    cpsc_al_unpad = float(np.mean([roc_auc_score(y_c4[unpad, k], p_c_aligned[unpad, k]) for k in range(4)]))
    cpsc_al_haslbl = float(np.mean([roc_auc_score(y_c4[has_lbl, k], p_c_aligned[has_lbl, k]) for k in range(4)]))

    cpsc_sd_aucs = {COMMON[k]: float(roc_auc_score(y_c4[:, k], p_c_stdev_4[:, k])) for k in range(4)}
    cpsc_sd_macro = float(np.mean(list(cpsc_sd_aucs.values())))

    audits = {"STTC_head": cpsc_st_audit(p_c[:, 2], clab)}
    if has_aux:
        audits["ST_union"] = cpsc_st_audit(p_c_union, clab)
        audits["ST_dev"] = cpsc_st_audit(p_c[:, 8], clab)
        audits["STD_head"] = cpsc_st_audit(p_c[:, 6], clab)
        audits["STE_head"] = cpsc_st_audit(p_c[:, 7], clab)

    op_leg = {COMMON[k]: sens_spec_1d(y_c4[:, k], p_c_leg[:, k], thr_legacy[COMMON[k]]) for k in range(4)}
    op_al = dict(op_leg)
    op_al["STTC"] = sens_spec_1d(y_c4[:, 1], p_c_union, thr_union)
    op_al_stdev = sens_spec_1d(y_c4[:, 1], p_c_stdev, thr_stdev)

    # Efficiency
    n_params = sum(p.numel() for p in model.parameters())
    model.eval()
    x1 = data["Xp"][:1].float() / data["sc_x"]
    b1 = data["Bp"][:1].float() / data["sc_b"]
    v1 = b1[:, :, 85:360]
    with torch.no_grad():
        for _ in range(20):
            model(x1, b1, v1) if variant == "M3_BeatODVRep" else model(x1)
        torch.cuda.synchronize()
        ts = []
        for _ in range(100):
            t0 = time.perf_counter()
            model(x1, b1, v1) if variant == "M3_BeatODVRep" else model(x1)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    lat_gpu_ms = float(np.median(ts))

    cpu_m = build_model(variant, len(LEAD_IDX[leads]), torch.device("cpu"))
    cpu_m.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
    cpu_m.eval()
    x1c, b1c, v1c = x1.cpu(), b1.cpu(), v1.cpu()
    torch.set_num_threads(os.cpu_count() or 4)
    with torch.no_grad():
        for _ in range(5):
            cpu_m(x1c, b1c, v1c) if variant == "M3_BeatODVRep" else cpu_m(x1c)
        ts = []
        for _ in range(30):
            t0 = time.perf_counter()
            cpu_m(x1c, b1c, v1c) if variant == "M3_BeatODVRep" else cpu_m(x1c)
            ts.append((time.perf_counter() - t0) * 1000)
    lat_cpu_ms = float(np.median(ts))

    res = dict(
        variant=variant, leads=leads, lead_names=LEAD_IDX[leads], seed=seed,
        best_val_common_macro_auc=best_val, epochs_run=len(hist),
        ptbxl_test_common_macro_auc=ptb_leg_macro, ptbxl_test_common_auc=ptb_leg_aucs,
        ptbxl_test_common_macro_auc_CI95=ptb_leg_ci, ptbxl_test_all_auc=ptb_all_auc,
        cpsc_aligned_macro_auc=cpsc_al_macro, cpsc_aligned_auc=cpsc_al_aucs,
        cpsc_aligned_macro_auc_CI95=cpsc_al_ci,
        cpsc_aligned_unpadded_macro_auc=cpsc_al_unpad, cpsc_aligned_haslabel_macro_auc=cpsc_al_haslbl,
        cpsc_legacy_macro_auc=cpsc_leg_macro, cpsc_legacy_auc=cpsc_leg_aucs,
        cpsc_legacy_macro_auc_CI95=cpsc_leg_ci,
        cpsc_stdev_macro_auc=cpsc_sd_macro, cpsc_stdev_auc=cpsc_sd_aucs,
        cpsc_st_audits=audits,
        cpsc_op_aligned=op_al, cpsc_op_legacy=op_leg, cpsc_op_stdev=op_al_stdev,
        params=n_params, latency_gpu_ms_b1=lat_gpu_ms, latency_cpu_ms_b1=lat_cpu_ms,
        history=hist,
    )
    with open(os.path.join(OUT_V2, f"{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    np.savez_compressed(os.path.join(OUT_V2, f"{tag}_preds.npz"),
                        ptbxl_te_prob=p_te, ptbxl_te_y=y_te, ptbxl_te_group=grp_te,
                        cpsc_prob_all=p_c, cpsc_prob_aligned=p_c_aligned,
                        cpsc_prob_legacy=p_c_leg, cpsc_y=y_c4, cpsc_padded=data["clen"]["padded"].values)
    torch.save(model.state_dict(), os.path.join(OUT_V2, f"{tag}.pt"))
    print("DONE", tag, f"ptb_leg={ptb_leg_macro:.4f} cpsc_leg={cpsc_leg_macro:.4f} "
          f"cpsc_aligned={cpsc_al_macro:.4f} (ST_union={cpsc_al_aucs['STTC']:.4f})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", default="all", choices=["all", "ablation12", "leads"])
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    runs = []
    if args.schedule in ("all", "ablation12"):
        runs += [("M1_SpecHarm", 12), ("M2_FineST", 12), ("M3_BeatODVRep", 12)]
    if args.schedule in ("all", "leads"):
        runs += [("M3_BeatODVRep", 6), ("M3_BeatODVRep", 3)]

    # Group by leads so GPU tensors load once per lead set
    by_leads = {}
    for v, L in runs:
        by_leads.setdefault(L, []).append(v)

    for L, variants in by_leads.items():
        data = load_data(L, device)
        for v in variants:
            for s in (0, 1, 2):
                out_json = os.path.join(OUT_V2, f"{v}_{L}L_seed{s}.json")
                if os.path.exists(out_json):
                    print("SKIP existing", out_json, flush=True)
                    continue
                eval_and_save(data, v, L, s, device, epochs=args.epochs)
        del data
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
