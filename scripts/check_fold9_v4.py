# -*- coding: utf-8 -*-
"""
Validation-only (PTB-XL folds 1-8 train, fold 9 val ONLY; NO fold 10 or CPSC touched).
Tests whether cropping the atrial P-wave / next-beat window (keeping [-70ms, +480ms], samples 85:360)
in a dedicated Ventricular Repolarization stream (TriStream / BeatOD-VRep) eliminates AF P-wave
shortcuts while preserving STD_/STE_INJ/ST_dev & STTC AUROC.
"""
import ast
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt, find_peaks
from sklearn.metrics import roc_auc_score

from check_fold9_v3 import (
    PTBXL_ROOT, LABELS, CACHE, MAIN_COLS, COMMON, AUX_COLS,
    build_aux_labels, extract_median_beats, Block, ortho_loss, cond_af_loss
)


class BeatODVRepResNet1D(nn.Module):
    """
    Physiologically Partitioned 3-Stream Lightweight ResNet (~580K params):
      1) Strip Stream   (X_filt, Lx5000) -> h_strip -> z_rhy (AF), z_scond (CD, HYP)
      2) Full-Beat      (X_med,  Lx400, [-240ms,+560ms]) -> h_beat -> z_dep (CD, HYP), z_sttc (MI, STTC, STTC_form)
      3) Ventricle-Only (X_vent, Lx275, [-70ms,+480ms], P-wave & RR-free!) -> z_phys (STD_, STE_INJ, ST_dev)
      NORM reads [z_rhy, z_scond, z_dep, z_sttc, z_phys].
    """
    def __init__(self, cin=12):
        super().__init__()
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
        self.head_cdhyp = nn.Linear(48 + 48, 2)
        self.head_sttc = nn.Linear(48 + 48, 3)  # MI, STTC, STTC_form (can also see z_phys!)
        self.head_phys = nn.Linear(48, 3)       # STD_, STE_INJ, ST_dev (ONLY sees P-wave/RR-free z_phys!)
        self.head_norm = nn.Linear(48 * 5, 1)

    def forward(self, x, xb, xv):
        hs = self.drop(self.s_body(self.s_stem(x)).mean(-1))
        hb = self.drop(self.b_body(self.b_stem(xb)).mean(-1))
        hv = self.drop(self.v_body(self.v_stem(xv)).mean(-1))
        z_rhy = F.relu(self.proj_rhy(hs))
        z_scond = F.relu(self.proj_scond(hs))
        z_dep = F.relu(self.proj_dep(hb))
        z_sttc = F.relu(self.proj_sttc(hb))
        z_phys = F.relu(self.proj_phys(hv))

        laf = self.head_af(z_rhy)
        lcdhyp = self.head_cdhyp(torch.cat([z_scond, z_dep], dim=1))
        lp = self.head_phys(z_phys)  # STD_, STE_INJ, ST_dev
        ls = self.head_sttc(torch.cat([z_sttc, z_phys], dim=1))  # MI, STTC, STTC_form
        lnorm = self.head_norm(torch.cat([z_rhy, z_scond, z_dep, z_sttc, z_phys], dim=1))
        logits = torch.cat([lnorm, ls[:, 0:2], lcdhyp, laf, lp, ls[:, 2:3]], dim=1)
        return logits, z_rhy, z_phys


def run_vrep(name, X_tr, X_va, B_tr, B_va, Y_tr, Y_va, sc_x, sc_b,
             lam_ortho=0.1, lam_caf=1.0, pr_anchor=False, epochs=25, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda")
    model = BeatODVRepResNet1D(12).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    bs = 128
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * int(np.ceil(len(X_tr) / bs)))
    scaler = torch.cuda.amp.GradScaler()
    rng = np.random.default_rng(seed)

    # Ventricle-only slice: [-70ms, +480ms] -> indices 85:360
    V_tr = B_tr[:, :, 85:360]
    V_va = B_va[:, :, 85:360]
    if pr_anchor:
        # subtract local QRS-onset/PR baseline (indices 0:15 of V = -70ms to -40ms) ONLY for V? Let's test!
        V_tr = V_tr - V_tr[:, :, :15].median(dim=2, keepdim=True).values
        V_va = V_va - V_va[:, :, :15].median(dim=2, keepdim=True).values
    sc_v = sc_b[:, :, :1]

    best_auc, best_metrics = -1, None
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(X_tr))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            g = torch.empty(len(b), 1, 1, device=dev).uniform_(0.8, 1.2)
            xb = (X_tr[b].float() / sc_x) * g + 0.01 * torch.randn(len(b), 12, X_tr.shape[2], device=dev)
            bb = (B_tr[b].float() / sc_b) * g + 0.005 * torch.randn(len(b), 12, B_tr.shape[2], device=dev)
            vb = (V_tr[b].float() / sc_v) * g + 0.005 * torch.randn(len(b), 12, V_tr.shape[2], device=dev)
            yb = Y_tr[b]
            with torch.autocast("cuda", dtype=torch.float16):
                logits, z_rhy, z_phys = model(xb, bb, vb)
                loss = (F.binary_cross_entropy_with_logits(logits.float(), yb)
                        + lam_ortho * ortho_loss(z_rhy.float(), z_phys.float())
                        + lam_caf * cond_af_loss(z_phys.float(), yb[:, 5], yb[:, 8]))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

        model.eval()
        ps = []
        with torch.no_grad():
            for i in range(0, len(X_va), 512):
                xb = X_va[i:i + 512].float() / sc_x
                bb = B_va[i:i + 512].float() / sc_b
                vb = V_va[i:i + 512].float() / sc_v
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(xb, bb, vb)[0]
                ps.append(torch.sigmoid(out.float()).cpu().numpy())
        p = np.concatenate(ps, 0)
        y = Y_va.cpu().numpy()
        c_aucs = {c: roc_auc_score(y[:, j], p[:, j]) for j, c in enumerate(MAIN_COLS)}
        macro4 = float(np.mean([c_aucs[c] for c in COMMON]))
        if macro4 > best_auc:
            best_auc = macro4
            af = y[:, 5] == 1
            st0 = y[:, 8] == 0
            extra = {
                "gap_STTC_AF": float(p[af, 2].mean() - p[~af, 2].mean()),
                "gap_STdev_AF": float(p[af, 8].mean() - p[~af, 8].mean()),
                "gap_STdev_AF_on_ST0": float(p[af & st0, 8].mean() - p[(~af) & st0, 8].mean()),
                "gap_STD_AF_on_ST0": float(p[af & st0, 6].mean() - p[(~af) & st0, 6].mean()),
            }
            for k, ac in enumerate(AUX_COLS):
                extra[ac] = float(roc_auc_score(y[:, 6 + k], p[:, 6 + k]))
            best_metrics = dict(macro4=macro4, params=n_params, **{f"v_{c}": v for c, v in c_aucs.items()}, **extra)

    print(f"[{name}] params={best_metrics['params']} macro4={best_metrics['macro4']:.4f}",
          {k: round(v, 4) for k, v in best_metrics.items() if k not in ("macro4", "params")}, flush=True)


def main():
    dev = torch.device("cuda")
    lab, aux = build_aux_labels()
    tr = np.where(lab["strat_fold"].values <= 8)[0]
    va = np.where(lab["strat_fold"].values == 9)[0]
    Xp = np.load(os.path.join(CACHE, "ptbxl_X.npy"), mmap_mode="r")

    Y10_tr = torch.tensor(np.hstack([lab.loc[tr, MAIN_COLS].values, aux.loc[tr, AUX_COLS].values]),
                          dtype=torch.float32, device=dev)
    Y10_va = torch.tensor(np.hstack([lab.loc[va, MAIN_COLS].values, aux.loc[va, AUX_COLS].values]),
                          dtype=torch.float32, device=dev)

    sos = butter(4, [0.5, 45.0], btype="bandpass", fs=500.0, output="sos")
    xtr_f = sosfiltfilt(sos, np.array(Xp[tr]).astype(np.float32), axis=2)
    xtr_f = (xtr_f - np.median(xtr_f, axis=2, keepdims=True)).astype(np.float16)
    xva_f = sosfiltfilt(sos, np.array(Xp[va]).astype(np.float32), axis=2)
    xva_f = (xva_f - np.median(xva_f, axis=2, keepdims=True)).astype(np.float16)

    btr, _ = extract_median_beats(xtr_f)
    bva, _ = extract_median_beats(xva_f)

    X_tr = torch.from_numpy(np.ascontiguousarray(xtr_f)).to(dev)
    X_va = torch.from_numpy(np.ascontiguousarray(xva_f)).to(dev)
    B_tr = torch.from_numpy(np.ascontiguousarray(btr)).to(dev)
    B_va = torch.from_numpy(np.ascontiguousarray(bva)).to(dev)

    sub = np.arange(0, len(tr), max(1, len(tr) // 2000))
    sc_x = X_tr[sub].float().std(dim=(0, 2), keepdim=True).clamp_min(1e-3)
    sc_b = B_tr[sub].float().std(dim=(0, 2), keepdim=True).clamp_min(1e-3)

    run_vrep("5_VRep_lam1", X_tr, X_va, B_tr, B_va, Y10_tr, Y10_va, sc_x, sc_b, lam_ortho=0.1, lam_caf=1.0, pr_anchor=False)
    run_vrep("6_VRep_lam2", X_tr, X_va, B_tr, B_va, Y10_tr, Y10_va, sc_x, sc_b, lam_ortho=0.1, lam_caf=2.0, pr_anchor=False)
    run_vrep("7_VRep_PR_lam2", X_tr, X_va, B_tr, B_va, Y10_tr, Y10_va, sc_x, sc_b, lam_ortho=0.1, lam_caf=2.0, pr_anchor=True)


if __name__ == "__main__":
    main()
