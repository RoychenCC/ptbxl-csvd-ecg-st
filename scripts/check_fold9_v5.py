# -*- coding: utf-8 -*-
"""
Validation-only (PTB-XL folds 1-8 train, fold 9 val ONLY; NO fold 10 or CPSC touched).
Fast check from cached ptbxl_X_bp.npy & ptbxl_B_med.npy:
  - Test detach_phys=True vs False (prevents STTC AF-confounded gradient from entering z_phys)
  - Test ST_union = 1 - (1 - p_STD)*(1 - p_STE_INJ) vs ST_dev vs STTC on fold 9
  - Verify 3L ([0, 1, 7]) BeatOD-VRep behavior on fold 9
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from check_fold9_v3 import Block, ortho_loss, cond_af_loss

LABELS = r"D:\Cby\AI_public_data\labels"
CACHE = r"D:\Cby\AI_public_data\cache"

MAIN_COLS = ["NORM", "MI", "STTC", "CD", "HYP", "AF"]
COMMON = ["NORM", "STTC", "CD", "AF"]
AUX_COLS = ["STD_", "STE_INJ", "ST_dev", "STTC_form"]
LEAD_IDX = {12: list(range(12)), 6: [0, 1, 6, 7, 9, 10], 3: [0, 1, 7]}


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

    def forward(self, x, xb, xv):
        hs = self.drop(self.s_body(self.s_stem(x)).mean(-1))
        hb = self.drop(self.b_body(self.b_stem(xb)).mean(-1))
        hv = self.drop(self.v_body(self.v_stem(xv)).mean(-1))
        z_rhy = F.relu(self.proj_rhy(hs))
        z_scond = F.relu(self.proj_scond(hs))
        z_dep = F.relu(self.proj_dep(hb))
        z_sttc = F.relu(self.proj_sttc(hb))
        z_phys = F.relu(self.proj_phys(hv))

        zp_for_sttc = z_phys.detach() if self.detach_phys else z_phys
        zp_for_norm = z_phys.detach() if self.detach_phys else z_phys

        laf = self.head_af(z_rhy)
        lcdhyp = self.head_cdhyp(torch.cat([z_scond, z_dep], dim=1))
        lp = self.head_phys(z_phys)
        ls = self.head_sttc(torch.cat([z_sttc, zp_for_sttc], dim=1))
        lnorm = self.head_norm(torch.cat([z_rhy, z_scond, z_dep, z_sttc, zp_for_norm], dim=1))
        logits = torch.cat([lnorm, ls[:, 0:2], lcdhyp, laf, lp, ls[:, 2:3]], dim=1)
        return logits, z_rhy, z_phys


def run_test(name, leads, detach_phys, lam_ortho=0.1, lam_caf=1.0, epochs=25, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda")
    lab = pd.read_csv(os.path.join(LABELS, "ptbxl_labels_v2.csv"))
    tr = np.where(lab["strat_fold"].values <= 8)[0]
    va = np.where(lab["strat_fold"].values == 9)[0]
    idx = LEAD_IDX[leads]

    Xp = np.load(os.path.join(CACHE, "ptbxl_X_bp.npy"), mmap_mode="r")
    Bp = np.load(os.path.join(CACHE, "ptbxl_B_med.npy"), mmap_mode="r")
    X_tr = torch.from_numpy(np.ascontiguousarray(Xp[tr][:, idx, :])).to(dev)
    X_va = torch.from_numpy(np.ascontiguousarray(Xp[va][:, idx, :])).to(dev)
    B_tr = torch.from_numpy(np.ascontiguousarray(Bp[tr][:, idx, :])).to(dev)
    B_va = torch.from_numpy(np.ascontiguousarray(Bp[va][:, idx, :])).to(dev)
    V_tr, V_va = B_tr[:, :, 85:360], B_va[:, :, 85:360]

    sub = np.arange(0, len(tr), max(1, len(tr) // 2000))
    sc_x = X_tr[sub].float().std(dim=(0, 2), keepdim=True).clamp_min(1e-3)
    sc_b = B_tr[sub].float().std(dim=(0, 2), keepdim=True).clamp_min(1e-3)

    Y_tr = torch.tensor(lab.loc[tr, MAIN_COLS + AUX_COLS].values, dtype=torch.float32, device=dev)
    Y_va = torch.tensor(lab.loc[va, MAIN_COLS + AUX_COLS].values, dtype=torch.float32, device=dev)

    model = BeatODVRepResNet1D(len(idx), detach_phys=detach_phys).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    bs = 128
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * int(np.ceil(len(X_tr) / bs)))
    scaler = torch.cuda.amp.GradScaler()
    rng = np.random.default_rng(seed)

    best_auc, best = -1, None
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(X_tr))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            g = torch.empty(len(b), 1, 1, device=dev).uniform_(0.8, 1.2)
            xb = (X_tr[b].float() / sc_x) * g + 0.01 * torch.randn(len(b), len(idx), X_tr.shape[2], device=dev)
            bb = (B_tr[b].float() / sc_b) * g + 0.005 * torch.randn(len(b), len(idx), B_tr.shape[2], device=dev)
            vb = (V_tr[b].float() / sc_b) * g + 0.005 * torch.randn(len(b), len(idx), V_tr.shape[2], device=dev)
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
                vb = V_va[i:i + 512].float() / sc_b
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(xb, bb, vb)[0]
                ps.append(torch.sigmoid(out.float()).cpu().numpy())
        p = np.concatenate(ps, 0)
        y = Y_va.cpu().numpy()
        aucs = {c: roc_auc_score(y[:, j], p[:, j]) for j, c in enumerate(MAIN_COLS)}
        macro4 = float(np.mean([aucs[c] for c in COMMON]))
        if macro4 > best_auc:
            best_auc = macro4
            p_union = 1.0 - (1.0 - p[:, 6]) * (1.0 - p[:, 7])
            y_spec = ((y[:, 6] == 1) | (y[:, 7] == 1)).astype(int)
            af = y[:, 5] == 1
            st0 = y[:, 8] == 0
            best = {
                "macro4": macro4,
                "v_NORM": aucs["NORM"], "v_STTC": aucs["STTC"], "v_CD": aucs["CD"], "v_AF": aucs["AF"],
                "STD_": float(roc_auc_score(y[:, 6], p[:, 6])),
                "STE_INJ": float(roc_auc_score(y[:, 7], p[:, 7])),
                "ST_dev": float(roc_auc_score(y[:, 8], p[:, 8])),
                "ST_spec_by_union": float(roc_auc_score(y_spec, p_union)),
                "ST_spec_by_dev": float(roc_auc_score(y_spec, p[:, 8])),
                "ST_spec_by_STTC": float(roc_auc_score(y_spec, p[:, 2])),
                "gap_STdev_AF_ST0": float(p[af & st0, 8].mean() - p[(~af) & st0, 8].mean()),
                "gap_union_AF_ST0": float(p_union[af & st0].mean() - p_union[(~af) & st0].mean()),
                "gap_STTC_AF_ST0": float(p[af & st0, 2].mean() - p[(~af) & st0, 2].mean()),
            }
    print(f"[{name}]", {k: round(v, 4) for k, v in best.items()}, flush=True)


if __name__ == "__main__":
    run_test("12L_nodetach", 12, detach_phys=False)
    run_test("12L_detach", 12, detach_phys=True)
    run_test("3L_detach", 3, detach_phys=True)
