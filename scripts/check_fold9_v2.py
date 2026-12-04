# -*- coding: utf-8 -*-
"""
Validation-only (PTB-XL folds 1-8 train, fold 9 val ONLY; NO fold 10 or CPSC touched).
Tests:
  1) raw baseline vs 0.5-45 Hz bandpass harmonization
  2) Ontology-Disentangled + ST-Deviation Multi-Head (OD-ECG)
"""
import ast
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import roc_auc_score

PTBXL_ROOT = (r"D:\Cby\AI_public_data\PTBXL\ptb-xl-1.0.3"
              r"\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
LABELS = r"D:\Cby\AI_public_data\labels"
CACHE = r"D:\Cby\AI_public_data\cache"

MAIN_COLS = ["NORM", "MI", "STTC", "CD", "HYP", "AF"]
COMMON = ["NORM", "STTC", "CD", "AF"]
AUX_COLS = ["STD_", "STE_INJ", "ST_dev", "STTC_form"]  # fine-grained ST targets on PTB-XL


def build_aux_labels():
    db = pd.read_csv(os.path.join(PTBXL_ROOT, "ptbxl_database.csv"))
    lab = pd.read_csv(os.path.join(LABELS, "ptbxl_labels.csv"))
    inj = {"INJAS", "INJAL", "INJIN", "INJLA", "INJIL"}
    rows = []
    for i, s in enumerate(db["scp_codes"]):
        d = ast.literal_eval(s) if isinstance(s, str) else {}
        std = int("STD_" in d)
        ste_inj = int(("STE_" in d) or any(c in d for c in inj))
        st_dev = int(std or ste_inj or ("NST_" in d))
        sttc_form = int((lab.loc[i, "STTC"] == 1) or ("STD_" in d) or ("STE_" in d))
        rows.append((std, ste_inj, st_dev, sttc_form))
    aux = pd.DataFrame(rows, columns=AUX_COLS)
    return lab, aux


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.sc = (nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))
                   if (stride != 1 or cin != cout) else nn.Identity())

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.sc(x))


class ResNet1D(nn.Module):
    def __init__(self, cin=12, n_out=6, widths=(32, 64, 128, 128)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(cin, widths[0], 15, 2, 7, bias=False),
                                  nn.BatchNorm1d(widths[0]), nn.ReLU())
        layers, c = [], widths[0]
        for w in widths:
            layers.append(Block(c, w, 2))
            c = w
        self.body = nn.Sequential(*layers)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(c, n_out)

    def forward(self, x):
        h = self.drop(self.body(self.stem(x)).mean(-1))
        return self.fc(h), h


class ODResNet1D(nn.Module):
    """
    Ontology-Disentangled ECG ResNet:
      penultimate h (128d) -> z_rc (64d, rhythm/conduction/hypertrophy) + z_repol (64d, ST/MI)
      NORM uses [z_rc, z_repol] (absence of abnormality across all axes)
      CD, HYP, AF use z_rc
      MI, STTC + fine-grained ST heads [STD_, STE_INJ, ST_dev, STTC_form] use z_repol
    """
    def __init__(self, cin=12, widths=(32, 64, 128, 128)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(cin, widths[0], 15, 2, 7, bias=False),
                                  nn.BatchNorm1d(widths[0]), nn.ReLU())
        layers, c = [], widths[0]
        for w in widths:
            layers.append(Block(c, w, 2))
            c = w
        self.body = nn.Sequential(*layers)
        self.drop = nn.Dropout(0.2)
        self.proj_rc = nn.Linear(c, 64)
        self.proj_rep = nn.Linear(c, 64)
        self.head_norm = nn.Linear(128, 1)
        self.head_rc = nn.Linear(64, 3)       # CD, HYP, AF
        self.head_rep = nn.Linear(64, 6)      # MI, STTC, STD_, STE_INJ, ST_dev, STTC_form

    def forward(self, x):
        h = self.drop(self.body(self.stem(x)).mean(-1))
        z_rc = F.relu(self.proj_rc(h))
        z_rep = F.relu(self.proj_rep(h))
        ln = self.head_norm(torch.cat([z_rc, z_rep], dim=1))   # NORM
        lrc = self.head_rc(z_rc)                               # CD, HYP, AF
        lrep = self.head_rep(z_rep)                            # MI, STTC, STD_, STE_INJ, ST_dev, STTC_form
        # reorder main 6 + 4 aux: [NORM, MI, STTC, CD, HYP, AF, STD_, STE_INJ, ST_dev, STTC_form]
        logits = torch.cat([ln, lrep[:, 0:2], lrc, lrep[:, 2:]], dim=1)
        return logits, z_rc, z_rep


def ortho_loss(z1, z2):
    z1c = z1 - z1.mean(0, keepdim=True)
    z2c = z2 - z2.mean(0, keepdim=True)
    z1n = z1c / (z1c.norm(dim=0, keepdim=True) + 1e-6)
    z2n = z2c / (z2c.norm(dim=0, keepdim=True) + 1e-6)
    cc = z1n.T @ z2n
    return (cc ** 2).mean()


def run_variant(name, X_tr, X_va, Y_tr, Y_va, scale, mode="base", lam_ortho=0.1, epochs=25, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda")
    if mode == "od":
        model = ODResNet1D(12).to(dev)
    else:
        n_out = Y_tr.shape[1]
        model = ResNet1D(12, n_out).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    bs = 128
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * int(np.ceil(len(X_tr) / bs)))
    scaler = torch.cuda.amp.GradScaler()
    rng = np.random.default_rng(seed)

    best_auc, best_metrics = -1, None
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(X_tr))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            xb = X_tr[b].float() / scale
            xb = xb * torch.empty(len(b), 1, 1, device=dev).uniform_(0.8, 1.2) + 0.01 * torch.randn_like(xb)
            yb = Y_tr[b]
            with torch.autocast("cuda", dtype=torch.float16):
                if mode == "od":
                    logits, z1, z2 = model(xb)
                    loss = F.binary_cross_entropy_with_logits(logits.float(), yb) + lam_ortho * ortho_loss(z1.float(), z2.float())
                else:
                    logits, _ = model(xb)
                    loss = F.binary_cross_entropy_with_logits(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        model.eval()
        ps = []
        with torch.no_grad():
            for i in range(0, len(X_va), 512):
                xb = X_va[i:i + 512].float() / scale
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(xb)[0]
                ps.append(torch.sigmoid(out.float()).cpu().numpy())
        p = np.concatenate(ps, 0)
        y = Y_va.cpu().numpy()
        c_aucs = {c: roc_auc_score(y[:, j], p[:, j]) for j, c in enumerate(MAIN_COLS)}
        macro4 = float(np.mean([c_aucs[c] for c in COMMON]))
        if macro4 > best_auc:
            best_auc = macro4
            extra = {}
            if p.shape[1] > 6:
                for k, ac in enumerate(AUX_COLS):
                    extra[ac] = float(roc_auc_score(y[:, 6 + k], p[:, 6 + k]))
                # check shortcut correlation: mean p(ST_dev) on AF=1 vs AF=0
                af = y[:, 5] == 1
                extra["gap_STTC_AF"] = float(p[af, 2].mean() - p[~af, 2].mean())
                extra["gap_STdev_AF"] = float(p[af, 8].mean() - p[~af, 8].mean())
            else:
                af = y[:, 5] == 1
                extra["gap_STTC_AF"] = float(p[af, 2].mean() - p[~af, 2].mean())
            best_metrics = dict(macro4=macro4, **{f"v_{c}": v for c, v in c_aucs.items()}, **extra)
    print(f"[{name}] best_fold9_macro4={best_metrics['macro4']:.4f}",
          {k: round(v, 4) for k, v in best_metrics.items() if k != "macro4"}, flush=True)


def main():
    dev = torch.device("cuda")
    lab, aux = build_aux_labels()
    tr = np.where(lab["strat_fold"].values <= 8)[0]
    va = np.where(lab["strat_fold"].values == 9)[0]
    Xp = np.load(os.path.join(CACHE, "ptbxl_X.npy"), mmap_mode="r")

    Y6_tr = torch.tensor(lab.loc[tr, MAIN_COLS].values, dtype=torch.float32, device=dev)
    Y6_va = torch.tensor(lab.loc[va, MAIN_COLS].values, dtype=torch.float32, device=dev)
    Y10_tr = torch.tensor(np.hstack([lab.loc[tr, MAIN_COLS].values, aux.loc[tr, AUX_COLS].values]),
                          dtype=torch.float32, device=dev)
    Y10_va = torch.tensor(np.hstack([lab.loc[va, MAIN_COLS].values, aux.loc[va, AUX_COLS].values]),
                          dtype=torch.float32, device=dev)

    # Raw tensors (folds 1-9 ONLY)
    X_tr_raw = torch.from_numpy(np.ascontiguousarray(Xp[tr])).to(dev)
    X_va_raw = torch.from_numpy(np.ascontiguousarray(Xp[va])).to(dev)
    sub = np.arange(0, len(tr), max(1, len(tr) // 2000))
    sc_raw = X_tr_raw[sub].float().std(dim=(0, 2), keepdim=True).clamp_min(1e-3)

    run_variant("1_raw_base", X_tr_raw, X_va_raw, Y6_tr, Y6_va, sc_raw, mode="base")
    del X_tr_raw, X_va_raw
    torch.cuda.empty_cache()

    # Filtered 0.5-45 Hz + per-record centering
    sos = butter(4, [0.5, 45.0], btype="bandpass", fs=500.0, output="sos")
    t0 = time.time()
    xtr_f = sosfiltfilt(sos, np.array(Xp[tr]).astype(np.float32), axis=2)
    xtr_f = (xtr_f - xtr_f.mean(2, keepdims=True)).astype(np.float16)
    xva_f = sosfiltfilt(sos, np.array(Xp[va]).astype(np.float32), axis=2)
    xva_f = (xva_f - xva_f.mean(2, keepdims=True)).astype(np.float16)
    print(f"Filtered tr+va in {time.time()-t0:.1f}s", flush=True)

    X_tr_f = torch.from_numpy(np.ascontiguousarray(xtr_f)).to(dev)
    X_va_f = torch.from_numpy(np.ascontiguousarray(xva_f)).to(dev)
    sc_f = X_tr_f[sub].float().std(dim=(0, 2), keepdim=True).clamp_min(1e-3)

    run_variant("2_filt_base", X_tr_f, X_va_f, Y6_tr, Y6_va, sc_f, mode="base")
    run_variant("3_filt_OD_lam0.1", X_tr_f, X_va_f, Y10_tr, Y10_va, sc_f, mode="od", lam_ortho=0.1)
    run_variant("4_filt_OD_lam0.5", X_tr_f, X_va_f, Y10_tr, Y10_va, sc_f, mode="od", lam_ortho=0.5)


if __name__ == "__main__":
    main()
