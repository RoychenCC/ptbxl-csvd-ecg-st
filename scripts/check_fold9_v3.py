# -*- coding: utf-8 -*-
"""
Validation-only (PTB-XL folds 1-8 train, fold 9 val ONLY; NO fold 10 or CPSC touched).
Tests Dual-Stream Strip + Median-Beat Ontology-Disentangled ResNet (BeatOD-ResNet1D):
  1) 0_filt_base      : 0.5-45 Hz filtered ResNet1D (6 heads)
  2) 1_BeatOD         : Strip + Median-Beat dual-stream (~530K params), hard ontology routing
  3) 2_BeatOD_condAF  : BeatOD + conditional AF-deconfounding loss on (ST_dev == 0) + ortho loss
  4) 3_BeatOD_PR_cAF  : BeatOD + PR-segment isoelectric baseline anchoring + condAF + ortho
  5) 4_BeatOD_splitST : Same as 2, but splits z_beat into z_phys (STD_/STE_INJ/ST_dev) vs z_sttc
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

PTBXL_ROOT = (r"D:\Cby\AI_public_data\PTBXL\ptb-xl-1.0.3"
              r"\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
LABELS = r"D:\Cby\AI_public_data\labels"
CACHE = r"D:\Cby\AI_public_data\cache"

MAIN_COLS = ["NORM", "MI", "STTC", "CD", "HYP", "AF"]
COMMON = ["NORM", "STTC", "CD", "AF"]
AUX_COLS = ["STD_", "STE_INJ", "ST_dev", "STTC_form"]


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


def extract_median_beats(X_filt, qrs_lead_idx=(0, 1, 7), win_pre=120, win_post=280):
    """
    Deterministic zero-parameter R-peak aligned median beat extractor.
    Uses 5-20 Hz QRS RMS envelope across available leads (works identically for 12L/6L/3L).
    Output shape: (N, L, 400) covering [-240 ms, +560 ms] around R-peak at 500 Hz.
    """
    sos_qrs = butter(2, [5.0, 20.0], btype="bandpass", fs=500.0, output="sos")
    qrs = sosfiltfilt(sos_qrs, X_filt[:, qrs_lead_idx, :].astype(np.float32), axis=2)
    env = np.sqrt((qrs ** 2).mean(axis=1))
    ker = np.ones(15, dtype=np.float32) / 15.0
    N, L, T = X_filt.shape
    beats = np.zeros((N, L, win_pre + win_post), dtype=np.float16)
    fallback = 0
    ref_lead = qrs_lead_idx[1] if len(qrs_lead_idx) > 1 else qrs_lead_idx[0]
    for i in range(N):
        e = np.convolve(env[i], ker, mode="same")
        thr = max(0.35 * float(np.percentile(e, 98)), 0.03)
        pks, _ = find_peaks(e, height=thr, distance=125)
        valid = []
        sig_ref = np.abs(X_filt[i, ref_lead].astype(np.float32))
        for p in pks:
            lo, hi = max(0, p - 12), min(T, p + 13)
            pr = lo + int(np.argmax(sig_ref[lo:hi]))
            if win_pre <= pr <= T - win_post:
                valid.append(pr)
        if len(valid) >= 2:
            arr = np.stack([X_filt[i, :, pr - win_pre:pr + win_post] for pr in valid], axis=0)
            beats[i] = np.median(arr, axis=0).astype(np.float16)
        elif len(valid) == 1:
            pr = valid[0]
            beats[i] = X_filt[i, :, pr - win_pre:pr + win_post].astype(np.float16)
        else:
            fallback += 1
            beats[i] = X_filt[i, :, 1000:1000 + win_pre + win_post].astype(np.float16)
    return beats, fallback


class Block(nn.Module):
    def __init__(self, cin, cout, k, stride):
        super().__init__()
        pad = k // 2
        self.c1 = nn.Conv1d(cin, cout, k, stride, pad, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, 1, pad, bias=False)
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
            layers.append(Block(c, w, 7, 2))
            c = w
        self.body = nn.Sequential(*layers)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(c, n_out)

    def forward(self, x, xb=None):
        h = self.drop(self.body(self.stem(x)).mean(-1))
        return self.fc(h), None, None


class BeatODResNet1D(nn.Module):
    """
    Dual-Stream Beat-Synchronized Ontology-Disentangled ResNet (~535K params):
      - Strip Encoder (X_filt, 12x5000): captures rhythm, ectopy, global conduction -> h_strip (128d)
      - Beat Encoder  (X_med,  12x400):  R-peak median beat (blind to RR irregularity) -> h_beat (128d)
      Hard routing:
        AF                       <- z_rhythm (64d from h_strip)
        CD, HYP                  <- [z_strip_cond (64d), z_depol (48d from h_beat)]
        MI, STTC, STTC_form      <- z_rep (80d from h_beat)  [or z_sttc (40d) if split_st]
        STD_, STE_INJ, ST_dev    <- z_phys (40d from h_beat, or shared z_rep if not split_st)
        NORM                     <- [z_rhythm, z_strip_cond, z_depol, z_rep]
    """
    def __init__(self, cin=12, split_st=False):
        super().__init__()
        self.split_st = split_st
        # Strip branch (~278K params)
        sw = (24, 48, 96, 128)
        self.s_stem = nn.Sequential(nn.Conv1d(cin, sw[0], 15, 2, 7, bias=False),
                                    nn.BatchNorm1d(sw[0]), nn.ReLU())
        sl, c = [], sw[0]
        for w in sw:
            sl.append(Block(c, w, 7, 2))
            c = w
        self.s_body = nn.Sequential(*sl)

        # Median-Beat branch (~255K params, shorter k=5 since L=400)
        bw = (24, 48, 96, 128)
        self.b_stem = nn.Sequential(nn.Conv1d(cin, bw[0], 7, 1, 3, bias=False),
                                    nn.BatchNorm1d(bw[0]), nn.ReLU())
        bl, c2 = [], bw[0]
        for w in bw:
            bl.append(Block(c2, w, 5, 2))
            c2 = w
        self.b_body = nn.Sequential(*bl)
        self.drop = nn.Dropout(0.2)

        self.proj_rhy = nn.Linear(c, 64)
        self.proj_scond = nn.Linear(c, 64)
        self.proj_dep = nn.Linear(c2, 48)
        if split_st:
            self.proj_sttc = nn.Linear(c2, 40)
            self.proj_phys = nn.Linear(c2, 40)
            self.head_sttc = nn.Linear(40, 3)  # MI, STTC, STTC_form
            self.head_phys = nn.Linear(40, 3)  # STD_, STE_INJ, ST_dev
        else:
            self.proj_rep = nn.Linear(c2, 80)
            self.head_rep = nn.Linear(80, 6)   # MI, STTC, STD_, STE_INJ, ST_dev, STTC_form

        self.head_af = nn.Linear(64, 1)
        self.head_cdhyp = nn.Linear(64 + 48, 2)
        self.head_norm = nn.Linear(64 + 64 + 48 + 80, 1)

    def forward(self, x, xb):
        hs = self.drop(self.s_body(self.s_stem(x)).mean(-1))
        hb = self.drop(self.b_body(self.b_stem(xb)).mean(-1))
        z_rhy = F.relu(self.proj_rhy(hs))
        z_scond = F.relu(self.proj_scond(hs))
        z_dep = F.relu(self.proj_dep(hb))

        if self.split_st:
            z_sttc = F.relu(self.proj_sttc(hb))
            z_phys = F.relu(self.proj_phys(hb))
            z_rep = torch.cat([z_sttc, z_phys], dim=1)
            ls = self.head_sttc(z_sttc)  # MI, STTC, STTC_form
            lp = self.head_phys(z_phys)  # STD_, STE_INJ, ST_dev
            lrep = torch.cat([ls[:, 0:2], lp, ls[:, 2:3]], dim=1)
        else:
            z_rep = F.relu(self.proj_rep(hb))
            z_phys = z_rep
            lrep = self.head_rep(z_rep)

        laf = self.head_af(z_rhy)
        lcdhyp = self.head_cdhyp(torch.cat([z_scond, z_dep], dim=1))
        lnorm = self.head_norm(torch.cat([z_rhy, z_scond, z_dep, z_rep], dim=1))
        # Output order: [NORM, MI, STTC, CD, HYP, AF, STD_, STE_INJ, ST_dev, STTC_form]
        logits = torch.cat([lnorm, lrep[:, 0:2], lcdhyp, laf, lrep[:, 2:]], dim=1)
        return logits, (z_rhy, z_dep), z_phys


def ortho_loss(z1, z2):
    z1c = z1 - z1.mean(0, keepdim=True)
    z2c = z2 - z2.mean(0, keepdim=True)
    z1n = z1c / (z1c.norm(dim=0, keepdim=True) + 1e-6)
    z2n = z2c / (z2c.norm(dim=0, keepdim=True) + 1e-6)
    return ((z1n.T @ z2n) ** 2).mean()


def cond_af_loss(z_phys, y_af, y_st_dev):
    """Penalize correlation between physical ST subspace and AF specifically among ST_dev==0 records."""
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


def run_variant(name, X_tr, X_va, B_tr, B_va, Y_tr, Y_va, sc_x, sc_b,
                mode="base", split_st=False, lam_ortho=0.0, lam_caf=0.0, epochs=25, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda")
    if mode == "base":
        model = ResNet1D(12, Y_tr.shape[1]).to(dev)
    else:
        model = BeatODResNet1D(12, split_st=split_st).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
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
            g = torch.empty(len(b), 1, 1, device=dev).uniform_(0.8, 1.2)
            xb = (X_tr[b].float() / sc_x) * g + 0.01 * torch.randn(len(b), 12, X_tr.shape[2], device=dev)
            bb = (B_tr[b].float() / sc_b) * g + 0.005 * torch.randn(len(b), 12, B_tr.shape[2], device=dev)
            yb = Y_tr[b]
            with torch.autocast("cuda", dtype=torch.float16):
                logits, z_other, z_phys = model(xb, bb)
                loss = F.binary_cross_entropy_with_logits(logits.float(), yb)
                if mode != "base" and lam_ortho > 0:
                    loss = loss + lam_ortho * ortho_loss(z_other[0].float(), z_phys.float())
                if mode != "base" and lam_caf > 0:
                    loss = loss + lam_caf * cond_af_loss(z_phys.float(), yb[:, 5], yb[:, 8])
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
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(xb, bb)[0]
                ps.append(torch.sigmoid(out.float()).cpu().numpy())
        p = np.concatenate(ps, 0)
        y = Y_va.cpu().numpy()
        c_aucs = {c: roc_auc_score(y[:, j], p[:, j]) for j, c in enumerate(MAIN_COLS)}
        macro4 = float(np.mean([c_aucs[c] for c in COMMON]))
        if macro4 > best_auc:
            best_auc = macro4
            af = y[:, 5] == 1
            extra = {"gap_STTC_AF": float(p[af, 2].mean() - p[~af, 2].mean())}
            if p.shape[1] > 6:
                for k, ac in enumerate(AUX_COLS):
                    extra[ac] = float(roc_auc_score(y[:, 6 + k], p[:, 6 + k]))
                extra["gap_STdev_AF"] = float(p[af, 8].mean() - p[~af, 8].mean())
                st0 = y[:, 8] == 0
                extra["gap_STdev_AF_on_ST0"] = float(p[af & st0, 8].mean() - p[(~af) & st0, 8].mean())
                extra["gap_STD_AF_on_ST0"] = float(p[af & st0, 6].mean() - p[(~af) & st0, 6].mean())
            best_metrics = dict(macro4=macro4, params=n_params, **{f"v_{c}": v for c, v in c_aucs.items()}, **extra)

    print(f"[{name}] params={best_metrics['params']} macro4={best_metrics['macro4']:.4f}",
          {k: round(v, 4) for k, v in best_metrics.items() if k not in ("macro4", "params")}, flush=True)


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

    t0 = time.time()
    sos = butter(4, [0.5, 45.0], btype="bandpass", fs=500.0, output="sos")
    xtr_f = sosfiltfilt(sos, np.array(Xp[tr]).astype(np.float32), axis=2)
    xtr_f = (xtr_f - np.median(xtr_f, axis=2, keepdims=True)).astype(np.float16)
    xva_f = sosfiltfilt(sos, np.array(Xp[va]).astype(np.float32), axis=2)
    xva_f = (xva_f - np.median(xva_f, axis=2, keepdims=True)).astype(np.float16)
    print(f"Filtered tr+va in {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    btr, fb_tr = extract_median_beats(xtr_f)
    bva, fb_va = extract_median_beats(xva_f)
    print(f"Median beats tr+va in {time.time()-t1:.1f}s (fallback tr={fb_tr}/{len(tr)}, va={fb_va}/{len(va)})", flush=True)

    X_tr = torch.from_numpy(np.ascontiguousarray(xtr_f)).to(dev)
    X_va = torch.from_numpy(np.ascontiguousarray(xva_f)).to(dev)
    B_tr = torch.from_numpy(np.ascontiguousarray(btr)).to(dev)
    B_va = torch.from_numpy(np.ascontiguousarray(bva)).to(dev)

    sub = np.arange(0, len(tr), max(1, len(tr) // 2000))
    sc_x = X_tr[sub].float().std(dim=(0, 2), keepdim=True).clamp_min(1e-3)
    sc_b = B_tr[sub].float().std(dim=(0, 2), keepdim=True).clamp_min(1e-3)

    run_variant("0_filt_base", X_tr, X_va, B_tr, B_va, Y6_tr, Y6_va, sc_x, sc_b, mode="base")
    run_variant("1_BeatOD", X_tr, X_va, B_tr, B_va, Y10_tr, Y10_va, sc_x, sc_b, mode="beat", split_st=False, lam_ortho=0.1, lam_caf=0.0)
    run_variant("2_BeatOD_condAF", X_tr, X_va, B_tr, B_va, Y10_tr, Y10_va, sc_x, sc_b, mode="beat", split_st=False, lam_ortho=0.1, lam_caf=0.5)
    run_variant("4_BeatOD_splitST_cAF", X_tr, X_va, B_tr, B_va, Y10_tr, Y10_va, sc_x, sc_b, mode="beat", split_st=True, lam_ortho=0.1, lam_caf=1.0)

    # PR-isoelectric anchored median beat (-80ms to -30ms = samples 80:105)
    btr_pr = (btr.astype(np.float32) - np.median(btr[:, :, 80:105].astype(np.float32), axis=2, keepdims=True)).astype(np.float16)
    bva_pr = (bva.astype(np.float32) - np.median(bva[:, :, 80:105].astype(np.float32), axis=2, keepdims=True)).astype(np.float16)
    B_tr_pr = torch.from_numpy(np.ascontiguousarray(btr_pr)).to(dev)
    B_va_pr = torch.from_numpy(np.ascontiguousarray(bva_pr)).to(dev)
    sc_b_pr = B_tr_pr[sub].float().std(dim=(0, 2), keepdim=True).clamp_min(1e-3)
    run_variant("3_BeatOD_PR_cAF", X_tr, X_va, B_tr_pr, B_va_pr, Y10_tr, Y10_va, sc_x, sc_b_pr, mode="beat", split_st=True, lam_ortho=0.1, lam_caf=1.0)


if __name__ == "__main__":
    main()
