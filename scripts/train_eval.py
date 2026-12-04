# -*- coding: utf-8 -*-
"""
Train a lightweight 1D-ResNet on PTB-XL (train folds 1-8, select on fold 9, test once on fold 10),
then evaluate once on CPSC2018 (external) using the 4 common labels.

Usage:
  python train_eval.py --leads 12 --seed 0
  python train_eval.py --leads 6  --seed 0
  python train_eval.py --leads 3  --seed 0

Pre-specified lead subsets (index in PTB-XL order I II III aVR aVL aVF V1..V6):
  12: all leads
   6: I, II, V1, V2, V4, V5
   3: I, II, V2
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
OUT = r"D:\Cby\AI_public_data\results"

LEAD_IDX = {
    12: list(range(12)),
    6: [0, 1, 6, 7, 9, 10],
    3: [0, 1, 7],
}
TRAIN_COLS = ["NORM", "MI", "STTC", "CD", "HYP", "AF"]   # PTB-XL 6 targets
COMMON = ["NORM", "STTC", "CD", "AF"]                    # shared with CPSC2018 (primary endpoint)
N_BOOT = 2000


# ----------------------------- model -----------------------------
class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))
        else:
            self.sc = nn.Identity()

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + self.sc(x))


class ResNet1D(nn.Module):
    def __init__(self, cin, n_out, widths=(32, 64, 128, 128)):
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
        x = self.body(self.stem(x))
        x = x.mean(-1)
        return self.fc(self.drop(x))


# ----------------------------- data -----------------------------
def load_data(leads, device):
    lab = pd.read_csv(os.path.join(LABELS, "ptbxl_labels.csv"))
    db = pd.read_csv(os.path.join(PTBXL_ROOT, "ptbxl_database.csv"), usecols=["ecg_id", "patient_id"])
    lab = lab.merge(db, on="ecg_id", how="left", validate="one_to_one")
    assert lab["patient_id"].notna().all()
    clab = pd.read_csv(os.path.join(LABELS, "cpsc_labels.csv"))
    clen = pd.read_csv(os.path.join(CACHE, "cpsc_len.csv"))
    assert (clen["rec"].values == clab["rec"].values).all()

    Xp = np.load(os.path.join(CACHE, "ptbxl_X.npy"), mmap_mode="r")
    Xc = np.load(os.path.join(CACHE, "cpsc_X.npy"), mmap_mode="r")
    idx = LEAD_IDX[leads]
    Xp_t = torch.from_numpy(np.ascontiguousarray(Xp[:, idx, :])).to(device)
    Xc_t = torch.from_numpy(np.ascontiguousarray(Xc[:, idx, :])).to(device)

    tr = np.where(lab["strat_fold"].values <= 8)[0]
    va = np.where(lab["strat_fold"].values == 9)[0]
    te = np.where(lab["strat_fold"].values == 10)[0]

    # per-lead scale from training set (no test/external information used)
    sub = tr[:: max(1, len(tr) // 2000)]
    scale = Xp_t[sub].float().std(dim=(0, 2), keepdim=True).clamp_min(1e-3)  # (1, L, 1)
    Y = torch.tensor(lab[TRAIN_COLS].values, dtype=torch.float32, device=device)
    return dict(lab=lab, clab=clab, clen=clen, Xp=Xp_t, Xc=Xc_t, scale=scale, Y=Y,
                tr=tr, va=va, te=te)


def prep(x, scale):
    return x.float() / scale


# ----------------------------- inference -----------------------------
@torch.no_grad()
def predict(model, X, scale, device, bs=512):
    model.eval()
    out = []
    for i in range(0, X.shape[0], bs):
        xb = prep(X[i:i + bs], scale)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(xb)
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out, 0)


def macro_auc(y, p, cols_idx):
    aucs = []
    for j in cols_idx:
        aucs.append(roc_auc_score(y[:, j], p[:, j]))
    return float(np.mean(aucs)), aucs


def patient_bootstrap(y, p, groups, cols_idx, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    grp_idx = {g: np.where(groups == g)[0] for g in ug}
    stats = []
    for _ in range(n_boot):
        samp = rng.choice(ug, size=len(ug), replace=True)
        ii = np.concatenate([grp_idx[g] for g in samp])
        yy, pp = y[ii], p[ii]
        try:
            m = np.mean([roc_auc_score(yy[:, j], pp[:, j]) for j in cols_idx])
            stats.append(m)
        except ValueError:
            continue
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def record_bootstrap(y, p, cols_idx, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    stats = []
    for _ in range(n_boot):
        ii = rng.integers(0, n, n)
        try:
            stats.append(np.mean([roc_auc_score(y[ii, j], p[ii, j]) for j in cols_idx]))
        except ValueError:
            continue
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def youden_thresholds(y, p, cols_idx):
    th = {}
    for j in cols_idx:
        fpr, tpr, t = roc_curve(y[:, j], p[:, j])
        th[j] = float(t[np.argmax(tpr - fpr)])
    return th


def sens_spec(y, p, thr):
    res = {}
    for j, t in thr.items():
        pred = p[:, j] >= t
        tp = np.sum(pred & (y[:, j] == 1))
        fn = np.sum(~pred & (y[:, j] == 1))
        tn = np.sum(~pred & (y[:, j] == 0))
        fp = np.sum(pred & (y[:, j] == 0))
        res[j] = dict(sens=float(tp / max(tp + fn, 1)), spec=float(tn / max(tn + fp, 1)), threshold=t)
    return res


# ----------------------------- training -----------------------------
def train(data, leads, seed, device, epochs=30, patience=7, bs=128, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_leads = len(LEAD_IDX[leads])
    model = ResNet1D(n_leads, len(TRAIN_COLS)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps_per_ep = int(np.ceil(len(data["tr"]) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_ep)
    scaler = torch.cuda.amp.GradScaler()
    common_idx = [TRAIN_COLS.index(c) for c in COMMON]
    y_va = data["Y"][data["va"]].cpu().numpy()

    best, best_state, bad, hist = -1, None, 0, []
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(data["tr"])
        t0, tot = time.time(), 0.0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            xb = prep(data["Xp"][b], data["scale"])
            # light augmentation: per-record amplitude scaling + small Gaussian noise
            xb = xb * torch.empty(len(b), 1, 1, device=device).uniform_(0.8, 1.2)
            xb = xb + 0.01 * torch.randn_like(xb)
            yb = data["Y"][b]
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = F.binary_cross_entropy_with_logits(model(xb).float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(b)
        p_va = predict(model, data["Xp"][data["va"]], data["scale"], device)
        val_auc, _ = macro_auc(y_va, p_va, common_idx)
        hist.append(dict(epoch=ep + 1, train_loss=tot / len(perm), val_macro_auc_common=val_auc))
        print(f"[{leads}L s{seed}] ep{ep+1:02d} loss={tot/len(perm):.4f} val_common_AUC={val_auc:.4f} "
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


# ----------------------------- main -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leads", type=int, choices=[12, 6, 3], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    data = load_data(args.leads, device)
    model, hist, best_val = train(data, args.leads, args.seed, device, epochs=args.epochs)

    common_idx_pt = [TRAIN_COLS.index(c) for c in COMMON]
    # ---- thresholds from PTB-XL fold 9 only
    p_va = predict(model, data["Xp"][data["va"]], data["scale"], device)
    y_va = data["Y"][data["va"]].cpu().numpy()
    thr = youden_thresholds(y_va, p_va, common_idx_pt)

    # ---- PTB-XL internal test (fold 10), evaluated once
    p_te = predict(model, data["Xp"][data["te"]], data["scale"], device)
    y_te = data["Y"][data["te"]].cpu().numpy()
    grp_te = data["lab"]["patient_id"].values[data["te"]]
    m_te, aucs_te = macro_auc(y_te, p_te, common_idx_pt)
    ci_te = patient_bootstrap(y_te, p_te, grp_te, common_idx_pt, seed=args.seed)
    auc_all6 = {c: roc_auc_score(y_te[:, j], p_te[:, j]) for j, c in enumerate(TRAIN_COLS)}

    # ---- CPSC2018 external test (evaluated once)
    p_c6 = predict(model, data["Xc"], data["scale"], device)
    clab = data["clab"]
    y_c = clab[COMMON].values.astype(np.float32)
    p_c = p_c6[:, common_idx_pt]
    m_c, aucs_c = macro_auc(y_c, p_c, range(len(COMMON)))
    ci_c = record_bootstrap(y_c, p_c, range(len(COMMON)), seed=args.seed)
    # sensitivity: records with full 10 s (not zero-padded)
    unpad = data["clen"]["padded"].values == 0
    m_cu, aucs_cu = macro_auc(y_c[unpad], p_c[unpad], range(len(COMMON)))

    # operating points: thresholds from PTB-XL fold 9, applied unchanged to CPSC
    thr_ext = {}
    for k, j in enumerate(common_idx_pt):
        thr_ext[k] = thr[j]
    op = sens_spec(y_c, p_c, thr_ext)
    op = {COMMON[k]: v for k, v in op.items()}

    # ---- efficiency
    n_params = sum(p.numel() for p in model.parameters())
    model.eval()
    x1 = data["Xp"][:1]
    x1 = prep(x1, data["scale"])
    with torch.no_grad():
        for _ in range(20):
            model(x1)
        torch.cuda.synchronize()
        ts = []
        for _ in range(100):
            t0 = time.perf_counter()
            model(x1)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    lat_gpu_ms = float(np.median(ts))
    cpu_model = ResNet1D(len(LEAD_IDX[args.leads]), len(TRAIN_COLS))
    cpu_model.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
    cpu_model.eval()
    x1c = x1.cpu()
    torch.set_num_threads(os.cpu_count() or 4)
    with torch.no_grad():
        for _ in range(5):
            cpu_model(x1c)
        ts = []
        for _ in range(30):
            t0 = time.perf_counter()
            cpu_model(x1c)
            ts.append((time.perf_counter() - t0) * 1000)
    lat_cpu_ms = float(np.median(ts))

    tag = f"{args.leads}L_seed{args.seed}"
    res = dict(
        leads=args.leads, lead_names=LEAD_IDX[args.leads], seed=args.seed,
        best_val_common_macro_auc=best_val, epochs_run=len(hist),
        ptbxl_test_common_macro_auc=m_te, ptbxl_test_common_auc=dict(zip(COMMON, aucs_te)),
        ptbxl_test_common_macro_auc_CI95=ci_te,
        ptbxl_test_all6_auc=auc_all6,
        cpsc_common_macro_auc=m_c, cpsc_common_auc=dict(zip(COMMON, aucs_c)),
        cpsc_common_macro_auc_CI95=ci_c,
        cpsc_unpadded_common_macro_auc=m_cu, cpsc_unpadded_common_auc=dict(zip(COMMON, aucs_cu)),
        cpsc_n=int(len(y_c)), cpsc_n_unpadded=int(unpad.sum()),
        cpsc_operating_point_fold9_thresholds=op,
        params=n_params, latency_gpu_ms_b1=lat_gpu_ms, latency_cpu_ms_b1=lat_cpu_ms,
        history=hist,
    )
    with open(os.path.join(OUT, f"{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    np.savez_compressed(os.path.join(OUT, f"{tag}_preds.npz"),
                        ptbxl_te_prob=p_te, ptbxl_te_y=y_te, ptbxl_te_group=grp_te,
                        cpsc_prob=p_c, cpsc_y=y_c, cpsc_padded=data["clen"]["padded"].values)
    torch.save(model.state_dict(), os.path.join(OUT, f"{tag}.pt"))
    print("DONE", tag, json.dumps({k: res[k] for k in ["ptbxl_test_common_macro_auc",
                                                        "cpsc_common_macro_auc", "params"]}), flush=True)


if __name__ == "__main__":
    main()
