# -*- coding: utf-8 -*-
"""
Prepare Second External Cohort: PhysioNet ecg-arrhythmia 1.0.0 (Chapman-Shaoxing + Ningbo, n=45,150).
Generates:
  - D:\\Cby\\AI_public_data\\labels\\chapman_labels.csv
  - D:\\Cby\\AI_public_data\\cache\\chapman_X.npy       (45150, 12, 5000) float16 (raw mV)
  - D:\\Cby\\AI_public_data\\cache\\chapman_X_bp.npy    (45150, 12, 5000) float16 (0.5-45 Hz BP + median centered)
  - D:\\Cby\\AI_public_data\\cache\\chapman_B_med.npy   (45150, 12, 400)  float16 (median beat [-240,+560 ms])
"""
import os
import time
import zipfile

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap
from scipy.signal import butter, find_peaks, sosfiltfilt

ZPATH = r"D:\Cby\AI_public_data\ChapmanNingbo\ecg-arrhythmia-1.0.0.zip"
LABELS = r"D:\Cby\AI_public_data\labels"
CACHE = r"D:\Cby\AI_public_data\cache"

QRS_LEADS = (0, 1, 7)  # I, II, V2
NORM_RHY_SET = {"426783006", "426177001", "427393009"}  # SR, SB, SA
CD_CPSC_SET = {"270492004", "164909002", "733534002", "59118001", "713427006"}
CD_FULL_SET = CD_CPSC_SET | {
    "713426002", "445118002", "445211001", "698252002", "251120003",
    "6374002", "233917008", "195042002", "27885002", "54016002",
}
ST_STRICT_SET = {"429622005", "164931005"}  # STD, STE
ST_BROAD_ST_SET = ST_STRICT_SET | {"428750005", "55930002", "164930006"}  # + NSSTTA, STC, STIAb
ST_BROAD_ALL_SET = ST_BROAD_ST_SET | {"164934002", "59931005"}  # + TAb, TInv
MI_SET = {"164865005", "57054005", "54329005", "164917005"}
HYP_SET = {"164873001", "89792004"}


def parse_valid_records(zf):
    heas = sorted([n for n in zf.namelist() if n.endswith(".hea")])
    records = []
    skipped = []
    for h in heas:
        lines = zf.read(h).decode("utf-8", errors="ignore").splitlines()
        p0 = lines[0].split()
        try:
            nsig, fs, nsamp = int(p0[1]), int(float(p0[2])), int(p0[3])
            if nsig != 12 or fs != 500 or nsamp != 5000 or len(lines) < 1 + nsig:
                raise ValueError("unexpected header dimensions")
            gains, bases = [], []
            for L in lines[1:1 + nsig]:
                ps = L.split()
                if len(ps) < 9:
                    raise ValueError("malformed signal line")
                gains.append(float(ps[2].split("/")[0]))
                bases.append(float(ps[4]))
        except Exception as e:
            skipped.append((h, str(e)))
            continue

        age, sex = "", ""
        dxs = set()
        for L in lines[1 + nsig:]:
            if L.startswith("#Age:"):
                age = L[5:].strip()
            elif L.startswith("#Sex:"):
                sex = L[5:].strip()
            elif L.startswith("#Dx:"):
                dxs = set(x.strip() for x in L[4:].strip().split(",") if x.strip())

        rec_id = os.path.basename(h)[:-4]
        num = int(rec_id[2:])
        subcohort = "Chapman" if num <= 10646 else "Ningbo"
        records.append(dict(
            hea=h, mat=h[:-4] + ".mat", rec_id=rec_id, subcohort=subcohort,
            age=age, sex=sex, dxs=dxs,
            gains=np.array(gains, dtype=np.float32),
            bases=np.array(bases, dtype=np.float32),
        ))
    print(f"Parsed valid={len(records)}, skipped={len(skipped)} ({[s[0] for s in skipped]})", flush=True)
    return records


def main():
    os.makedirs(LABELS, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    zf = zipfile.ZipFile(ZPATH, "r")
    recs = parse_valid_records(zf)
    N = len(recs)

    X_raw = open_memmap(os.path.join(CACHE, "chapman_X.npy"), mode="w+", dtype=np.float16, shape=(N, 12, 5000))
    X_bp = open_memmap(os.path.join(CACHE, "chapman_X_bp.npy"), mode="w+", dtype=np.float16, shape=(N, 12, 5000))
    B_med = open_memmap(os.path.join(CACHE, "chapman_B_med.npy"), mode="w+", dtype=np.float16, shape=(N, 12, 400))

    sos_bp = butter(4, [0.5, 45.0], btype="bandpass", fs=500.0, output="sos")
    sos_qrs = butter(2, [5.0, 20.0], btype="bandpass", fs=500.0, output="sos")
    ker = np.ones(15, dtype=np.float32) / 15.0
    win_pre, win_post = 120, 280

    t0 = time.time()
    chunk = 1500
    fallback = 0
    nan_recs = 0
    flat_recs = 0
    peaks_counts = []
    rows = []

    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        m = e - s
        buf = np.empty((m, 12, 5000), dtype=np.float32)
        for j, r in enumerate(recs[s:e]):
            mb = zf.read(r["mat"])
            arr = np.frombuffer(mb[24:], dtype="<i2").reshape(5000, 12).T.astype(np.float32)
            sig = (arr - r["bases"][:, None]) / r["gains"][:, None]
            has_nan = not np.isfinite(sig).all()
            if has_nan:
                nan_recs += 1
                sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
            flat_cnt = int((sig.std(axis=1) < 1e-6).sum())
            if flat_cnt > 0:
                flat_recs += 1
            buf[j] = sig

            dxs = r["dxs"]
            rows.append(dict(
                rec_id=r["rec_id"],
                subcohort=r["subcohort"],
                age=r["age"],
                sex=r["sex"],
                dx_codes=";".join(sorted(dxs)),
                flat_lead_cnt=flat_cnt,
                pacemaker=int("10370003" in dxs),
                NORM=int(bool(dxs) and dxs.issubset(NORM_RHY_SET)),
                NORM_pure_sr=int(dxs == {"426783006"}),
                AF=int("164889003" in dxs),
                CD=int(bool(dxs & CD_FULL_SET)),
                CD_cpsc=int(bool(dxs & CD_CPSC_SET)),
                ST_strict=int(bool(dxs & ST_STRICT_SET)),
                STD=int("429622005" in dxs),
                STE=int("164931005" in dxs),
                ST_broad_st=int(bool(dxs & ST_BROAD_ST_SET)),
                ST_broad_all=int(bool(dxs & ST_BROAD_ALL_SET)),
                MI=int(bool(dxs & MI_SET)),
                HYP=int(bool(dxs & HYP_SET)),
            ))

        X_raw[s:e] = buf.astype(np.float16)
        xf = sosfiltfilt(sos_bp, buf, axis=2)
        xf = xf - np.median(xf, axis=2, keepdims=True)
        X_bp[s:e] = xf.astype(np.float16)

        qrs = sosfiltfilt(sos_qrs, xf[:, QRS_LEADS, :], axis=2)
        env = np.sqrt((qrs ** 2).mean(axis=1))
        for j in range(m):
            ev = np.convolve(env[j], ker, mode="same")
            thr = max(0.35 * float(np.percentile(ev, 98)), 0.03)
            pks, _ = find_peaks(ev, height=thr, distance=125)
            sig_ref = np.abs(xf[j, 1])
            valid = []
            for p in pks:
                lo, hi = max(0, p - 12), min(5000, p + 13)
                pr = lo + int(np.argmax(sig_ref[lo:hi]))
                if win_pre <= pr <= 5000 - win_post:
                    valid.append(pr)
            peaks_counts.append(len(valid))
            if len(valid) >= 2:
                arr_b = np.stack([xf[j, :, pr - win_pre:pr + win_post] for pr in valid], axis=0)
                B_med[s + j] = np.median(arr_b, axis=0).astype(np.float16)
            elif len(valid) == 1:
                pr = valid[0]
                B_med[s + j] = xf[j, :, pr - win_pre:pr + win_post].astype(np.float16)
            else:
                fallback += 1
                B_med[s + j] = xf[j, :, 1000:1000 + win_pre + win_post].astype(np.float16)

        print(f"  [{e}/{N}] elapsed={time.time()-t0:.1f}s fallback={fallback} flat={flat_recs}", flush=True)

    X_raw.flush()
    X_bp.flush()
    B_med.flush()
    df = pd.DataFrame(rows)
    lbl_path = os.path.join(LABELS, "chapman_labels.csv")
    df.to_csv(lbl_path, index=False)
    print(f"DONE prep: N={N}, nan={nan_recs}, flat_recs={flat_recs}, fallback={fallback}/{N}, "
          f"peaks med={np.median(peaks_counts):.1f} (min={min(peaks_counts)}, max={max(peaks_counts)})", flush=True)
    print("Label sums:", df[["NORM", "NORM_pure_sr", "AF", "CD", "CD_cpsc",
                              "ST_strict", "STD", "STE", "ST_broad_st", "ST_broad_all", "MI", "HYP", "pacemaker"]].sum().to_dict(),
          flush=True)


if __name__ == "__main__":
    main()
