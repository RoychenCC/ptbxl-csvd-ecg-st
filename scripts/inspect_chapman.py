# -*- coding: utf-8 -*-
"""Inspect PhysioNet ecg-arrhythmia 1.0.0 (n=45,152) headers, SHA256, SNOMED counts, and spectral baseline."""
import hashlib
import os
import tempfile
import zipfile
from collections import Counter

import numpy as np
import pandas as pd
import wfdb

ZPATH = r"D:\Cby\AI_public_data\ChapmanNingbo\ecg-arrhythmia-1.0.0.zip"
DICT_CSV = r"D:\Cby\AI_public_data\ChapmanNingbo\ConditionNames_SNOMED-CT.csv"
SHA_TXT = r"D:\Cby\AI_public_data\ChapmanNingbo\SHA256SUMS.txt"


def main():
    dict_df = pd.read_csv(DICT_CSV)
    sn_map = {}
    for _, row in dict_df.iterrows():
        c = str(row["Snomed_CT"])
        sn_map.setdefault(c, []).append(str(row["Acronym Name"]))
    sn_map = {k: "/".join(v) for k, v in sn_map.items()}

    with open(SHA_TXT, encoding="utf-8") as f:
        sha_ref = {p.split()[1]: p.split()[0] for p in f if len(p.split()) == 2}

    zf = zipfile.ZipFile(ZPATH, "r")
    heas = sorted([n for n in zf.namelist() if n.endswith(".hea")])
    print("Total .hea:", len(heas), flush=True)

    prefix = heas[0].split("WFDBRecords")[0]
    rng = np.random.default_rng(0)
    for nm in rng.choice(heas, 100, replace=False):
        for ext in (nm, nm[:-4] + ".mat"):
            rel = ext[len(prefix):]
            assert hashlib.sha256(zf.read(ext)).hexdigest() == sha_ref[rel], f"SHA mismatch {rel}"
    print("200-file SHA256 spot check: PASS", flush=True)

    fs_cnt, nsig_cnt, nsamp_cnt = Counter(), Counter(), Counter()
    lead_ord_cnt, fmt_cnt, gain_cnt = Counter(), Counter(), Counter()
    dx_cnt = Counter()
    dx_sets = []
    empty_dx = 0
    bad_mat_size = 0
    bad_headers = []
    valid_heas = []
    for h in heas:
        lines = zf.read(h).decode("utf-8", errors="ignore").splitlines()
        p0 = lines[0].split()
        try:
            nsig, fs, nsamp = int(p0[1]), int(float(p0[2])), int(p0[3])
            if len(lines) < 1 + nsig:
                raise ValueError("too few lines")
            leads, fmts, gains = [], [], []
            for L in lines[1:1 + nsig]:
                ps = L.split()
                if len(ps) < 9:
                    raise ValueError(f"short signal line: {L}")
                fmts.append(ps[1])
                gains.append(ps[2])
                leads.append(ps[-1])
        except Exception as e:
            bad_headers.append((h, str(e), lines[:3]))
            continue
        valid_heas.append(h)
        nsig_cnt[nsig] += 1
        fs_cnt[fs] += 1
        nsamp_cnt[nsamp] += 1
        for x in fmts:
            fmt_cnt[x] += 1
        for x in gains:
            gain_cnt[x] += 1
        lead_ord_cnt[tuple(leads)] += 1
        dxs = set()
        for L in lines[1 + nsig:]:
            if L.startswith("#Dx:"):
                raw = L[4:].strip()
                if raw:
                    dxs = set(x.strip() for x in raw.split(",") if x.strip())
        if not dxs:
            empty_dx += 1
        dx_sets.append(dxs)
        for d in dxs:
            dx_cnt[d] += 1
        zi = zf.getinfo(h[:-4] + ".mat")
        if zi.file_size != 24 + nsamp * nsig * 2:
            bad_mat_size += 1

    print(f"bad_headers: {len(bad_headers)} -> {bad_headers[:5]}")
    heas = valid_heas
    print("nsig:", dict(nsig_cnt), "fs:", dict(fs_cnt), "nsamp:", dict(nsamp_cnt))
    print("fmt:", dict(fmt_cnt), "gain:", dict(gain_cnt), "bad_mat_size:", bad_mat_size)
    print("lead_orders:", len(lead_ord_cnt), list(lead_ord_cnt.items())[:3])
    print("empty_dx:", empty_dx, "avg_labels:", round(float(np.mean([len(x) for x in dx_sets])), 3))
    print("\nAll SNOMED codes present:")
    for code, cnt in dx_cnt.most_common():
        print(f"  {code:12s} ({sn_map.get(code, '?'):22s}): {cnt:6d}")

    # Co-occurrence checks with AFIB (164889003) and SR (426783006)
    afib = np.array(["164889003" in s for s in dx_sets])
    stdd = np.array(["429622005" in s for s in dx_sets])
    sttu = np.array(["164931005" in s for s in dx_sets])
    sttc = np.array(["428750005" in s for s in dx_sets])
    twc = np.array(["164934002" in s for s in dx_sets])
    two = np.array(["59931005" in s for s in dx_sets])
    sr = np.array(["426783006" in s for s in dx_sets])
    rbbb = np.array(["59118001" in s for s in dx_sets])
    lbbb = np.array(["164909002" in s for s in dx_sets])
    avb1 = np.array(["270492004" in s for s in dx_sets])

    st_strict = stdd | sttu
    st_stt = stdd | sttu | sttc | twc | two | np.array(["164930006" in s for s in dx_sets])
    print("\nKey clinical counts & co-occurrences:")
    print(f"  AFIB total={afib.sum()} | AFIB & STDD={ (afib & stdd).sum() } ({100*(afib & stdd).mean()/afib.mean():.1f}%)")
    print(f"  AFIB & strict(STDD|STTU)={ (afib & st_strict).sum() } ({100*(afib & st_strict).sum()/afib.sum():.1f}%)")
    print(f"  AFIB & broad_STTC(STDD|STTU|STTC|TWC|TWO|STE)={ (afib & st_stt).sum() } ({100*(afib & st_stt).sum()/afib.sum():.1f}%)")
    print(f"  Pure SR (len==1 & SR)={(sr & np.array([len(s)==1 for s in dx_sets])).sum()}")
    print(f"  SR total={sr.sum()} | SR & ~any_morph_ST={ (sr & ~st_stt & ~rbbb & ~lbbb & ~avb1).sum() }")
    print(f"  STDD={stdd.sum()} STTU={sttu.sum()} STTC={sttc.sum()} TWC={twc.sum()} TWO={two.sum()} strict={st_strict.sum()} broad={st_stt.sum()}")
    print(f"  CD(1AVB|LBBB|RBBB)={(avb1 | lbbb | rbbb).sum()} | LBBB={lbbb.sum()} RBBB={rbbb.sum()} 1AVB={avb1.sum()}")

    # Verify fast reader vs wfdb.rdrecord + check spectral <0.67Hz energy and NaN/zero
    with tempfile.TemporaryDirectory() as td:
        diffs = []
        for nm in rng.choice(heas, 20, replace=False):
            bname = os.path.basename(nm)[:-4]
            hb = zf.read(nm)
            mb = zf.read(nm[:-4] + ".mat")
            with open(os.path.join(td, bname + ".hea"), "wb") as f:
                f.write(hb)
            with open(os.path.join(td, bname + ".mat"), "wb") as f:
                f.write(mb)
            rec = wfdb.rdrecord(os.path.join(td, bname))
            lines = hb.decode().splitlines()
            gains, base = [], []
            for L in lines[1:13]:
                ps = L.split()
                gains.append(float(ps[2].split("/")[0]))
                base.append(float(ps[4]))
            arr = np.frombuffer(mb[24:], dtype="<i2").reshape(-1, 12).astype(np.float64)
            sig_fast = (arr - np.array(base)) / np.array(gains)
            diffs.append(np.max(np.abs(sig_fast - rec.p_signal)))
        print("Max diff fast .mat vs wfdb.rdrecord (20 recs):", max(diffs))

    # Spectral <0.67 Hz energy ratio on 1000 random records
    lf_ratios = []
    freqs = np.fft.rfftfreq(5000, d=1.0 / 500.0)
    lf_mask = (freqs > 0) & (freqs < 0.67)
    for nm in rng.choice(heas, 1000, replace=False):
        mb = zf.read(nm[:-4] + ".mat")
        arr = np.frombuffer(mb[24:], dtype="<i2").reshape(-1, 12).T.astype(np.float64) / 1000.0
        arr = arr - arr.mean(axis=1, keepdims=True)
        pwr = np.abs(np.fft.rfft(arr, axis=1)) ** 2
        lf_ratios.append(float(pwr[:, lf_mask].sum() / max(pwr.sum(), 1e-12)))
    print(f"Spectral <0.67Hz energy fraction (1000 recs): median={np.median(lf_ratios):.4f}, p90={np.percentile(lf_ratios, 90):.4f}")


if __name__ == "__main__":
    main()
