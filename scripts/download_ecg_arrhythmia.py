# -*- coding: utf-8 -*-
"""Resumable 16-thread HTTP-Range downloader for PhysioNet ecg-arrhythmia-1.0.0.zip."""
import concurrent.futures
import os
import sys
import time
import urllib.request
import zipfile

URL = "https://physionet-open.s3.amazonaws.com/ecg-arrhythmia/ecg-arrhythmia-1.0.0.zip"
OUT_ZIP = r"D:\Cby\AI_public_data\ChapmanNingbo\ecg-arrhythmia-1.0.0.zip"
PROXY = "http://127.0.0.1:10809"
CHUNK = 4 * 1024 * 1024  # 4 MB
WORKERS = 16


def get_opener():
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": PROXY, "https": PROXY})
    )


def fetch_chunk(args):
    idx, start, end, chunk_path = args
    expected = end - start + 1
    if os.path.exists(chunk_path) and os.path.getsize(chunk_path) == expected:
        return expected, True
    op = get_opener()
    for attempt in range(6):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
            with op.open(req, timeout=30) as r:
                data = r.read()
            if len(data) == expected:
                tmp = chunk_path + ".tmp"
                with open(tmp, "wb") as f:
                    f.write(data)
                os.replace(tmp, chunk_path)
                return expected, False
        except Exception as e:
            if attempt == 5:
                raise RuntimeError(f"Chunk {idx} failed: {e}") from e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Chunk {idx} incomplete")


def main():
    os.makedirs(os.path.dirname(OUT_ZIP), exist_ok=True)
    part_dir = OUT_ZIP + "_parts"
    os.makedirs(part_dir, exist_ok=True)

    op = get_opener()
    req = urllib.request.Request(URL, method="HEAD")
    with op.open(req, timeout=20) as r:
        total_size = int(r.headers["Content-Length"])
    print(f"Remote size: {total_size:,} bytes ({total_size/1024**3:.3f} GiB)", flush=True)

    if os.path.exists(OUT_ZIP) and os.path.getsize(OUT_ZIP) == total_size:
        print("ZIP already complete, skipping download.", flush=True)
    else:
        tasks = []
        idx = 0
        for start in range(0, total_size, CHUNK):
            end = min(start + CHUNK - 1, total_size - 1)
            cp = os.path.join(part_dir, f"part_{idx:04d}.bin")
            tasks.append((idx, start, end, cp))
            idx += 1

        t0 = time.time()
        done_bytes = 0
        new_bytes = 0
        with concurrent.futures.ThreadPoolExecutor(WORKERS) as ex:
            futs = [ex.submit(fetch_chunk, t) for t in tasks]
            for k, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                sz, cached = fut.result()
                done_bytes += sz
                if not cached:
                    new_bytes += sz
                if k % 25 == 0 or k == len(tasks):
                    el = max(time.time() - t0, 1e-3)
                    spd = new_bytes / el / 1048576
                    rem = (total_size - done_bytes) / max(spd * 1048576, 1)
                    print(f"[{k}/{len(tasks)}] {done_bytes/1048576:.1f}/{total_size/1048576:.1f} MB "
                          f"({100*done_bytes/total_size:.1f}%) speed={spd:.2f} MB/s ETA={rem:.0f}s", flush=True)

        print("Assembling ZIP...", flush=True)
        tmp_zip = OUT_ZIP + ".assembling"
        with open(tmp_zip, "wb") as out:
            for _, _, _, cp in tasks:
                with open(cp, "rb") as f:
                    out.write(f.read())
        os.replace(tmp_zip, OUT_ZIP)
        assert os.path.getsize(OUT_ZIP) == total_size

        print("Cleaning chunk parts...", flush=True)
        for _, _, _, cp in tasks:
            os.remove(cp)
        os.rmdir(part_dir)

    print("Verifying ZIP archive integrity (listing count)...", flush=True)
    with zipfile.ZipFile(OUT_ZIP, "r") as zf:
        names = zf.namelist()
        heas = [n for n in names if n.endswith(".hea")]
        mats = [n for n in names if n.endswith(".mat")]
        print(f"ZIP OK: total entries={len(names)}, .hea={len(heas)}, .mat={len(mats)}", flush=True)


if __name__ == "__main__":
    main()
