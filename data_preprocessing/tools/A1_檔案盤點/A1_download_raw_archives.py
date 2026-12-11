"""A1 下載：從司法院資料開放平台下載終結案件原始資料（民國 106–115 年；研究期間 2017–2025）。

來源：司法院資料開放平台 https://opendata.judicial.gov.tw/
資料集：「○年(○月)司法院及所屬各級法院之終結案件資料與欄位說明」。
每個資料集有兩個 7z 檔：案件資料、司法統計系統資料欄位說明。
下載網址格式：https://opendata.judicial.gov.tw/api/FilesetLists/{fileSetId}/file

輸出（下載的檔案原封不動保存）：
  data/raw/cases/<fileSetId>_<民國年>[<月>].7z           案件資料
  data/raw/docs/<fileSetId>_欄位說明_<民國年>[<月>].7z    欄位說明
  data/raw/raw_manifest.csv       每個下載檔一列：期別、檔案 ID、大小、SHA-256、下載網址、時間
  data/raw/download_failures.csv  下載失敗的檔（全部成功時不會有這個檔）

可以重跑：已經下載過的檔案會跳過。只有「案件資料」下載失敗時程式才回傳錯誤；
欄位說明下載失敗只記錄下來（每一期的欄位說明內容都一樣）。
執行方式（在 final_project/ 底下）：uv run python tools/A1_檔案盤點/A1_download_raw_archives.py [--years 106-115]
"""

import argparse
import csv
import hashlib
import json
import re
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = "https://opendata.judicial.gov.tw/api"
ROOT = Path(__file__).resolve().parents[2]  # this file: tools/<step folder>/<script>.py
RAW = ROOT / "data" / "raw"
TITLE_RE = re.compile(r"^(\d{3})年(?:(\d{1,2})月)?司法院及所屬各級法院之終結案件資料與欄位說明$")
UA = {"User-Agent": "Mozilla/5.0 (research data download)"}


def get_json(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def list_datasets():
    out, page = [], 1
    while True:
        d = get_json(f"{API}/Datasets?page={page}")["pagedList"]
        for it in d["items"]:
            m = TITLE_RE.match(it["title"].strip())
            if m:
                it["_year"] = int(m.group(1))
                it["_month"] = int(m.group(2)) if m.group(2) else None
                out.append(it)
        if not d["hasNextPage"]:
            return out
        page += 1


def download(fid, dest):
    url = f"{API}/FilesetLists/{fid}/file"
    req = urllib.request.Request(url, headers=UA)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
                expected = int(r.headers.get("Content-Length") or -1)
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if expected >= 0 and tmp.stat().st_size != expected:
                raise IOError(f"size mismatch {tmp.stat().st_size} != {expected}")
            tmp.replace(dest)
            return
        except Exception as e:  # retry on network errors
            print(f"  retry {attempt + 1} for {fid}: {e}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed to download fileSetId {fid}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    # 115 is included only to catch cases closed <= 2025 but uploaded late;
    # the period filter on 全案終結日期 is applied later, not here.
    ap.add_argument("--years", default="106-115")
    args = ap.parse_args()
    lo, hi = (int(x) for x in args.years.split("-"))

    (RAW / "cases").mkdir(parents=True, exist_ok=True)
    (RAW / "docs").mkdir(parents=True, exist_ok=True)

    datasets = [d for d in list_datasets() if lo <= d["_year"] <= hi]
    datasets.sort(key=lambda d: (d["_year"], d["_month"] or 0))
    print(f"{len(datasets)} datasets for ROC {lo}-{hi}")

    rows, failed = [], []
    for d in datasets:
        period = f"{d['_year']}" + (f"{d['_month']:02d}" if d["_month"] else "")
        for fs in d["filesetLists"]:
            is_doc = "欄位說明" in fs["resourceDescription"]
            fid = fs["fileSetId"]
            ext = fs["resourceFormat"].lower()
            sub = "docs" if is_doc else "cases"
            name = f"{fid}_欄位說明_{period}.{ext}" if is_doc else f"{fid}_{period}.{ext}"
            dest = RAW / sub / name
            if not dest.exists():
                print(f"downloading {sub}/{name}")
                try:
                    download(fid, dest)
                except RuntimeError as e:
                    # Server sometimes returns HTTP 500 for one file; record it and go on.
                    print(f"  FAILED: {e}")
                    failed.append({"fileset_id": fid, "kind": "field_doc" if is_doc else "case_data",
                                   "period": period, "source_url": f"{API}/FilesetLists/{fid}/file"})
                    continue
            rows.append({
                "roc_year": d["_year"],
                "month": d["_month"] or "",
                "period_type": "monthly" if d["_month"] else "yearly",
                "kind": "field_doc" if is_doc else "case_data",
                "dataset_id": d["datasetId"],
                "dataset_title": d["title"].strip(),
                "dataset_published": d.get("publishedDate") or "",
                "dataset_updated": d.get("updateTime") or "",
                "fileset_id": fid,
                "resource_description": fs["resourceDescription"],
                "format": fs["resourceFormat"],
                "local_path": str(dest.relative_to(ROOT)),
                "size_bytes": dest.stat().st_size,
                "sha256": sha256(dest),
                "source_url": f"{API}/FilesetLists/{fid}/file",
                "downloaded_at_utc": datetime.fromtimestamp(dest.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"),
            })

    with open(RAW / "raw_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {RAW / 'raw_manifest.csv'}")

    fail_path = RAW / "download_failures.csv"
    if failed:
        with open(fail_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(failed[0]))
            w.writeheader()
            w.writerows(failed)
        print(f"{len(failed)} file(s) failed, listed in {fail_path}; run again later to retry")
        # Only missing CASE DATA stops the pipeline. A missing 欄位說明 copy is harmless (every
        # period ships the same field guide), so it is recorded but does not fail the run.
        if any(x["kind"] == "case_data" for x in failed):
            raise SystemExit(1)
        return
    fail_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
