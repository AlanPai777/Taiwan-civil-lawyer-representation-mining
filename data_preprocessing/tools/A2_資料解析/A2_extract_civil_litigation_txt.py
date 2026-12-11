"""A2 解壓縮：只解出地方法院（代碼結尾 DV）和簡易庭（代碼結尾 EV）的「民事訴訟」檔。

高等法院（HV）、最高法院（TPSV）、智慧財產及商業法院（IPCV）和其他案件類型，
都不屬於「地院民事訴訟事件檔」，不解壓縮。

讀取：data/raw/raw_manifest.csv、data/raw/cases/*.7z
輸出：data/interim/civil_txt/<期別>/<壓縮檔內原本的路徑>（每次執行會先清空再重建）

執行方式（在 final_project/ 底下）：uv run --with py7zr python tools/A2_資料解析/A2_extract_civil_litigation_txt.py
"""

import csv
import re
import shutil
from pathlib import Path

import py7zr

ROOT = Path(__file__).resolve().parents[2]  # this file: tools/<step folder>/<script>.py
RAW = ROOT / "data" / "raw"
DEST = ROOT / "data" / "interim" / "civil_txt"
TARGET_RE = re.compile(r"\.[A-Z]{2}(DV|EV)\.民事訴訟\.txt$")


def main():
    if DEST.exists():
        shutil.rmtree(DEST)
    manifest = [r for r in csv.DictReader(open(RAW / "raw_manifest.csv", encoding="utf-8"))
                if r["kind"] == "case_data"]
    total = 0
    for r in manifest:
        period = r["roc_year"] + (f"{int(r['month']):02d}" if r["month"] else "")
        with py7zr.SevenZipFile(ROOT / r["local_path"], "r") as z:
            names = [n for n in z.getnames() if TARGET_RE.search(n.replace("\\", "/"))]
        with py7zr.SevenZipFile(ROOT / r["local_path"], "r") as z:
            z.extract(path=DEST / period, targets=names)
        total += len(names)
        print(f"{period}: {len(names)} files")
    print(f"extracted {total} files into {DEST}")


if __name__ == "__main__":
    main()
