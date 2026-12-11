"""A1 盤點：列出每個原始 7z 壓縮檔裡的每一個檔案（不用解壓縮）。

讀取：data/raw/raw_manifest.csv、data/raw/cases/*.7z
輸出：
  data/interim/a1_archive_members.csv   壓縮檔裡的每一個檔案一列
  data/interim/a1_summary_by_period.csv 每一期：檔案數、法院數、民事訴訟檔數
  deliverables/inventory/A1_raw_archive_list.csv、A1_files_per_period.csv、A1_files_inside_archives.csv
    （上面兩個檔和 raw_manifest.csv 的副本，給組員看；excel/inventory/ 有 Excel 版）

執行方式（在 final_project/ 底下）：uv run --with py7zr python tools/A1_檔案盤點/A1_list_files_in_archives.py
"""

import csv
import re
from collections import defaultdict
from pathlib import Path

import py7zr

ROOT = Path(__file__).resolve().parents[2]  # this file: tools/<step folder>/<script>.py
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "interim"
# e.g. upload11509/upload11509/臺灣高雄地方法院/11509.KSDV.民事訴訟.txt
NAME_RE = re.compile(r"^(?P<upload>\d{3,5})\.(?P<code>[A-Z]+)\.(?P<kind>[^.]+)\.txt$")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = [r for r in csv.DictReader(open(RAW / "raw_manifest.csv", encoding="utf-8"))
                if r["kind"] == "case_data"]
    members = []
    for r in manifest:
        period = r["roc_year"] + (f"{int(r['month']):02d}" if r["month"] else "")
        with py7zr.SevenZipFile(ROOT / r["local_path"], "r") as z:
            for info in z.list():
                if info.is_directory:
                    continue
                p = info.filename.replace("\\", "/")
                base = p.rsplit("/", 1)[-1]
                parts = p.split("/")
                m = NAME_RE.match(base)
                members.append({
                    "archive": r["local_path"],
                    "period": period,
                    "period_type": r["period_type"],
                    "member_path": p,
                    "court_folder": parts[-2] if len(parts) >= 2 else "",
                    "upload_tag": m["upload"] if m else "",
                    "court_code": m["code"] if m else "",
                    "file_kind": m["kind"] if m else "",
                    "name_parsed": bool(m),
                    "size_bytes": info.uncompressed,
                })

    with open(OUT / "a1_archive_members.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(members[0]))
        w.writeheader()
        w.writerows(members)

    by = defaultdict(lambda: {"files": 0, "courts": set(), "civil_files": 0, "civil_bytes": 0,
                              "unparsed_names": 0, "upload_tags": set()})
    for m in members:
        s = by[m["period"]]
        s["files"] += 1
        s["courts"].add(m["court_code"])
        s["upload_tags"].add(m["upload_tag"])
        s["unparsed_names"] += not m["name_parsed"]
        if m["file_kind"] == "民事訴訟":
            s["civil_files"] += 1
            s["civil_bytes"] += m["size_bytes"]
    with open(OUT / "a1_summary_by_period.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["period", "files", "court_codes", "civil_litigation_files",
                    "civil_litigation_bytes", "unparsed_names", "upload_tags"])
        for p in sorted(by):
            s = by[p]
            w.writerow([p, s["files"], len(s["courts"]), s["civil_files"], s["civil_bytes"],
                        s["unparsed_names"], " ".join(sorted(t for t in s["upload_tags"] if t))])
    print(f"{len(members)} archive members from {len(manifest)} archives")

    # Deliverable copies (原始檔清單): the download manifest, the per-period summary, and the full
    # list of files inside the archives, in deliverables/inventory/ (+ UTF-8-SIG copies in excel/).
    for src, dst in [(RAW / "raw_manifest.csv", "A1_raw_archive_list.csv"),
                     (OUT / "a1_summary_by_period.csv", "A1_files_per_period.csv"),
                     (OUT / "a1_archive_members.csv", "A1_files_inside_archives.csv")]:
        rows = list(csv.reader(open(src, encoding="utf-8")))
        for base, enc in ((ROOT / "deliverables" / "inventory", "utf-8"),
                          (ROOT / "deliverables" / "excel" / "inventory", "utf-8-sig")):
            base.mkdir(parents=True, exist_ok=True)
            with open(base / dst, "w", newline="", encoding=enc) as f:
                csv.writer(f).writerows(rows)
    print("inventory copied to deliverables/inventory/")


if __name__ == "__main__":
    main()
