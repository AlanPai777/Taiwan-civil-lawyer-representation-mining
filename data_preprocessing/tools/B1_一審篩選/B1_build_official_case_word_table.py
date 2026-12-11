"""B1 參考資料：把官方的「案號字別」表整理成一份 CSV（只需要執行一次）。

來源（PDF 都存在 data/reference/case_word_tables/）：
  1. 司法院「地方法院民事事件開放查詢字別表」（2023-09-22 製作，共 257 個字別）
     https://cpor.judicial.gov.tw/cqry/download/DV.pdf
     → 主要依據。每個字別都有「案件種類」（例如 民事訴訟、民事二審、民事再審）。
  2. 「臺灣高等法院以下各級法院民刑事案件案號字別及案件種類對照表」101 年版（植根法律網轉載）
     http://www.rootlaw.com.tw/Attach/L-Doc/A060020001015900-1011011-5000-001.pdf
     → 補充。第 1 份沒有列「除」（除權判決）和「民事抗告」這一類，從這份補上。
     這份 PDF 轉成文字後，案件種類名稱的位置不固定，所以只從下面 4 個已經人工確認過邊界的
     行號範圍取字別：民事訴訟 7–63、民事再審 88–205、第三人撤銷訴訟 206–212、民事抗告 624–693。

輸出：data/reference/case_word_tables/official_civil_case_words.csv
  欄位：word（字別）、case_group（官方案件種類）、description（官方說明）、source（出自哪一份）
  同一個字別兩份都有時，以第 1 份為準。

需要系統工具 pdftotext（poppler）。重建資料時不需要執行本程式，直接讀已存好的 CSV。
執行方式（在 final_project/ 底下）：uv run python tools/B1_一審篩選/B1_build_official_case_word_table.py
"""

import csv
import re
import subprocess
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # 本檔位置：tools/<步驟資料夾>/<程式>.py
DIR = ROOT / "data" / "reference" / "case_word_tables"
PDF_2023 = DIR / "司法院_地方法院民事事件開放查詢字別表_2023-09-22.pdf"
PDF_2012 = DIR / "案號字別及案件種類對照表_101年版_植根法律網轉載.pdf"
OUT = DIR / "official_civil_case_words.csv"

# 第 1 份：依編號決定案件種類（編號範圍是從 PDF 逐頁確認的）
GROUPS_2023 = [(1, 40, "民事訴訟"), (41, 48, "國賠－訴訟"), (49, 50, "公職人員選舉"), (51, 96, "民事再審"),
               (97, 101, "第三人撤銷訴訟"), (102, 138, "民事一審調解"), (139, 167, "民事一審簡易"),
               (168, 182, "民事二審"), (183, 194, "民事二審調解"), (195, 205, "民事二審更審"),
               (206, 231, "民事第一審小額"), (232, 244, "民事第二審小額"), (245, 257, "民事第二審更審小額")]
# 案件種類名稱在 PDF 裡會被切成好幾段，夾在字別欄前面；這些片段要跳過
GROUP_FRAGMENTS = {"民事訴訟", "國賠－訴", "訟", "公職人員", "選舉", "民事再審", "第三人撤", "銷訴訟", "民事一審",
                   "調解", "簡易", "民事二審", "更審", "民事第一", "審小額", "民事第二", "審更審", "小額"}
# PDF 文字會先做 NFKC 正規化（全形「－」變成半形「-」），所以片段也要用正規化後的寫法比對
GROUP_FRAGMENTS = {unicodedata.normalize("NFKC", g) for g in GROUP_FRAGMENTS}
SKIP_2023 = re.compile(r"開放查詢字別表|地方法院民事事件|※註|^\s*放。|第\d+頁[,，]共|編號\s+案件種類|以下皆為空白")
# 第 2 份：只取這幾個人工確認過的行號範圍
RANGES_2012 = [(7, 63, "民事訴訟"), (88, 205, "民事再審"), (206, 212, "第三人撤銷訴訟"), (624, 693, "民事抗告")]


def pdf_text(path):
    """PDF 轉文字。PDF 裡有些字是外觀相同的「相容漢字」（例如「更」寫成 U+F901），
    用 NFKC 正規化轉回一般的字，否則會比對不到資料裡的字別。"""
    text = subprocess.run(["pdftotext", "-layout", str(path), "-"], check=True,
                          capture_output=True, text=True).stdout
    return unicodedata.normalize("NFKC", text).split("\n")


def parse_2023():
    def group(n):
        return next(g for a, b, g in GROUPS_2023 if a <= n <= b)

    def complete(d):  # 說明是不是已經寫完（跨行的說明要接起來）
        return bool(d) and d[-1] in "）)件者訴"

    items = []
    for line in pdf_text(PDF_2023):
        if not line.strip() or SKIP_2023.search(line):
            continue
        m = re.match(r"^\s*(\d{1,3})\s+(.*)$", line)
        if m:
            toks = [t for t in m.group(2).split() if t not in GROUP_FRAGMENTS]
            items.append(["row", int(m.group(1)), toks[0], "".join(toks[1:])])
        else:
            s = "".join(t for t in line.split() if t not in GROUP_FRAGMENTS)
            if s:
                items.append(["text", s])
    # 沒有編號的文字行：先補完上一個字別的說明，剩下的是下一個字別說明的開頭
    prev, pending = None, []
    for it in items:
        if it[0] == "text":
            if prev is not None and not complete(prev[3]):
                prev[3] += it[1]
            else:
                pending.append(it[1])
        else:
            it[3] = "".join(pending) + it[3]
            pending, prev = [], it
    rows = [it for it in items if it[0] == "row"]
    assert [r[1] for r in rows] == list(range(1, 258)), "第 1 份應該剛好是編號 1–257"
    bad = [r[2] for r in rows if not re.fullmatch(r"[\u4e00-\u9fff]{1,8}", r[2])]
    assert not bad, f"字別應該只有中文字：{bad}"
    return [{"word": r[2], "case_group": group(r[1]), "description": r[3],
             "source": "司法院開放查詢字別表(2023)"} for r in rows]


def parse_2012():
    out = []
    for i, line in enumerate(pdf_text(PDF_2012), start=1):
        grp = next((g for a, b, g in RANGES_2012 if a <= i <= b), None)
        if grp is None:
            continue
        toks = line.split()
        if not line.startswith(" ") and toks:  # 行首是案件種類名稱，字別在後面
            toks = toks[1:]
        if toks and re.fullmatch(r"[一-鿿]{1,8}", toks[0]):
            out.append({"word": toks[0], "case_group": grp, "description": "".join(toks[1:]),
                        "source": "案號字別對照表101年版"})
    return out


def main():
    rows = parse_2023()
    seen = {r["word"] for r in rows}
    extra = [r for r in parse_2012() if r["word"] not in seen]
    # 同一個字別在第 2 份出現兩次時只留第一次
    uniq = {}
    for r in extra:
        uniq.setdefault(r["word"], r)
    rows += list(uniq.values())
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["word", "case_group", "description", "source"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} 個字別（2023 開放查詢表 257 個 + 101 年對照表補充 {len(uniq)} 個）-> {OUT}")


if __name__ == "__main__":
    main()
