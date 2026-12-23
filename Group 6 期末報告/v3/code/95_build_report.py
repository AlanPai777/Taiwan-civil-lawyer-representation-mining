"""把報告草稿組成一份 Word 檔（之後也用同一份原稿轉 LaTeX）。

做法：依序合併 ../report/draft/ 的 00_abstract 到 09_appendix，再用 pandoc 3.7 轉成 Word。
  - Word 樣板：由 pandoc 預設樣板修改，表格為三線表（上下粗線、標題列下細線、沒有直線），
    中文標楷體、英文與數字 Times New Roman、內文 12 級、行距 1.5 倍。
  - 公式編號：pandoc_tag.lua 把 \\tag{x} 改成公式後的「(x)」。
  - 表格欄寬：依每一欄的文字長度自動分配（fit_tables），只改轉檔用的暫存稿，不改草稿。
  - 標題取自 00_abstract.md 的第一行。

輸入：../report/draft/00_abstract.md、01–09 各章、../report/figures/*.png
輸出：../report/report_v3.docx、../report/reference_v3.docx（樣板，組員改樣式時用）
執行：python3 95_build_report.py
"""
import re, shutil, subprocess, tempfile, unicodedata, zipfile
from pathlib import Path
from common import ROOT, Checks

D = ROOT / "report/draft"; OUT = ROOT / "report"
ORDER = ["00_abstract", "01_introduction", "02_related_work", "03_problem", "04_data", "05_method", "06_results", "07_conclusion", "08_references", "09_appendix"]
REF = OUT / "reference_v3.docx"; DOCX = OUT / "report_v3.docx"; LUA = ROOT / "code/pandoc_tag.lua"

# ---------- 1. Word 樣板 ----------
tmp = Path(tempfile.mkdtemp())
base = tmp / "default.docx"
subprocess.run(["pandoc", "-o", str(base), "--print-default-data-file", "reference.docx"], check=True)
z = zipfile.ZipFile(base); files = {n: z.read(n) for n in z.namelist()}
st = files["word/styles.xml"].decode("utf-8")
FONT = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="標楷體" w:cs="Times New Roman" />'
# 全文預設：字型、12 級、行距 1.5 倍
st = re.sub(r"(<w:docDefaults>.*?<w:rPrDefault>\s*<w:rPr>)", r"\1" + FONT + '<w:sz w:val="24" /><w:szCs w:val="24" />', st, count=1, flags=re.S)
st = re.sub(r"(<w:pPrDefault>\s*<w:pPr>)", r'\1<w:spacing w:line="360" w:lineRule="auto" />', st, count=1)
# 標題：黑色、標楷體，拿掉預設的藍色與主題字型
st = re.sub(r"<w:color [^>]*/>", "", st)
st = re.sub(r"<w:rFonts [^>]*w:asciiTheme[^>]*/>", FONT, st)
# 三線表：表格上下 1.5 pt，標題列下 0.75 pt，表內 10 級字
st = st.replace('<w:tblPr>\n      <w:tblInd w:w="0" w:type="dxa" />',
                '<w:tblPr>\n      <w:tblBorders><w:top w:val="single" w:sz="12" w:space="0" w:color="000000" /><w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000" /></w:tblBorders>\n      <w:tblInd w:w="0" w:type="dxa" />', 1)
st = st.replace('<w:bottom w:val="single"/>', '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000" />', 1)
st = st.replace('<w:basedOn w:val="TableNormal" />', '<w:basedOn w:val="TableNormal" />\n    <w:rPr><w:sz w:val="20" /><w:szCs w:val="20" /></w:rPr>', 1)
# 表格內單行間距（pandoc 表格儲存格用 Compact 樣式）
st = re.sub(r'(w:styleId="Compact">.*?<w:pPr>\s*)<w:spacing [^>]*/>', r'\1<w:spacing w:before="20" w:after="20" w:line="240" w:lineRule="auto" />', st, count=1, flags=re.S)
# 公式段落：置中
st = st.replace("</w:styles>", '<w:style w:type="paragraph" w:customStyle="1" w:styleId="Equation"><w:name w:val="Equation" /><w:basedOn w:val="Normal" />'
                '<w:pPr><w:jc w:val="center" /><w:spacing w:before="120" w:after="120" /></w:pPr></w:style></w:styles>')
files["word/styles.xml"] = st.encode("utf-8")
with zipfile.ZipFile(REF, "w", zipfile.ZIP_DEFLATED) as w:
    for n_, b in files.items(): w.writestr(n_, b)

# ---------- 2. 表格欄寬 ----------
LINE, PAD = 86, 2.4      # 一行約可放 86 個半形字（內文寬 6 吋、表內 10 級字），每欄左右留白約 2.4 個半形字


def width(t):
    """顯示寬度：中文和全形算 2，英文和數字算 1。粗體符號和數學式的指令不計。"""
    t = re.sub(r"\\[A-Za-z]+|[$*{}_^`\\]", "", t).strip()
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in t)


def col_widths(rows):
    """短的欄位（通常是數字）給足寬度、不換行，剩下的寬度由長的欄位依長度的平方根分配。
    整張表放不下時，較長的標題可以折成兩行，把寬度讓給內容。"""
    nat = [max(width(r[j]) for r in rows) for j in range(len(rows[0]))]
    if sum(nat) + PAD * len(nat) > LINE:
        nat = [max([width(r[j]) for r in rows[1:]] + [min(width(rows[0][j]), max(6, width(rows[0][j]) / 2 + 1))]) for j in range(len(nat))]
    free = LINE - PAD * len(nat); out = {}; left = set(range(len(nat)))
    while left:
        small = [j for j in left if nat[j] <= free / len(left)]
        if not small: break
        for j in small: out[j] = nat[j]; free -= nat[j]; left.remove(j)
    tot = sum(nat[j] ** .5 for j in left)
    for j in left: out[j] = free * nat[j] ** .5 / tot
    return [max(3, round((out[j] + PAD) * 5)) for j in range(len(nat))]   # 乘 5 只是讓比例更精確


def fit_tables(md):
    """pandoc 用分隔線「-」的數量比例決定欄寬，所以依內容改寫分隔線。"""
    def fix(m):
        L = m.group(0).rstrip("\n").split("\n"); cells = [[c.strip() for c in re.split(r"(?<!\\)\|", x.strip().strip("|"))] for x in L]
        if len(L) < 2 or not all(re.fullmatch(r":?-+:?", c) for c in cells[1]): return m.group(0)
        n_ = len(cells[1]); body = [(r_ + [""] * n_)[:n_] for i, r_ in enumerate(cells) if i != 1]
        L[1] = "|" + "|".join((":" if c[0] == ":" else "") + "-" * w_ + (":" if c[-1] == ":" else "") for c, w_ in zip(cells[1], col_widths(body))) + "|"
        return "\n".join(L) + "\n"
    return re.sub(r"(?:^\|.*\n)+", fix, md, flags=re.M)


# ---------- 3. 合併原稿 ----------
parts = []
for f in ORDER:
    t = (D / f"{f}.md").read_text(encoding="utf-8")
    t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    if f == "00_abstract":
        title = re.search(r"^# (.+)$", t, re.M).group(1); t = re.sub(r"^# .+\n", "", t, count=1, flags=re.M)
        t = t.replace("## 摘要", "# 摘要 {.unnumbered}")
    parts.append(t.strip())
md = tmp / "report.md"
md.write_text(f"---\ntitle: \"{title}\"\nauthor: \"Group 6\"\nlang: zh-TW\n---\n\n" + fit_tables("\n\n".join(parts) + "\n"), encoding="utf-8")
shutil.copy(md, OUT / "report_v3_combined.md")

# ---------- 4. pandoc ----------
subprocess.run(["pandoc", "--quiet", str(md), "-o", str(DOCX), "--reference-doc", str(REF), "--lua-filter", str(LUA),
                "--resource-path", str(D), "-f", "markdown+tex_math_dollars+pipe_tables"], check=True)

# 表格不拆開：同一列不跨頁，表名和表格留在同一頁
zin = zipfile.ZipFile(DOCX); parts_ = {i.filename: zin.read(i.filename) for i in zin.infolist()}; zin.close()
doc = parts_["word/document.xml"].decode("utf-8")
doc = re.sub(r"<w:tr>(\s*)<w:trPr>", r"<w:tr>\1<w:trPr><w:cantSplit />", doc); doc = re.sub(r"<w:tr>(?!\s*<w:trPr>)", "<w:tr><w:trPr><w:cantSplit /></w:trPr>", doc)


def keep(m):
    t = re.sub(r"<[^>]+>", "", m.group(0)).strip()
    if not re.match(r"表 [\dA-G]+\.\d+：", t): return m.group(0)
    return re.sub(r"(<w:pStyle [^>]*/>)", r"\1<w:keepNext />", m.group(0), count=1)


doc = re.sub(r"<w:p>.*?</w:p>", keep, doc, flags=re.S); parts_["word/document.xml"] = doc.encode("utf-8")
with zipfile.ZipFile(DOCX, "w", zipfile.ZIP_DEFLATED) as w:
    for n_, b in parts_.items(): w.writestr(n_, b)
print("輸出：", DOCX)

# ---------- 5. 檢查 ----------
x = zipfile.ZipFile(DOCX).read("word/document.xml").decode("utf-8")
plain = "\n".join(re.sub(r"<[^>]+>", "", p_) for p_ in re.findall(r"<w:p[ >].*?</w:p>", x, re.S))
ck = Checks()
ck.ok("標題在文件中", title in plain)
ck.ok("每一章都在文件中", all(h in plain for h in ["第一章 緒論", "第二章 相關文獻探討", "第三章 問題定義", "第四章 資料", "第五章 研究方法", "第六章 實驗結果與討論", "第七章 結論", "參考文獻", "附錄"]))
ck.ok("公式編號 (3.1)–(3.5)、(5.1)–(5.7) 都保留", all(f"({c})" in plain for c in ["3.1", "3.2", "3.3", "3.4", "3.5", "5.1", "5.2", "5.3", "5.4", "5.5", "5.6", "5.7"]))
NF = sum(len(re.findall(r"^!\[", p_, re.M)) for p_ in parts)
ck.ok(f"{NF} 張圖都嵌入", sum(n_.startswith("word/media/") for n_ in zipfile.ZipFile(DOCX).namelist()) == NF)
NT = sum(len(re.findall(r"^\|[ :|-]+\|$", p_, re.M)) for p_ in parts)
ck.ok(f"{NT} 張表格都轉成 Word 表格", x.count("<w:tbl>") == NT)
ck.ok("每張表的表名都和表格留在同一頁", x.count("<w:keepNext />") == len(re.findall(r"^\*\*表 [\dA-G]+\.\d+：", "\n".join(parts), re.M)))
ck.ok("沒有分號", ";" not in plain.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">") and "；" not in plain)
ck.ok("沒有殘留的【待補】", "【待" not in plain)
ck.report()
