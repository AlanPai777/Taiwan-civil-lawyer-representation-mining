"""把報告草稿組成一份 Word 檔（之後也用同一份原稿轉 LaTeX）。

做法：依序合併 ../report/draft/ 的 00_abstract 到 09_appendix，再用 pandoc 3.7 轉成 Word。
  - Word 樣板：由 pandoc 預設樣板修改，表格為三線表（上下粗線、標題列下細線、沒有直線），
    中文標楷體、英文與數字 Times New Roman、內文 12 級、行距 1.5 倍。
  - 公式編號：pandoc_tag.lua 把 \\tag{x} 改成公式後的「(x)」。
  - 標題取自 00_abstract.md 的第一行。

輸入：../report/draft/00_abstract.md、01–09 各章、../report/figures/*.png
輸出：../report/report_v3.docx、../report/reference_v3.docx（樣板，組員改樣式時用）
執行：python3 95_build_report.py
"""
import re, shutil, subprocess, tempfile, zipfile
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

# ---------- 2. 合併原稿 ----------
parts = []
for f in ORDER:
    t = (D / f"{f}.md").read_text(encoding="utf-8")
    t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    if f == "00_abstract":
        title = re.search(r"^# (.+)$", t, re.M).group(1); t = re.sub(r"^# .+\n", "", t, count=1, flags=re.M)
        t = t.replace("## 摘要", "# 摘要 {.unnumbered}")
    parts.append(t.strip())
md = tmp / "report.md"
md.write_text(f"---\ntitle: \"{title}\"\nauthor: \"Group 6\"\nlang: zh-TW\n---\n\n" + "\n\n".join(parts) + "\n", encoding="utf-8")
shutil.copy(md, OUT / "report_v3_combined.md")

# ---------- 3. pandoc ----------
subprocess.run(["pandoc", "--quiet", str(md), "-o", str(DOCX), "--reference-doc", str(REF), "--lua-filter", str(LUA),
                "--resource-path", str(D), "-f", "markdown+tex_math_dollars+pipe_tables"], check=True)
print("輸出：", DOCX)

# ---------- 4. 檢查 ----------
x = zipfile.ZipFile(DOCX).read("word/document.xml").decode("utf-8")
plain = "\n".join(re.sub(r"<[^>]+>", "", p_) for p_ in re.findall(r"<w:p[ >].*?</w:p>", x, re.S))
ck = Checks()
ck.ok("標題在文件中", title in plain)
ck.ok("每一章都在文件中", all(h in plain for h in ["第一章 緒論", "第二章 相關文獻探討", "第三章 問題定義", "第四章 資料", "第五章 研究方法", "第六章 實驗結果與討論", "第七章 結論", "參考文獻", "附錄"]))
ck.ok("公式編號 (3.1)–(3.5)、(5.1)–(5.6) 都保留", all(f"({c})" in plain for c in ["3.1", "3.2", "3.3", "3.4", "3.5", "5.1", "5.2", "5.3", "5.4", "5.5", "5.6"]))
ck.ok("兩張圖都嵌入", sum(n_.startswith("word/media/") for n_ in zipfile.ZipFile(DOCX).namelist()) >= 2)
ck.ok("沒有分號", ";" not in plain.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">") and "；" not in plain)
ck.ok("沒有殘留的【待補】", "【待" not in plain)
ck.report()
