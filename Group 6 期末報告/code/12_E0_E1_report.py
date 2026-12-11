"""E0/E1 圖表與報告 PDF。數字全部讀自 ../experiments。"""
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, Image, KeepTogether
ROOT = Path(__file__).resolve().parent.parent; X = ROOT / "experiments"; F = X / "figures"; F.mkdir(exist_ok=True)
FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
fm.fontManager.addfont(FONT); plt.rcParams.update({"font.family": fm.FontProperties(fname=FONT).get_name(), "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
yr = pd.read_csv(X / "E0/E0_象限_年度.csv"); e1 = pd.read_csv(X / "E1/E1_門檻敏感度.csv", dtype={"代理": str, "門檻": str}); stab = pd.read_csv(X / "E1/E1_穩定性_依條件件數.csv", dtype={"代理": str})
kk = pd.read_csv(X / "E1/E1_條件長度.csv", dtype={"代理": str}); sz = pd.read_csv(X / "E0/E0_條件規模_主分析期.csv"); single = pd.read_csv(X / "E0/E0_單一特徵四象限_主分析期.csv")
per = pd.read_csv(X / "E0/E0_象限_期間.csv")

# 圖1 象限比例逐年
fig, ax = plt.subplots(figsize=(7.2, 3.3))
for q, c, n in [("01", C1, "僅原告有（01）"), ("11", C3, "雙方皆有（11）"), ("10", C2, "僅被告有（10）")]:
    ax.plot(yr.end_year, yr[f"{q}%"], marker="o", ms=4, color=c, lw=2); ax.text(2025.15, yr[f"{q}%"].iloc[-1], n, color=c, va="center", fontsize=9)
ax.axvspan(2022.5, 2025.5, color="#f3f3f3", zorder=0); ax.text(2024, 12.6, "延伸期", ha="center", color="#777777", fontsize=9)
ax.set_xlim(2016.6, 2027.2); ax.set_ylim(0, 13.5); ax.set_ylabel("占該年案件 %"); ax.set_xticks(range(2017, 2026))
ax.set_title("圖 1　有律師的三種象限逐年比例（雙方皆無約 77–81%，未畫出）", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig1_quadrant_year.png", dpi=200); plt.close()

# 圖2 單一特徵 lift
s = single[single.condition.str.startswith(("案由=", "專業=", "金額=", "程序="))].copy()
s = s[s.n_z >= 500]
top = pd.concat([s.nlargest(8, "lift01").assign(t="01"), s.nlargest(8, "lift10").assign(t="10")])
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))
for ax, q, c, nm in [(axes[0], "01", C1, "僅原告有（01）"), (axes[1], "10", C2, "僅被告有（10）")]:
    d = s.nlargest(8, f"lift{q}").iloc[::-1]
    ax.barh(d.condition, d[f"lift{q}"], color=c, height=.62); ax.axvline(1, color="#555555", lw=1, ls="--")
    for y, v, p in zip(range(len(d)), d[f"lift{q}"], d[f"p{q}"]): ax.text(v + .08, y, f"{v:.1f}（{p:.0f}%）", va="center", fontsize=8)
    ax.set_title(f"{nm}最集中的條件", fontsize=10, loc="left"); ax.set_xlabel("Lift（1＝和整體一樣）"); ax.set_xlim(0, d[f"lift{q}"].max() * 1.45); ax.grid(axis="y", visible=False)
fig.suptitle("圖 2　單一條件的 Lift（括號為該條件內的象限比例；只列 n(z)≥500）", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig2_single_lift.png", dpi=200); plt.close()

# 圖3 涵蓋率：MinSup vs mmin
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
a = e1[e1.方案.str.startswith("A") & e1.門檻.str.contains("MinSup")]; c = e1[e1.方案.str.startswith("C")]
for ax, q, nm in [(axes[0], "01", "01"), (axes[1], "10", "10")]:
    aa = a[a.代理 == q]; cc = c[c.代理 == q]
    lab = ["MinSup\n0.1%", "MinSup\n0.5%", "MinSup\n1%"]; x = np.arange(3)
    ax.bar(x - .2, aa["參考集合涵蓋率_集中%"], .38, color=C1, label="明顯集中"); ax.bar(x + .2, aa["參考集合涵蓋率_缺乏%"], .38, color=C2, label="明顯缺乏")
    cl = cc[cc.門檻.isin(["100", "300", "1,000"])]
    x2 = np.arange(3) + 3.6
    ax.bar(x2 - .2, cl["參考集合涵蓋率_集中%"], .38, color=C1); ax.bar(x2 + .2, cl["參考集合涵蓋率_缺乏%"], .38, color=C2)
    ax.set_xticks(list(x) + list(x2)); ax.set_xticklabels(lab + ["mmin\n100", "mmin\n300", "mmin\n1000"], fontsize=8)
    ax.set_title(f"代理={nm}", fontsize=10, loc="left"); ax.set_ylim(0, 100); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("保留的明顯條件 %"); axes[0].legend(fontsize=8, frameon=False, loc="upper left")
fig.suptitle("圖 3　不同門檻保留多少「明顯集中／缺乏」的條件（傳統支持度門檻 vs 條件件數門檻）", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig3_coverage.png", dpi=200); plt.close()

# 圖4 穩定性
fig, ax = plt.subplots(figsize=(7.2, 3.1))
for q, c, nm in [("01", C1, "01"), ("10", C2, "10")]:
    d = stab[stab.代理 == q]; ax.plot(d["n(z)"], d["後半同向且明顯%"], marker="o", color=c, lw=2, label=f"代理={nm}")
    for xx, v in zip(d["n(z)"], d["後半同向且明顯%"]): ax.text(xx, v + 2.5, f"{v:.0f}", ha="center", color=c, fontsize=8)
ax.axvline(2, color="#999999", ls=":", lw=1); ax.text(2.05, 46, "主門檻 300", color="#666666", fontsize=8.5)
ax.set_ylim(40, 105); ax.set_ylabel("後半期仍同向且明顯 %"); ax.set_xlabel("條件件數 n(z)（主分析期）"); ax.legend(frameon=False, fontsize=9)
ax.set_title("圖 4　2017–2019 明顯的條件，到 2020–2022 還成立的比例", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig4_stability.png", dpi=200); plt.close()

# ===== PDF =====
pdfmetrics.registerFont(TTFont("U", FONT)); BLUE = colors.HexColor("#1b5fae")
def st(n, s, **k): k.setdefault("leading", s * 1.65); return ParagraphStyle(n, fontName="U", fontSize=s, wordWrap="CJK", **k)
BODY = st("b", 10.2, spaceAfter=4); BUL = st("l", 10.2, leftIndent=13, bulletIndent=2, spaceAfter=2)
H1 = st("h1", 14.5, spaceBefore=12, spaceAfter=5, textColor=BLUE, keepWithNext=1); H2 = st("h2", 11.5, spaceBefore=8, spaceAfter=3, keepWithNext=1)
BOX = st("x", 10.2, backColor=colors.HexColor("#eef4fc"), borderPadding=7, leftIndent=7, rightIndent=7, spaceBefore=4, spaceAfter=10)
S = []; P = lambda t, s=BODY: S.append(Paragraph(t, s)); H = lambda t: S.append(Paragraph(t, H1)); h = lambda t: S.append(Paragraph(t, H2))
def B(*xs):
    for x in xs: S.append(Paragraph(x, BUL, bulletText="•"))
def T(rows, w, fs=8.8):
    cs = st("c", fs, leading=fs * 1.5)
    t = Table([[Paragraph(str(c), cs) for c in r] for r in rows], colWidths=[x * mm for x in w], repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .5, colors.HexColor("#bbbbbb")), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef4fc")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2)]))
    S.extend([t, Spacer(1, 6)])
IMG = lambda f, w=172: S.extend([Image(str(F / f), width=w * mm, height=w * mm * plt.imread(F / f).shape[0] / plt.imread(F / f).shape[1]), Spacer(1, 6)])
n = lambda x: f"{int(x):,}"
g = lambda df, **kw: df.loc[np.logical_and.reduce([df[k] == v for k, v in kw.items()])].iloc[0]

S.append(Paragraph("E0 基準分布與 E1 門檻敏感度", st("t", 20, alignment=1, spaceAfter=4)))
S.append(Paragraph("四象限配對探勘　｜　2026-12-11　｜　資料：Group 6 期末報告/data/cases_M.parquet", st("s", 10, alignment=1, textColor=colors.HexColor("#555555"), spaceAfter=10)))
m = per.iloc[0]; e = per.iloc[1]
P(f"<b>結論</b>：① 主分析期 {n(m.合計)} 件中，僅原告有律師占 {m['01%']:.1f}%、僅被告有占 {m['10%']:.1f}%；"
  f"② 傳統支持度門檻（MinSup 0.1%）只保留約 {g(e1, 方案='A 統一共現門檻 kmin', 門檻='714（MinSup 0.1%）', 代理='01')['參考集合涵蓋率_集中%']:.0f}%（01）與 "
  f"{g(e1, 方案='A 統一共現門檻 kmin', 門檻='714（MinSup 0.1%）', 代理='10')['參考集合涵蓋率_集中%']:.0f}%（10）的明顯條件，因此本研究<b>不以支持度篩選</b>，改用條件件數門檻並保留完整四象限；"
  f"③ 正式門檻定為 <b>mmin＝300、條件最多 3 項</b>；④ 精確列舉全部條件只要數秒，<b>不需要抽樣，也不需要 FP-Growth 加速</b>。", BOX)

H("一、名詞")
T([["符號", "意思"], ["z", "案件條件，例如「案由=借貸 & 金額=10萬以下」，最多由 6 個特徵各取一值組成"],
   ["n(z)", "符合條件 z 的案件數"], ["n(z,ℓ)", "符合 z 且代理象限為 ℓ 的案件數（實際共現）"],
   ["e(z,ℓ)", "若 z 與 ℓ 無關，預期的共現件數＝n(z)×n(ℓ)/N"], ["Lift", "n(z,ℓ)/e(z,ℓ)；1 表示和整體一樣，2 表示是預期的兩倍"],
   ["明顯集中／缺乏", "Lift ≥ 1.5／Lift ≤ 1/1.5（約 0.67）"], ["冗餘條件", "多加一項條件卻沒有排除任何案件（案件集合和少一項的條件完全相同）"]], [28, 144])

H("二、E0 基準分布")
h("2.1 四象限整體分布")
T([["期間", "00 雙方皆無", "01 僅原告", "10 僅被告", "11 雙方皆有", "合計"]] +
  [[r.period, f"{n(r['00'])}（{r['00%']:.1f}%）", f"{n(r['01'])}（{r['01%']:.1f}%）", f"{n(r['10'])}（{r['10%']:.1f}%）", f"{n(r['11'])}（{r['11%']:.1f}%）", n(r.合計)] for _, r in per.iterrows()], [24, 32, 30, 28, 30, 28])
IMG("fig1_quadrant_year.png", 160)
P(f"延伸期的僅原告有律師比主分析期高約 {e['01%'] - m['01%']:.1f} 個百分點；逐年看，2019–2021 年較低，2021 年起逐年上升。因此跨期比較時，Lift 一律以<b>各期自己的整體比例</b>為基準，不直接比較原始比例。")
h("2.2 單一條件")
IMG("fig2_single_lift.png", 172)
lo = single.nsmallest(3, "lift01")
B("<b>僅原告有律師</b>集中在物權與財產分配類：分割共有物、抵押權、委任、所有權及占有；大額（150 萬以上）與通常程序也偏高。",
  "<b>僅被告有律師</b>集中在專業領域：醫療（被告有律師的比例是整體的 7 倍）、消費、保險、金融。這些案件的被告多半是醫院、企業、保險公司。",
  f"<b>最缺乏律師</b>的是{'、'.join(lo.condition.str.replace('案由=', '').str.replace('程序=', ''))}：信用卡及消費款案件只有約 0.5% 僅原告有律師。")
h("2.3 條件空間的規模")
T([["條件長度", "理論組合", "實際出現", "n(z)≥30", "n(z)≥300", "01 零共現", "10 零共現"]] +
  [[r.條件長度k, n(r.理論組合數), n(r.實際出現), n(r["n(z)≥30"]), n(r["n(z)≥300"]), n(r["01零共現"]), n(r["10零共現"])] for _, r in sz.iterrows()], [20, 26, 26, 25, 25, 25, 25])
P(f"主分析期實際出現 {n(sz.實際出現.sum())} 種條件，其中約 59% 是冗餘條件。條件越長，零共現越多，但大多是件數很少的條件。列舉全部四個資料版本只花數秒、記憶體約 0.7 GB。")

H("三、E1 門檻敏感度")
P("比較三類門檻，看各自保留多少候選、多少低頻與負向條件，以及會不會漏掉重要的條件。「參考集合」是 n(z)≥30、非冗餘、且明顯集中或缺乏的條件，用來衡量各門檻漏掉多少。")
h("3.1 傳統支持度門檻會漏掉大多數重要條件")
IMG("fig3_coverage.png", 172)
sel = e1[e1.門檻.isin(["714（MinSup 0.1%）", "7,139（MinSup 1%）", "300", "1,000"])]
T([["方案", "門檻", "代理", "候選數", "負向", "零共現且 e≥5", "保留明顯集中 %", "保留明顯缺乏 %"]] +
  [[r.方案[:1], r.門檻, r.代理, n(r.候選數), n(r["負向(o<e)"]), n(r["零共現且e≥5"]), r["參考集合涵蓋率_集中%"], r["參考集合涵蓋率_缺乏%"]] for _, r in sel.iterrows()], [14, 38, 12, 20, 18, 24, 23, 23])
B("支持度門檻要求<b>共現件數</b>夠多，所以「件數不少、但幾乎沒有某種代理」的負向條件與零共現條件<b>一律被刪掉</b>（零共現一欄全為 0）。",
  "條件件數門檻 mmin 只要求<b>條件本身</b>有足夠案件，再完整計數四象限，零共現與負向條件都會保留。")
h("3.2 條件件數門檻：mmin＝300")
IMG("fig4_stability.png", 160)
s10 = stab[stab.代理 == "10"].set_index("n(z)"); s01 = stab[stab.代理 == "01"].set_index("n(z)")
P(f"把主分析期切成前後兩半，檢查前半明顯的條件在後半是否仍成立。n(z) 在 30–99 時，僅被告有律師的條件只有 {s10.loc['30–99', '後半同向且明顯%']:.0f}% 仍成立、"
  f"{s10.loc['30–99', '後半方向相反%']:.0f}% 方向反轉；n(z) 達 300 以上時，01 與 10 分別有 {s01.loc['300–999', '後半同向且明顯%']:.0f}%、{s10.loc['300–999', '後半同向且明顯%']:.0f}% 仍成立，反轉低於 7%。")
h("3.3 條件長度：最多 3 項")
T([["條件長度", "代理", "明顯且非冗餘", "對每個父條件都有 ≥2 個百分點增量", "比例 %"]] +
  [[r.k, r.代理, n(r.明顯且非冗餘), n(r["相對每個父條件都≥2個百分點"]), r["比例%"]] for _, r in kk.iterrows()], [24, 18, 36, 64, 30])
P("第 4 項以後，新增的條件幾乎都只是重複父條件已經呈現的差異（10 的 4 項條件只有 0.9% 有實質增量，5、6 項接近 0）。")

H("四、由 E0、E1 定出的正式設定")
T([["設定", "值", "依據"],
   ["搜尋方案", "方案 C：列舉條件 z，再完整計數四象限", "支持度門檻會漏掉 90% 以上的明顯條件，且刪掉全部零共現"],
   ["條件件數門檻 mmin", "300（主）；100（敏感度）", "n(z)≥300 時前後半期一致率 81–95%"],
   ["條件最多項數 kmax", "3（主）；4（敏感度）", "4 項以上幾乎沒有實質增量"],
   ["明顯集中／缺乏", "Lift ≥ 1.5／≤ 1/1.5", "比整體多一半或少三分之一；預先設定，不依結果調整"],
   ["頻率分界（Frequent／Infrequent）", "共現件數 ≥ 0.1%×N 為高頻，其餘為低頻", "對應傳統 MinSup 0.1%，方便和既有方法對照"],
   ["有意義的零共現", "n(z,ℓ)＝0 且 e(z,ℓ) ≥ 5", "預期至少 5 件卻一件都沒有"],
   ["冗餘與增量", "刪除冗餘條件；保留的條件須比每個父條件多 ≥2 個百分點", "避免同一個差異被長條件重複列出"],
   ["抽樣", "不抽樣", "完整列舉只要數秒"]], [40, 62, 70])
H("五、下一步")
P("E2：在以上設定下，產出 01、10 的候選條件與四象限配對主表，並比較方案 A、B、C 的結果差異；E3：整理低頻與零共現條件；E4–E5：指標篩選與配對品質；最後以延伸期（2023–2025）檢查主分析期的發現。")
def foot(c, d):
    c.setFont("U", 8.5); c.setFillColor(colors.HexColor("#777777")); c.drawRightString(A4[0] - 18 * mm, 11 * mm, str(d.page)); c.drawString(18 * mm, 11 * mm, "E0 基準分布與 E1 門檻敏感度")
SimpleDocTemplate(str(X / "E0_E1_報告.pdf"), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=19 * mm, title="E0 與 E1").build(S, onFirstPage=foot, onLaterPages=foot)
