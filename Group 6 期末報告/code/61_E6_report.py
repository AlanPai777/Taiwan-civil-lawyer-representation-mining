"""E6 圖表與報告 PDF（含 E0–E6 總整理）。數字讀自 ../experiments。"""
from pathlib import Path
import json, pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, Image
ROOT = Path(__file__).resolve().parent.parent; X = ROOT / "experiments"; E6 = X / "E6"; F = X / "figures"
FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
fm.fontManager.addfont(FONT); plt.rcParams.update({"font.family": fm.FontProperties(fname=FONT).get_name(), "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
st_ = pd.read_csv(E6 / "E6_壓力測試.csv"); sm = pd.read_csv(E6 / "E6_抽樣比較.csv"); pr = json.load(open(E6 / "E6_參數.json"))
srs = sm[sm.設計 == "簡單隨機"]; sw = sm[sm.設計 == "象限分層・加權"].iloc[0]; su = sm[sm.設計 == "象限分層・不加權"].iloc[0]

# 圖12
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
ax = axes[0]
for col, c, lab in [("Recall", C1, "Recall（全部）"), ("Recall_10", C2, "Recall（僅被告）"), ("Precision", C3, "Precision")]:
    ax.plot(srs.抽樣比例 * 100, srs[col] * 100, marker="o", color=c, lw=2, label=lab)
ax.scatter([sw.抽樣比例 * 100], [sw.Recall * 100], marker="D", color=C4, zorder=5, label="象限分層・加權")
ax.scatter([su.抽樣比例 * 100], [su.Recall * 100], marker="X", s=60, color="#888888", zorder=5, label="象限分層・不加權")
ax.axhline(100, color="#555555", lw=1, ls="--"); ax.set_ylim(25, 102); ax.set_xlabel("抽樣比例 %"); ax.set_ylabel("%"); ax.legend(fontsize=7.3, frameon=False, loc="lower right")
ax.set_title("與全量結果相比", loc="left", fontsize=10)
ax = axes[1]
ax.bar(srs.抽樣比例.map(lambda r: f"{r:.0%}"), srs.方向顛倒數, color=C2, width=.55)
for i, v in enumerate(srs.方向顛倒數): ax.text(i, v + 4, f"{v:.0f}", ha="center", fontsize=8.5)
ax.set_xlabel("簡單隨機抽樣比例"); ax.set_ylabel("條數（20 次平均）"); ax.set_title("集中／缺乏判斷顛倒的規則", loc="left", fontsize=10); ax.grid(axis="x", visible=False)
fig.suptitle("圖 12　抽樣後找到的明顯規則（參考集合＝全量的 5,185 條）", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig12_E6_sampling.png", dpi=200); plt.close()

# ===== PDF =====
pdfmetrics.registerFont(TTFont("U", FONT)); BLUE = colors.HexColor("#1b5fae")
def st(n, s, **k): k.setdefault("leading", s * 1.65); return ParagraphStyle(n, fontName="U", fontSize=s, wordWrap="CJK", **k)
BODY = st("b", 10.2, spaceAfter=4); BUL = st("l", 10.2, leftIndent=13, bulletIndent=2, spaceAfter=2)
H1 = st("h1", 14.5, spaceBefore=12, spaceAfter=5, textColor=BLUE, keepWithNext=1); H2 = st("h2", 11.5, spaceBefore=8, spaceAfter=3, keepWithNext=1)
BOX = st("x", 10.2, backColor=colors.HexColor("#eef4fc"), borderPadding=7, leftIndent=7, rightIndent=7, spaceBefore=4, spaceAfter=10)
S = []; P_ = lambda t, s=BODY: S.append(Paragraph(t, s)); H = lambda t: S.append(Paragraph(t, H1)); h = lambda t: S.append(Paragraph(t, H2))
def B(*xs):
    for x in xs: S.append(Paragraph(x, BUL, bulletText="•"))
def T(rows, w, fs=8.6):
    cs = st("c", fs, leading=fs * 1.5)
    t = Table([[Paragraph(str(c), cs) for c in r] for r in rows], colWidths=[x * mm for x in w], repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .5, colors.HexColor("#bbbbbb")), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef4fc")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2)]))
    S.extend([t, Spacer(1, 6)])
def IMG(f, w=172):
    a = plt.imread(F / f); S.extend([Image(str(F / f), width=w * mm, height=w * mm * a.shape[0] / a.shape[1]), Spacer(1, 6)])
n = lambda x: f"{int(x):,}"; pc = lambda x: f"{x * 100:.1f}%"
s10 = srs[srs.抽樣比例 == .1].iloc[0]; s50 = srs[srs.抽樣比例 == .5].iloc[0]; worst = st_.iloc[-1]

S.append(Paragraph("E6 抽樣判斷", st("t", 20, alignment=1, spaceAfter=4)))
S.append(Paragraph("四象限配對探勘　｜　2026-12-11　｜　主分析期 2017–2022", st("s", 10, alignment=1, textColor=colors.HexColor("#555555"), spaceAfter=10)))
P_(f"<b>結論：全量方案足夠，不需要抽樣。</b>① 最大搜尋範圍（6 項條件、不設件數門檻，共 {n(worst.條件數)} 個條件）也只要 {worst.秒} 秒、約 {n(worst.峰值記憶體MB)} MB；"
   f"② 抽 10% 只省不到 1 秒，卻會漏掉 {pc(1 - s10.Recall)} 的明顯規則、多出 {pc(1 - s10.Precision)} 的錯誤規則，平均 {s10.方向顛倒數:.0f} 條把集中誤判成缺乏或反過來；抽到 50% 仍漏掉 {pc(1 - s50.Recall)}；"
   f"③ 依象限等量抽樣若不加權，Recall 只有 {pc(su.Recall)}；④ 研究真正的限制在資料與解讀，抽樣都無法改善。", BOX)

H("一、全量方案有沒有瓶頸")
T([["最大條件項數", "最低條件件數", "條件數", "秒", "峰值記憶體 MB"]] + [[int(r.最大條件項數), n(r.最低條件件數), n(r.條件數), r.秒, n(r.峰值記憶體MB)] for r in st_.itertuples()], [34, 34, 34, 30, 40])
P_("第一列是正式設定，最後一列把搜尋範圍放到最大：所有特徵的所有組合、條件只要有 1 件就列入。成本只增加到約 3 秒，記憶體不變。"
   "E2 也顯示 FP-Growth 與列舉都在數秒內完成。規範要求先找出全量方案的具體瓶頸，再考慮限制搜尋、分區、分批或抽樣；這裡<b>找不到運算上的瓶頸</b>。")

H("二、抽樣比較（條件式）")
P_(f"雖然沒有瓶頸，仍依規範第 06 節做一次比較，作為「不抽樣」的證據。參考集合 C_M 是全量方案下主分析期、最多 3 項、n(z) ≥ 300、非冗餘、明顯集中或缺乏的規則，共 {n(pr['C_M'])} 條（01 {n(pr['C_M_01'])}、10 {n(pr['C_M_10'])}）。"
   f"每種設計重複 {pr['重複次數']} 次，以同一套判準比較。")
T([["設計", "做法"], ["簡單隨機", "每件案件以相同機率抽出；件數乘回 1/抽樣比例"],
   ["象限分層・加權", f"四個象限各抽 {n(pr['分層每象限'])} 件（約 5.6%），每件以「該象限總件數 ÷ 抽出件數」加權，基準比例用母體比例"],
   ["象限分層・不加權", "同上，但直接用樣本計算，等於把四個象限視為一樣多；規範明言此種 Support、Confidence 不得視為母體值"]], [36, 136])
IMG("fig12_E6_sampling.png")
T([["設計", "抽樣比例", "Recall", "Precision", "Recall 01", "Recall 10", "Recall 缺乏", "精選規則 Recall", "方向顛倒", "重複間一致"]] +
  [[r.設計, f"{r.抽樣比例:.1%}", pc(r.Recall), pc(r.Precision), pc(r.Recall_01), pc(r.Recall_10), pc(r.Recall_缺乏), pc(r.Recall_精選規則), f"{r.方向顛倒數:.0f}", f"{r.重複間Jaccard:.2f}"] for _, r in sm.iterrows()],
  [28, 15, 15, 16, 15, 15, 16, 19, 15, 18], fs=7.8)
B("Recall＝全量的明顯規則有多少在樣本中也被找到；Precision＝樣本找到的明顯規則有多少確實在全量中明顯。兩者都是相對於全量結果，不代表法律上的真相。",
  "「精選規則 Recall」是 E5 的 208 條正式規則在樣本中被找回的比例：抽 10% 也會遺失約 7%。",
  "「重複間一致」是同一設計不同次抽樣找到的規則集合的平均 Jaccard：抽 10% 時只有約 0.7，代表每次抽樣得到的結果都不太一樣。",
  "僅被告有律師（10）是最少的象限，簡單隨機抽樣對它的損失最大；依象限分層並加權可以改善，但仍不如全量。",
  "抽樣省下的時間不到 1 秒，不足以抵銷上述損失。")

H("三、真正的限制：抽樣無法改善")
T([["限制", "影響", "抽樣能否改善", "處理方式"],
   ["少數類別原始件數不足", "部分案由、法院、專業的單方代理件數很少", "不能（抽樣只會更少）", "最低條件件數 300、父條件預期 ≥ 10"],
   ["各院登錄習慣可能不同", "含特定法院的規則可能反映登錄差異", "不能", "標記 has_court；逐年不一致者不列入正式結果"],
   ["公開資料的涵蓋", "結論只適用於公開裁判資料中的案件", "不能", "報告註明適用範圍"],
   ["搜尋造成的選擇偏差", "從大量條件中挑出最極端者，容易高估", "不能", "延伸期重現、逐年穩定、保守強度"],
   ["相關不等於因果", "代理與案件條件的關聯不代表原因", "不能", "只做描述；機制交由法律資源配置分析"]], [36, 46, 30, 60], fs=8.2)
H("四、還缺什麼")
B("<b>獨立驗證</b>：資料、母體、四象限計數與指標都需要另一個人或新對話依 docs/獨立驗證規格.md 重算。",
  "<b>階段 4A 司法結果比較</b>：results/ 已提供可比較象限與 Mj 結果計數，比例差與 Simpson's Paradox 檢查尚未進行。",
  "<b>階段 4B 法律資源配置</b>：規則只描述律師在哪些情境較常或較少出現；原因需要質性資料或其他量化證據。",
  "<b>法律情境解讀</b>：集中與反差型規則（例如信用卡高金額案件的原告代理）需要具法律背景的組員檢視判決內容，確認合理的解釋。")

H("五、E0–E6 總整理")
T([["實驗", "問題", "結果與正式設定"],
   ["E0 基準分布", "資料長怎樣、規模多大", "僅原告 8.2%、僅被告 2.9%；6.4 萬種條件，列舉數秒"],
   ["E1 門檻敏感度", "門檻怎麼定", "不用支持度門檻；n(z) ≥ 300、最多 3 項"],
   ["E2 搜尋方法", "A、B、C 哪個好", "精確結果相同；採方案 C，以 FP-Growth 搜尋再計數四象限"],
   ["E3 低頻配對", "傳統門檻漏掉的有沒有價值", "約七成可由父條件解釋；有研究價值 345 條；零共現改以父條件為基準"],
   ["E4 指標篩選", "用什麼排序、怎麼去重", "保守強度排序、父條件預期 ≥ 10、Jaccard 0.9 合併，精選 229 條"],
   ["E5 配對品質", "重算是否一致、是否穩定", "重算一致；逐年穩健 208 條為正式結果；四象限配對主表 185 個條件"],
   ["E6 抽樣判斷", "要不要抽樣", "不需要：沒有運算瓶頸，抽樣會遺失與誤判規則"]], [28, 46, 98])
def foot(c, d):
    c.setFont("U", 8.5); c.setFillColor(colors.HexColor("#777777")); c.drawRightString(A4[0] - 18 * mm, 11 * mm, str(d.page)); c.drawString(18 * mm, 11 * mm, "E6 抽樣判斷")
SimpleDocTemplate(str(X / "E6_報告.pdf"), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=19 * mm, title="E6 抽樣判斷").build(S, onFirstPage=foot, onLaterPages=foot)
