"""E4 圖表與報告 PDF。數字全部讀自 ../experiments/E4。"""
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
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, Image
ROOT = Path(__file__).resolve().parent.parent; E4 = ROOT / "experiments/E4"; F = ROOT / "experiments/figures"
FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
fm.fontManager.addfont(FONT); plt.rcParams.update({"font.family": fm.FontProperties(fname=FONT).get_name(), "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
bias = pd.read_csv(E4 / "E4_指標偏向.csv"); fe = pd.read_csv(E4 / "E4_件數與e篩選.csv"); hc = pd.read_csv(E4 / "E4_H-confidence診斷.csv", dtype={"target": str})
ov = pd.read_csv(E4 / "E4_前50重疊.csv").set_index("指標A"); sens = pd.read_csv(E4 / "E4_近似重複敏感度.csv")
R = pd.read_csv(E4 / "E4_精選規則.csv", dtype={"target": str})

# 圖9 指標偏向
b = bias[(bias.集合 == "全部非冗餘") & (bias.指標 != "（集合本身）")].iloc[::-1]
fig, axes = plt.subplots(1, 4, figsize=(7.6, 3.3), sharey=True)
for ax, col, c, t in [(axes[0], "實際件數<30 %", C2, "實際件數 <30"), (axes[1], "代理=10 %", C1, "代理＝10"), (axes[2], "集中方向 %", C3, "集中方向"), (axes[3], "最多案由占 %", "#8a6fd1", "單一案由占比")]:
    ax.barh(b.指標, b[col], color=c, height=.6); ax.set_xlim(0, 105); ax.set_title(t + "（%）", fontsize=9, loc="left"); ax.grid(axis="y", visible=False)
    ref = bias[(bias.集合 == "全部非冗餘") & (bias.指標 == "（集合本身）")][col].iloc[0]; ax.axvline(ref, color="#555555", ls="--", lw=1)
    for y, v in enumerate(b[col]): ax.text(v + 2, y, f"{v:.0f}", va="center", fontsize=7.5)
axes[0].tick_params(axis="y", labelsize=8)
fig.suptitle("圖 9　各指標前 50 名的組成（虛線＝全部候選的比例）", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig9_E4_bias.png", dpi=200); plt.close()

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
n = lambda x: f"{int(x):,}"
g = lambda m: bias[(bias.集合 == "全部非冗餘") & (bias.指標 == m)].iloc[0]
fin = sens.iloc[-1]

S.append(Paragraph("E4 指標篩選與近似重複", st("t", 20, alignment=1, spaceAfter=4)))
S.append(Paragraph("四象限配對探勘　｜　2026-12-11　｜　方案 C，主分析期 2017–2022", st("s", 10, alignment=1, textColor=colors.HexColor("#555555"), spaceAfter=10)))
P_(f"<b>結論</b>：① 常用指標各有明顯偏向：Lift 前 50 名有 {g('Lift（|log|）')['實際件數<30 %']}% 實際件數不到 30；Confidence 前 50 名全是僅原告有律師、{g('Confidence')['最多案由占 %']}% 是分割共有物；"
   f"Support、PS、H-confidence 偏好涵蓋十幾萬件的大條件；② 本研究以<b>保守強度</b>排序：相對父條件的強度，取主分析期與延伸期較弱的一期，前 50 名沒有延伸期反轉，代理類別各半；"
   f"③ H-confidence 在本資料只能當診斷，因為所有規則都是跨支持度（cross-support）模式；④ 以案件重疊 90% 合併近似重複，並要求父條件預期 ≥ 10 件，最後保留 <b>{n(fin.代表規則數)} 條精選規則</b>（01 {n(fin['01'])}、10 {n(fin['10'])}）。", BOX)

H("一、比較的指標")
T([["指標", "意思", "說明"],
   ["Lift（|log|）", "實際 ÷ 預期，取對數絕對值", "集中與缺乏同等看待"],
   ["Confidence", "條件內該代理的比例", "同一代理內與 Lift、Δ 排序完全相同"],
   ["|Δ|", "條件內比例 − 整體比例", "同一代理內與 Confidence 等價"],
   ["|PS|", "Piatetsky-Shapiro：(實際 − 預期) ÷ N", "＝條件占比 × Δ，偏好大條件"],
   ["Support", "實際共現 ÷ N", "傳統 FIM 用的支持度"],
   ["H-confidence", "實際 ÷ max(n(z), n(ℓ))", "跨支持度模式的診斷"],
   ["相對父條件（|log|）", "E3 的新資訊判準", "排除只是繼承父條件的差異"],
   ["保守強度", "相對父條件的強度，取兩期較弱者；延伸期不足或反轉記為 0", "同時考慮新資訊與跨期重現"]], [36, 72, 64])

H("二、各指標偏好什麼")
IMG("fig9_E4_bias.png")
bb = bias[bias.集合 == "全部非冗餘"]
T([["指標", "前 50 中位數 n(z)", "實際 <30 %", "代理=10 %", "集中 %", "最多的案由（占 %）", "平均長度"]] +
  [[r.指標, n(r["前50中位數n(z)"]), r["實際件數<30 %"], r["代理=10 %"], r["集中方向 %"], f"{r.最多的案由}（{r['最多案由占 %']}）", r.條件長度平均] for _, r in bb.iterrows()], [38, 24, 18, 18, 15, 40, 19], fs=8.2)
B("<b>Lift</b>：前 50 名全是缺乏方向、九成多實際件數不到 30，偏好零共現與極少件數。",
  "<b>Confidence、|Δ|</b>：只看條件內的比例，整體比例較高的 01 自然占優勢，前 50 名全是 01，幾乎都是分割共有物。",
  "<b>Support、|PS|、H-confidence</b>：偏好涵蓋十幾萬件的大條件，例如「金額=10萬以下」，結果大多是已知的事。",
  "<b>相對父條件</b>：有新資訊，但前 50 名有 16% 在延伸期反轉；<b>保守強度</b>把反轉降為 0，代理類別也最平衡。")
h("排序是否等價")
P_(f"同一個代理內，Confidence、|Δ| 與 Lift 的排序完全相同（只差一個常數）；Support 與 H-confidence 的 Spearman 相關達 0.99 以上。"
   f"跨指標的前 50 名幾乎不重疊：例如 Lift 與 Support 重疊 {ov.loc['Lift（|log|）', 'Support']} 條，相對父條件與保守強度重疊 {ov.loc['相對父條件（|log|）', '保守強度（兩期較弱者）']} 條。完整矩陣見 E4_前50重疊.csv。")

H("三、件數與預期值篩選前後")
T([["篩選", "排序", "剩餘規則", "前 50 中位數 n(z)", "前 50 實際 <30 %", "前 50 延伸期反轉 %", "與不篩選重疊"]] +
  [[r.篩選, r.排序指標, n(r.剩餘規則), n(r["前50中位數n(z)"]), r["前50實際件數<30 %"], r["前50延伸期反轉 %"], r.與不篩選前50重疊] for _, r in fe.iterrows()], [30, 34, 18, 22, 22, 24, 22], fs=8)
B("要求實際件數 ≥ 30 會把所有「預期很多、實際很少」的缺乏條件刪掉，等於重犯傳統門檻的問題。",
  "改成要求<b>以父條件比例算的預期件數 ≥ 10</b>：集中與缺乏方向都適用，確保每條規則有足夠的資訊判斷差異。")

H("四、H-confidence 診斷")
T([["代理", "cross-support 比", "規則數", "H-confidence 中位數", "最大值", "其中明顯集中"]] +
  [[r.target, r.cs_bin, n(r.規則數), f"{r.H_confidence中位數:.4f}", f"{r.H_confidence最大:.4f}", n(r.明顯集中)] for _, r in hc.iterrows()], [18, 30, 22, 36, 28, 32])
P_("cross-support 比是 n(z) 與 n(ℓ) 較小者除以較大者。本研究的條件多半只有數千件，而 n(01) 約 5.9 萬件，比值大多小於 0.2，H-confidence 最大也只有 0.23。"
   "若用 H-confidence 篩選，幾乎所有規則都會被刪掉，包括明顯集中的規則。所以它在這份資料只能說明「條件與代理類別的規模差很多」，不當作排序或篩選依據。")

H("五、近似重複")
T([["Jaccard 門檻", "原規則數", "合併後代表規則", "01", "10"]] + [[r.Jaccard門檻, n(r.原規則數), n(r.代表規則數), n(r["01"]), n(r["10"])] for _, r in sens.iterrows()], [60, 26, 34, 26, 26])
P_("兩條規則若代理類別相同、方向相同，且涵蓋的案件有 90% 以上重疊（Jaccard ≥ 0.9），就視為同一個發現，保留條件最短、件數最多的那條。"
   "門檻在 0.8–0.95 之間變動時，代表規則數只在 257–287 之間，結果不敏感。例如「分割共有物 & 地方法院 & 彰化」與「分割共有物 & 通常 & 彰化」只差 1 件，合併成一條。")

H("六、精選規則")
cnt = R.groupby(["target", "類型"]).size().unstack(fill_value=0)
T([["代理", "強化型・集中", "強化型・缺乏", "反差型", "合計"]] + [[q, n(cnt.loc[q].get("強化型・集中", 0)), n(cnt.loc[q].get("強化型・缺乏", 0)), n(cnt.loc[q].get("反差型", 0)), n(cnt.loc[q].sum())] for q in cnt.index], [30, 36, 36, 36, 34])
def ex(q, t, k=6):
    d = R[(R.target == q) & (R.類型 == t)].head(k)
    T([[f"{t}", "n(z)", "實際", "父條件", "相對父條件", "延伸期", "合併"]] +
      [[r.condition, n(r.n_z), n(r.o), r.best_parent, f"{r.lift_vs_parent:.2f}", f"{r.ext_lift_vs_parent:.2f}", r.cluster_size] for _, r in d.iterrows()], [58, 15, 13, 42, 16, 14, 12], fs=7.8)
for q, nm in [("01", "僅原告有律師（01）"), ("10", "僅被告有律師（10）")]:
    h(nm)
    for t in ["強化型・集中", "強化型・缺乏", "反差型"]: ex(q, t)
P_("「合併」欄是該規則代表幾條近似重複的規則。完整清單見 E4_精選規則.csv。")

H("七、由 E4 定出的正式設定")
T([["設定", "值", "依據"],
   ["排序指標", "保守強度：相對父條件的 |log Lift|，取主分析期與延伸期較弱者", "其他指標偏好極少件數、單一代理或大條件"],
   ["資訊量篩選", "以父條件比例算的預期件數 ≥ 10", "不排除缺乏方向，又能刪掉資訊太少的規則"],
   ["近似重複", "同代理、同方向、Jaccard ≥ 0.9 合併；保留最短、件數最多者", "0.8–0.95 結果不敏感"],
   ["H-confidence", "只作診斷，不用於排序或篩選", "全部規則都是跨支持度模式"],
   ["報告方式", "依代理 × 類型（強化集中、強化缺乏、反差）分開排名", "避免單一類型或案由占滿列表"]], [30, 82, 60])
H("八、下一步")
P_("E5：把精選規則回到全部案件重算四象限，檢查條件數、涵蓋聯集、方向性、法律情境、逐年分布與可比較象限，並整理成正式的四象限配對主表。")
def foot(c, d):
    c.setFont("U", 8.5); c.setFillColor(colors.HexColor("#777777")); c.drawRightString(A4[0] - 18 * mm, 11 * mm, str(d.page)); c.drawString(18 * mm, 11 * mm, "E4 指標篩選與近似重複")
SimpleDocTemplate(str(ROOT / "experiments/E4_報告.pdf"), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=19 * mm, title="E4 指標篩選與近似重複").build(S, onFirstPage=foot, onLaterPages=foot)
