"""階段 4B 圖表與報告 PDF。數字讀自 ../stage4B。"""
from pathlib import Path
import ast, pandas as pd, numpy as np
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
ROOT = Path(__file__).resolve().parent.parent; O = ROOT / "stage4B"; F = O / "figures"; F.mkdir(exist_ok=True)
FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
fm.fontManager.addfont(FONT); plt.rcParams.update({"font.family": fm.FontProperties(fname=FONT).get_name(), "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
pc = pd.read_csv(O / "4B_1_案由配置類型.csv"); ps = pd.read_csv(O / "4B_1b_專業配置類型.csv"); ov = pd.read_csv(O / "4B_2b_金額整體.csv"); gr = pd.read_csv(O / "4B_2_金額梯度.csv")
dep = pd.read_csv(O / "4B_3_兩造相依.csv"); ct = pd.read_csv(O / "4B_4_法院標準化.csv"); dec = pd.read_csv(O / "4B_5_時間變化分解.csv"); qs = pd.read_csv(O / "4B_6_質性抽樣清單與編碼表.csv")
mh = ast.literal_eval(open(O / "4B_MH_OR.txt").read())
M = pd.read_parquet(ROOT / "data/cases_M.parquet", columns=["period", "quadrant"]); bm = M[M.period == "2017–2022"].quadrant.value_counts(normalize=True)
pany = (1 - bm["00"]) * 100; Ds_all = (bm["01"] - bm["10"]) / (bm["01"] + bm["10"])

# 圖 D：案由地圖
fig, ax = plt.subplots(figsize=(7.4, 4.4))
col = pc.單方方向.map({"偏原告": C1, "偏被告": C2, "與整體相近": "#9a9a9a"})
ax.scatter(pc["有律師%"], pc.Ds, s=np.sqrt(pc.n) * 1.1, c=col, alpha=.75, edgecolors="white", linewidths=.8)
for r in pc.itertuples():
    ax.annotate(r.cause_group, (r._8 if False else r[pc.columns.get_loc("有律師%") + 1], r.Ds), fontsize=7.4, xytext=(4, 3), textcoords="offset points", color="#333333")
ax.axvline(pany, color="#555555", ls="--", lw=1); ax.axhline(Ds_all, color="#555555", ls="--", lw=1)
ax.text(pany + .5, -.08, f"整體 {pany:.0f}%", fontsize=7.5, color="#555555"); ax.text(83, Ds_all + .02, f"整體 Ds {Ds_all:.2f}", fontsize=7.5, color="#555555", ha="right")
ax.set_xlim(-2, 85); ax.set_ylim(-.1, 1.0); ax.set_xlabel("至少一方有律師的比例 %（密集度）"); ax.set_ylabel("只有一方有律師時偏向原告的程度 Ds")
ax.set_title("圖 D　各案由的律師配置（2017–2022；圓圈大小＝件數；藍＝偏原告，橘＝偏被告）", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(F / "figD_cause_map.png", dpi=200); plt.close()

# 圖 E：金額梯度
fig, ax = plt.subplots(figsize=(7.2, 3.3)); x = np.arange(len(ov))
ax.stackplot(x, ov.p01 * 100, ov.p10 * 100, ov.p11 * 100, colors=[C1, C2, C3], alpha=.85, labels=["僅原告有", "僅被告有", "雙方皆有"])
for i, v in enumerate(ov.有任一律師 * 100): ax.text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(ov.amount_bin, fontsize=8.5); ax.set_ylim(0, 80); ax.set_ylabel("占該金額級距案件 %"); ax.legend(fontsize=8, frameon=False, loc="upper left")
ax.set_title("圖 E　訴訟標的金額越高，越常有律師；高額案件以雙方皆有為主（2017–2022）", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "figE_amount.png", dpi=200); plt.close()

# 圖 F：法院 O/E
cm = ct[ct.期間 == "2017–2022"].set_index("法院"); ce = ct[ct.期間 == "2023–2025"].set_index("法院"); order = cm["O/E_有律師"].sort_values().index
fig, ax = plt.subplots(figsize=(7.2, 4.6)); y = np.arange(len(order))
ax.barh(y, cm.loc[order, "O/E_有律師"] - 1, left=1, color=[C2 if v < 1 else C1 for v in cm.loc[order, "O/E_有律師"]], height=.6, label="2017–2022")
ax.scatter(ce.loc[order, "O/E_有律師"], y, color="#333333", s=14, zorder=3, label="2023–2025")
ax.axvline(1, color="#555555", lw=1); ax.set_yticks(y); ax.set_yticklabels([o.replace("地方法院", "") for o in order], fontsize=8); ax.set_xlim(.7, 1.3)
ax.set_xlabel("實際有律師比例 ÷ 依案件組成預期的比例"); ax.legend(fontsize=8, frameon=False, loc="lower right"); ax.grid(axis="y", visible=False)
ax.set_title("圖 F　控制案件組成後，各地方法院的代理率（1＝與預期相同）", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "figF_courts.png", dpi=200); plt.close()

# ===== PDF =====
pdfmetrics.registerFont(TTFont("U", FONT)); BLUE = colors.HexColor("#1b5fae")
def st(n, s, **k): k.setdefault("leading", s * 1.65); return ParagraphStyle(n, fontName="U", fontSize=s, wordWrap="CJK", **k)
BODY = st("b", 10.3, spaceAfter=4); BUL = st("l", 10.3, leftIndent=13, bulletIndent=2, spaceAfter=2)
H1 = st("h1", 14.5, spaceBefore=12, spaceAfter=5, textColor=BLUE, keepWithNext=1); H2 = st("h2", 11.5, spaceBefore=8, spaceAfter=3, keepWithNext=1)
BOX = st("x", 10.3, backColor=colors.HexColor("#eef4fc"), borderPadding=7, leftIndent=7, rightIndent=7, spaceBefore=4, spaceAfter=10)
WARN = st("w", 10.2, backColor=colors.HexColor("#fff4e5"), borderPadding=7, leftIndent=7, rightIndent=7, spaceBefore=4, spaceAfter=10)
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
d0 = dep.iloc[0]; d1 = dep.iloc[1]; da = dec.set_index("指標")
same = int(pc.兩期同型.sum()); mono = int(gr.單調遞增.sum()); rho_min = gr.Spearman.min()
oe = cm["O/E_有律師"]; rho_c = ct["兩期O/E相關"].iloc[0]

S.append(Paragraph("階段 4B：法律資源配置", st("t", 20, alignment=1, spaceAfter=4)))
S.append(Paragraph("主要分析母體 M　｜　2026-12-11　｜　量化證據與質性研究準備", st("s", 10, alignment=1, textColor=colors.HexColor("#555555"), spaceAfter=10)))
P_(f"<b>結論</b>：① 律師配置可以用兩個維度描述：<b>密集度</b>（有多少案件有律師）和<b>單方方向</b>（只有一方請時偏哪一方）；欠款類案由密集度低，財產與物權類偏原告，保險事件、繼承、損害賠償與醫療、消費、金融等專業類別偏被告，{same}/{len(pc)} 個案由兩期類型相同。"
   f"② <b>金額</b>是最強的梯度：10 萬以下只有 {ov.有任一律師.iloc[0]*100:.1f}% 有律師，1000 萬以上 {ov.有任一律師.iloc[-1]*100:.0f}%，每個案由內都隨金額上升。"
   f"③ <b>兩造相依</b>很強：原告有律師時，被告有律師的比例是 {d0['原告有律師時被告有律師%']:.0f}%，原告沒律師時只有 {d0['原告沒律師時被告有律師%']:.1f}%；控制案件類型後 OR 仍約 {mh['2017–2022']:.1f}。"
   f"④ 法院之間的差異大多來自案件組成，控制後只在 {oe.min():.2f}–{oe.max():.2f} 倍之間。⑤ 2023–2025 年代理率上升，幾乎全來自案件組成改變。", BOX)
P_("<b>資料能回答與不能回答的</b>：資料只有案件特徵，沒有當事人身分、所得、律師供給與法律扶助資訊。所以本章只能描述<b>律師配置的樣態</b>，並把可能的機制整理成待驗證的假設；機制本身需要閱讀判決等質性證據（第七節）。", WARN)

H("一、配置類型：密集度 × 單方方向")
IMG("figD_cause_map.png")
P_(f"橫軸是至少一方有律師的比例，整體為 {pany:.1f}%；縱軸 Ds＝(僅原告 − 僅被告)/(僅原告 + 僅被告)，1 表示單方代理全是原告，−1 表示全是被告，整體為 {Ds_all:.2f}。密集度以整體的 1.5 倍、2/3 為高低界線；方向以和整體差 0.1 以上為偏向。")
T([["類型", "案由（2017–2022）"]] + [[t, "、".join(g.cause_group)] for t, g in pc.groupby("type")], [44, 128])
T([["專業類別", "有律師 %", "Ds", "類型"]] + [[r.specialty, f"{r['有律師%']:.1f}", f"{r.Ds:.2f}", r.type] for _, r in ps.sort_values("有律師%").iterrows()], [40, 30, 30, 72])
B("<b>密集度低</b>：借貸、信用卡、公用事業費用，都是件數最多的欠款類案件，九成以上雙方都沒有律師。",
  "<b>偏原告</b>：分割共有物、抵押權、所有權及占有、委任、公司事件；單方代理幾乎都是原告。",
  "<b>偏被告</b>：案由中的保險事件、繼承、損害賠償、不當得利；專業類別中的醫療（Ds −0.66，單方代理以被告為主）、消費、保險、金融。醫療、保險等類別的被告可能較常是機構或企業，但資料沒有當事人身分，這只是待驗證的推測。")

H("二、金額梯度")
IMG("figE_amount.png", 165)
P_(f"在 {len(gr)} 個案由內分別看，有律師的比例和金額級距的 Spearman 相關最低為 {rho_min:.2f}，{mono} 個完全隨金額上升（容許 0.5 個百分點的波動）。"
   "金額較低時以單方代理為主；150 萬以上，雙方皆有逐漸成為最常見的有律師形態，僅原告有的比例反而下降。")
P_("可能的機制（待驗證）：律師費用相對於訴訟標的的比例；程序差異（小額、簡易、通常程序對代理的需要不同）；高額案件的爭議較複雜。三者在資料中高度重疊，無法分開。")

H("三、兩造相依")
T([["範圍", "OR（未調整）", "原告有律師時，被告有律師 %", "原告沒律師時，被告有律師 %", "控制案由×金額×程序的 OR"]] +
  [[d0.範圍, f"{d0.OR:.1f}", f"{d0['原告有律師時被告有律師%']:.1f}", f"{d0['原告沒律師時被告有律師%']:.1f}", f"{mh['2017–2022']:.2f}"],
   [d1.範圍, f"{d1.OR:.1f}", f"{d1['原告有律師時被告有律師%']:.1f}", f"{d1['原告沒律師時被告有律師%']:.1f}", f"{mh['2023–2025']:.2f}"]], [32, 24, 42, 42, 32])
P_("一方有律師時，另一方也有律師的機會高很多。即使在同一案由、同一金額、同一程序內比較，OR 仍約 6 到 7。"
   "可能的解釋（待驗證）：對方請律師後跟進；或案件本身的爭議程度同時讓雙方都請律師。資料無法區分這兩者。這也意味著「單方代理」相對少見，在某些情境集中時值得特別注意。")

H("四、地區差異")
IMG("figF_courts.png", 160)
P_(f"每個法院的實際代理率，和「依該院案由 × 金額 × 程序的組成、套用全國比例」算出的預期代理率相比。比值在 {oe.min():.2f} 到 {oe.max():.2f} 之間，兩期的排序相關為 {rho_c:.2f}（中度穩定）。"
   f"例如臺北原始代理率只有 {cm.loc['臺北地方法院','實際有律師%']:.1f}%，但預期也只有 {cm.loc['臺北地方法院','依案件組成預期%']:.1f}%，主要因為小額欠款案件多。")
B("較低：澎湖、連江、基隆、雲林、金門；較高：臺東、花蓮、橋頭、臺南。",
  "可能的機制（待驗證）：當地律師供給、法律扶助的可及性、各院登錄習慣。資料沒有律師分布或登錄方式的資訊，無法區分。離島法院件數少，比值較不穩定。")

H("五、2017–2022 到 2023–2025 的變化")
T([["指標", "2017–2022 %", "2023–2025 %", "總變化", "案件組成改變", "同類案件內變化", "交互／僅一期出現"]] +
  [[i, f"{r['主分析期%']:.2f}", f"{r['延伸期%']:.2f}", f"{r['總變化(百分點)']:+.2f}", f"{r['案件組成改變']:+.2f}", f"{r['同類案件內變化']:+.2f}", f"{r['交互與只出現一期的類別']:+.2f}"] for i, r in da.iterrows()],
  [24, 22, 22, 20, 26, 28, 30])
P_(f"至少一方有律師的比例上升 {da.loc['至少一方有','總變化(百分點)']:.1f} 個百分點，其中 {da.loc['至少一方有','案件組成改變']:.1f} 來自案件組成改變（延伸期信用卡、借貸等小額欠款案件占比下降），"
   f"同類案件內只增加 {da.loc['至少一方有','同類案件內變化']:.1f}。也就是說，代理率上升主要不是「同樣的案件更常請律師」，而是「案件組成變了」。分解以「案由 × 金額 × 程序」為單位。")

H("六、機制假設整理")
T([["樣態", "可能機制（待驗證）", "現有資料的證據", "需要的證據"],
   ["欠款類密集度低", "標的小、爭議少；原告多為機構，可能自行處理", "金額梯度；4A 中原告近乎全勝", "判決中原告類型、被告是否到庭"],
   ["物權財產類偏原告", "起訴方需要整理產權與分割方案；被告人數多", "Ds 0.7–0.8，兩期穩定", "判決中的共有人數、是否有鑑定"],
   ["醫療、保險偏被告", "被告為醫院或保險公司，常態委任律師", "Ds 為負；Lift 7 倍", "判決中被告類型、是否為重複當事人"],
   ["高額雙方皆有", "標的大、爭點複雜；對方請律師後跟進", "金額梯度；兩造相依 OR 約 6–7", "判決中的委任時點、爭點數"],
   ["地區差異", "律師供給、法律扶助、登錄習慣", "O/E 0.79–1.16，兩期相關 0.70", "各地律師數、法扶資料、登錄方式"]], [28, 52, 44, 48], fs=8.2)

H("七、質性研究準備")
P_(f"已依 8 種樣態各隨機抽出 10 件 2017–2022 年的案件（共 {len(qs)} 件，固定亂數種子可重現），存在 <b>4B_6_質性抽樣清單與編碼表.csv</b>。每件附法院、民國年、字別、號，可在司法院裁判書查詢系統查到判決。")
T([["樣態", "母體件數"]] + [[k, n(g.該樣態總件數.iloc[0])] for k, g in qs.groupby("樣態")], [130, 42])
h("編碼欄位（清單中已預留空欄）")
T([["欄位", "填寫方式"], ["原告類型、被告類型", "自然人／公司／金融機構／醫療機構／保險公司／政府機關／其他"], ["是否提及法律扶助", "是／否（判決書中是否出現法律扶助相關字樣）"],
   ["律師在爭點中的角色", "簡述律師主張的重點，例如提出時效抗辯、鑑定聲請"], ["請律師的可能原因", "依判決內容推測，例如標的大、對造為機構、爭點複雜"], ["備註", "其他觀察"]], [44, 128])
B("建議兩位組員各自編碼同一批案件，再比較一致程度；不一致的地方討論後定案。",
  "判決書可能有遮蔽的個資，只記錄類型，不要抄錄姓名。",
  "10 件只能用來產生與檢查假設，不能推論比例。")
H("八、交付")
T([["檔案（stage4B/）", "內容"], ["4B_1_案由配置類型.csv、4B_1b_專業配置類型.csv", "密集度、方向、OR、多標籤，兩期類型"], ["4B_1c_主表條件多標籤.csv", "E5 主表 185 個條件的配置標籤"],
   ["4B_2_金額梯度.csv、4B_2b_金額整體.csv", "各案由內金額與代理率"], ["4B_3_兩造相依.csv、4B_MH_OR.txt", "整體與各案由 OR、控制後 OR"],
   ["4B_4_法院標準化.csv", "各法院實際與預期代理率"], ["4B_5_時間變化分解.csv", "兩期變化拆解"], ["4B_6_質性抽樣清單與編碼表.csv", "80 件待讀判決與編碼欄位"]], [70, 102])
def foot(c, d):
    c.setFont("U", 8.5); c.setFillColor(colors.HexColor("#777777")); c.drawRightString(A4[0] - 18 * mm, 11 * mm, str(d.page)); c.drawString(18 * mm, 11 * mm, "階段 4B：法律資源配置（未經獨立驗證）")
SimpleDocTemplate(str(O / "4B_報告.pdf"), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=19 * mm, title="階段 4B").build(S, onFirstPage=foot, onLaterPages=foot)
