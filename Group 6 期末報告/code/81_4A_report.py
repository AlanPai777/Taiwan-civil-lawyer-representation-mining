"""階段 4A 圖表與報告 PDF。數字讀自 ../stage4A。"""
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
ROOT = Path(__file__).resolve().parent.parent; O = ROOT / "stage4A"; F = O / "figures"; F.mkdir(exist_ok=True)
FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
fm.fontManager.addfont(FONT); plt.rcParams.update({"font.family": fm.FontProperties(fname=FONT).get_name(), "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
mn = pd.read_csv(O / "4A_1_主比較.csv"); sd = pd.read_csv(O / "4A_2_分層方式.csv"); rb = pd.read_csv(O / "4A_3_穩健性.csv"); cz = pd.read_csv(O / "4A_4_條件層級.csv"); dh = pd.read_csv(O / "4A_5_難案假設.csv")
LAB = {"q01−q00": "原告有 vs 沒律師\n（被告沒律師）→ 原告全勝", "q11−q10": "原告有 vs 沒律師\n（被告有律師）→ 原告全勝",
       "q10−q00": "被告有 vs 沒律師\n（原告沒律師）→ 被告全勝", "q11−q01": "被告有 vs 沒律師\n（原告有律師）→ 被告全勝"}
ORD = ["q01−q00", "q11−q10", "q10−q00", "q11−q01"]
pm = mn[mn.結果.isin(["原告全勝", "被告全勝"])]

# 圖 A：原始 vs 調整
fig, ax = plt.subplots(figsize=(7.4, 3.6)); ys = np.arange(4)[::-1]
for off, per, mk in [(.15, "2017–2022", "o"), (-.15, "2023–2025", "s")]:
    d = pm[pm.期間 == per].set_index("比較").loc[ORD]
    ax.scatter(d.原始差距 * 100, ys + off, marker=mk, facecolors="white", edgecolors="#777777", s=40, zorder=3, label=f"{per} 原始")
    ax.scatter(d.調整後差距 * 100, ys + off, marker=mk, color=C1 if per == "2017–2022" else C2, s=45, zorder=4, label=f"{per} 調整後")
    for y, a, b in zip(ys + off, d.原始差距 * 100, d.調整後差距 * 100): ax.annotate("", (b, y), (a, y), arrowprops=dict(arrowstyle="->", color="#bbbbbb", lw=1))
ax.axvline(0, color="#555555", lw=1); ax.set_yticks(ys); ax.set_yticklabels([LAB[k] for k in ORD], fontsize=8.2); ax.set_xlabel("比例差（百分點）；正值＝有律師那組較高")
ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, -.42)); ax.grid(axis="y", visible=False)
ax.set_title("圖 A　四組比較：原始差距（空心）→ 控制案由、金額、程序後（實心）", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "figA_contrasts.png", dpi=200, bbox_inches="tight"); plt.close()

# 圖 B：分層方式
order = ["不分層", "只分金額", "只分程序", "只分法院", "只分案由", "案由×金額×程序（主）", "再加法院"]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
for ax, k, c in [(axes[0], "q01−q00", C1), (axes[1], "q10−q00", C2)]:
    d = sd[sd.比較 == k].set_index("分層").loc[order]
    ax.barh(range(len(order))[::-1], d.差距 * 100, color=c, height=.6)
    for y, v in zip(range(len(order))[::-1], d.差距 * 100): ax.text(v + (1 if v >= 0 else -1), y, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax.axvline(0, color="#555555", lw=1); ax.set_title(LAB[k].replace("\n", ""), fontsize=8.6, loc="left"); ax.grid(axis="y", visible=False)
    ax.set_xlim(-34, 8) if k == "q01−q00" else ax.set_xlim(0, 48)
axes[0].set_yticks(range(len(order))[::-1]); axes[0].set_yticklabels(order, fontsize=8.2)
fig.suptitle("圖 B　用不同方式分層後的差距（百分點，2017–2022）：案由解釋了最多", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "figB_strata.png", dpi=200); plt.close()

# 圖 C：條件層級兩期比較
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for k, c in zip(ORD, [C1, C3, C2, C4]):
    d = cz[(cz.比較 == k) & cz.延伸期可比較]
    ax.scatter(d.差距 * 100, d.延伸期差距 * 100, s=14, alpha=.6, color=c, edgecolors="none", label=LAB[k].replace("\n", ""))
ax.axhline(0, color="#999999", lw=.8); ax.axvline(0, color="#999999", lw=.8); ax.plot([-60, 60], [-60, 60], color="#555555", ls="--", lw=1)
ax.set_xlim(-60, 60); ax.set_ylim(-60, 60); ax.set_xlabel("2017–2022 差距（百分點）"); ax.set_ylabel("2023–2025 差距")
ax.legend(fontsize=7.2, frameon=False, loc="upper left"); ax.set_title("圖 C　E5 主表各條件內的差距：兩期比較（虛線＝兩期相同）", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "figC_conditions.png", dpi=200); plt.close()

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
pp = lambda x: f"{x * 100:+.1f}" if pd.notna(x) else "—"; pc = lambda x: f"{x * 100:.1f}%"; n = lambda x: f"{int(x):,}"
g = lambda per, k, y: mn[(mn.期間 == per) & (mn.比較 == k) & (mn.結果 == y)].iloc[0]
r = lambda per, v, d, k: rb[(rb.期間 == per) & (rb.版本 == v) & (rb.勝負定義 == d) & (rb.比較 == k)].iloc[0].調整後差距
a1, a2 = g("2017–2022", "q10−q00", "被告全勝"), g("2017–2022", "q01−q00", "原告全勝")
cs = cz.groupby("比較").agg(條件數=("差距", "size"), 正=("差距", lambda x: int((x > 0).sum())), 中位數=("差距", "median"), 可=("延伸期可比較", "sum"), 同=("延伸期同向", lambda x: int(x.dropna().astype(bool).sum())))

S.append(Paragraph("階段 4A：律師代理與法院結果", st("t", 20, alignment=1, spaceAfter=4)))
S.append(Paragraph("實體勝敗子樣本 Mj　｜　2026-12-11　｜　發現：2017–2022，檢查：2023–2025", st("s", 10, alignment=1, textColor=colors.HexColor("#555555"), spaceAfter=10)))
P_(f"<b>結論</b>：① <b>被告有律師</b>和較高的被告全勝率有穩定關聯：原告沒律師時，控制案由、金額、程序後差 {pp(a1.調整後差距)} 個百分點（延伸期 {pp(g('2023–2025','q10−q00','被告全勝').調整後差距)}），原告有律師時差 {pp(g('2017–2022','q11−q01','被告全勝').調整後差距)}；各種定義與版本都同方向，約 96% 以上的層別也同方向。"
   f"② <b>原告有律師</b>時，原始差距 {pp(a2.原始差距)} 個百分點，控制後只剩 {pp(a2.調整後差距)}，約八成五來自案件組成不同（主要是案由）；而且原告有律師時「勝敗互見」較多，若部分勝訴也算贏，差距變成 {pp(r('2017–2022','主版本','至少部分勝訴','q01−q00'))}。"
   f"③ 四組比較都<b>沒有 Simpson's Paradox 式的方向反轉</b>，但原告端的差距大幅縮小。④ 〈思路架構〉的難案假設在預設門檻下不成立。", BOX)
P_("<b>重要</b>：以下比例差都是<b>觀察到的關聯</b>，不是律師的效果。會請律師的人，案件可能本來就不同（例如被告有理由才請律師），資料無法區分。依規範，完整母體的精確計數沒有抽樣誤差，所以不做 p 值，改用跨期重現與層別一致性判斷穩定性。", WARN)

H("一、比較方法")
T([["代號", "固定", "比較", "主要結果"], ["q01−q00", "被告沒律師", "原告有律師 vs 原告沒律師", "原告全勝率"], ["q11−q10", "被告有律師", "原告有律師 vs 原告沒律師", "原告全勝率"],
   ["q10−q00", "原告沒律師", "被告有律師 vs 被告沒律師", "被告全勝率"], ["q11−q01", "原告有律師", "被告有律師 vs 被告沒律師", "被告全勝率"]], [24, 30, 66, 52])
B("母體：Mj（恰有一種實體結果的案件），2017–2022 年 623,640 件、2023–2025 年 311,645 件。",
  "全勝：原告全勝＝「勝訴」、被告全勝＝「敗訴」；勝敗互見另外列。穩健性版本把勝敗互見同時算入雙方（至少部分勝訴）。",
  f"<b>調整後差距</b>：在「案由 × 金額 × 程序」相同的層別內比較，兩組各至少 30 件的層別才採用，再依有律師那組的件數加權平均，也就是「和有律師那組同樣組成的案件相比」。")

H("二、主要結果")
IMG("figA_contrasts.png")
T([["期間", "比較", "有律師組 n", "對照組 n", "有律師組", "對照組", "原始差距", "調整後", "涵蓋 %", "層別同向 %"]] +
  [[x.期間, x.比較, n(x.n_有律師組), n(x.n_對照組), pc(x.有律師組比例), pc(x.對照組比例), pp(x.原始差距), pp(x.調整後差距), f"{x['涵蓋有律師組%']:.0f}", f"{x['與調整後同向的層（加權）%']:.0f}"]
   for _, x in pm.iterrows()], [20, 17, 18, 18, 17, 16, 17, 16, 14, 19], fs=7.9)
B("「層別同向 %」是調整後差距方向相同的層別占比（依有律師組件數加權）。被告端兩組都在 95% 以上；原告端只有 50–70%，代表不同案件類型的方向不一致。",
  "原告端：原告有律師時，勝敗互見明顯較多（被告沒律師時，調整後 " + pp(g("2017–2022", "q01−q00", "勝敗互見").調整後差距) + " 個百分點），也就是比較常「贏一部分」，而不是「全贏」。")

H("三、Simpson's Paradox 檢查")
IMG("figB_strata.png")
P_(f"Simpson's Paradox 指的是：整體看起來是一個方向，分組後卻是相反方向。四組比較中，原始差距和調整後差距的方向都相同，所以<b>沒有方向反轉</b>。"
   f"但原告端（q01−q00）的差距從 {pp(a2.原始差距)} 縮到 {pp(a2.調整後差距)}：雙方都沒律師的案件大多是借貸、信用卡，原告本來就幾乎全勝，直接相比會誇大差距。圖 B 顯示，只用案由分層就消除了大部分差距；金額、程序、法院單獨分層效果有限。")
P_("依規範，Simpson's Paradox 的正式識別由專責組員處理；這裡的檢查結果與分層資料可直接交接。", st("n", 9.5, textColor=colors.HexColor("#555555")))

H("四、穩健性")
vs = ["主版本", "排除反訴", "只含單一結果標籤", "排除含其他專業", "分層再加法院"]
rows = [["比較", "勝負定義", "期間"] + vs]
for k in ORD:
    for dfn in ["全勝", "至少部分勝訴"]:
        for per in ["2017–2022", "2023–2025"]:
            rows.append([k, dfn, per] + [pp(r(per, v, dfn, k)) if not (v == "分層再加法院" and dfn != "全勝") else "—" for v in vs])
T(rows, [17, 22, 20, 20, 20, 24, 24, 24], fs=7.8)
B("被告端（q10−q00、q11−q01）在所有版本都在約 +20 到 +37 個百分點之間（最低 +19.6）。",
  "原告端（q01−q00）用全勝定義是 −4 到 −13，用至少部分勝訴是 +2 左右，方向隨定義改變；q11−q10 在 −3 到 +9 之間，接近 0。")

H("五、不同案件情境的差異（E5 主表的條件）")
IMG("figC_conditions.png", 160)
T([["比較", "可比較條件", "差距為正", "中位數", "延伸期也可比較", "延伸期同向"]] +
  [[k, n(cs.loc[k, "條件數"]), n(cs.loc[k, "正"]), pp(cs.loc[k, "中位數"]), n(cs.loc[k, "可"]), n(cs.loc[k, "同"])] for k in ORD], [26, 28, 26, 26, 34, 32])
P_("在 E5 主表的每個條件內各自比較（兩組各至少 30 件）。被告端幾乎每個條件都是正值，兩期也大多一致。原告端：被告沒律師時（q01−q00）以負值為主，但約兩成條件是正值；被告有律師時（q11−q10）正負都有。顯示原告有律師時的結果因案件類型而異。條件內只固定了條件本身，其他特徵仍未控制，個別條件的數字不宜單獨解讀。完整清單見 4A_4_條件層級.csv。")

H("六、〈思路架構〉假設二：難案假設")
P_("假設：請律師的多是勝負不明朗的案件；若是如此，在不明朗的案件中，原告有律師時的負差距應該縮小。做法：用 2017–2022 年雙方都沒律師的案件，算每個「案由 × 金額」格的原告全勝率，80% 以上或 20% 以下為「一面倒」（預設門檻，分析前決定），其餘為「較不明朗」；再用 2023–2025 年的案件比較。")
T([["門檻", "難度", "比較", "有律師組 n", "有律師組占該類 %", "調整後差距"]] +
  [[x.門檻, x.難度, x.比較, n(x.n_有律師組), f"{x['有律師組占該類%']:.1f}", pp(x.調整後差距)] for _, x in dh.iterrows()], [32, 22, 22, 26, 34, 30])
d80 = dh[(dh.門檻.str.startswith("80")) & (dh.比較 == "q01−q00")].set_index("難度")
B(f"<b>部分成立</b>：較不明朗的案件確實比較常有律師（原告有律師占 {d80.loc['較不明朗','有律師組占該類%']:.1f}%，一面倒只占 {d80.loc['一面倒','有律師組占該類%']:.1f}%）。",
  f"<b>主要推論不成立</b>：預設 80/20 下，較不明朗案件的差距（{pp(d80.loc['較不明朗','調整後差距'])}）沒有比一面倒（{pp(d80.loc['一面倒','調整後差距'])}）小。改用 70/30 才看起來成立，但那是事後換門檻，不能當作支持。")

H("七、可以怎麼寫進報告")
B("「控制案由、金額與程序後，被告有律師的案件，被告全勝的比例高出約 20–29 個百分點，兩個時期一致。」",
  "「原告有律師時，原告全勝的比例較低，但這大多是因為請律師的原告所處的案件類型不同；控制後差距很小，而且原告有律師時較常部分勝訴。」",
  "「我們曾以案件難度解釋原告端的差異，但預先設定的檢驗不支持此解釋。」",
  "避免：「請律師能提高勝訴率」「原告請律師反而不利」——資料無法支持因果說法。")
H("八、交付")
T([["檔案（stage4A/）", "內容"], ["4A_1_主比較.csv", "四組比較 × 兩期：件數、比例、原始與調整後差距、涵蓋率、層別一致性、反轉標記"],
   ["4A_2_分層方式.csv", "各種分層方式下的差距（找出造成差異的特徵）"], ["4A_3_穩健性.csv", "勝負定義、排除反訴、單一標籤、一般案件、加法院分層"],
   ["4A_4_條件層級.csv", "E5 主表每個條件內的四組比較與延伸期"], ["4A_5_難案假設.csv", "思路架構假設二的檢驗"]], [44, 128])
def foot(c, d):
    c.setFont("U", 8.5); c.setFillColor(colors.HexColor("#777777")); c.drawRightString(A4[0] - 18 * mm, 11 * mm, str(d.page)); c.drawString(18 * mm, 11 * mm, "階段 4A：律師代理與法院結果（未經獨立驗證）")
SimpleDocTemplate(str(O / "4A_報告.pdf"), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=19 * mm, title="階段 4A").build(S, onFirstPage=foot, onLaterPages=foot)
