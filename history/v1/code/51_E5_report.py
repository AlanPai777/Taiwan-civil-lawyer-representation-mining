"""E5 圖表、報告 PDF、正式主表欄位說明。數字讀自 ../experiments/E5 與 ../results。"""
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
ROOT = Path(__file__).resolve().parent.parent; E5 = ROOT / "experiments/E5"; RES = ROOT / "results"; F = ROOT / "experiments/figures"
FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
fm.fontManager.addfont(FONT); plt.rcParams.update({"font.family": fm.FontProperties(fname=FONT).get_name(), "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
T = pd.read_parquet(RES / "四象限配對主表.parquet"); RE = pd.read_csv(RES / "規則評估表.csv", dtype={"target": str})
Y = pd.read_csv(RES / "逐年四象限計數.csv"); M = pd.read_parquet(ROOT / "data/cases_M.parquet", columns=["end_year", "quadrant"])
yb = M.groupby("end_year").quadrant.value_counts(normalize=True).unstack()
cov = pd.read_csv(E5 / "E5_涵蓋聯集.csv", dtype={"代理": str})

# 圖10 逐年 Lift
fig, ax = plt.subplots(figsize=(7.2, 3.5)); ends = []; top = 0
for cond, q, c, lab in [("專業=醫療", "10", C2, "醫療 ⇒ 僅被告"), ("案由=保險事件", "10", C4, "保險事件 ⇒ 僅被告"), ("案由=分割共有物", "01", C1, "分割共有物 ⇒ 僅原告"), ("案由=抵押權", "01", C3, "抵押權 ⇒ 僅原告")]:
    d = Y[Y.condition == cond].set_index("end_year"); l = (d[f"n{q}"] / d.n_z) / yb.loc[d.index, q]
    ax.plot(l.index, l.values, marker="o", ms=4, lw=2, color=c); ends.append([l.iloc[-1], lab, c]); top = max(top, l.max())
ends.sort(key=lambda e: e[0]); gap = top * .07
for i in range(1, len(ends)):
    if ends[i][0] - ends[i - 1][0] < gap: ends[i][0] = ends[i - 1][0] + gap
for yv, lab, c in ends: ax.text(2025.15, yv, lab, color=c, va="center", fontsize=8.5)
ax.axhline(1, color="#555555", lw=1, ls="--"); ax.axvspan(2022.5, 2025.5, color="#f3f3f3", zorder=0)
ax.set_xlim(2016.6, 2027.6); ax.set_ylim(0, top * 1.08); ax.set_xticks(range(2017, 2026)); ax.set_ylabel("Lift（以當年整體為基準）")
ax.set_title("圖 10　四條最強規則的逐年 Lift（灰底為延伸期）", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig10_E5_yearly.png", dpi=200); plt.close()

# 圖11 可比較象限
cm = T.filter(like="可比較_").mean() * 100
fig, ax = plt.subplots(figsize=(7.2, 2.4))
labs = [c.replace("可比較_", "") for c in cm.index]
ax.barh(labs[::-1], cm.values[::-1], color=C1, height=.55)
for y, v in enumerate(cm.values[::-1]): ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=8.5)
ax.set_xlim(0, 100); ax.set_xlabel("可比較的條件 %"); ax.grid(axis="y", visible=False)
ax.set_title("圖 11　四種固定對造比較中，兩組 Mj 件數都 ≥ 30 的條件比例（主分析期）", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig11_E5_comparable.png", dpi=200); plt.close()

# 欄位說明
desc = [("z_id", "條件編號（與 E2 相同）"), ("condition", "案件條件"), ("k", "條件項數"), ("rules", "此條件被選為精選規則的規則編號"),
        ("targets", "被選中的代理類別"), ("types", "規則類型：強化型・集中／強化型・缺乏／反差型"),
        ("{p}_n_z", "條件件數（main＝2017–2022，ext＝2023–2025）"), ("{p}_n{q}", "該象限件數（第一碼被告、第二碼原告）"),
        ("{p}_p{q}", "該象限比例"), ("{p}_lift{q}", "該象限比例 ÷ 同期整體比例"), ("{p}_delta{q}", "該象限比例 − 同期整體比例"),
        ("{p}_D", "方向不對稱 D＝p01 − p10"), ("{p}_Ds", "Ds＝(n01 − n10)/(n01 + n10)；無單方代理時為空"),
        ("{p}_OR、{p}_OR_status", "兩造代理相依 OR＝n11·n00/(n10·n01) 與狀態"), ("{p}_phi、{p}_phi_status", "兩造代理相關 Phi 與狀態"),
        ("context", "法律情境：條件由哪些特徵組成"), ("has_court", "條件是否含特定法院"), ("Ds_all_main", "主分析期整體 Ds"),
        ("asymmetry", "方向性：比整體更偏原告／更偏被告（Ds 差 > 0.1）／相近"),
        ("可比較_…", "固定對造代理狀態時，兩組 Mj 件數都 ≥ 30（可供主軸 A 比較勝敗）"), ("可比較組數", "四種比較中可行的數目")]
pd.DataFrame(desc, columns=["欄位", "說明"]).to_csv(RES / "四象限配對主表_欄位說明.csv", index=False, encoding="utf-8-sig")

# ===== PDF =====
pdfmetrics.registerFont(TTFont("U", FONT)); BLUE = colors.HexColor("#1b5fae")
def st(n, s, **k): k.setdefault("leading", s * 1.65); return ParagraphStyle(n, fontName="U", fontSize=s, wordWrap="CJK", **k)
BODY = st("b", 10.2, spaceAfter=4); BUL = st("l", 10.2, leftIndent=13, bulletIndent=2, spaceAfter=2)
H1 = st("h1", 14.5, spaceBefore=12, spaceAfter=5, textColor=BLUE, keepWithNext=1); H2 = st("h2", 11.5, spaceBefore=8, spaceAfter=3, keepWithNext=1)
BOX = st("x", 10.2, backColor=colors.HexColor("#eef4fc"), borderPadding=7, leftIndent=7, rightIndent=7, spaceBefore=4, spaceAfter=10)
S = []; P_ = lambda t, s=BODY: S.append(Paragraph(t, s)); H = lambda t: S.append(Paragraph(t, H1)); h = lambda t: S.append(Paragraph(t, H2))
def B(*xs):
    for x in xs: S.append(Paragraph(x, BUL, bulletText="•"))
def TB(rows, w, fs=8.6):
    cs = st("c", fs, leading=fs * 1.5)
    t = Table([[Paragraph(str(c), cs) for c in r] for r in rows], colWidths=[x * mm for x in w], repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .5, colors.HexColor("#bbbbbb")), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef4fc")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2)]))
    S.extend([t, Spacer(1, 6)])
def IMG(f, w=172):
    a = plt.imread(F / f); S.extend([Image(str(F / f), width=w * mm, height=w * mm * a.shape[0] / a.shape[1]), Spacer(1, 6)])
n = lambda x: f"{int(x):,}" if pd.notna(x) else "—"
stab = RE.逐年穩定.value_counts(); robust = RE[RE.逐年穩定.isin(["每年同方向", "僅一年例外"])]
cmp4 = int((T.可比較組數 == 4).sum())

S.append(Paragraph("E5 配對品質與正式四象限配對主表", st("t", 19, alignment=1, spaceAfter=4)))
S.append(Paragraph("四象限配對探勘　｜　2026-12-11　｜　精選規則回全部案件重算", st("s", 10, alignment=1, textColor=colors.HexColor("#555555"), spaceAfter=10)))
P_(f"<b>結論</b>：① {len(RE)} 條精選規則對應 {len(T)} 個不同條件；以另一套程式逐案重算，四象限件數與 E2 <b>完全一致</b>；"
   f"② 逐年檢查相對父條件的方向，{stab.get('每年同方向', 0)} 條每年同方向、{stab.get('僅一年例外', 0)} 條只有一年例外，{stab.get('多年不一致', 0)} 條多年不一致（多數含特定法院），"
   f"正式結果採用前兩類共 <b>{len(robust)} 條</b>；③ {cmp4} 個條件在四種固定對造比較中都有足夠的 Mj 件數，可直接交給司法結果分析；④ 正式主表與欄位說明放在 results/。", BOX)

H("一、重算核對")
P_("E5 不使用 E2 的計數程式，直接在 cases_M.parquet 逐案篩選每個條件、重新計數兩期四象限，並與 E2 結果逐格比對，全部一致；每個條件四象限加總等於 n(z)；OR 與 Phi 在全部條件都可計算，沒有退化值。")

H("二、規則數、條件數與涵蓋聯集")
TB([["代理", "類型", "規則數", "涵蓋案件（主分析期）", "涵蓋 %", "涵蓋的該代理案件 %"]] +
   [[r.代理, r.類型, n(r.規則數), n(r["涵蓋案件（主分析期）"]), r["涵蓋%"], (r["占全部01%"] if r.代理 == "01" else r["占全部10%"] if r.代理 == "10" else "—")] for _, r in cov.iterrows()], [18, 30, 20, 40, 22, 42])
B("涵蓋以<b>案件聯集</b>計算（同一件案件被多條規則涵蓋只算一次），不加總 Support。",
  f"強化型・集中的規則涵蓋了 88.6%（01）與 93.2%（10）的單方代理案件；也就是說，絕大多數單方代理案件都落在至少一個「單方代理特別集中」的情境裡。",
  "反差型只涵蓋少數案件，屬於細部情境，適合用來說明例外。")

H("三、逐年穩定")
IMG("fig10_E5_yearly.png", 165)
ts = pd.read_csv(E5 / "E5_逐年穩定.csv", dtype={"target": str})
TB([["代理", "類型", "每年同方向", "僅一年例外", "多年不一致"]] + [[str(r.target).zfill(2), r.類型, n(r.每年同方向), n(r.僅一年例外), n(r.多年不一致)] for _, r in ts.iterrows()], [20, 40, 36, 36, 36])
bad = RE[RE.逐年穩定 == "多年不一致"]
P_(f"逐年以當年資料計算「相對父條件」的比值（當年 n(z) ≥ 100 才計），看方向是否與主分析期相同。多年不一致的 {len(bad)} 條中有 {int(bad.has_court.sum())} 條含特定法院，"
   "反差型也較多。這些規則保留在主表並標記，但不列入正式結果。")

H("四、法律情境與方向性")
lx = pd.read_csv(E5 / "E5_法律情境x類型.csv", dtype={"target": str}); cols = [c for c in ["案由為主", "案由＋地區", "專業為主", "專業＋地區", "地區為主", "金額或程序"] if c in lx]
TB([["代理", "類型"] + cols] + [[str(r.target).zfill(2), r.類型] + [n(r[c]) for c in cols] for _, r in lx.iterrows()], [16, 32] + [21] * len(cols), fs=8.2)
B("<b>強化型・集中</b>以案由與專業為主：僅原告集中在物權與財產分配（分割共有物、抵押權、所有權），僅被告集中在專業領域（醫療、保險、消費、勞動）。",
  "<b>強化型・缺乏</b>與<b>反差型</b>有很多「案由＋地區」，代表同一案由在不同法院的代理樣態不同。這部分可能混有各院登錄習慣的差異，解讀要保守。")
ad = pd.read_csv(E5 / "E5_方向性.csv")
P_("方向性以 Ds 比較：主分析期整體 Ds 為 " + f"{T.Ds_all_main.iloc[0]:.2f}（單方代理中僅原告較多）。" +
   "；".join(f"{r.asymmetry} {r.條件數} 個條件" for _, r in ad.iterrows()) + "（與整體差 0.1 以上才算偏向）。")

H("五、可比較象限（交給司法結果分析）")
IMG("fig11_E5_comparable.png", 165)
cp = pd.read_csv(E5 / "E5_可比較象限.csv")
P_("依規範第 07 節，固定一方的代理狀態，比較另一方有無律師時的結果比例。每個條件在 Mj（實體勝敗子樣本）內重新計算四象限件數與三種結果件數，兩組都 ≥ 30 件才標為可比較。"
   + "可比較組數分布：" + "、".join(f"{r.可比較組數} 組 {r.條件數} 個" for _, r in cp.iterrows()) + "。")
B("「固定被告無律師、比較原告有無律師」最常可行（84%），因為 00 與 01 是最大的兩個象限。",
  "比例差只描述關聯，不是律師的效果；Simpson's Paradox 的檢查由司法結果分析負責。")

H("六、正式結果：逐年穩健的規則（各類前 5）")
for q, nm in [("01", "僅原告有律師"), ("10", "僅被告有律師")]:
    h(f"{nm}（{q}）")
    for t in ["強化型・集中", "強化型・缺乏", "反差型"]:
        d = robust[(robust.target == q) & (robust.類型 == t)].sort_values("conservative", ascending=False).head(5)
        TB([[t, "n(z)", "比例", "父條件", "相對父條件", "延伸期", "逐年"]] +
           [[r.condition, n(r.n_z), f"{r.o / r.n_z * 100:.1f}%", r.best_parent, f"{r.lift_vs_parent:.2f}", f"{r.ext_lift_vs_parent:.2f}", f"{int(r.同方向年數)}/{int(r.有效年數)}"] for _, r in d.iterrows()],
           [56, 15, 14, 42, 17, 14, 12], fs=7.8)

H("七、交付檔案（results/）")
TB([["檔案", "內容"], ["四象限配對主表.csv／.parquet", f"{len(T)} 個條件各一列：兩期四象限件數、比例、Lift、Δ、D、Ds、OR、Phi、法律情境、方向性、可比較標記"],
    ["四象限配對主表_欄位說明.csv", "每個欄位的意思"], ["規則評估表.csv", f"{len(RE)} 條規則：父條件、相對父條件、延伸期、逐年穩定、類型、排名"],
    ["可比較象限_Mj結果計數.csv", "每個條件 × 期間 × 象限的 Mj 件數與原告勝訴、勝敗互見、原告敗訴件數"], ["逐年四象限計數.csv", "每個條件 2017–2025 每年的四象限件數"]], [56, 116])
H("八、下一步")
P_("E6：綜合 E0–E5 判斷全量方案是否足夠、是否需要抽樣。依目前證據，全量計算只需數秒且沒有資源瓶頸，預期結論是不需要抽樣；E6 會正式記錄這個判斷與依據。")
def foot(c, d):
    c.setFont("U", 8.5); c.setFillColor(colors.HexColor("#777777")); c.drawRightString(A4[0] - 18 * mm, 11 * mm, str(d.page)); c.drawString(18 * mm, 11 * mm, "E5 配對品質與正式四象限配對主表")
SimpleDocTemplate(str(ROOT / "experiments/E5_報告.pdf"), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=19 * mm, title="E5").build(S, onFirstPage=foot, onLaterPages=foot)
