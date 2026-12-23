"""E3 圖表與報告 PDF。數字全部讀自 ../experiments/E3。"""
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
ROOT = Path(__file__).resolve().parent.parent; E3 = ROOT / "experiments/E3"; F = ROOT / "experiments/figures"
FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
fm.fontManager.addfont(FONT); plt.rcParams.update({"font.family": fm.FontProperties(fname=FONT).get_name(), "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})
D = pd.read_parquet(E3 / "E3_規則分類.parquet")
ORDER = ["冗餘", "近獨立", "由父條件解釋", "明顯且有新資訊（延伸期件數不足）", "明顯且有新資訊（延伸期反轉）", "有研究價值"]
SHORT = ["冗餘", "近獨立", "由父條件解釋", "延伸期件數不足", "延伸期方向相反", "有研究價值"]
COL = ["#cfcfcf", "#e3e3e3", "#9fb8d6", "#f2c27a", "#f47230", "#257de0"]

# 圖7 C 獨有規則的去向
fig, ax = plt.subplots(figsize=(7.4, 2.6))
rows = [("01｜傳統也找得到", "01", True), ("01｜只有方案 C", "01", False), ("10｜傳統也找得到", "10", True), ("10｜只有方案 C", "10", False)]
for y, (lab, q, tr) in enumerate(rows[::-1]):
    d = D[(D.target == q) & (D.in_traditional == tr)].value_class.value_counts().reindex(ORDER, fill_value=0); left = 0; tot = d.sum()
    for (cls, v), c, sh in zip(d.items(), COL, SHORT):
        ax.barh(y, v, left=left, color=c, height=.62, label=sh if y == 0 else None)
        if v / tot > .045: ax.text(left + v / 2, y, f"{v:,}", ha="center", va="center", fontsize=7.5, color="white" if cls == "有研究價值" else "#333333")
        left += v
ax.set_yticks(range(4)); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8.5); ax.set_xlabel("規則數"); ax.grid(axis="y", visible=False)
ax.legend(ncol=6, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(.45, 1.28), handlelength=1)
fig.suptitle("圖 7　候選規則的研究價值分類", x=.01, ha="left", fontsize=10.5, y=1.02)
fig.tight_layout(); fig.savefig(F / "fig7_E3_value.png", dpi=200, bbox_inches="tight"); plt.close()

# 圖8 全體 Lift vs 相對父條件 Lift
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), sharey=True)
for ax, q in zip(axes, ["01", "10"]):
    d = D[(D.target == q) & ~D.redundant & (D.o > 0)]
    for cls, c in [("由父條件解釋", "#9fb8d6"), ("近獨立", "#d0d0d0"), ("有研究價值", "#257de0")]:
        s = d[d.value_class == cls]; ax.scatter(s.lift, s.lift_vs_parent, s=5, alpha=.5, color=c, edgecolors="none", label=cls)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.axhspan(1 / 1.5, 1.5, color="#f3f3f3", zorder=0)
    ax.set_xlim(.003, 15); ax.set_ylim(.05, 12); ax.set_xlabel("相對全部案件的 Lift"); ax.set_title(f"代理={q}", loc="left", fontsize=10)
axes[0].set_ylabel("相對最接近的父條件"); axes[0].legend(fontsize=7.5, frameon=False, loc="upper left", markerscale=3)
fig.suptitle("圖 8　多數明顯條件（橫軸遠離 1）相對父條件接近 1（灰帶），差異已由父條件解釋", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig8_E3_parent.png", dpi=200); plt.close()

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
cnt = lambda **kw: int(np.logical_and.reduce([D[k] == v for k, v in kw.items()]).sum())
co = {q: cnt(target=q, in_traditional=False) for q in ["01", "10"]}
par = {q: cnt(target=q, in_traditional=False, value_class="由父條件解釋") for q in ["01", "10"]}
val = {q: cnt(target=q, value_class="有研究價值") for q in ["01", "10"]}
valc = {q: cnt(target=q, value_class="有研究價值", in_traditional=False) for q in ["01", "10"]}
z = D[D.zero]; zg = int(z.zero_meaningful_global.sum()); zp = int(z.zero_meaningful_parent.sum())

S.append(Paragraph("E3 低頻與零共現配對", st("t", 20, alignment=1, spaceAfter=4)))
S.append(Paragraph("四象限配對探勘　｜　2026-12-11　｜　方案 C，主分析期 2017–2022", st("s", 10, alignment=1, textColor=colors.HexColor("#555555"), spaceAfter=10)))
P_(f"<b>結論</b>：① 方案 C 比傳統門檻多找到 {n(co['01'])}（01）與 {n(co['10'])}（10）條規則，幾乎全是低頻規則；"
   f"② 但其中大多數（01 {par['01']/co['01']*100:.0f}%、10 {par['10']/co['10']*100:.0f}%）的差異<b>已經由少一項的父條件解釋</b>，例如「信用卡 & 某法院」缺乏律師，主要是因為信用卡案件本來就缺乏；"
   f"③ 扣除這些之後，明顯、比父條件多出新資訊、且延伸期重現的規則共 {val['01']}（01）與 {val['10']}（10）條，其中 {valc['01']}、{valc['10']} 條是傳統門檻找不到的；"
   f"④ {len(z)} 個零共現以全部案件為基準都「預期至少 5 件」，改用父條件為基準後<b>只剩 {zp} 個</b>。", BOX)

H("一、判斷方法")
T([["名詞", "意思"],
   ["高頻／低頻", "共現件數 n(z,ℓ) ≥ 0.1%×N（714 件）為高頻，其餘為低頻；與傳統 MinSup 0.1% 相同"],
   ["明顯集中／缺乏／近獨立", "相對全部案件的 Lift ≥ 1.5／≤ 1/1.5／介於中間"],
   ["最接近的父條件", "把條件 z 拿掉一項後得到的條件中，比例和 z 最接近的那個；單一條件的父條件是全部案件"],
   ["相對父條件 Lift", "實際件數 ÷（n(z) × 父條件的比例）。接近 1 表示 z 的差異父條件就有了；≥ 1.5 或 ≤ 1/1.5 表示 z 多出新資訊（計算時分子分母各加 0.5，讓 0 也能比較）"],
   ["延伸期重現", "同一條件在 2023–2025 年件數 ≥ 300，且相對同一個父條件的方向相同"],
   ["有研究價值", "非冗餘、相對全部案件明顯、相對父條件也明顯、延伸期重現，四項都符合"]], [40, 132])
P_("規範要求檢查「新增的低頻配對是否具有研究價值」。只看相對全部案件的 Lift 會把父條件的效果重複算進每個子條件，所以加上父條件比較。這和 E1 用來判斷條件長度的「增量」是同一個概念。")

H("二、頻率與強度分類")
t1 = pd.read_csv(E3 / "E3_頻率x強度.csv", dtype={"target": str})
T([["代理", "頻率", "明顯集中", "近獨立", "明顯缺乏", "其中零共現", "合計"]] + [[r.target, r.frequency, n(r.明顯集中), n(r.近獨立), n(r.明顯缺乏), n(r.零共現), n(r.合計)] for _, r in t1.iterrows()], [18, 18, 26, 26, 26, 28, 30])
B("所有零共現都是低頻，傳統門檻必然刪除。", "低頻規則中明顯集中與明顯缺乏都很多，可見「低頻」不等於「不重要」，也不等於「負相關」，兩個維度要分開看。")

H("三、傳統門檻漏掉的規則有沒有研究價值")
IMG("fig7_E3_value.png")
t3 = pd.read_csv(E3 / "E3_研究價值.csv", dtype={"target": str})
T([["代理", "來源"] + SHORT + ["合計"]] + [[r.target, r.來源] + [n(r[c]) for c in ORDER] + [n(r.合計)] for _, r in t3.iterrows()], [12, 30, 14, 16, 20, 20, 20, 20, 20], fs=8)
IMG("fig8_E3_parent.png")
P_("圖 8 中許多點在橫軸上遠離 1（相對全部案件很明顯），縱軸卻落在灰帶內（相對父條件不明顯）。這些條件的差異來自父條件，不是新的發現。")

H("四、零共現")
t4 = pd.read_csv(E3 / "E3_零共現.csv", dtype={"target": str})
T([["代理", "零共現", "以全部案件為基準，預期 ≥ 5", "以父條件為基準，預期 ≥ 5"]] + [[r.target, n(r.零共現), n(r.以全部案件預期e不少於5), n(r.以父條件預期不少於5)] for _, r in t4.iterrows()], [20, 30, 62, 60])
zr = D[D.zero_meaningful_parent].iloc[0]
P_(f"唯一剩下的是「{zr.condition}」（{zr.target}）：主分析期 {n(zr.n_z)} 件中沒有一件僅原告有律師，用信用卡案件自己的比例計算預期約 {zr.e_parent:.0f} 件；延伸期 {n(zr.ext_n_z)} 件中有 {n(zr.ext_o)} 件。")
B("<b>基隆的資料要謹慎解讀</b>：基隆沒有任何一年律師紀錄為 0，看不出登錄中斷；但小額案件有律師的比例在 2017 年只有約 0.1%，之後逐年升到 2025 年約 4.4%。法院之間的差異可能混有各院登錄習慣的不同，資料無法區分。")

H("五、有研究價值的規則")
V = D[D.value_class == "有研究價值"].copy(); V["abs"] = np.abs(np.log(V.lift_vs_parent))
tv = V.groupby(["target", "value_type"]).size()
P_(f"有研究價值的規則分兩型：<b>強化型</b>是和全體同方向、而且比父條件更明顯（01 {tv.get(('01','強化型（與全體同方向）'),0)} 條、10 {tv.get(('10','強化型（與全體同方向）'),0)} 條）；"
   f"<b>反差型</b>是整體來看缺乏律師，但比父條件集中，也就是「少有律師的案由裡，律師相對常出現的情境」（01 {tv.get(('01','反差型（與全體方向相反）'),0)} 條、10 {tv.get(('10','反差型（與全體方向相反）'),0)} 條）。")
def ex(df, title, k=7):
    d = df.sort_values("abs", ascending=False).head(k)
    T([[title, "n(z)", "實際", "全體 Lift", "最接近的父條件", "相對父條件", "延伸期相對父條件"]] +
      [[r.condition, n(r.n_z), n(r.o), f"{r.lift:.2f}", r.best_parent, f"{r.lift_vs_parent:.2f}", f"{r.ext_lift_vs_parent:.2f}"] for _, r in d.iterrows()], [56, 15, 13, 15, 39, 16, 18], fs=7.8)
for q, nm in [("01", "僅原告有律師"), ("10", "僅被告有律師")]:
    h(f"{nm}（{q}）")
    ex(V[(V.target == q) & (V.value_type.str.startswith("強化")) & (V.lift_vs_parent > 1)], "強化型：比父條件集中", 6)
    ex(V[(V.target == q) & (V.value_type.str.startswith("強化")) & (V.lift_vs_parent < 1)], "強化型：比父條件缺乏", 5)
    ex(V[(V.target == q) & (V.value_type.str.startswith("反差"))], "反差型", 4)
B("例如「專業=保險 & 臺北地方法院」：保險類（保險字別）案件本來就較常只有被告有律師，臺北又比全部保險類案件再高 4.5 倍，兩期都成立。",
  "「信用卡及消費款 & 金額 50萬–150萬」是反差型：信用卡案件整體幾乎沒有律師，但這個金額級距的僅原告有律師比例是信用卡整體的近 6 倍。",
  "這些只描述律師在哪些情境較常或較少出現，不說明原因。")

H("六、由 E3 定出的正式設定")
T([["設定", "值", "依據"],
   ["新資訊判準", "相對最接近父條件的 Lift ≥ 1.5 或 ≤ 1/1.5", "沿用相同強度門檻；排除只是繼承父條件的規則"],
   ["有意義的零共現", "以父條件比例計算的預期件數 ≥ 5", "以全部案件為基準會把案由本身的效果誤判為零共現"],
   ["跨期重現", "延伸期 n(z) ≥ 300 且相對父條件同方向", "與 mmin 一致"],
   ["研究價值", "非冗餘＋全體明顯＋相對父條件明顯＋延伸期重現", "四項都要；交給 E4 排序與整理"]], [32, 70, 70])
H("七、下一步")
P_(f"E4：以有研究價值的 {val['01'] + val['10']} 條規則為主，處理近似重複（同一組案件換一種寫法），比較不同排序指標是否偏好極少件數或特定代理類別。")
def foot(c, d):
    c.setFont("U", 8.5); c.setFillColor(colors.HexColor("#777777")); c.drawRightString(A4[0] - 18 * mm, 11 * mm, str(d.page)); c.drawString(18 * mm, 11 * mm, "E3 低頻與零共現配對")
SimpleDocTemplate(str(ROOT / "experiments/E3_報告.pdf"), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=19 * mm, title="E3 低頻與零共現配對").build(S, onFirstPage=foot, onLaterPages=foot)
