"""E2 圖表與報告 PDF。數字全部讀自 ../experiments/E2。"""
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
ROOT = Path(__file__).resolve().parent.parent; E2 = ROOT / "experiments/E2"; F = ROOT / "experiments/figures"
FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
fm.fontManager.addfont(FONT); plt.rcParams.update({"font.family": fm.FontProperties(fname=FONT).get_name(), "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
ck = pd.read_csv(E2 / "E2_交叉核對.csv"); cost = pd.read_csv(E2 / "E2_成本.csv", dtype={"threshold": str})
cov = pd.read_csv(E2 / "E2_涵蓋比較.csv", dtype={"代理": str}); P = pd.read_parquet(E2 / "E2_四象限配對主紀錄.parquet")
cand = pd.read_parquet(E2 / "E2_候選規則.parquet")
nr = P[~P.redundant]

# 圖5 各設定找到的明顯缺乏與零共現
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
for ax, q in zip(axes, ["01", "10"]):
    d = cov[cov.代理 == q]; y = np.arange(len(d))[::-1]
    ax.barh(y + .2, d.明顯集中, .38, color=C1, label="明顯集中"); ax.barh(y - .2, d.明顯缺乏, .38, color=C2, label="明顯缺乏")
    for yy, v1, v2, z in zip(y, d.明顯集中, d.明顯缺乏, d["零共現且e≥5"]):
        ax.text(v1 + 40, yy + .2, f"{v1:,}", va="center", fontsize=7.5); ax.text(v2 + 40, yy - .2, f"{v2:,}（零共現 {z}）", va="center", fontsize=7.5)
    ax.set_yticks(y); ax.set_yticklabels(d.設定, fontsize=8); ax.set_title(f"代理={q}", loc="left", fontsize=10); ax.set_xlim(0, 4400); ax.grid(axis="y", visible=False)
axes[0].legend(fontsize=8, frameon=False, loc="lower right")
fig.suptitle("圖 5　各搜尋設定找到的明顯條件數（括號：預期 ≥5 件卻為 0 的條件）", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig5_E2_settings.png", dpi=200); plt.close()

# 圖6 主分析期 vs 延伸期 Lift
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
for ax, q, c in [(axes[0], "01", C1), (axes[1], "10", C2)]:
    d = nr[nr.ext_enough & (nr[f"n{q}"] > 0) & (nr[f"ext_n{q}"] > 0)]
    ax.scatter(d[f"lift{q}"], d[f"ext_lift{q}"], s=5, alpha=.35, color=c, edgecolors="none")
    ax.set_xscale("log"); ax.set_yscale("log"); lim = (0.02, 15); ax.plot(lim, lim, color="#555555", lw=1, ls="--"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.axhline(1, color="#bbbbbb", lw=.8); ax.axvline(1, color="#bbbbbb", lw=.8)
    ax.set_xlabel("2017–2022 Lift"); ax.set_title(f"代理={q}（{len(d):,} 個條件）", loc="left", fontsize=10)
axes[0].set_ylabel("2023–2025 Lift")
fig.suptitle("圖 6　同一條件在兩期的 Lift（對數尺度；虛線＝兩期相同）", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig6_E2_crossperiod.png", dpi=200); plt.close()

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
g = lambda s, q: cov[(cov.設定 == s) & (cov.代理 == q)].iloc[0]
same = {}
for q in ["01", "10"]:
    s = nr[nr.ext_enough & (nr[f"strength{q}"] != "近獨立")]
    ok = ((s[f"strength{q}"] == "明顯集中") & (s[f"ext_lift{q}"] > 1)) | ((s[f"strength{q}"] == "明顯缺乏") & (s[f"ext_lift{q}"] < 1))
    same[q] = (len(s), ok.mean() * 100)
tA, tC = "A｜MinSup 0.1%（傳統）", "C｜mmin=300（正式）"

S.append(Paragraph("E2 搜尋方法比較", st("t", 20, alignment=1, spaceAfter=4)))
S.append(Paragraph("四象限配對探勘　｜　2026-12-11　｜　主分析期 2017–2022，條件最多 3 項", st("s", 10, alignment=1, textColor=colors.HexColor("#555555"), spaceAfter=10)))
P_(f"<b>結論</b>：① 在相同規格下，方案 A、B、C 以及 C 的兩種實作（列舉、FP-Growth）得到<b>完全相同</b>的候選與計數，{len(ck)} 項核對全部通過；"
   f"② 各方法都只要數秒、約 0.5–1 GB 記憶體，成本不是選擇依據；③ 差別在<b>找得到哪些條件</b>：傳統 MinSup 0.1% 只找到 {g(tA,'01').明顯缺乏}／{g(tA,'10').明顯缺乏} 個明顯缺乏條件，"
   f"方案 C 找到 {g(tC,'01').明顯缺乏}／{g(tC,'10').明顯缺乏} 個，並保留 {g(tC,'01')['零共現且e≥5']}／{g(tC,'10')['零共現且e≥5']} 個零共現條件（01／10）；"
   f"④ 方案 C 在主分析期明顯的條件，延伸期有 {same['01'][1]:.0f}%（01）與 {same['10'][1]:.0f}%（10）維持同方向。<b>正式採用方案 C，以 FP-Growth 搜尋條件、再完整計數四象限。</b>", BOX)

H("一、比較的方法")
T([["方案", "做法", "門檻作用在"], ["A 通用 FIM", "在完整交易資料（6 個特徵＋代理）上做 FP-Growth，保留含代理項目的項目集，產生 z⇒01、z⇒10", "共現件數 n(z,ℓ) ≥ kmin"],
   ["B 代理限定 FIM", "只在某一象限的案件內做 FP-Growth 找 z（其件數就是 n(z,ℓ)），再回全部案件數 n(z)", "共現件數 n(z,ℓ) ≥ kmin，或依象限設 1%×n(ℓ)"],
   ["C 條件搜尋＋四象限計數", "先找 n(z) ≥ mmin 的條件，再計數該條件下全部四個象限（含 0）。實作兩種：直接列舉、FP-Growth", "條件件數 n(z) ≥ mmin"]], [36, 100, 36])
P_("A、B 讀 transactions.jsonl.gz，C 讀 cases_M.parquet，兩條路徑的結果互相核對，也順帶驗證了交易資料。每個方法在獨立的程序中執行，時間與記憶體量法一致。")

H("二、精確結果核對")
T([["核對項目", "結果", "候選數"]] + [[r.核對項目, "通過" if r.通過 else "不通過", n(r.候選數)] for _, r in ck.iterrows()], [120, 22, 30], fs=8.3)
P_("依規範，精確演算法在相同規格下必須取得相同結果；有差異要先查編碼與門檻換算。這裡沒有任何差異，也確認了規範中的完整性性質：只要 mmin ≤ kmin，方案 C 就涵蓋 A、B 的全部候選。")

H("三、成本")
cc = cost[cost.period == "2017–2022"]
T([["方法", "門檻", "規則／條件數", "秒", "峰值記憶體 MB"]] + [[r.method, r.threshold, n(r.rows), r.seconds, n(r.peak_MB)] for _, r in cc.iterrows()], [30, 30, 40, 30, 42])
P_("時間主要花在讀資料：A、B 要解析約 70 萬行 JSON，C 直接讀 parquet。各方法的差異在幾秒內，對這份資料不構成選擇依據，也<b>不需要靠抽樣省時間</b>。")

H("四、涵蓋比較")
IMG("fig5_E2_settings.png")
T([["設定", "代理", "規則數", "負向", "零共現 e≥5", "明顯集中", "明顯缺乏", "明顯集中條件涵蓋的 ℓ 案件 %"]] +
  [[r.設定, r.代理, n(r.規則數), n(r.負向), n(r["零共現且e≥5"]), n(r.明顯集中), n(r.明顯缺乏), r["明顯集中條件涵蓋的ℓ案件%"]] for _, r in cov.iterrows()], [42, 12, 18, 16, 20, 20, 20, 24], fs=8.2)
B("<b>以案件聯集計算，各設定都涵蓋 100% 案件</b>，因為單一條件（例如「程序=小額」）本身就涵蓋大量案件。所以涵蓋率無法區分方法，差別在找到的條件細到什麼程度。",
  f"<b>集中方向</b>：傳統門檻已涵蓋大部分 ℓ 案件（01 {g(tA,'01')['明顯集中條件涵蓋的ℓ案件%']}%、10 {g(tA,'10')['明顯集中條件涵蓋的ℓ案件%']}%），方案 C 多找到的是更細的情境。",
  "<b>缺乏方向</b>：差距最大。傳統門檻要求共現件數夠多，「件數不少卻很少有某種代理」的條件幾乎都被刪掉；零共現條件一個都留不下。",
  "A 用 kmin=30 雖然也能找到很多條件，但納入大量 n(z) 不到 300 的條件，E1 已顯示這些條件跨時間不穩定。")

H("五、方案 C 的候選與配對主紀錄（初版）")
P_(f"正式設定下共有 {n(len(P))} 個條件、{n(len(cand))} 條規則（每個條件各一條 01、10）。其中 {n(P.redundant.sum())} 個條件是冗餘的。"
   "每個條件都已計算四象限件數與比例、Lift、Δ、方向不對稱 D 與 Ds、兩造相依 OR 與 Phi，並附上延伸期的同一條件計數。")
IMG("fig6_E2_crossperiod.png")
P_(f"主分析期明顯集中或缺乏、且延伸期件數也達 300 的條件中，01 有 {same['01'][1]:.1f}%（{n(same['01'][0])} 個）、10 有 {same['10'][1]:.1f}%（{n(same['10'][0])} 個）在延伸期維持同方向。")
h("預覽：最集中的條件（非冗餘）")
for q, nm in [("01", "僅原告有律師"), ("10", "僅被告有律師")]:
    d = nr.nlargest(6, f"lift{q}")
    T([[f"{nm}（{q}）", "n(z)", f"n({q})", "比例", "Lift", "延伸期 Lift"]] +
      [[r.condition, n(r.n_z), n(r[f"n{q}"]), f"{r[f'p{q}']*100:.1f}%", f"{r[f'lift{q}']:.2f}", f"{r[f'ext_lift{q}']:.2f}"] for _, r in d.iterrows()], [88, 17, 17, 16, 15, 19], fs=8.2)
h("預覽：預期至少 5 件、實際為 0 的條件（e 最大者）")
z = cand[cand.zero_meaningful].merge(P[["z_id", "redundant", "ext_n01", "ext_n10", "ext_n_z"]], on="z_id")
z = z[~z.redundant].sort_values("e", ascending=False).groupby("target").head(5)
T([["條件", "代理", "n(z)", "預期 e", "實際", "延伸期實際／n(z)"]] +
  [[r.condition, r.target, n(r.n_z), f"{r.e:.1f}", 0, f"{n(r[f'ext_n{r.target}'])}／{n(r.ext_n_z)}"] for _, r in z.iterrows()], [92, 12, 18, 16, 12, 22], fs=8.2)
cc_ = P[P.condition == "案由=信用卡及消費款"].iloc[0]; kl = P[P.condition == "案由=信用卡及消費款 & 法院=基隆地方法院"].iloc[0]
B(f"<b>這些零共現大多來自案由本身</b>：信用卡及消費款整體只有 {cc_.p01*100:.2f}% 僅原告有律師。若用該案由自己的比例計算，基隆的預期只有約 {kl.n_z*cc_.p01:.0f} 件，而不是以全部案件為基準的 {kl.n_z*0.0824:.0f} 件。E3 會改用父條件的比例，判斷零共現是否另有意義。")
B("目前的列表有<b>近似重複</b>：例如「分割共有物 & 地方法院 & 彰化」與「分割共有物 & 通常 & 彰化」只差 1 件，因為兩個特徵在該情境下幾乎相同。正式冗餘檢查只刪「完全相同」的條件，近似重複要在 E4 處理。",
  "明顯集中的前幾名都是分割共有物加某地方法院，同一個案由占滿列表。E4 會依特徵層級整理，避免排序被單一案由主導。")

H("六、由 E2 定出的正式設定")
T([["設定", "值", "依據"], ["搜尋方案", "C：條件搜尋＋四象限計數", "與 A、B 相同規格下結果一致，但能保留缺乏與零共現條件"],
   ["實作", "FP-Growth 搜尋條件（n(z)≥300、最多 3 項），再回全部案件計數四象限", "與列舉結果完全相同；FP-Growth 可直接延伸到更多特徵"],
   ["交叉核對", "每次正式執行都以列舉法核對 FP-Growth 結果", "規範要求精確方法互相核對"],
   ["A、B 的角色", "只作為對照，用來說明傳統門檻漏掉哪些條件（E3）", "—"]], [30, 80, 62])
H("七、下一步")
P_("E3：比較方案 C 與傳統門檻的差集，分類高低頻、正負向、近獨立與零共現，檢查新增的低頻與缺乏條件是否有研究價值。E4：處理近似重複、比較不同排序指標。")
def foot(c, d):
    c.setFont("U", 8.5); c.setFillColor(colors.HexColor("#777777")); c.drawRightString(A4[0] - 18 * mm, 11 * mm, str(d.page)); c.drawString(18 * mm, 11 * mm, "E2 搜尋方法比較")
SimpleDocTemplate(str(ROOT / "experiments/E2_報告.pdf"), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=19 * mm, title="E2 搜尋方法比較").build(S, onFirstPage=foot, onLaterPages=foot)
