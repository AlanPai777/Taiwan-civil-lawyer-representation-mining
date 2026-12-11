"""E0–E6 白話總結（給組員）。數字讀自 ../data、../experiments、../results。"""
from pathlib import Path
import json, pandas as pd, numpy as np
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, Image, KeepTogether
ROOT = Path(__file__).resolve().parent.parent; X = ROOT / "experiments"; F = X / "figures"; RES = ROOT / "results"
M = pd.read_parquet(ROOT / "data/cases_M.parquet", columns=["period", "quadrant"])
P = pd.read_parquet(X / "E2/E2_四象限配對主紀錄.parquet").set_index("condition")
e1 = pd.read_csv(X / "E1/E1_門檻敏感度.csv", dtype={"代理": str, "門檻": str}); cov2 = pd.read_csv(X / "E2/E2_涵蓋比較.csv", dtype={"代理": str})
D3 = pd.read_parquet(X / "E3/E3_規則分類.parquet"); RE = pd.read_csv(RES / "規則評估表.csv", dtype={"target": str})
cov5 = pd.read_csv(X / "E5/E5_涵蓋聯集.csv", dtype={"代理": str}); sm = pd.read_csv(X / "E6/E6_抽樣比較.csv"); T5 = pd.read_parquet(RES / "四象限配對主表.parquet")
main = M[M.period == "2017–2022"]; sh = main.quadrant.value_counts(normalize=True) * 100
g = lambda c, col: P.loc[c, col]
ms01 = e1[(e1.門檻 == "714（MinSup 0.1%）") & (e1.代理 == "01")].iloc[0]["參考集合涵蓋率_集中%"]; ms10 = e1[(e1.門檻 == "714（MinSup 0.1%）") & (e1.代理 == "10")].iloc[0]["參考集合涵蓋率_集中%"]
c2 = lambda s, q, col: cov2[(cov2.設定 == s) & (cov2.代理 == q)].iloc[0][col]
co = D3[~D3.in_traditional]; par_share = (co.value_class == "由父條件解釋").mean() * 100
val = int((D3.value_class == "有研究價值").sum()); zeros = int(D3.zero.sum()); zp = int(D3.zero_meaningful_parent.sum())
robust = RE[RE.逐年穩定.isin(["每年同方向", "僅一年例外"])]
s10 = sm[(sm.設計 == "簡單隨機") & (sm.抽樣比例 == .1)].iloc[0]
c88 = cov5[(cov5.代理 == "01") & (cov5.類型 == "強化型・集中")].iloc[0]["占全部01%"]; c93 = cov5[(cov5.代理 == "10") & (cov5.類型 == "強化型・集中")].iloc[0]["占全部10%"]

pdfmetrics.registerFont(TTFont("U", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf")); BLUE = colors.HexColor("#1b5fae")
def st(n, s, **k): k.setdefault("leading", s * 1.7); return ParagraphStyle(n, fontName="U", fontSize=s, wordWrap="CJK", **k)
BODY = st("b", 10.8, spaceAfter=5); BUL = st("l", 10.8, leftIndent=14, bulletIndent=2, spaceAfter=3)
H1 = st("h1", 15, spaceBefore=12, spaceAfter=6, textColor=BLUE, keepWithNext=1); H2 = st("h2", 12, spaceBefore=8, spaceAfter=4, keepWithNext=1)
BOX = st("x", 11, backColor=colors.HexColor("#eef4fc"), borderPadding=8, leftIndent=8, rightIndent=8, spaceBefore=4, spaceAfter=12)
WARN = st("w", 10.5, backColor=colors.HexColor("#fff4e5"), borderPadding=8, leftIndent=8, rightIndent=8, spaceBefore=4, spaceAfter=12)
S = []; P_ = lambda t, s=BODY: S.append(Paragraph(t, s)); H = lambda t: S.append(Paragraph(t, H1)); h = lambda t: S.append(Paragraph(t, H2))
def B(*xs):
    for x in xs: S.append(Paragraph(x, BUL, bulletText="•"))
def T(rows, w, fs=9.6, head=True):
    cs = st("c", fs, leading=fs * 1.55)
    t = Table([[Paragraph(str(c), cs) for c in r] for r in rows], colWidths=[x * mm for x in w], repeatRows=1 if head else 0)
    sty = [("GRID", (0, 0), (-1, -1), .5, colors.HexColor("#bbbbbb")), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if head: sty.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef4fc")))
    t.setStyle(TableStyle(sty)); S.extend([t, Spacer(1, 7)])
def IMG(f, w=165):
    a = plt.imread(F / f); S.extend([Image(str(F / f), width=w * mm, height=w * mm * a.shape[0] / a.shape[1]), Spacer(1, 6)])
pc = lambda x: f"{x * 100:.1f}%"; n = lambda x: f"{int(x):,}"

S.append(Paragraph("四象限配對探勘：白話總結", st("t", 21, alignment=1, spaceAfter=4)))
S.append(Paragraph("E0–E6 做了什麼、發現什麼　｜　2026-12-11　｜　詳細內容見 Group 6 期末報告/experiments 各實驗報告", st("s", 10, alignment=1, textColor=colors.HexColor("#555555"), spaceAfter=12)))
P_(f"<b>一句話</b>：在約 71 萬件地院民事第一審案件（2017–2022）中，「只有一方請律師」的案件不是隨機出現的："
   f"<b>只有原告請律師</b>集中在分土地、抵押權這類財產案件；<b>只有被告請律師</b>集中在醫療、保險這類專業案件；"
   f"信用卡、欠錢這類案件幾乎沒有人請律師。這些樣態在 2023–2025 年也幾乎都成立。", BOX)
P_("<b>注意</b>：以下全部只描述「律師在哪裡比較常出現」，不談誰贏誰輸，也不代表律師造成什麼結果。所有數字還沒經過第二人獨立驗證。", WARN)

H("一、我們在做什麼")
P_("每件案件依照原告、被告有沒有請律師，分成四種（代號第一碼是被告、第二碼是原告）：")
T([["", "原告沒請律師", "原告有請律師"], ["被告沒請律師", f"00 雙方都沒有（{sh['00']:.1f}%）", f"01 只有原告有（{sh['01']:.1f}%）"],
   ["被告有請律師", f"10 只有被告有（{sh['10']:.1f}%）", f"11 雙方都有（{sh['11']:.1f}%）"]], [40, 62, 62])
P_("我們要找的是：<b>在什麼樣的案件裡，特別容易（或特別不容易）出現 01 或 10</b>，也就是只有一方有專業法律資源的情況。"
   "「案件條件」由案由、金額、程序（小額／簡易／通常）、專業類別（醫療、勞動…）、法院類型、哪一個法院組合而成，例如「案由=借貸 & 金額=10萬以下」。")
h("用來判斷的指標：Lift")
P_("Lift ＝ 這個條件裡某種代理的比例 ÷ 全部案件的比例。<b>Lift = 1</b> 表示和整體一樣；<b>2</b> 表示是整體的兩倍；<b>0.5</b> 表示只有一半。"
   f"例如醫療案件有 {g('專業=醫療', 'p10') * 100:.1f}% 是只有被告請律師，全部案件只有 {sh['10']:.1f}%，Lift 約 {g('專業=醫療', 'lift10'):.0f}。")

H("二、七個實驗，一個一個講")
def step(code, q, did, found, dec):
    S.append(KeepTogether([Paragraph(f"{code}　{q}", H2), Table([[Paragraph(a, st("k", 10.2, leading=16, textColor=BLUE)), Paragraph(b, st("v", 10.2, leading=16))] for a, b in
        [("做了什麼", did), ("發現", found), ("所以決定", dec)]], colWidths=[22 * mm, 150 * mm], style=[("GRID", (0, 0), (-1, -1), .5, colors.HexColor("#cccccc")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f6f9fd"))]), Spacer(1, 6)]))
step("E0", "資料長什麼樣子？", "數四種代理各有多少，列出所有可能的案件條件。",
     f"八成案件雙方都沒律師；只有被告有律師最少，只占 {sh['10']:.1f}%。所有條件組合約 6.4 萬種，電腦全部算完只要約 3 秒。",
     "資料不大，可以全部算，不用抽樣。")
step("E1", "門檻要怎麼定？", "傳統資料採掘（FP-Growth）會先刪掉「出現次數太少」的組合。我們測試這種刪法會損失什麼。",
     f"用常見的門檻（0.1%），重要的條件只留下約 {ms01:.0f}%（01）和 {ms10:.0f}%（10），而且「件數不少、卻幾乎沒人請律師」的條件全部被刪掉，偏偏這正是我們想找的。",
     "改成「條件本身至少 300 件」才分析，再完整數四種代理。條件最多組合 3 項，因為第 4 項以後幾乎沒有新資訊。")
step("E2", "用哪一種搜尋方法？", "比較三種做法（A 傳統、B 先分代理再找、C 先找條件再數四種代理），以及 C 用直接列舉和 FP-Growth 兩種寫法。",
     f"同樣的門檻下，所有方法找到的結果<b>一模一樣</b>，速度也都只要幾秒。差別在於 C 找到的「明顯缺乏律師」條件多很多（{c2('C｜mmin=300（正式）', '01', '明顯缺乏')} 條 vs 傳統的 {c2('A｜MinSup 0.1%（傳統）', '01', '明顯缺乏')} 條，以 01 為例）。",
     "正式採用方案 C，以 FP-Growth 找條件，再數四種代理。")
step("E3", "多找到的那些，有用嗎？", "方案 C 比傳統多找到幾千條規則。我們檢查它們是不是「真的新發現」。",
     f"約 {par_share:.0f}% 只是繼承了上一層。例如「信用卡 & 基隆」沒律師，其實是因為信用卡案件本來就沒律師，和基隆關係不大。"
     f"把這些扣掉、再要求 2023–2025 年也成立，剩下 {val} 條有研究價值。原本 {zeros} 個「一件都沒有」的條件，扣掉案由的影響後只剩 {zp} 個。",
     "判斷新發現時，一律和「少一項的上一層條件」比較，而不是只跟全部案件比。")
step("E4", "要怎麼排序、怎麼去重複？", "比較 8 種常用指標排出來的前 50 名長什麼樣子。",
     "每種指標都有怪癖：有的只挑件數極少的、有的全挑「只有原告」、有的只挑涵蓋十幾萬件的大條件。另外很多規則其實是同一批案件換個寫法（例如只差 1 件）。",
     f"用「保守強度」排序（兩個時期都要明顯，取較弱的那個），把 90% 案件重疊的規則合併，最後精選 {len(RE)} 條。")
step("E5", "結果可靠嗎？", "用另一套程式從頭重算；逐年檢查 2017–2025 每一年；整理成正式主表。",
     f"重算結果完全一致。{len(robust)} 條規則幾乎每年都同方向（最多一年例外）；不穩定的大多和特定法院有關。只有原告有律師的案件中，{c88:.0f}% 落在至少一個「特別集中」的情境裡（只有被告：{c93:.0f}%）。",
     f"正式結果採用這 {len(robust)} 條。正式主表放在 results/。")
step("E6", "要不要抽樣？", "把搜尋範圍開到最大測速度；再實際抽樣，看會不會失真。",
     f"全部算也只要約 3 秒。抽 10% 只省不到 1 秒，卻會漏掉 {pc(1 - s10.Recall)} 的規則、多出 {pc(1 - s10.Precision)} 的錯誤規則。",
     "不抽樣，用全部資料。")

H("三、主要發現（可以照著講）")
IMG("fig2_single_lift.png", 168)
h("1. 只有原告請律師：財產、土地類案件")
B(f"分割共有物：{g('案由=分割共有物', 'p01') * 100:.0f}% 只有原告有律師，是整體的 {g('案由=分割共有物', 'lift01'):.1f} 倍。",
  f"抵押權 {g('案由=抵押權', 'p01') * 100:.0f}%、所有權及占有 {g('案由=所有權及占有', 'p01') * 100:.0f}%，也都是整體的 3–4 倍。金額 150 萬以上的案件也偏高。")
h("2. 只有被告請律師：專業領域案件")
B(f"醫療：{g('專業=醫療', 'p10') * 100:.0f}% 只有被告有律師，是整體的 {g('專業=醫療', 'lift10'):.0f} 倍；消費、保險、金融、勞動也明顯偏高。",
  f"臺北的保險類案件（保險字別）又比全部保險類案件高約 {D3[(D3.condition == '專業=保險 & 法院=臺北地方法院') & (D3.target == '10')].lift_vs_parent.iloc[0]:.1f} 倍，兩個時期都成立。",
  "這類案件的被告常是醫院、保險公司、企業，但資料裡沒有當事人身分，這只是推測。")
h("3. 幾乎沒人請律師：小額、欠款類案件")
B(f"信用卡及消費款：只有原告有律師 {g('案由=信用卡及消費款', 'p01') * 100:.1f}%、只有被告有律師 {g('案由=信用卡及消費款', 'p10') * 100:.1f}%。",
  "公用事業費用、小額程序、10 萬以下的案件也一樣很少有律師。")
h("4. 例外中的例外（反差型）")
kk = D3[(D3.condition == "案由=信用卡及消費款 & 金額=50萬–150萬") & (D3.target == "01")].iloc[0]
P_(f"信用卡案件整體幾乎沒律師，但金額 50–150 萬的那些，只有原告有律師的比例是信用卡整體的 {kk.lift_vs_parent:.1f} 倍。這類「少有律師的案由裡，律師相對常出現的情境」適合拿來討論為什麼。")
h("5. 很穩定")
IMG("fig10_E5_yearly.png", 160)
P_("最強的幾條規則，9 年來每一年都明顯高於整體（Lift 都在 2.7 以上），不是某一年的偶然。")

H("四、哪些話不能說")
T([["不要這樣說", "可以這樣說"],
   ["請律師就會贏／律師造成某種結果", "律師代理在某些案件中特別常見或特別少見"],
   ["被告是弱勢、原告是強者", "原告是提告的一方、被告是被告的一方；資料沒有當事人身分"],
   ["法律不平等", "專業法律資源（律師代理）的分布在不同案件之間差很多"],
   ["某某法院的人比較不請律師", "某些法院的紀錄顯示代理率較低，可能也反映登錄習慣不同"]], [80, 92])

H("五、組員可能會問")
for q_, a_ in [("為什麼不直接用課堂教的 FP-Growth？", "有用。我們用 FP-Growth 找條件，但不用它的「最小支持度」來刪東西，因為那會刪掉我們最想找的「幾乎沒人請律師」的情況。E2 也證明用不用 FP-Growth 結果完全一樣。"),
               ("為什麼要和「上一層條件」比？", "不然會重複計算。信用卡案件本來就沒律師，「信用卡 & 任何法院」看起來都會很缺乏，但那不是新發現。"),
               ("為什麼要看 2023–2025？", "用 2017–2022 找到的樣態，到另一段時間還成立，才比較可信。"),
               ("勝敗呢？", "這部分（階段 4A）還沒做。我們已經把每個條件可以拿來比較勝敗的件數整理好了。"),
               ("可以直接用這些數字報告嗎？", "還不行，需要先有人獨立重算驗證。")]:
    S.append(KeepTogether([Paragraph(f"<b>Q：{q_}</b>", BODY), Paragraph(f"A：{a_}", st("a", 10.8, leftIndent=14, spaceAfter=7))]))

H("六、接下來需要大家幫忙")
T([["工作", "說明"], ["獨立驗證", "開一個新的 Claude Code 對話，貼上 Group 6 期末報告/docs/獨立驗證規格.md 的指示，自己重算再對照"],
   ["階段 4A 勝敗比較", "同一類案件中，比較有沒有律師時的勝敗比例；並檢查 Simpson's Paradox"],
   ["階段 4B 原因探討", "為什麼律師集中在這些案件？需要閱讀判決或其他資料"],
   ["法律解讀", "請有法律背景的組員看主要發現，確認解釋合理"]], [40, 132])
def foot(c, d):
    c.setFont("U", 8.5); c.setFillColor(colors.HexColor("#777777")); c.drawRightString(A4[0] - 18 * mm, 11 * mm, str(d.page)); c.drawString(18 * mm, 11 * mm, "四象限配對探勘：白話總結（草稿，未經獨立驗證）")
SimpleDocTemplate(str(ROOT / "E0-E6_白話總結.pdf"), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=19 * mm, title="四象限配對探勘：白話總結").build(S, onFirstPage=foot, onLaterPages=foot)
