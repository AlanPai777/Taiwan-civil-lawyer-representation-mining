"""完整報告用的示意圖：資料切分、研究方法總覽、條件怎麼組合、五種分層方式並排。數字讀自 ../data/segments_summary.csv 與結果檔。

顏色：找規律段藍（C1）、挑規律段橘（C2）、最終測試段綠（C3），兩張圖一致。

輸入：../data/segments_summary.csv、../experiments/plan_B/ 的 E3_rules.parquet、E5_rule_eval.csv、../experiments/conditions/B_find.parquet、../stage4A/triangulation.csv
輸出：../report/figures/fig4_2_split.png、fig5_1_pipeline.png、fig_combine.png、fig_five_strata.png
執行：python3 94_report_figures.py
"""
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from common import ROOT, setup_plot, read_csv, C1, C2, C3, GREY

O = ROOT / "report/figures"; O.mkdir(parents=True, exist_ok=True)
plt = setup_plot()
S = read_csv(ROOT / "data/segments_summary.csv"); S = S[S.plan == "B"].set_index("segment")
YRS = [str(y) for y in range(2017, 2026)]
n = lambda v: f"{int(v):,}"

# ---------- 圖 4.2 資料切分 ----------
fig, ax = plt.subplots(figsize=(7.6, 3.0))
for i, y in enumerate(YRS):
    f, s, t = S.loc["find", y], S.loc["select", y], S.loc["test", y]
    if t:
        ax.bar(i, t, color=C3, width=.72)
        ax.text(i, t / 2, f"{t / 1000:.0f}k", ha="center", va="center", fontsize=7.5, color="white")
    else:
        ax.bar(i, f, color=C1, width=.72); ax.bar(i, s, bottom=f, color=C2, width=.72)
        ax.text(i, f / 2, f"{f / 1000:.0f}k", ha="center", va="center", fontsize=7.5, color="white")
        ax.text(i, f + s / 2, f"{s / 1000:.0f}k", ha="center", va="center", fontsize=7.5, color="white")
ax.axvline(5.5, color=GREY, ls="--", lw=1)
ax.set_xticks(range(len(YRS))); ax.set_xticklabels(YRS, fontsize=8.5); ax.set_ylabel("案件數", fontsize=9)
ax.set_ylim(0, 150000); ax.grid(axis="x", visible=False)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
ax.text(2.5, 143000, f"2017 到 2022 年：每年內隨機分成兩半", ha="center", fontsize=8.5)
ax.text(7, 143000, "2023 到 2025 年", ha="center", fontsize=8.5)
for c, lab in [(C1, f"找規律段（{n(S.loc['find', 'n'])} 件）：找出候選規則、決定門檻"),
               (C2, f"挑規律段（{n(S.loc['select', 'n'])} 件）：統計檢定，挑出可靠的規則"),
               (C3, f"最終測試段（{n(S.loc['test', 'n'])} 件）：規則名單確定後才使用")]:
    ax.bar(0, 0, color=c, label=lab)
ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=1)
fig.tight_layout(); fig.savefig(O / "fig4_2_split.png", dpi=220, bbox_inches="tight"); plt.close()

# ---------- 圖 5.1 研究方法總覽 ----------
E3 = pd.read_parquet(ROOT / "experiments/plan_B/E3_rules.parquet"); R = read_csv(ROOT / "experiments/plan_B/E5_rule_eval.csv", dtype={"target": str})
N0, N3, N4, NR = len(E3), int(E3.sel_holm_pass.sum()), len(R), int(R.robust.sum()); CA, INK = "#7a5cc4", "#222222"
fig, ax = plt.subplots(figsize=(8.2, 5.9)); ax.set_xlim(0, 120); ax.set_ylim(0, 86); ax.axis("off")


def frame(y, h, title):
    ax.add_patch(FancyBboxPatch((1, y), 118, h, boxstyle="round,pad=0,rounding_size=2", fc="none", ec="#8a8f98", lw=1.1, ls=(0, (3, 2))))
    ax.text(60, y + h - 2.6, title, ha="center", va="center", fontsize=10.5, color=INK)


def box(x, y, w, h, text, color, sub=None, fs=8.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=color + "38", ec=color, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.35)
    if sub: ax.text(x + w / 2, y - 2.4, sub, ha="center", va="top", fontsize=7.3, color="#444444", linespacing=1.3)


def docs(x, y, text):
    for k in (2, 1, 0): ax.add_patch(FancyBboxPatch((x + k * 1.1, y + k * 1.1), 11, 10, boxstyle="round,pad=0,rounding_size=1.2", fc="#eceef1", ec="#555555", lw=1))
    ax.text(x + 5.5, y + 5, text, ha="center", va="center", fontsize=7.8, color=INK, linespacing=1.3)


def bars(x, y, k, color, top):
    for j in range(k): ax.add_patch(FancyBboxPatch((x, y + j * 2.6), 9, 1.7, boxstyle="round,pad=0,rounding_size=.4", fc=color + "70", ec=color, lw=.8))
    ax.text(x + 4.5, y + k * 2.6 + .6, top, ha="center", va="bottom", fontsize=8, color=INK)


def arrow(x1, y1, x2, y2): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#444444", lw=1.1, shrinkA=0, shrinkB=0))


frame(47, 37, "問題一：誰會請律師")
docs(3.5, 61, "2017 到\n2022 年\n案件"); box(21, 60.5, 13, 12, "決定門檻\n列舉條件", C1, "至少 300 件\n最多 3 項"); bars(39.5, 60, 5, C1, f"{N0:,} 條")
box(53.5, 60.5, 14, 12, "六項檢查\n統計檢定", C2, "Fisher 檢定\nHolm 校正"); bars(72.5, 61.3, 3, C2, f"{N3} 條"); box(86, 60.5, 13, 12, "合併相似\n逐年檢查", CA, f"規則名單\n{NR} 條"); box(104, 60.5, 13, 12, "最終測試", C3, "2023 到\n2025 年")
for a, b in [(17.2, 20.6), (34.6, 38.9), (49.2, 53), (68, 72), (82.2, 85.5), (99.5, 103.5)]: arrow(a, 66.5, b, 66.5)
frame(7, 37, "問題二：有律師和沒有律師的結果是否不同")
docs(3.5, 20, "有判決\n結果的\n案件"); box(21, 19.5, 13, 12, "固定對造\n有無律師", CA, "四組比較")
arrow(17.2, 25.5, 20.6, 25.5)
for j, t in enumerate(["S1 案由、金額、程序", "S2 換特徵", "S3 結局分群", "S4 傾向分數", "S5 決策樹"]): box(43, 33.2 - j * 4.6, 23, 3.7, t, CA, fs=7.5); arrow(34.5, 25.5, 42.6, 35 - j * 4.6); arrow(66.4, 35 - j * 4.6, 74.6, 25.5)
ax.text(54.5, 12.6, "五種分層方式", ha="center", va="top", fontsize=7.3, color="#444444")
box(75, 19.5, 18, 12, "層內比較\n依件數加權", CA, "調整後差距"); box(102, 19.5, 15, 12, "逐年比較", C3, "2023 到\n2025 年"); arrow(93.5, 25.5, 101.5, 25.5)
for c, lab, x in [(C1, "找規律段", 10), (C2, "挑規律段", 33), (CA, "2017 到 2022 年全部", 56), (C3, "2023 到 2025 年", 90)]:
    ax.add_patch(FancyBboxPatch((x, 1.6), 3, 2.6, boxstyle="round,pad=0,rounding_size=.5", fc=c + "38", ec=c, lw=1.1)); ax.text(x + 4.3, 2.9, lab, va="center", fontsize=8, color=INK)
fig.tight_layout(); fig.savefig(O / "fig5_1_pipeline.png", dpi=220, bbox_inches="tight"); plt.close()
assert (N0, N3, N4, NR) == (5048, 152, 123, 122), (N0, N3, N4, NR)

# ---------- 條件怎麼組合 ----------
F = pd.read_parquet(ROOT / "experiments/conditions/B_find.parquet").set_index("condition"); K3 = F[(F.k <= 3) & (F.n_z >= 300)].k.value_counts()
c1, c2, c3 = F.n_z["專業=保險"], F.n_z["專業=保險 & 法院=臺北地方法院"], F.n_z["程序=通常 & 專業=保險 & 法院=臺北地方法院"]; RED = "#c0392b"
fig, ax = plt.subplots(figsize=(8.2, 4.1)); ax.set_xlim(0, 120); ax.set_ylim(0, 60); ax.axis("off")
for x, t in [(11, "六個特徵"), (54, "例子"), (102, "符合 300 件的條件")]: ax.text(x, 57, t, ha="center", va="center", fontsize=9.5, color=INK)
for j, t in enumerate(["案由", "金額", "程序", "專業類別", "法院類型", "法院"]): box(3, 45.5 - j * 7.6, 16, 5.6, t, "#8a8f98")
ROW = [(41, "一項", [("專業＝保險", C1)], c1, K3[1]), (24, "兩項", [("專業＝保險", C1), ("法院＝臺北", C2)], c2, K3[2]), (7, "三項", [("專業＝保險", C1), ("法院＝臺北", C2), ("程序＝通常", CA)], c3, K3[3])]
for y, lab, it, n_, tot in ROW:
    arrow(19.6, 26, 25.4, y + 4); ax.text(28.5, y + 4, lab, ha="center", va="center", fontsize=9, color=INK)
    for j, (t, c) in enumerate(it):
        box(33 + j * 16.6, y + .6, 14.4, 6.8, t, c, fs=7.8)
        if j: ax.text(32 + j * 16.6 - .1, y + 4, "∧", ha="center", va="center", fontsize=9)
    ok = n_ >= 300; ax.text(33, y - 1.6, f"{n_:,} 件，{'保留' if ok else '不到 300 件，不保留'}", ha="left", va="top", fontsize=8, color=INK if ok else RED)
    arrow(84, y + 4, 91, y + 4); box(92, y + .6, 20, 6.8, f"{tot:,} 個", "#8a8f98", fs=9)
for y in (37.2, 20.2): ax.text(102, y, "＋", ha="center", va="center", fontsize=10, color=INK)
ax.text(102, 2.6, f"共 {K3.sum():,} 個條件，各配 01 和 10，＝ {K3.sum() * 2:,} 條候選規則", ha="right", va="center", fontsize=8.6, color=INK)
fig.tight_layout(); fig.savefig(O / "fig_combine.png", dpi=220, bbox_inches="tight"); plt.close(); assert K3.sum() * 2 == N0

# ---------- 五種分層方式並排 ----------
tr = read_csv(ROOT / "stage4A/triangulation.csv"); tr = tr[(tr.contrast == "q01−q00") & (tr.definition == "全勝")].set_index("strategy").n_strata
fig, ax = plt.subplots(figsize=(8.4, 4.5)); ax.set_xlim(0, 125); ax.set_ylim(0, 66); ax.axis("off"); BG = "#8a8f98"
COLS = [("S1", "主要分層", "三個特徵\n都相同"), ("S2", "換特徵", "資料挑出的\n特徵都相同"), ("S3", "結局分群", "沒有律師時\n結局相似"), ("S4", "傾向分數", "請律師的\n機率相近"), ("S5", "決策樹", "走到樹的\n同一個終點")]
for j, (k, nm, d) in enumerate(COLS):
    x = 1 + j * 25; m = x + 11.5; ax.add_patch(FancyBboxPatch((x, 11), 23, 53, boxstyle="round,pad=0,rounding_size=1.8", fc="white", ec=CA if j else C1, lw=1.5 if j else 2))
    ax.text(m, 60, k, ha="center", va="center", fontsize=12, color=INK); ax.text(m, 55.4, nm, ha="center", va="center", fontsize=9.5, color=INK); ax.text(m, 22.4, d, ha="center", va="center", fontsize=8.6, color=INK, linespacing=1.4); ax.text(m, 14.4, f"{int(tr[k])} 類", ha="center", va="center", fontsize=10.5, color=INK)
    ax.plot([x + 2, x + 21], [18, 18], color="#d5d8dc", lw=.8)
for x, its, cs in [(1, ["案由", "金額", "程序"], [C1, C1, C1]), (26, ["案由", "程序", "專業類別"], [C1, C1, C2])]:
    for i, (t, c) in enumerate(zip(its, cs)): box(x + 4, 45.5 - i * 7.6, 15, 5.8, t, c, fs=8.2)
rg = __import__("numpy").random.default_rng(3)
for (cx, cy), c in zip([(57, 46), (67.6, 41), (59, 33)], [C1, C2, C3]): ax.add_patch(__import__("matplotlib.patches", fromlist=["Ellipse"]).Ellipse((cx, cy), 11, 9.5, fc=c + "22", ec=c, lw=1, ls="--")); ax.scatter(cx + rg.uniform(-3.4, 3.4, 8), cy + rg.uniform(-2.8, 2.8, 8), s=11, color=c)
for i, al in enumerate(["14", "2c", "50", "88", "d0"]): ax.add_patch(FancyBboxPatch((79 + i * 3.9, 32), 3.2, 4 + i * 3.4, boxstyle="round,pad=0,rounding_size=.3", fc=C1 + al, ec=C1, lw=.9))
ax.text(79, 30.2, "低", fontsize=7.6, va="top", color=INK); ax.text(98, 30.2, "高", fontsize=7.6, va="top", ha="right", color=INK)
ND = {(112.5, 48.5): C1, (106.5, 40): CA, (118.5, 40): CA}; LF = [(103.5, 31.5), (109.5, 31.5), (115.5, 31.5), (121.5, 31.5)]
for a_, b_ in [((112.5, 48.5), (106.5, 40)), ((112.5, 48.5), (118.5, 40)), ((106.5, 40), LF[0]), ((106.5, 40), LF[1]), ((118.5, 40), LF[2]), ((118.5, 40), LF[3])]: ax.plot([a_[0], b_[0]], [a_[1], b_[1]], color="#555555", lw=1, zorder=1)
for (x_, y_), c in ND.items(): ax.scatter(x_, y_, s=120, color="white", edgecolors=c, lw=1.6, zorder=2); ax.text(x_, y_, "?", ha="center", va="center", fontsize=8, zorder=3)
for x_, y_ in LF: ax.scatter(x_, y_, s=80, marker="s", color="#cdeee6", edgecolors=C3, lw=1.3, zorder=2)
box(22, 1, 81, 6, "分好之後都一樣：每一類內比較有律師和沒有律師，再依件數加權合併", BG, fs=8.8)
for j in range(5): arrow(12.5 + j * 25, 10.6, 12.5 + j * 25 if 0 < j < 4 else (24 if j == 0 else 101), 7.4)
fig.tight_layout(); fig.savefig(O / "fig_five_strata.png", dpi=220, bbox_inches="tight"); plt.close()
print("輸出：", O / "fig4_2_split.png", O / "fig5_1_pipeline.png")
