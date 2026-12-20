"""完整報告用的示意圖：圖 4.2 資料切分、圖 5.1 研究方法總覽。數字讀自 ../data/segments_summary.csv 與結果檔。

顏色：找規律段藍（C1）、挑規律段橘（C2）、最終測試段綠（C3），兩張圖一致。

輸入：../data/segments_summary.csv、../experiments/plan_B/E5_rule_eval.csv
輸出：../report/figures/fig4_2_split.png、fig5_1_pipeline.png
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
R = read_csv(ROOT / "experiments/plan_B/E5_rule_eval.csv", dtype={"target": str}); NR = int(R.robust.sum())
fig, ax = plt.subplots(figsize=(7.8, 5.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")


def box(x, y, w, h, title, sub, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=color, ec="none", alpha=.16))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc="none", ec=color, lw=1.3))
    ax.text(x + w / 2, y + h * .66, title, ha="center", va="center", fontsize=8.6, fontweight="bold")
    ax.text(x + w / 2, y + h * .28, sub, ha="center", va="center", fontsize=7.2, color="#333333")


def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.1))


ax.text(25, 97, "問題一：誰會請律師", ha="center", fontsize=10, fontweight="bold")
ax.text(76, 97, "問題二：有律師和沒有律師的結果", ha="center", fontsize=10, fontweight="bold")
L = [(80, "E1 決定門檻", "最少 300 件、最多 3 項", C1), (67, "E2 列舉條件", "六個特徵的所有組合", C1),
     (54, "E3 篩選與檢定", "Fisher 精確檢定＋Holm 校正", C2), (41, "E4 合併相似的規則", "依保守強度排序", C2),
     (28, "E5 逐年檢查", f"規則名單 {NR} 條", "#7a5cc4"), (15, "最終測試", "2023 到 2025 年", C3)]
for i, (y, t, s, c) in enumerate(L):
    box(8, y, 34, 9, t, s, c)
    if i: arrow(25, L[i - 1][0], 25, y + 9.8)
Rr = [(80, "固定對造的律師狀態", "四組比較", "#7a5cc4"), (67, "分層", "案由 × 金額 × 程序", "#7a5cc4"),
      (54, "層內比較、加權合併", "調整後差距", "#7a5cc4"), (41, "三角驗證", "五種分層方式", "#7a5cc4"),
      (28, "最終測試", "2023 到 2025 年", C3)]
for i, (y, t, s, c) in enumerate(Rr):
    box(59, y, 34, 9, t, s, c)
    if i: arrow(76, Rr[i - 1][0], 76, y + 9.8)
box(59, 15, 34, 9, "配置類型", "依代理情形的組成分群", "#7a5cc4")
ax.add_patch(FancyBboxPatch((3, 1), 94, 7, boxstyle="round,pad=0.4,rounding_size=1.2", fc="#f1f3f5", ec="#adb5bd", lw=1))
ax.text(50, 4.5, "穩健性分析：換門檻、換切法（五個亂數種子）、置換檢定（打亂 100 次）、固定特徵置換", ha="center", va="center", fontsize=8)
for c, lab, x in [(C1, "找規律段", 6), (C2, "挑規律段", 26), ("#7a5cc4", "2017 到 2022 年全部", 46), (C3, "最終測試段", 74)]:
    ax.add_patch(FancyBboxPatch((x, 91.2), 2.2, 2.2, boxstyle="square,pad=0", fc=c, alpha=.5, ec=c))
    ax.text(x + 3.2, 92.3, lab, va="center", fontsize=7.5)
fig.tight_layout(); fig.savefig(O / "fig5_1_pipeline.png", dpi=220, bbox_inches="tight"); plt.close()
print("輸出：", O / "fig4_2_split.png", O / "fig5_1_pipeline.png")
