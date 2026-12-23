"""E1–E5 v3 報告 PDF。數字全部讀自 ../experiments（10、11、30、40、50 產生）。

圖表的畫法照 v2 51，內文改寫成說明 v3：挑規律段加入 Fisher 精確檢定與 Holm 校正。版本之間的比較不放在這份報告，見完整報告附錄 D。

輸入：../experiments/E0_E1/*.csv、E3_value_summary.csv、plan_{B,A}/E3_rules.parquet、plan_{B,A}/E5_rule_eval.csv
輸出：../experiments/E1_E5_v3_report.pdf、../experiments/figures/fig*.png
執行：python3 51_E1_E5_report.py
"""
import numpy as np, pandas as pd
from common import ROOT, Report, setup_plot, read_csv, C1, C2, C3, C4, QCOLOR, QNAME
X = ROOT / "experiments"; F = X / "figures"; F.mkdir(exist_ok=True)
plt = setup_plot()
e0 = read_csv(X / "E0_E1/E0_quadrant_by_segment.csv"); sl = read_csv(X / "E0_E1/E0_single_lift.csv")
st = read_csv(X / "E0_E1/E1_stability.csv", dtype={"target": str}); lt = read_csv(X / "E0_E1/E1_length.csv", dtype={"target": str})
dec = read_csv(X / "E0_E1/E1_decision.csv").set_index("plan")
vs = read_csv(X / "E3_value_summary.csv", dtype={"target": str}); vs = vs[vs.plan.isin(["B", "A"])]
E3 = {p: pd.read_parquet(X / f"plan_{p}/E3_rules.parquet") for p in "BA"}
RE = {p: read_csv(X / f"plan_{p}/E5_rule_eval.csv", dtype={"target": str}) for p in "BA"}
PC = {"B": C1, "A": C2}; PN = {"B": "方案 B（隨機分半）", "A": "方案 A（依年份切）"}
HN = {"B": "方案 B：找規律段隨機兩半", "A": "方案 A：2017–2018 vs 2019–2020"}
CLS = ["冗餘", "近獨立", "由父條件解釋", "第二段件數不足", "第二段反轉", "第二段未通過檢定", "有研究價值"]
CN = {"第二段件數不足": "挑規律段件數不足", "第二段反轉": "挑規律段反轉", "第二段未通過檢定": "挑規律段未通過檢定"}

# 圖1 兩段是否可比：四象限比例＋單一條件 Lift（照 v2）
fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1.2, 1, 1]})
ax = axes[0]; lab = []; x = 0
for p in "BA":
    for s in ["find", "select"]:
        r = e0[(e0.plan == p) & (e0.segment == s)].iloc[0]; bottom = 0
        for q in ["01", "10", "11"]:
            ax.bar(x, r[f"pct{q}"], bottom=bottom, color=QCOLOR[q], width=.7, label=f"{q} {QNAME[q]}" if x == 0 else None); bottom += r[f"pct{q}"]
        ax.text(x, bottom + .3, f"{bottom:.1f}", ha="center", fontsize=7.5); lab.append(f"{p}\n{'找' if s == 'find' else '挑'}"); x += 1
    x += .5
ax.set_xticks([0, 1, 2.5, 3.5]); ax.set_xticklabels(lab, fontsize=8); ax.set_ylabel("%（00 未畫出）", fontsize=8.5); ax.set_ylim(0, 22)
ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3, handlelength=1, columnspacing=.6)
ax.grid(axis="x", visible=False); ax.set_title("有律師的三種代理情形比例", fontsize=9, loc="left")
for ax, p in zip(axes[1:], "BA"):
    d = sl[sl.plan == p]
    for q, c in [("01", C1), ("10", C2)]:
        ax.scatter(np.log2(d[f"lift{q}_find"]), np.log2(d[f"lift{q}_select"]), s=9, color=c, alpha=.7, label=q)
    r = [np.corrcoef(np.log(d[f"lift{q}_find"]), np.log(d[f"lift{q}_select"]))[0, 1] for q in ["01", "10"]]
    lim = [-4.5, 3.5]; ax.plot(lim, lim, color="#999999", lw=.8, ls="--"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_title(f"方案 {p}：單一條件的提升度", fontsize=9, loc="left")
    ax.text(3.3, -4.2, f"相關 r\n01＝{r[0]:.2f}\n10＝{r[1]:.2f}", ha="right", va="bottom", fontsize=7.5, color="#555555")
    ax.set_xlabel("找規律段 log₂ 提升度", fontsize=8); ax.set_ylabel("挑規律段 log₂ 提升度", fontsize=8)
axes[1].legend(fontsize=7, frameon=False, title="代理情形", title_fontsize=7)
fig.suptitle("圖 1　找規律段和挑規律段的組成很接近（方案 B 幾乎完全相同）", x=.01, ha="left", fontsize=10)
fig.tight_layout(); fig.savefig(F / "fig1_segments.png", dpi=200); plt.close()

# 圖2 E1 門檻
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
bins = ["30–99", "100–299", "300–999", "1000–2999", "≥3000"]
for ax, q in zip(axes, ["01", "10"]):
    for p in "BA":
        d = st[(st.plan == p) & (st.target == q)].set_index("n_bin").reindex(bins)
        ax.plot(range(5), d.same_strong_pct, marker="o", color=PC[p], lw=2, label=HN[p])
    ax.axhline(80, color=C4, ls="--", lw=1); ax.axvline(1.5, color="#bbbbbb", ls=":", lw=1); ax.text(1.55, 97, "門檻 300", fontsize=8, color="#666666")
    ax.set_xticks(range(5)); ax.set_xticklabels(bins, fontsize=7.5); ax.set_title(f"代理情形＝{q}", fontsize=9.5, loc="left"); ax.set_ylim(50, 100)
    ax.set_xlabel("條件件數 n(z)", fontsize=8)
axes[0].set_ylabel("後半仍同向且明顯 %"); axes[1].legend(fontsize=7, frameon=False, loc="lower right")
fig.suptitle("圖 2　前半明顯的條件，在後半仍然成立的比例（橘線 80% 為判準）", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig2_E1_stability.png", dpi=200); plt.close()

# 圖3 E3 研究價值分類（含未通過檢定）
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6), sharey=True)
cc = {"冗餘": "#d0d0d0", "近獨立": "#b0b8c0", "由父條件解釋": "#8a96a3", "第二段件數不足": C4, "第二段反轉": "#d9534f", "第二段未通過檢定": "#f0ad4e", "有研究價值": C3}
for ax, q in zip(axes, ["01", "10"]):
    for i, p in enumerate("BA"):
        d = vs[(vs.plan == p) & (vs.target == q)][CLS].sum(); left = 0
        for c in CLS:
            ax.barh(i, d[c], left=left, color=cc[c], height=.6, label=CN.get(c, c) if (q == "01" and i == 0) else None); left += d[c]
        ax.text(left + 30, i, f"價值 {int(d['有研究價值'])}", va="center", fontsize=7.5)
    ax.set_yticks(range(2)); ax.set_yticklabels(["方案 B", "方案 A"]); ax.invert_yaxis(); ax.set_title(f"代理情形＝{q}", fontsize=9.5, loc="left")
    ax.set_xlabel("規則數", fontsize=8.5); ax.grid(axis="y", visible=False); ax.set_xlim(0, 3400)
fig.legend(fontsize=7, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.02))
fig.suptitle("圖 3　E3 每條候選規則停在哪一項檢查", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, .13, 1, 1)); fig.savefig(F / "fig3_E3_value.png", dpi=200); plt.close()

# 圖4 挑規律段的統計檢定：進入檢定 → 同方向 → 通過 BH → 通過 Holm
FN = {}
for p in "BA":
    e = E3[p]; f_ = e[e.sel_in_family]
    FN[p] = {q: [int((f_.target == q).sum()), int(((f_.sel_replicated == "同方向") & (f_.target == q)).sum()),
                 int((f_.sel_bh_pass & (f_.sel_replicated == "同方向") & (f_.target == q)).sum()),
                 int((f_.sel_holm_pass & (f_.sel_replicated == "同方向") & (f_.target == q)).sum())] for q in ["01", "10"]}
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
STEP = ["進入檢定", "挑規律段同方向", "通過 BH（並列）", "通過 Holm（採用）"]; SC = ["#b0b8c0", C2, C4, C3]
for ax, p in zip(axes, "BA"):
    for j, q in enumerate(["01", "10"]):
        for k in range(4):
            v = FN[p][q][k]; ax.bar(j * 5 + k, v, color=SC[k], width=.85, label=STEP[k] if (p == "B" and j == 0) else None)
            ax.text(j * 5 + k, v + 4, str(v), ha="center", fontsize=7.5)
    ax.set_xticks([1.5, 6.5]); ax.set_xticklabels(["01 只有原告", "10 只有被告"], fontsize=8.5); ax.set_title(PN[p], fontsize=9.5, loc="left")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("規則數"); fig.legend(fontsize=7.5, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.02))
fig.suptitle("圖 4　挑規律段的統計檢定：方向相同的規則中，約四成通過 Holm 校正", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, .1, 1, 1)); fig.savefig(F / "fig4_E3_test.png", dpi=200); plt.close()

# 圖5 精選規則在兩段的相對父條件（方案 B）
R = RE["B"]
fig, ax = plt.subplots(figsize=(6.4, 3.9))
TC = {"強化型・集中": C1, "強化型・缺乏": C2, "反差型": C3}
for t, c in TC.items():
    d = R[R.類型 == t]; ax.scatter(np.log2(d.lift_vs_parent), np.log2(d.sel_lift_vs_parent), s=14, color=c, alpha=.75, label=f"{t}（{len(d)}）")
lim = [-6, 4]; ax.plot(lim, lim, color="#999999", lw=.8, ls="--"); ax.axhline(0, color="#bbbbbb", lw=.8); ax.axvline(0, color="#bbbbbb", lw=.8)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("找規律段：相對父條件 log₂"); ax.set_ylabel("挑規律段：相對父條件 log₂")
ax.legend(fontsize=8, frameon=False, loc="upper left")
ax.set_title("圖 5　方案 B 精選規則在兩段的強度（越靠近虛線，兩段越一致）", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(F / "fig5_E4_two_segments.png", dpi=200); plt.close()

# 圖6 逐年穩定
YC = {"每年同方向": C3, "僅一年例外": C4, "多年不一致": "#d9534f"}
fig, ax = plt.subplots(figsize=(7.2, 1.8))
for i, p in enumerate("BA"):
    g = RE[p].yearly.value_counts(); left = 0; tot = g.sum()
    for c, col in YC.items():
        v = g.get(c, 0); ax.barh(i, v / tot * 100, left=left, color=col, height=.6, label=c if i == 0 else None)
        if v: ax.text(left + v / tot * 50, i, str(v), ha="center", va="center", fontsize=7.5, color="white")
        left += v / tot * 100
ax.set_yticks(range(2)); ax.set_yticklabels([PN[p] for p in "BA"], fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 100)
ax.set_xlabel("精選規則 %"); ax.legend(fontsize=7.5, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(.5, 1.0)); ax.grid(axis="y", visible=False)
ax.set_title("圖 6　E5 逐年檢查（2017–2022 每一年的方向是否和找規律段相同）", loc="left", fontsize=10, pad=18)
fig.tight_layout(); fig.savefig(F / "fig6_E5_yearly.png", dpi=200); plt.close()

# ===== PDF =====
P = Report("E1–E5：找規律、挑規律與統計檢定", "四象限配對探勘 v3　｜　資料：2017–2022（2023–2025 未使用）", X / "E1_E5_v3_report.pdf",
           fig_dir=F, footer="E1–E5 v3 報告")
nB, nA = len(RE["B"]), len(RE["A"]); robB, robA = int(RE["B"].robust.sum()), int(RE["A"].robust.sum())
tot = {p: [sum(FN[p][q][k] for q in ["01", "10"]) for k in range(4)] for p in "BA"}
P.box(f"<b>結論</b>：① 只用找規律段重新決定門檻，方案 A、B 都選出 <b>最少 {int(dec.loc['B', 'mmin'])} 件、最多 {int(dec.loc['B', 'kmax'])} 項</b>。"
      f"② 方案 B 進入挑規律段檢定的候選規則有 {tot['B'][0]} 條，其中 {tot['B'][1]} 條方向相同，再經 Fisher 精確檢定與 Holm 校正，"
      f"<b>{tot['B'][3]} 條通過</b>（並列的 BH 校正為 {tot['B'][2]} 條）。"
      f"③ 合併相似規則後，方案 B 有 {nB} 條精選規則，其中 <b>{robB} 條逐年穩健</b>，這就是最終測試用的規則名單。方案 A 為 {nA} 條，其中 {robA} 條逐年穩健。")

P.H("一、本報告的內容")
P.P("這份報告說明問題一「誰會請律師」的規則探勘，從決定門檻到逐年檢查。資料只用 2017–2022 年，切成兩段，2023–2025 年完全不使用：")
P.T([["段", "角色", "方案 B（主要）", "方案 A（敏感度）"],
     ["找規律", "列舉條件、計算提升度與相對父條件倍數、決定門檻", "2017–2022 每年隨機一半", "2017–2020"],
     ["挑規律", "E3 方向檢查與統計檢定、E4 保守強度", "另一半", "2021–2022"],
     ["逐年檢查", "E5", "2017–2022 六年", "2017–2022 六年"],
     ["最終測試", "規則名單確定後才使用", "2023–2025", "2023–2025"]], [24, 72, 40, 36], fs=8.4)
P.P("挑規律段除了要求方向相同，還要通過統計檢定：對每一個父條件做單尾 Fisher 精確檢定，取最大的 p 值，"
    "再把所有進入檢定的候選規則一起做 Holm 校正（α＝0.05）。")

P.H("二、核對：程式算的是對的")
P.T([["項目", "核對內容", "結果"],
     ["條件列舉（10）", "找規律段、挑規律段的全部條件與四象限計數", "和前一版完全相同"],
     ["E1（11）", "穩定性表、條件長度表，事先寫好的判準選出 300 件、3 項", "和前一版完全相同"],
     ["E3（30）", "關掉統計檢定時，每條規則的分類和前一版完全相同", "完全相同"],
     ["E3（30）", "通過檢定的規則都包含在前一版的有研究價值規則中、p 值只在候選範圍內計算、Holm 通過的都通過 BH", "全部成立"],
     ["單元測試", "Fisher 檢定和 scipy 一致、Holm 與 BH 和手算一致、沒有規則通過時不會出錯（共 18 項）", "全部通過"]], [26, 118, 28], fs=8.4)

P.H("三、E0：兩段可以比較嗎")
P.IMG("fig1_segments.png", 172)
b1 = e0.set_index(["plan", "segment"])
P.P(f"方案 B 兩段的四種代理情形比例相差不到 0.15 個百分點，單一條件提升度的相關係數至少 0.98，兩段的差異只來自隨機。"
    f"方案 A 的挑規律段（2021–2022）只有原告有律師的比例是 {b1.loc[('A', 'select'), 'pct01']:.2f}%，"
    f"比找規律段高 {b1.loc[('A', 'select'), 'pct01'] - b1.loc[('A', 'find'), 'pct01']:.2f} 個百分點。所以提升度一律以各段自己的整體比例為基準。")

P.H("四、E1：決定門檻")
P.P("在找規律段內再切兩半，檢查前半明顯的條件在後半是否仍同方向而且明顯。判準事先寫好："
    "<b>最少件數</b>取最小的件數級距，01 和 10 都有至少 80% 仍同向且明顯、少於 7% 反轉。"
    "<b>最多項數</b>取最大的項數，至少一種代理情形有 5% 以上的明顯條件，相對每個父條件都多 2 個百分點以上。")
P.IMG("fig2_E1_stability.png", 165)
s3 = st[st.n_bin == "300–999"].set_index(["plan", "target"]); s1 = st[st.n_bin == "100–299"].set_index(["plan", "target"])
P.B(f"件數 300–999 時，方案 B 的 01 和 10 分別有 {s3.loc[('B', '01'), 'same_strong_pct']:.0f}% 和 {s3.loc[('B', '10'), 'same_strong_pct']:.0f}% 仍成立，"
    f"方案 A 為 {s3.loc[('A', '01'), 'same_strong_pct']:.0f}% 和 {s3.loc[('A', '10'), 'same_strong_pct']:.0f}%。",
    f"件數 100–299 時，10 只剩 {s1.loc[('B', '10'), 'same_strong_pct']:.0f}% 和 {s1.loc[('A', '10'), 'same_strong_pct']:.0f}%，未達 80%，所以最少件數是 300。")
lk = lt[(lt.k <= 4) & lt.plan.isin(["B", "A"])].pivot_table(index="k", columns=["plan", "target"], values="pct")
P.T([["條件項數", "B 01", "B 10", "A 01", "A 10"]] +
    [[k] + [f"{lk.loc[k, (p, q)]:.1f}%" for p in "BA" for q in ["01", "10"]] for k in lk.index], [28, 28, 28, 28, 28], fs=8.4)
P.P("表中是明顯而且不冗餘的條件中，相對每個父條件都多 2 個百分點以上的比例。4 項以後都低於 5%，所以最多項數是 3。")

P.H("五、E3：篩選與統計檢定")
P.IMG("fig3_E3_value.png", 172)
v = vs.groupby("plan")[CLS].sum()
P.P("每條候選規則依序檢查是否冗餘、是否明顯、是否有新資訊、挑規律段件數是否足夠、方向是否相同、是否通過統計檢定。圖 3 顯示每條規則停在哪一項。"
    "大多數候選規則在前三項就被排除，因為它們只是重複父條件已經說過的事。")
P.IMG("fig4_E3_test.png", 165)
P.B(f"方案 B：{tot['B'][1]} 條方向相同的規則中，{tot['B'][3]} 條通過 Holm 校正，"
    f"{int(v.loc['B', '第二段未通過檢定'])} 條方向相同但未通過檢定。也就是說，方向相同不代表差距大到可以排除碰巧。",
    f"方案 A：{tot['A'][1]} 條方向相同，{tot['A'][3]} 條通過 Holm 校正。",
    f"並列的 BH 校正比較寬鬆，方案 B 有 {tot['B'][2]} 條通過。本研究採用 Holm 校正，BH 只作為參考。")
fe = E3["B"]; fe = fe[fe.sel_in_family & (fe.sel_replicated == "同方向")]
fe = fe.assign(ok=fe.sel_holm_pass, strength=np.exp(np.abs(np.log(fe.sel_lift_vs_parent))))
g = fe.groupby("ok").agg(n=("ok", "size"), s=("strength", "median"), o=("sel_o", "median"), k2=("k", lambda x: (x >= 2).mean() * 100))
P.T([["方案 B，挑規律段同方向的規則", "條數", "倍數中位數", "屬於該代理情形的件數中位數", "兩項以上條件的比例"],
     ["通過 Holm 校正", int(g.loc[True, "n"]), f"{g.loc[True, 's']:.2f}", f"{g.loc[True, 'o']:.0f}", f"{g.loc[True, 'k2']:.0f}%"],
     ["沒有通過", int(g.loc[False, "n"]), f"{g.loc[False, 's']:.2f}", f"{g.loc[False, 'o']:.0f}", f"{g.loc[False, 'k2']:.0f}%"]], [56, 20, 26, 46, 30], fs=8.4)
P.P(f"沒有通過檢定的規則，倍數並不小（中位數 {g.loc[False, 's']:.2f} 倍），主要差在件數：條件內真正屬於該代理情形的案件，中位數只有 {g.loc[False, 'o']:.0f} 件，"
    f"通過的規則則有 {g.loc[True, 'o']:.0f} 件。件數這麼少時，多幾件或少幾件都可能只是運氣。"
    f"而且沒通過的規則有 {g.loc[False, 'k2']:.0f}% 是兩項以上的細分條件，必須相對每一個父條件都顯著，門檻更高。"
    f"另外，同時檢定 {tot['B'][0]} 條規則也讓校正後的 p 值變大。")

P.H("六、E4–E5：精選規則與逐年檢查")
t = pd.concat([RE[p].groupby(["target", "類型"]).size().rename(p) for p in "BA"], axis=1).fillna(0)
P.T([["代理情形", "類型", "方案 B", "方案 A"]] + [[i[0], i[1], int(r.B), int(r.A)] for i, r in t.iterrows()] +
    [["合計", "", nB, nA]], [24, 40, 30, 30], fs=8.6)
P.IMG("fig5_E4_two_segments.png", 140)
P.P("通過檢定的規則依保守強度排序，也就是兩段相對父條件倍數中較弱的一段。同一種代理情形、同方向、案件重疊 Jaccard 至少 0.9 的規則合併成一條，"
    "父條件預期件數至少 10 件。圖 5 的點都在左下或右上，因為方向相同本來就是入選條件，離虛線越遠，兩段的強度差越多。")
P.IMG("fig6_E5_yearly.png", 165)
P.B(f"方案 B 的 {nB} 條精選規則中，{robB} 條逐年穩健（每年同方向或只有一年例外）。方案 A 為 {robA} 條中的 {robA} 條。" if robA == nA else
    f"方案 B 的 {nB} 條精選規則中，{robB} 條逐年穩健（每年同方向或只有一年例外）。方案 A 為 {nA} 條中的 {robA} 條。")

P.H("七、由實驗定出的設定")
P.T([["設定", "值", "依據"],
     ["主要規則名單", f"方案 B 逐年穩健的 {robB} 條規則（{RE['B'][RE['B'].robust].condition.nunique()} 個條件）", "隨機分半的兩段只差在隨機，最適合檢查規則是不是碰巧"],
     ["敏感度規則名單", f"方案 A 逐年穩健的 {robA} 條", "依年份切，檢查規律是否隨年代改變"],
     ["最少件數、最多項數", f"{int(dec.loc['B', 'mmin'])} 件、{int(dec.loc['B', 'kmax'])} 項", "E1 只用找規律段，判準事先寫好"],
     ["統計檢定", "單尾 Fisher 精確檢定，每個父條件都檢定取最大 p 值，Holm 校正 α＝0.05", "Webb（2007）、Hämäläinen 與 Webb（2019）"],
     ["其他門檻", "提升度與相對父條件 1.5 倍、Jaccard 0.9、父條件預期至少 10 件、逐年至少 100 件", "敏感度分析見 84 號"],
     ["最終測試", "規則名單確定後，才在 2023–2025 檢驗", "見最終測試報告"]], [30, 70, 72], fs=8.4)
P.build()
print("輸出：", X / "E1_E5_v3_report.pdf")
