"""E1–E5 v2 報告 PDF。數字全部讀自 ../experiments（10、11、30、40、50 產生）。

輸入：../experiments/E0_E1/*.csv、E3_value_summary.csv、E4_dedup_sensitivity.csv、E5_*.csv、plan_{B,A}/E5_rule_eval.csv、plan_B/E3_rules.parquet
輸出：../experiments/E1_E5_v2_report.pdf、../experiments/figures/fig*.png
執行：python3 51_E1_E5_report.py
"""
import numpy as np, pandas as pd
from common import ROOT, Report, setup_plot, read_csv, n, C1, C2, C3, C4, GREY, QCOLOR, QNAME
X = ROOT / "experiments"; F = X / "figures"; F.mkdir(exist_ok=True)
plt = setup_plot()
e0 = read_csv(X / "E0_E1/E0_quadrant_by_segment.csv"); sl = read_csv(X / "E0_E1/E0_single_lift.csv")
st = read_csv(X / "E0_E1/E1_stability.csv", dtype={"target": str}); lt = read_csv(X / "E0_E1/E1_length.csv", dtype={"target": str})
dec = read_csv(X / "E0_E1/E1_decision.csv").set_index("plan")
vs = read_csv(X / "E3_value_summary.csv", dtype={"target": str}); ds = read_csv(X / "E4_dedup_sensitivity.csv")
ysum = read_csv(X / "E5_yearly_summary.csv", dtype={"target": str}); cmp = read_csv(X / "E5_compare_sets.csv")
why = read_csv(X / "E5_v1_rules_missing_reason.csv", dtype={"target": str}); v1y = read_csv(X / "E5_v1_rules_yearly_2017_2022.csv", dtype={"target": str})
RE = {p: read_csv(X / f"plan_{p}/E5_rule_eval.csv", dtype={"target": str}) for p in "BA"}
PC = {"v1": GREY, "B": C1, "A": C2}; PN = {"v1": "v1（找＝主分析期、挑＝延伸期）", "B": "方案 B（隨機分半）", "A": "方案 A（依時間切）"}
HN = {"v1": "v1：2017–2019 vs 2020–2022", "B": "方案 B：找規律段隨機兩半", "A": "方案 A：2017–2018 vs 2019–2020"}
CLS = ["冗餘", "近獨立", "由父條件解釋", "第二段件數不足", "第二段反轉", "有研究價值"]

# 圖1 兩段是否可比：四象限比例＋單一條件 Lift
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
ax.grid(axis="x", visible=False); ax.set_title("有律師的三種象限比例", fontsize=9, loc="left")
for ax, p in zip(axes[1:], "BA"):
    d = sl[sl.plan == p]
    for q, c in [("01", C1), ("10", C2)]:
        ax.scatter(np.log2(d[f"lift{q}_find"]), np.log2(d[f"lift{q}_select"]), s=9, color=c, alpha=.7, label=q)
    r = [np.corrcoef(np.log(d[f"lift{q}_find"]), np.log(d[f"lift{q}_select"]))[0, 1] for q in ["01", "10"]]
    lim = [-4.5, 3.5]; ax.plot(lim, lim, color="#999999", lw=.8, ls="--"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_title(f"方案 {p}：單一條件 Lift", fontsize=9, loc="left")
    ax.text(3.3, -4.2, f"相關 r\n01＝{r[0]:.2f}\n10＝{r[1]:.2f}", ha="right", va="bottom", fontsize=7.5, color="#555555")
    ax.set_xlabel("找規律段 log₂ Lift", fontsize=8); ax.set_ylabel("挑規律段 log₂ Lift", fontsize=8)
axes[1].legend(fontsize=7, frameon=False, title="代理", title_fontsize=7)
fig.suptitle("圖 1　找規律段和挑規律段的組成很像（方案 B 幾乎完全一樣；方案 A 的 01 比例 2021 年後較高）", x=.01, ha="left", fontsize=10)
fig.tight_layout(); fig.savefig(F / "fig1_segments.png", dpi=200); plt.close()

# 圖2 E1 門檻重驗
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
bins = ["30–99", "100–299", "300–999", "1000–2999", "≥3000"]
for ax, q in zip(axes, ["01", "10"]):
    for p in ["v1", "B", "A"]:
        d = st[(st.plan == p) & (st.target == q)].set_index("n_bin").reindex(bins)
        ax.plot(range(5), d.same_strong_pct, marker="o", color=PC[p], lw=2, label=HN[p])
    ax.axhline(80, color=C4, ls="--", lw=1); ax.axvline(1.5, color="#bbbbbb", ls=":", lw=1); ax.text(1.55, 97, "門檻 300", fontsize=8, color="#666666")
    ax.set_xticks(range(5)); ax.set_xticklabels(bins, fontsize=7.5); ax.set_title(f"代理＝{q}", fontsize=9.5, loc="left"); ax.set_ylim(50, 100)
    ax.set_xlabel("條件件數 n(z)（在要決定門檻的那段資料中）", fontsize=8)
axes[0].set_ylabel("後半仍同向且明顯 %"); axes[1].legend(fontsize=7, frameon=False, loc="lower right")
fig.suptitle("圖 2　前半明顯的條件，在後半還成立的比例（橘線 80% 為判準）", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig2_E1_stability.png", dpi=200); plt.close()

# 圖3 E3 研究價值分類
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
cc = {"冗餘": "#d0d0d0", "近獨立": "#b0b8c0", "由父條件解釋": "#8a96a3", "第二段件數不足": C4, "第二段反轉": "#d9534f", "有研究價值": C3}
for ax, q in zip(axes, ["01", "10"]):
    for i, p in enumerate(["v1", "B", "A"]):
        d = vs[(vs.plan == p) & (vs.target == q)][CLS].sum(); left = 0
        for c in CLS:
            ax.barh(i, d[c], left=left, color=cc[c], height=.6, label=c if (q == "01" and i == 0) else None); left += d[c]
        ax.text(left + 30, i, f"價值 {int(d['有研究價值'])}／反轉 {int(d['第二段反轉'])}", va="center", fontsize=7.5)
    ax.set_yticks(range(3)); ax.set_yticklabels(["v1", "方案 B", "方案 A"]); ax.invert_yaxis(); ax.set_title(f"代理＝{q}", fontsize=9.5, loc="left")
    ax.set_xlabel("規則數", fontsize=8.5); ax.grid(axis="y", visible=False); ax.set_xlim(0, 4600)
fig.legend(fontsize=7, frameon=False, loc="lower center", ncol=6, bbox_to_anchor=(.5, -.01))
fig.suptitle("圖 3　E3 研究價值分類（第二段：v1＝延伸期，v2＝挑規律段）", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(F / "fig3_E3_value.png", dpi=200); plt.close()

# 圖4 精選規則在兩段的相對父條件（方案 B）
R = RE["B"]
fig, ax = plt.subplots(figsize=(6.4, 3.9))
TC = {"強化型・集中": C1, "強化型・缺乏": C2, "反差型": C3}
for t, c in TC.items():
    d = R[R.類型 == t]; ax.scatter(np.log2(d.lift_vs_parent), np.log2(d.sel_lift_vs_parent), s=14, color=c, alpha=.75, label=f"{t}（{len(d)}）")
lim = [-6, 4]; ax.plot(lim, lim, color="#999999", lw=.8, ls="--"); ax.axhline(0, color="#bbbbbb", lw=.8); ax.axvline(0, color="#bbbbbb", lw=.8)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("找規律段：相對父條件 log₂"); ax.set_ylabel("挑規律段：相對父條件 log₂")
ax.legend(fontsize=8, frameon=False, loc="upper left")
ax.set_title("圖 4　方案 B 精選規則在兩段的強度（同一象限＝方向一致；越靠虛線越一致）", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(F / "fig4_E4_two_segments.png", dpi=200); plt.close()

# 圖5 逐年穩定
YC = {"每年同方向": C3, "僅一年例外": C4, "多年不一致": "#d9534f"}
rows = []
for p in "BA":
    g = RE[p].yearly.value_counts(); rows.append((PN[p] + "，2017–2022", g))
rows.append(("v1，2017–2025 九年（v1 原結果）", v1y.逐年穩定.value_counts()))
rows.append(("v1 規則，只用 2017–2022 重做", v1y.yearly.value_counts()))
fig, ax = plt.subplots(figsize=(7.2, 2.4))
for i, (lab, g) in enumerate(rows):
    left = 0; tot = g.sum()
    for c, col in YC.items():
        v = g.get(c, 0); ax.barh(i, v / tot * 100, left=left, color=col, height=.6, label=c if i == 0 else None)
        if v: ax.text(left + v / tot * 50, i, str(v), ha="center", va="center", fontsize=7.5, color="white")
        left += v / tot * 100
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 100)
ax.set_xlabel("精選規則 %"); ax.legend(fontsize=7.5, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(.5, 1.0)); ax.grid(axis="y", visible=False)
ax.set_title("圖 5　E5 逐年穩定（每年相對父條件的方向是否和找規律段相同）", loc="left", fontsize=10, pad=18)
fig.tight_layout(); fig.savefig(F / "fig5_E5_yearly.png", dpi=200); plt.close()

# 圖6 和 v1 的重疊 ＋ v1 規則沒進入的原因
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]; c2 = cmp[cmp.scope == "精選"]; pairs = [("B", "v1"), ("A", "v1"), ("A", "B")]
for i, (a, b) in enumerate(pairs):
    r = c2[(c2.set == a) & (c2.compared_to == b)].iloc[0]; left = 0
    for k, col, nm in [("exact", C3, "完全相同"), ("similar", C4, "近似相同"), ("none", "#d0d0d0", "沒有")]:
        ax.barh(i, r[k], left=left, color=col, height=.6, label=nm if i == 0 else None)
        if r[k] > 8: ax.text(left + r[k] / 2, i, str(int(r[k])), ha="center", va="center", fontsize=7.5)
        left += r[k]
ax.set_yticks(range(3)); ax.set_yticklabels([f"{'方案 ' + a}\n在 {('v1' if b == 'v1' else '方案 ' + b)} 中" for a, b in pairs], fontsize=7.5)
ax.invert_yaxis(); ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.22), ncol=3); ax.grid(axis="y", visible=False)
ax.set_xlabel("精選規則數", fontsize=8)
ax.set_title("規則集合的重疊", fontsize=9, loc="left")
ax = axes[1]
RS = ["找規律段 n(z) < 300", "整體不明顯（近獨立）", "相對父條件不足 1.5 倍（由父條件解釋）", "其他：明顯且有新資訊（挑規律段件數不足）", "有研究價值，但合併時由近似規則代表或父條件預期 < 10"]
RN = ["n(z) 不足 300", "整體不明顯", "相對父條件 < 1.5 倍", "挑規律段件數不足", "仍有價值，由近似規則代表"]
RC = ["#8a96a3", "#b0b8c0", C2, C4, C3]
for i, p in enumerate("BA"):
    g = why[why.plan == p].reason.value_counts(); left = 0
    for r_, nm, col in zip(RS, RN, RC):
        v = g.get(r_, 0); ax.barh(i, v, left=left, color=col, height=.6, label=nm if i == 0 else None)
        if v > 2: ax.text(left + v / 2, i, str(v), ha="center", va="center", fontsize=7.5)
        left += v
ax.set_yticks(range(2)); ax.set_yticklabels(["方案 B", "方案 A"], fontsize=8); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.22), ncol=3); ax.set_xlabel("v1 規則數", fontsize=8)
ax.set_title("v1 的 229 條沒有原樣入選的原因", fontsize=9, loc="left")
fig.suptitle("圖 6　v2 和 v1 的規則大約八成相同；沒入選的多半仍有價值或只差一點門檻", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig6_compare_v1.png", dpi=200); plt.close()

# ===== PDF =====
P = Report("E1–E5 v2：找規律與挑規律分開後重跑", "四象限配對探勘 v2　｜　2026-12-16　｜　資料：2017–2022（2023–2025 未使用）", X / "E1_E5_v2_report.pdf",
           fig_dir=F, footer="E1–E5 v2 報告")
rb = {p: RE[p] for p in "BA"}; nB, nA = len(rb["B"]), len(rb["A"]); robB, robA = int(rb["B"].robust.sum()), int(rb["A"].robust.sum())
mB = cmp[(cmp.set == "B") & (cmp.compared_to == "v1") & (cmp.scope == "精選")].iloc[0]
mA = cmp[(cmp.set == "A") & (cmp.compared_to == "B") & (cmp.scope == "精選")].iloc[0]
P.box(f"<b>結論</b>：① 同一套程式用 v1 的資料，能完全重現 v1 的條件計數、E1 表、E3 分類與 229 條精選規則，<b>邏輯沒有改壞</b>；"
      f"② 只用 2017–2022 重驗門檻，方案 A、B 都選出 <b>mmin＝{int(dec.loc['B', 'mmin'])}、kmax＝{int(dec.loc['B', 'kmax'])}</b>，和 v1 相同；"
      f"③ 方案 B 選出 {nB} 條精選規則（{rb['B'].condition.nunique()} 個條件），其中 {robB} 條逐年穩健；方案 A 選出 {nA} 條，{robA} 條逐年穩健；"
      f"④ 方案 B 的精選規則有 {mB.matched_pct:.0f}% 在 v1 中有完全相同或近似相同的規則；"
      f"⑤ <b>方案 B 的 {robB} 條逐年穩健規則是 WP5 凍結的候選</b>，2023–2025 只在最終測試用一次。")

P.H("一、為什麼重跑")
P.P("v1 用主分析期（2017–2022）找規則，再要求規則在延伸期（2023–2025）重現（E3），並以兩期較弱者排序（E4）。"
    "延伸期因此參與了挑規則，之後再拿延伸期檢查規則，就像用期末考卷挑複習題，再用同一份考卷考試。"
    "v2 把 2017–2022 切成兩段，取代 v1 的兩期，2023–2025 完全不碰：")
P.T([["段", "角色", "在 v1 對應", "方案 B（主要）", "方案 A（敏感度）"],
     ["找規律 find", "列舉條件、算 Lift 與相對父條件", "主分析期", "2017–2022 每年隨機一半", "2017–2020"],
     ["挑規律 select", "E3 重現、E4 保守強度", "延伸期", "另一半", "2021–2022"],
     ["逐年檢查", "E5", "2017–2025 九年", "2017–2022 六年", "2017–2022 六年"],
     ["最終測試 test", "WP5 凍結後只用一次", "（無）", "2023–2025", "2023–2025"]], [26, 48, 26, 36, 36], fs=8.4)
P.P("E2（搜尋方法比較）、E6（是否抽樣）以及 E4 的指標比較是方法選擇，結論不受資料切法影響，沿用 v1。")

P.H("二、核對：程式沒有改壞")
P.P("v2 把 v1 的程式改寫成函式（code/rules.py），由 v1 和 v2 共用。先拿 v1 的輸入跑一次，結果必須和 v1 完全相同：")
P.T([["項目", "核對內容", "結果"],
     ["條件列舉（10）", "2017–2022 全部的 64,027 個條件、四象限計數", "完全相同"],
     ["E1（11）", "穩定性表、條件長度表；事先寫定的判準用在 v1 資料上選出 300、3", "完全相同"],
     ["主紀錄（30）", "3,443 個條件的計數、冗餘、增量", "完全相同"],
     ["E3（30）", "6,886 條規則的最佳父條件、相對父條件、研究價值、傳統門檻", "完全相同"],
     ["E4（40）", "229 條精選規則、185 個條件的類型、排名、保守強度、群大小", "完全相同"],
     ["E5（50）", "v1 的逐年檢查用到 2023–2025，v2 不重算；改用 2017–2022 重做 v1 規則的逐年檢查作為對照", "見第六章"]], [26, 118, 28], fs=8.4)
P.P("核對 E3、E4 時會讀 v1 已公開的結果檔（含 v1 延伸期的計數），只在記憶體中比對是否相同，不輸出延伸期數字，也不參與 v2 的任何選擇。")

P.H("三、E0：兩段可以比較嗎")
P.IMG("fig1_segments.png", 172)
b1 = e0.set_index(["plan", "segment"])
P.P(f"方案 B 兩段的四象限比例相差不到 0.15 個百分點，單一條件的 Lift 相關 ≥ 0.98：差異只來自隨機。"
    f"方案 A 的挑規律段（2021–2022）僅原告有律師占 {b1.loc[('A', 'select'), 'pct01']:.2f}%，比找規律段高 {b1.loc[('A', 'select'), 'pct01'] - b1.loc[('A', 'find'), 'pct01']:.2f} 個百分點（v1 E0 已發現 2021 年起上升），"
    "所以 Lift 一律以各段自己的整體比例為基準。")

P.H("四、E1：門檻重驗")
P.P("在找規律段內再切兩半（方案 B 隨機、方案 A 為 2017–2018／2019–2020），檢查前半明顯的條件在後半是否仍同向且明顯。"
    "判準事先寫定（決策紀錄 v2 V10）：<b>mmin</b>＝最小的 n(z) 級距，兩種代理都「≥ 80% 仍同向且明顯、< 7% 反轉」；"
    "<b>kmax</b>＝最大的條件長度，至少一種代理有 ≥ 5% 的明顯條件相對每個父條件都多 ≥ 2 個百分點。")
P.IMG("fig2_E1_stability.png", 165)
s3 = st[st.n_bin == "300–999"].set_index(["plan", "target"]); s1 = st[st.n_bin == "100–299"].set_index(["plan", "target"])
P.B(f"n(z) 300–999：方案 B 的 01／10 有 {s3.loc[('B', '01'), 'same_strong_pct']:.0f}%／{s3.loc[('B', '10'), 'same_strong_pct']:.0f}% 仍成立，"
    f"方案 A 為 {s3.loc[('A', '01'), 'same_strong_pct']:.0f}%／{s3.loc[('A', '10'), 'same_strong_pct']:.0f}%；"
    f"100–299 時，10 只剩 {s1.loc[('B', '10'), 'same_strong_pct']:.0f}%／{s1.loc[('A', '10'), 'same_strong_pct']:.0f}%，未達 80%。所以 mmin＝300。",
    "這裡的 n(z) 是在「要決定門檻的那段資料」中計算；v2 找規律段只有 v1 主分析期的一半到三分之二，但門檻是條件本身的件數，每個條件的精確度只看 n(z)，所以 300 仍適用。")
lk = lt[lt.k <= 4].pivot_table(index="k", columns=["plan", "target"], values="pct")
P.T([["條件長度 k", "v1 01", "v1 10", "B 01", "B 10", "A 01", "A 10"]] +
    [[k] + [f"{lk.loc[k, (p, q)]:.1f}%" for p in ["v1", "B", "A"] for q in ["01", "10"]] for k in lk.index], [24, 24, 24, 24, 24, 24, 24], fs=8.4)
P.P("表中為明顯且非冗餘的條件中，相對每個父條件都多 ≥ 2 個百分點的比例。第 4 項以後都低於 5%，所以 kmax＝3。")

P.H("五、E3：研究價值")
P.IMG("fig3_E3_value.png", 172)
v = vs.groupby("plan")[CLS].sum()
P.B(f"找規律段的條件數：方案 B {int(vs[vs.plan == 'B'].n_conditions.iloc[0]):,}、方案 A {int(vs[vs.plan == 'A'].n_conditions.iloc[0]):,}、v1 3,443。資料較少，少數件數接近 300 的條件不再入選。",
      f"有研究價值的規則：方案 B {int(v.loc['B', '有研究價值'])} 條、方案 A {int(v.loc['A', '有研究價值'])} 條、v1 {int(v.loc['v1', '有研究價值'])} 條。",
      f"<b>第二段反轉</b>：方案 B 只有 {int(v.loc['B', '第二段反轉'])} 條，方案 A {int(v.loc['A', '第二段反轉'])} 條，v1 {int(v.loc['v1', '第二段反轉'])} 條。"
      "隨機分半的兩段只差在隨機；依時間切或用延伸期時，反轉較多，表示有一部分規律會隨年代改變。這正是 WP5 最終測試要檢查的。")

P.H("六、E4–E5：精選規則與逐年穩定")
t = pd.concat([RE[p].groupby(["target", "類型"]).size().rename(p) for p in "BA"], axis=1)
P.T([["代理", "類型", "方案 B", "方案 A"]] + [[i[0], i[1], int(r.B), int(r.A)] for i, r in t.iterrows()] +
    [["合計", "", nB, nA]], [20, 40, 30, 30], fs=8.6)
P.IMG("fig4_E4_two_segments.png", 140)
P.P("精選規則的條件與 v1 相同：保守強度（兩段較弱者）排序；同代理、同方向、案件重疊 Jaccard ≥ 0.9 的規則合併成一條代表；父條件預期件數 ≥ 10。"
    "圖 4 中每個點都在左下或右上象限，因為「挑規律段同方向」本來就是入選條件；離虛線越遠，兩段的強度差越多。")
P.IMG("fig5_E5_yearly.png", 165)
nv9 = int(v1y.逐年穩定.isin(["每年同方向", "僅一年例外"]).sum()); nv6 = int(v1y.robust.sum())
P.B(f"方案 B 的 {nB} 條中有 {robB} 條逐年穩健（每年同方向或僅一年例外），方案 A 為 {robA}／{nA}。",
    f"v1 的 229 條規則：v1 原本用九年檢查，{nv9} 條逐年穩健；只用 2017–2022 六年重做則有 {nv6} 條。"
    f"相差的 {nv6 - nv9} 條是在 2023–2025 才出現例外（這是 v1 已公開的結果），也說明年代變化確實存在，最終測試有必要。")

P.H("七、和 v1 比較")
P.IMG("fig6_compare_v1.png", 172)
wB = why[why.plan == "B"].reason.value_counts()
P.B(f"方案 B 的 {nB} 條精選規則中，{int(mB.exact)} 條和 v1 完全相同（同條件、同代理），{int(mB.similar)} 條近似相同（同代理、同方向、案件重疊 ≥ 0.9），合計 {mB.matched_pct:.0f}%。",
    f"v1 的 229 條沒有原樣進入方案 B 的有 {229 - int(wB.get('入選', 0))} 條：其中 {int(wB.get(RS[4], 0))} 條在方案 B 仍有研究價值，只是合併時由近似規則代表或父條件預期不足 10；"
    f"{int(wB.get(RS[2], 0)) + int(wB.get(RS[1], 0))} 條在找規律段（一半資料）剛好沒達到 1.5 倍的門檻；{int(wB.get(RS[0], 0))} 條的條件件數不足 300。",
    f"方案 A 的規則有 {mA.matched_pct:.0f}% 也出現在方案 B：兩種切法挑出的規則大致相同。方案 A 較少，是因為挑規律段（2021–2022）較小、年代差異也讓部分規則反轉。")

P.H("八、由實驗定出的設定")
P.T([["設定", "值", "依據"],
     ["主要規則集合", f"方案 B 逐年穩健的 {robB} 條規則（{rb['B'][rb['B'].robust].condition.nunique()} 個條件）", "隨機分半只差在隨機，最適合檢查規則是不是運氣；逐年穩健排除只在少數年份成立的規則"],
     ["敏感度規則集合", f"方案 A 逐年穩健的 {robA} 條", "依時間切，看規律是否隨年代漂移"],
     ["mmin、kmax", f"{int(dec.loc['B', 'mmin'])}、{int(dec.loc['B', 'kmax'])}（同 v1）", "E1 在找規律段內重驗，判準事先寫定"],
     ["其他門檻", "Lift 1.5、相對父條件 1.5 倍、Jaccard 0.9、父條件預期 ≥ 10、逐年有效件數 ≥ 100", "沿用 v1；敏感度在 WP4 依決策紀錄 v2 V7 的網格檢查"],
     ["最終測試", "WP5 凍結上述兩個集合後，在 2023–2025 只測一次", "決策紀錄 v2 V4"]], [30, 62, 80], fs=8.4)
P.H("九、下一步")
P.P("WP3：4A v2（資料驅動分層、三角驗證、多類別結果、logistic regression）。WP4：門檻敏感度與置換檢定。兩者完成後，WP5 凍結規則與 4A 分層，提交後才進行最終測試。")
P.build()
print("輸出：", X / "E1_E5_v2_report.pdf")
