"""最終測試報告 PDF（WP5）。數字全部讀自 ../final_test（60 產生）。

輸入：../final_test/verdict.csv、test_*.csv、run_info.json、frozen_4A.csv
輸出：../final_test/final_test_report.pdf、../final_test/figures/fig*.png
執行：python3 61_final_test_report.py
"""
import json
import numpy as np, pandas as pd
from common import ROOT, Report, setup_plot, read_csv, n, C1, C2, C3, C4, GREY
FT = ROOT / "final_test"; F = FT / "figures"; F.mkdir(exist_ok=True)
plt = setup_plot()
V = read_csv(FT / "verdict.csv"); tr = read_csv(FT / "test_rules.csv", dtype={"target": str}); rs = read_csv(FT / "test_rules_summary.csv")
t4 = read_csv(FT / "test_4A.csv"); mc = read_csv(FT / "test_multiclass.csv"); hc = read_csv(FT / "test_hard_case.csv")
F4 = read_csv(FT / "frozen_4A.csv"); info = json.loads((FT / "run_info.json").read_text(encoding="utf-8"))
CO = ["q01−q00", "q11−q10", "q10−q00", "q11−q01"]
pp = lambda v: f"{v * 100:+.1f}"
B = tr[(tr.set == "B（主要）")]; Be = B[B.enough]; bad = Be[~Be.same_direction]
has_court = lambda s: s.str.contains(r"(?:^| )法院=", regex=True)

# 圖1 規則：兩期的相對父條件
fig, ax = plt.subplots(figsize=(6.4, 4.0))
TC = {"強化型・集中": C1, "強化型・缺乏": C2, "反差型": C3}
for t, c in TC.items():
    d = Be[Be.類型 == t]; ax.scatter(np.log2(d.frozen_lift_vs_parent), np.log2(d.test_lift_vs_parent), s=14, color=c, alpha=.75, label=f"{t}（{len(d)}）")
ax.scatter(np.log2(bad.frozen_lift_vs_parent), np.log2(bad.test_lift_vs_parent), s=60, facecolor="none", edgecolor="#c92a2a", lw=1.3, label=f"方向反轉（{len(bad)}）")
lim = [-6, 4]; ax.plot(lim, lim, color="#999999", lw=.8, ls="--"); ax.axhline(0, color="#bbbbbb", lw=.8); ax.axvline(0, color="#bbbbbb", lw=.8)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("2017–2022（找規律段）：相對父條件 log₂"); ax.set_ylabel("2023–2025：相對父條件 log₂")
ax.legend(fontsize=8, frameon=False, loc="upper left")
ax.set_title("圖 1　方案 B 凍結規則在 2023–2025 的表現（左下、右上＝同方向）", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(F / "fig1_rules_scatter.png", dpi=200); plt.close()

# 圖2 同方向比例（依類型）
fig, ax = plt.subplots(figsize=(7.4, 3.0))
groups = [g for g in rs[rs.set == "B（主要）"].group if g != "全部"]; x = np.arange(len(groups) + 1)
for j, (s, c) in enumerate([("B（主要）", C1), ("A（敏感度）", C2), ("v1（非獨立，對照）", GREY)]):
    d = rs[rs.set == s].set_index("group").reindex(["全部"] + groups)
    ax.bar(x + (j - 1) * .26, d.same_direction_pct, .25, color=c, label=s)
ax.axhline(80, color=C4, ls="--", lw=1.2); ax.text(len(groups) + .45, 80.5, "標準 80%", fontsize=8, color="#b08000", ha="right")
ax.set_xticks(x); ax.set_xticklabels(["全部"] + [g.replace("｜", "\n") for g in groups], fontsize=7.5); ax.set_ylim(50, 102); ax.set_ylabel("同方向 %")
ax.legend(fontsize=7.5, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(.5, 1.0)); ax.grid(axis="x", visible=False)
ax.set_title("圖 2　各類規則在 2023–2025 仍同方向的比例（v1 規則用延伸期挑選，非獨立）", loc="left", fontsize=10, pad=20)
fig.tight_layout(); fig.savefig(F / "fig2_rules_by_type.png", dpi=200); plt.close()

# 圖3 4A 兩期比較（主分層）
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), sharey=True)
for ax, d in zip(axes, ["全勝", "至少部分勝訴"]):
    s = t4[(t4.strategy == "S1") & (t4.definition == d)].set_index("contrast").reindex(CO)
    y = np.arange(4)
    ax.errorbar(s.frozen_adj_diff * 100, y - .12, fmt="o", color=GREY, ms=6, label="2017–2022（凍結）")
    ax.errorbar(s.adj_diff * 100, y + .12, xerr=1.96 * s.se * 100, fmt="D", color=C2, ms=5, label="2023–2025（測試）")
    if d == "全勝":
        ax.axvspan(-5, 5, color="#e7f5ff", zorder=0); ax.axvline(10, color=C4, ls="--", lw=1)
    ax.axvline(0, color="#777777", lw=.8); ax.set_yticks(y); ax.set_yticklabels(CO, fontsize=8); ax.grid(axis="y", visible=False)
    ax.set_title(d + ("（藍帶＝原告端 ±5；虛線＝被告端 +10）" if d == "全勝" else "（只描述）"), fontsize=8.5, loc="left"); ax.set_xlabel("調整後差距（百分點）", fontsize=8.5)
axes[0].invert_yaxis(); axes[1].legend(fontsize=7.5, frameon=False, loc="lower right")
fig.suptitle("圖 3　4A 主分層：被告端在兩期都很大；原告端「全勝」擴大到 −9，「至少部分勝訴」不變", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig3_4A_periods.png", dpi=200); plt.close()

# 圖4 01 vs 00 的完整結局，兩期
OUT6 = ["原告勝訴", "勝敗互見", "原告敗訴", "裁定駁回", "移送管轄", "撤回、和解、其他"]; col = ["#2b8a3e", "#8ce99a", "#f08c00", "#c92a2a", "#868e96", "#ced4da"]
fm = F4[(F4.item == "multiclass") & (F4.contrast == "q01−q00")].set_index("outcome"); tm = mc[mc.contrast == "q01−q00"].set_index("outcome")
bars = [("2017–2022\n原告有律師", fm.pct_a), ("2017–2022\n對照（同組成）", fm.pct_c_std), ("2023–2025\n原告有律師", tm.pct_a), ("2023–2025\n對照（同組成）", tm.pct_c_std)]
fig, ax = plt.subplots(figsize=(7.2, 3.3))
for i, (lab, s) in enumerate(bars):
    bottom = 0
    for o, c in zip(OUT6, col):
        v = s.get(o, 0); ax.bar(i + (i >= 2) * .4, v, bottom=bottom, color=c, width=.7, label=o if i == 0 else None)
        if v > 6: ax.text(i + (i >= 2) * .4, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if o in ("原告勝訴", "原告敗訴", "裁定駁回") else "#333333")
        bottom += v
ax.set_xticks([0, 1, 2.4, 3.4]); ax.set_xticklabels([b[0] for b in bars], fontsize=8); ax.set_ylim(0, 100); ax.set_ylabel("M 層級全部結局 %"); ax.grid(axis="x", visible=False)
ax.legend(fontsize=7, frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(.5, -.17))
ax.set_title("圖 4　01 vs 00 的完整結局：2023–2025 原告有律師的案件「勝敗互見」更多，對照組仍有兩成被駁回", loc="left", fontsize=9.5)
fig.tight_layout(); fig.savefig(F / "fig4_multiclass_periods.png", dpi=200); plt.close()

# ===== PDF =====
R = Report("最終測試：2023–2025", "WP5　｜　2026-12-16　｜　凍結提交 " + info["preregistration_commit"][:7] + "（" + info["preregistration_commit"].split()[1][:16].replace("T", " ") + "）後執行一次",
           FT / "final_test_report.pdf", fig_dir=F, footer="最終測試報告")
vv = V.set_index("criterion")
b_all = rs[(rs.set == "B（主要）") & (rs.group == "全部")].iloc[0]; a_all = rs[(rs.set == "A（敏感度）") & (rs.group == "全部")].iloc[0]
s1 = t4[t4.strategy == "S1"].set_index(["contrast", "definition"])
R.box(f"<b>結論</b>：五項事先寫定的標準中，<b>四項通過、一項未通過</b>。"
      f"① <b>規則（R1，新證據）</b>：方案 B 的凍結規則在 2023–2025 有 <b>{b_all.same_direction_pct:.1f}%</b> 仍同方向（標準 80%）；方案 A {a_all.same_direction_pct:.1f}%。"
      f"② <b>4A 被告端（A1、A2）</b>：{pp(s1.loc[('q10−q00', '全勝'), 'adj_diff'])}、{pp(s1.loc[('q11−q01', '全勝'), 'adj_diff'])}，通過。"
      f"③ <b>4A 原告端</b>：11 vs 10 {pp(s1.loc[('q11−q10', '全勝'), 'adj_diff'])} 通過；<b>01 vs 00 為 {pp(s1.loc[('q01−q00', '全勝'), 'adj_diff'])}，超出 ±5，未通過</b>。"
      f"同一組比較用「至少部分勝訴」則是 {pp(s1.loc[('q01−q00', '至少部分勝訴'), 'adj_diff'])}（2017–2022 {pp(s1.loc[('q01−q00', '至少部分勝訴'), 'frozen_adj_diff'])}），幾乎不變。"
      "④ 4A 的 A1–A4 和 v1 已公開的延伸期數字相同（見第一章），真正的新證據是 R1。")

R.H("一、這次測試是什麼")
R.P("v2 只用 2017–2022 找規則、做 4A，2023–2025 一直沒有讀。測試前把規則清單、要算的數字和通過標準寫成事前登記文件（docs/preregistration.md），"
    f"由使用者單獨提交進 git（{info['preregistration_commit'][:7]}，{info['preregistration_commit'].split()[1][:19].replace('T', ' ')}）。"
    "測試程式執行時先核對 9 個凍結檔案的雜湊與提交狀態，全部相符才讀 2023–2025，而且只執行這一次。比喻：比賽前把預測封進信封、請公證人蓋章，賽後當眾拆開。")
CODE = {"R1 規則同方向": ("R1", "方案 B 規則"), "4A 被告端 q10−q00": ("A1", "被告端 10 vs 00"), "4A 被告端 q11−q01": ("A2", "被告端 11 vs 01"),
        "4A 原告端 q01−q00": ("A3", "原告端 01 vs 00"), "4A 原告端 q11−q10": ("A4", "原告端 11 vs 10")}
R.T([["代號", "項目", "標準", "2023–2025", "結果"]] +
    [[*CODE[c], r.rule, r.value, "通過" if str(r["pass"]) == "True" else "<b>未通過</b>"] for c, r in vv.iterrows()],
    [14, 30, 62, 44, 18], fs=8.2)
R.P("<b>要讀懂這張表，有一點必須先說清楚</b>：4A 的主分層、資料和 v1 完全相同，而 v1 在延伸期本來就算過 4A（v1 的延伸期只用來挑規則，4A 的分層沒有用它決定）。"
    "所以 A1–A4 的數字和 v1／Phase 5 已公開的延伸期數字一模一樣。研究者在測試前看過這些數字（事前登記文件第 6 節已聲明；WP3 讀 Phase 5 結果表時也看過 01 vs 00 的 −9.04）。"
    "A1–A4 是用事先寫定的標準重新檢視已知結果；<b>只有 R1（規則）是第一次在沒用過的資料上檢驗</b>。")

R.H("二、規則（R1）")
R.IMG("fig1_rules_scatter.png", 140)
R.IMG("fig2_rules_by_type.png", 168)
R.B(f"方案 B 的 {len(B)} 條凍結規則中，{int(b_all.n_enough)} 條在 2023–2025 件數 ≥ 300，其中 <b>{b_all.same_direction_pct:.1f}%</b> 相對父條件仍同方向；"
    f"{int(b_all.n_insufficient)} 條件數不足，不計入（事前寫定）。仍達 1.5 倍的有 {b_all.still_strong_pct:.0f}%：方向大多守住，但強度普遍變弱（點往虛線下方、靠近 0）。",
    f"方案 A：{a_all.same_direction_pct:.1f}%，也通過 80%。v1 的 229 條規則 100% 同方向，但 v1 本來就要求規則在延伸期同方向才入選，所以這個數字不是獨立證據。",
    f"<b>反轉的 {len(bad)} 條</b>中，{int(has_court(bad.condition).sum())} 條含特定法院（全部規則中含法院的比例為 {has_court(Be.condition).mean() * 100:.0f}%）；"
    f"{int((bad.類型 == '反差型').sum())} 條是反差型（與全體方向相反的規則）。地區性、反差型的規律較容易隨年代改變，這和 WP4 的發現一致。")
R.T([["條件", "代理", "類型", "2017–2022", "2023–2025", "件數"]] +
    [[r.condition, r.target, r.類型, f"{r.frozen_lift_vs_parent:.2f}", f"{r.test_lift_vs_parent:.2f}", n(r.test_n_z)] for r in bad.itertuples()],
    [74, 12, 24, 20, 20, 20], fs=7.8)
R.P("表中為相對父條件的倍數（>1＝比父條件更常有該代理）。")

R.H("三、4A")
R.IMG("fig3_4A_periods.png", 172)
rows = [["比較", "定義", "S0 不分層", "S1 主分層", "S2", "S3", "S4", "S5"]]
for nm in CO:
    for d in ["全勝", "至少部分勝訴"]:
        g = t4[(t4.contrast == nm) & (t4.definition == d)].set_index("strategy")
        rows.append([nm, d] + [pp(g.loc[s, "adj_diff"]) for s in ["S0", "S1", "S2", "S3", "S4", "S5"]])
R.T(rows, [20, 26, 21, 21, 21, 21, 21, 21], fs=8)
R.B("被告端（10 vs 00、11 vs 01）在每種分層下都保持 +20 以上，兩期一致；被告有律師與被告全勝的關聯是本研究最穩的結論。",
    f"原告端 01 vs 00 的「全勝」在 S1、S2、S4、S5 都落在 {pp(t4[(t4.contrast == 'q01−q00') & (t4.definition == '全勝') & t4.strategy.isin(['S1', 'S2', 'S4', 'S5'])].adj_diff.max())}"
    f" 到 {pp(t4[(t4.contrast == 'q01−q00') & (t4.definition == '全勝') & t4.strategy.isin(['S1', 'S2', 'S4', 'S5'])].adj_diff.min())}，不是分層方法造成的；"
    "「至少部分勝訴」則在兩期都是小的正值。")
R.IMG("fig4_multiclass_periods.png", 160)
fq = fm; tq = tm
R.P(f"<b>A3 為什麼沒過</b>：2023–2025 原告有律師的案件，勝敗互見占 {tq.loc['勝敗互見', 'pct_a']:.1f}%（2017–2022 {fq.loc['勝敗互見', 'pct_a']:.1f}%），"
    f"同組成的對照組只有 {tq.loc['勝敗互見', 'pct_c_std']:.1f}%；原告全勝則是 {tq.loc['原告勝訴', 'pct_a']:.1f}% 對 {tq.loc['原告勝訴', 'pct_c_std']:.1f}%。"
    "有律師的原告更常「贏一部分」而不是「全贏」，所以只看實體判決中的全勝，差距擴大；把勝敗互見算進來，差距幾乎不變。"
    f"同時，對照組仍有 {tq.loc['裁定駁回', 'pct_c_std']:.1f}% 在判決前被裁定駁回（有律師組 {tq.loc['裁定駁回', 'pct_a']:.1f}%），和 2017–2022 相同。"
    "可能原因（未驗證）：有律師時請求較多、金額較高，較容易部分勝訴；WP6 判決試讀可以檢查。")

R.H("四、難案假設（描述）")
fh = F4[F4.item == "hard_case"].set_index(["difficulty", "contrast"]).adj_diff; th = hc.set_index(["difficulty", "contrast"])
R.T([["難度", "比較", "2017–2022（挑規律段）", "2023–2025", "95% CI"]] +
    [[k[0], k[1], pp(fh[k]), pp(r.adj_diff), f"{pp(r.adj_diff - 1.96 * r.se)}～{pp(r.adj_diff + 1.96 * r.se)}"] for k, r in th.iterrows()], [22, 24, 42, 30, 44], fs=8.4)
R.P("2017–2022 中，01 vs 00 在「較不明朗」案件的負差距較小（部分支持假設）；2023–2025 反過來，「較不明朗」的負差距較大。10 vs 00 在 2023–2025 則是「較不明朗」較大。"
    "難案的模式在兩期不一致，<b>不能支持</b>「律師在難案差別較大」這個假設。")

R.H("五、結論與限制")
R.B("<b>可以說的</b>：① 2017–2022 找到的四象限配對規則，在完全沒用過的 2023–2025 有九成以上仍同方向，規則不是只在挑選資料上成立；"
    "② 被告有律師時被告全勝較多，兩期、六種分層都一致；③ 原告端在至少部分勝訴的定義下，兩期都只有小的正差距。",
    "<b>不能說的</b>：① 原告有律師時「全勝」的差距不穩定（−4 到 −9），結論依勝負定義而定；② 難案假設不成立；③ 規則的強度在新資料中普遍變弱，含特定法院的規則較不穩定。",
    "4A 的 A1–A4 和 v1 已公開的延伸期數字相同，不是獨立的新證據；事前登記只保證通過標準在測試前寫定。",
    "所有結果都是關聯，不代表因果。")
R.P("本測試只執行一次；結果不論好壞都照實報告，規則清單與通過標準沒有修改。下一步：WP6（4B 配置類型分群與判決試讀），WP7（白話總結與 v2 完整報告）。")
R.build()
print("輸出：", FT / "final_test_report.pdf")
