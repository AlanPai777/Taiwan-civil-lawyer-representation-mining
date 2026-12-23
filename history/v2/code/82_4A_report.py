"""4A v2 報告 PDF。數字全部讀自 ../stage4A（80、81 產生）。

輸入：../stage4A/*.csv
輸出：../stage4A/stage4A_v2_report.pdf、../stage4A/figures/fig*.png
執行：python3 82_4A_report.py
"""
import numpy as np, pandas as pd
from common import ROOT, Report, setup_plot, read_csv, n, C1, C2, C3, C4, GREY
O = ROOT / "stage4A"; F = O / "figures"; F.mkdir(exist_ok=True)
plt = setup_plot()
ksel = read_csv(O / "cluster_k_selection.csv"); cp = read_csv(O / "cluster_profiles.csv"); tsel = read_csv(O / "tree_depth_selection.csv")
ps = read_csv(O / "ps_summary.csv"); tri = read_csv(O / "triangulation.csv"); mc = read_csv(O / "multiclass.csv")
lo = read_csv(O / "logit_or.csv"); lp = read_csv(O / "logit_by_procedure.csv"); mh = read_csv(O / "mh_rr.csv"); hard = read_csv(O / "hard_case.csv")
K = int(ksel[ksel.chosen].K.iloc[0]); DEPTH = int(tsel[tsel.chosen].depth.iloc[0])
CO = ["q01−q00", "q11−q10", "q10−q00", "q11−q01"]
CN = {"q01−q00": "01 vs 00：被告無律師，原告有沒有", "q11−q10": "11 vs 10：被告有律師，原告有沒有",
      "q10−q00": "10 vs 00：原告無律師，被告有沒有", "q11−q01": "11 vs 01：原告有律師，被告有沒有"}
OUTN = {"q01−q00": "原告全勝", "q11−q10": "原告全勝", "q10−q00": "被告全勝", "q11−q01": "被告全勝"}
OUT6 = ["原告勝訴", "勝敗互見", "原告敗訴", "裁定駁回", "移送管轄", "撤回、和解、其他"]
SC = {"S0": "#999999", "S1": C1, "S2": "#5aa0ef", "S3": C4, "S4": C2, "S5": C3}
SN = dict(zip(tri.strategy, tri.strategy_name))
T = tri.set_index(["contrast", "definition", "strategy"])
pp = lambda v: f"{v * 100:+.1f}"

# 圖1 分群：ARI 與群的結局組成
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw={"width_ratios": [1, 1.5]})
ax = axes[0]; ax.plot(ksel.K, ksel.ARI, marker="o", color=C1, lw=2); ax.axhline(.8, color=C4, ls="--", lw=1)
ax.scatter([K], ksel[ksel.chosen].ARI, s=120, facecolor="none", edgecolor=C2, lw=2, zorder=4)
ax.set_xlabel("群數 K"); ax.set_xticks(range(2, 13, 2)); ax.set_ylabel("ARI（方案 B 兩半）"); ax.set_ylim(0, 1); ax.set_title("群數怎麼選", fontsize=9.5, loc="left")
ax = axes[1]; col = ["#2b8a3e", "#8ce99a", "#f08c00", "#c92a2a", "#868e96", "#ced4da"]
for i, r in cp.iterrows():
    left = 0
    for o, c in zip(OUT6, col):
        v = r[f"pct_{o}"]; ax.barh(i, v, left=left, color=c, height=.6, label=o if i == 0 else None)
        if v > 6: ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if o in ("原告勝訴", "原告敗訴") else "#333333")
        left += v
ax.set_yticks(range(len(cp))); ax.set_yticklabels([f"群 {int(r.cluster)}\n{int(r.n_cells)} 格" for _, r in cp.iterrows()], fontsize=8)
ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("雙方皆無律師案件的結局 %", fontsize=8.5); ax.grid(axis="y", visible=False)
ax.legend(fontsize=6.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.3)); ax.set_title("各群的結局組成", fontsize=9.5, loc="left")
fig.suptitle(f"圖 1　結果分布分群：兩半資料分得一致（ARI ≥ 0.8）的最大群數只有 K＝{K}", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig1_clusters.png", dpi=200); plt.close()

# 圖2 預後樹深度 ＋ PS 五分位件數
fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9))
ax = axes[0]; ax.plot(tsel.depth, tsel.logloss_select, marker="o", ms=3, color=C3, lw=2)
ax.scatter([DEPTH], tsel[tsel.chosen].logloss_select, s=100, facecolor="none", edgecolor=C2, lw=2, zorder=4)
ax.set_xlabel("樹深"); ax.set_ylabel("挑規律段 log-loss（越低越好）", fontsize=8.5); ax.set_title(f"預後樹：深度 {DEPTH}（{int(tsel[tsel.chosen].n_leaves.iloc[0])} 個葉節點）", fontsize=9.5, loc="left")
ax = axes[1]; r = ps[ps.contrast == "q01−q00"].iloc[0]; x = np.arange(1, 6)
va = np.array([r[f"q{i}_n_a"] for i in x], float); vc = np.array([r[f"q{i}_n_c"] for i in x], float)
ax.bar(x - .2, va / va.sum() * 100, .4, color=C1, label="01（有律師組）"); ax.bar(x + .2, vc / vc.sum() * 100, .4, color=GREY, label="00（對照組）")
ax.set_xticks(x); ax.set_xlabel("propensity score 五分位"); ax.set_ylabel("占該組 %"); ax.legend(fontsize=7.5, frameon=False, loc="upper left")
ax.set_title(f"01 vs 00：有律師組集中在第 5 分位（AUC＝{r.auc:.2f}）", fontsize=9, loc="left"); ax.grid(axis="x", visible=False)
fig.suptitle("圖 2　預後樹的深度由挑規律段決定；propensity score 顯示兩組重疊有限", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig2_tree_ps.png", dpi=200); plt.close()

# 圖3 三角驗證
fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.6))
for ax, nm in zip(axes.ravel(), CO):
    for j, (defn, mk) in enumerate([("全勝", "o"), ("至少部分勝訴", "s")]):
        for i, s in enumerate(SC):
            r = T.loc[(nm, defn, s)]; y = i + (j - .5) * .32
            ax.errorbar(r.adj_diff * 100, y, xerr=[[(r.adj_diff - r.ci_lo) * 100], [(r.ci_hi - r.adj_diff) * 100]], fmt=mk, color=SC[s],
                        ms=5 if j == 0 else 4.5, mfc=SC[s] if j == 0 else "white", capsize=0, lw=1)
    ax.axvline(0, color="#777777", lw=.8); ax.set_yticks(range(6)); ax.set_yticklabels(["不分層", "案由×金額×程序", "案由×程序×專業", f"結果分群 K={K}", "PS 五分位", "預後樹"], fontsize=7.5)
    ax.invert_yaxis(); ax.set_title(CN[nm], fontsize=8.5, loc="left"); ax.grid(axis="y", visible=False); ax.set_xlabel("調整後差距（百分點，95% CI）", fontsize=8)
axes[0, 0].plot([], [], "o", color="#555555", label="全勝"); axes[0, 0].plot([], [], "s", color="#555555", mfc="white", label="至少部分勝訴")
axes[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
fig.suptitle("圖 3　三角驗證：六種分層方式下，四組比較的調整後差距", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig3_triangulation.png", dpi=200); plt.close()

# 圖4 多類別結局
G = ["有律師組（合格層）", "對照組（加權到有律師組的組成）", "對照組（原始）"]; GL = ["有律師組", "對照組\n（同組成）", "對照組\n（原始）"]
col = ["#2b8a3e", "#8ce99a", "#f08c00", "#c92a2a", "#868e96", "#ced4da"]
fig, axes = plt.subplots(1, 4, figsize=(7.6, 3.6), sharey=True)
for ax, nm in zip(axes, CO):
    for i, g in enumerate(G):
        d = mc[(mc.contrast == nm) & (mc.group == g)].set_index("outcome").pct; bottom = 0
        for o, c in zip(OUT6, col):
            v = d[o]; ax.bar(i, v, bottom=bottom, color=c, width=.7, label=o if (nm == CO[0] and i == 0) else None)
            if v > 7: ax.text(i, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if o in ("原告勝訴", "原告敗訴", "裁定駁回") else "#333333")
            bottom += v
    ax.set_xticks(range(3)); ax.set_xticklabels(GL, fontsize=7); ax.set_title(nm, fontsize=9, loc="left"); ax.set_ylim(0, 100); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("M 層級全部結局 %")
fig.legend(fontsize=7, frameon=False, ncol=6, loc="lower center", bbox_to_anchor=(.5, -.01))
fig.suptitle("圖 4　把所有結局一起看：被告無律師時，原告沒請律師的案件有大量裁定駁回", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, .06, 1, 1)); fig.savefig(F / "fig4_multiclass.png", dpi=200); plt.close()

# 圖5 OR 比較 ＋ 依程序
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"width_ratios": [1, 1.1]})
ax = axes[0]; MK = [("logit A", "A", C1, "o"), ("logit B", "B", C2, "^"), ("MH-OR", None, C3, "D")]
for i, nm in enumerate(CO):
    for j, (lab, m, c, mk) in enumerate(MK):
        if m:
            r = lo[(lo.contrast == nm) & (lo.model == m) & lo.outcome.str.endswith("_win")].iloc[0]; v, l, h = r.OR, r.OR_lo, r.OR_hi
        else:
            v = mh[(mh.contrast == nm) & (mh.definition == "全勝")].MH_OR.iloc[0]; l = h = v
        ax.errorbar(v, i + (j - 1) * .22, xerr=[[v - l], [h - v]], fmt=mk, color=c, ms=5, label=lab if i == 0 else None)
ax.axvline(1, color="#777777", lw=.8); ax.set_xscale("log"); ax.set_yticks(range(4)); ax.set_yticklabels(CO, fontsize=8); ax.invert_yaxis()
ax.set_xlabel("勝算比 OR（全勝；對數尺度）", fontsize=8.5); ax.legend(fontsize=7, frameon=False, loc="upper right"); ax.grid(axis="y", visible=False)
ax.set_title("三種調整方法的 OR", fontsize=9.5, loc="left")
ax = axes[1]; PC = {"小額": C4, "簡易": C2, "通常": C1}
for i, nm in enumerate(CO):
    for j, p in enumerate(["小額", "簡易", "通常"]):
        r = lp[(lp.contrast == nm) & (lp.procedure == p)].iloc[0]
        ax.errorbar(r.OR, i + (j - 1) * .22, xerr=[[r.OR - r.OR_lo], [r.OR_hi - r.OR]], fmt="o", color=PC[p], ms=5, label=p if i == 0 else None)
ax.axvline(1, color="#777777", lw=.8); ax.set_xscale("log"); ax.set_yticks(range(4)); ax.set_yticklabels(CO, fontsize=8); ax.invert_yaxis()
ax.set_xlabel("OR（模型 C：象限×程序）", fontsize=8.5); ax.legend(fontsize=7, frameon=False, loc="upper right", title="程序", title_fontsize=7); ax.grid(axis="y", visible=False)
ax.set_title("效果依程序而不同", fontsize=9.5, loc="left")
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
for ax in axes:
    tk = [t for t in [.5, 1, 2, 4, 8, 16] if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]
    ax.xaxis.set_major_locator(FixedLocator(tk)); ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in tk])); ax.xaxis.set_minor_locator(NullLocator())
fig.suptitle("圖 5　看全勝時，logistic regression 與 MH-OR 方向一致；被告律師在小額程序的關聯最強", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig5_or.png", dpi=200); plt.close()

# ===== PDF =====
R = Report("4A v2：分層依據、三角驗證與完整結局", "司法結果比較 v2　｜　2026-12-16　｜　資料：2017–2022（2023–2025 未使用）", O / "stage4A_v2_report.pdf",
           fig_dir=F, footer="4A v2 報告")
g = lambda nm, d, s, c="adj_diff": T.loc[(nm, d, s), c]
d_rng = lambda nm, d, ss=("S1", "S2", "S4", "S5"): (min(g(nm, d, s) for s in ss), max(g(nm, d, s) for s in ss))
a1, b1 = d_rng("q10−q00", "全勝"); a2, b2 = d_rng("q11−q01", "全勝"); a3, b3 = d_rng("q01−q00", "全勝"); a4, b4 = d_rng("q01−q00", "至少部分勝訴")
m01 = mc[(mc.contrast == "q01−q00")].pivot_table(index="outcome", columns="group", values="pct")
R.box(f"<b>結論</b>：① <b>被告端很穩</b>：不論用哪種分層，被告有律師時被告全勝的比例都明顯較高"
      f"（10 vs 00：{pp(a1)}～{pp(b1)}；11 vs 01：{pp(a2)}～{pp(b2)} 個百分點）；"
      f"② <b>原告端在實體判決中接近零</b>：01 vs 00 全勝 {pp(a3)}～{pp(b3)}、至少部分勝訴 {pp(a4)}～{pp(b4)}，方向依定義而定；"
      f"③ <b>把所有結局一起看，原告端的圖像不同</b>：同組成下，原告有律師的案件全勝 {m01.loc['原告勝訴', '有律師組（合格層）']:.0f}%、"
      f"對照組 {m01.loc['原告勝訴', '對照組（加權到有律師組的組成）']:.0f}%，對照組另有 {m01.loc['裁定駁回', '對照組（加權到有律師組的組成）']:.0f}% 被裁定駁回"
      f"（有律師組只有 {m01.loc['裁定駁回', '有律師組（合格層）']:.0f}%）；"
      f"④ 結果分布分群只能穩定分成 {K} 群，太粗，控制不了案由，差距明顯偏離其他方法；"
      "⑤ 以上都是關聯，不代表因果。")

R.H("一、做什麼、為什麼")
R.P("4A 問的是：「對造的律師狀態固定時，這一方有律師，結果是否不同？」難處是會請律師的案件本來就可能不一樣（辛普森悖論）。"
    "v1 用案由×金額×程序分層，決策紀錄 v2 已補上這三個變數的證據。這份報告再做三件事：")
R.B("<b>三角驗證</b>：換成資料驅動的分層方式，看結論會不會變。像用三把不同的尺量同一張桌子，三把都量出差不多的長度，才相信那個數字。",
    "<b>完整結局</b>：v1 只看實體判決（Mj）。Phase 5 發現把裁定駁回算進來後，原告端的方向會翻轉；這裡把六種結局一起看。",
    "<b>模型對照</b>：分層法之外，用 logistic regression 與 MH-OR 再算一次。")
R.T([["代號", "分層方式", "怎麼分", "用到誰的結果", "講義"],
     ["S0", "不分層", "—", "—", "—"],
     ["S1", "案由×金額×程序", "v1 主分層", "不用結果", "DM_06（分層）"],
     ["S2", "案由×程序×專業", "決策紀錄 v2 V5，資料挑出的組合", "不用結果", "—"],
     ["S3", f"結果分布分群（K＝{K}）", "依「雙方皆無律師」案件的結局比例，把案由×金額×程序的格子分群", "只用 00 案件", "DM_07–08（K-means、ARI）"],
     ["S4", "Propensity score 五分位", "logistic 估「有律師」的機率，切五等分", "不用結果", "DM_04（logistic）"],
     ["S5", f"預後決策樹（深度 {DEPTH}）", "用 00 案件預測判決結果，葉節點為層", "只用 00 案件，且只用找規律段", "DM_02（決策樹）"]],
    [12, 34, 62, 34, 30], fs=8.2)
R.P("每種方式都不用「有律師組的結果」決定怎麼分，避免分層本身偏向某個答案。每層兩組各 ≥ 30 件才納入，以有律師組件數加權（同 v1）。")

R.H("二、資料驅動的分層")
R.h("2.1 結果分布分群（S3）")
R.IMG("fig1_clusters.png", 172)
R.P(f"在方案 B 兩半各分一次，用 ARI 看兩次分群是否一致（事先寫定：取 ARI ≥ 0.8 的最大 K）。K＝{K} 的 ARI 為 {ksel[ksel.chosen].ARI.iloc[0]:.2f}，K≥4 就掉到 0.7 以下。三群大致是：")
R.T([["群", "格子數", "案件數", "00 案件原告全勝 %", "裁定駁回 %", "主要案由"]] +
    [[int(r.cluster), int(r.n_cells), n(r.n_M), f"{r['pct_原告勝訴']:.0f}", f"{r['pct_裁定駁回']:.0f}", r.top_causes] for _, r in cp.iterrows()],
    [12, 18, 24, 30, 22, 66], fs=8.2)
R.P("群 1 是借貸、信用卡等「原告幾乎都贏」的案件；群 3 幾乎全是損害賠償（勝敗互見多）；其餘 260 格都在群 2。"
    "分群穩定，但只有 3 群：同一群裡仍混著很多不同案由，所以 S3 控制不了案由這個最主要的干擾（見第三章）。")
R.h("2.2 Propensity score（S4）與預後決策樹（S5）")
R.IMG("fig2_tree_ps.png", 172)
R.B("預後樹只用方案 B 找規律段的 00 案件配適，樹深從 2 到 30 中挑「挑規律段 log-loss 最低」者，避免同一批案件既用來建樹又用來比較。",
    f"Propensity score 模型的 AUC：01 vs 00 {ps.set_index('contrast').loc['q01−q00', 'auc']:.2f}、10 vs 00 {ps.set_index('contrast').loc['q10−q00', 'auc']:.2f}、"
    f"11 vs 10 {ps.set_index('contrast').loc['q11−q10', 'auc']:.2f}、11 vs 01 {ps.set_index('contrast').loc['q11−q01', 'auc']:.2f}。"
    "AUC 很高表示案件條件很能預測誰會請律師，也表示兩組重疊有限：01 vs 00 的有律師組八成落在第 5 分位，五分位分層在第 5 分位內仍可能有殘餘差異。")

R.H("三、三角驗證")
R.IMG("fig3_triangulation.png", 172)
rows = [["比較", "定義"] + ["不分層", "S1", "S2", "S3", "S4", "S5"]]
for nm in CO:
    for d in ["全勝", "至少部分勝訴"]:
        rows.append([nm, d] + [pp(g(nm, d, s)) for s in ["S0", "S1", "S2", "S3", "S4", "S5"]])
R.T(rows, [22, 26, 20, 20, 20, 20, 20, 20], fs=8.2)
R.P("表中為調整後差距（百分點）。95% 信賴區間多在 ±1 個百分點以內（圖 3）。")
R.B(f"<b>被告端（10 vs 00、11 vs 01）</b>：五種分層方式都得到大的正差距，不分層與分層的差距縮小，但方向與量級不變。這是最穩的結論。",
    f"<b>原告端，被告無律師（01 vs 00）</b>：不分層 {pp(g('q01−q00', '全勝', 'S0'))}；S1、S2、S4、S5 都縮小到 {pp(a3)}～{pp(b3)}（全勝）與 {pp(a4)}～{pp(b4)}（至少部分勝訴）。"
    "四種方法一致：原始的大幅負差距主要來自案件組成，分層後只剩很小的差距，正負號依勝負定義而定。",
    f"<b>原告端，被告有律師（11 vs 10）</b>：各方法都是小的正差距（全勝 {pp(min(g('q11−q10', '全勝', s) for s in ['S1', 'S2', 'S4', 'S5']))}～{pp(max(g('q11−q10', '全勝', s) for s in ['S1', 'S2', 'S4', 'S5']))}）。",
    f"<b>S3 是例外</b>：01 vs 00 全勝為 {pp(g('q01−q00', '全勝', 'S3'))}，比其他方法更負。原因是 S3 只有 {K} 群、沒有控制案由；這也印證決策紀錄 v2 的發現：案由是最關鍵的變數。")

R.H("四、把所有結局一起看")
R.IMG("fig4_multiclass.png", 172)
m10 = mc[(mc.contrast == "q10−q00")].pivot_table(index="outcome", columns="group", values="pct")
R.P("v1 的 4A 只看實體判決（Mj）。但沒有進入實體判決的案件（裁定駁回、移送等）也是結局，而且兩組的比例差很多。"
    "這裡以 M 層級全部案件比較六種結局，對照組依案由×金額×程序加權到有律師組的組成（「同組成」）。")
R.B(f"<b>01 vs 00</b>：原告有律師的案件，原告勝訴 {m01.loc['原告勝訴', '有律師組（合格層）']:.1f}%、裁定駁回 {m01.loc['裁定駁回', '有律師組（合格層）']:.1f}%；"
    f"同組成的對照組（原告沒律師）原告勝訴 {m01.loc['原告勝訴', '對照組（加權到有律師組的組成）']:.1f}%、裁定駁回 {m01.loc['裁定駁回', '對照組（加權到有律師組的組成）']:.1f}%。"
    "在全部結局中，原告有律師的勝訴比例反而較高；在 Mj 中看起來較低，是因為對照組有很多案件在進入實體判決前就被駁回，剩下的多半是好贏的案件。",
    "比喻：比較兩班的段考平均，但 B 班有兩成學生在考前就被請出考場，剩下來考試的多半是程度好的，平均自然好看。只看「有考試的人」會得到相反的結論。",
    f"<b>10 vs 00</b>：被告有律師時，原告敗訴 {m10.loc['原告敗訴', '有律師組（合格層）']:.1f}%，同組成對照組 {m10.loc['原告敗訴', '對照組（加權到有律師組的組成）']:.1f}%；被告端在全部結局中同樣明顯。",
    "限制：裁定駁回多為程序原因（例如未繳裁判費、不合法），不一定代表實體上會輸；「原告勝訴」在兩組的實質內容（全額或部分）也可能不同。WP6 的判決試讀會檢查。")

R.H("五、logistic regression 與 MH-OR")
R.IMG("fig5_or.png", 172)
L = lo.set_index(["contrast", "outcome", "model"]); M_ = mh.set_index(["contrast", "definition"])
rows = [["比較", "結果", "logit A", "logit B", "MH-OR", "標準化 RR"]]
for nm, y, d in [("q01−q00", "plaintiff_win", "全勝"), ("q01−q00", "plaintiff_atleast", "至少部分勝訴"), ("q11−q10", "plaintiff_win", "全勝"),
                 ("q11−q10", "plaintiff_atleast", "至少部分勝訴"), ("q10−q00", "defendant_win", "全勝"), ("q10−q00", "defendant_atleast", "至少部分勝訴"),
                 ("q11−q01", "defendant_win", "全勝"), ("q11−q01", "defendant_atleast", "至少部分勝訴")]:
    a_, b_ = L.loc[(nm, y, "A")], L.loc[(nm, y, "B")]
    rows.append([nm, d, f"{a_.OR:.2f}（{a_.OR_lo:.2f}–{a_.OR_hi:.2f}）", f"{b_.OR:.2f}", f"{M_.loc[(nm, d), 'MH_OR']:.2f}", f"{M_.loc[(nm, d), 'std_RR']:.2f}"])
R.T(rows, [22, 28, 44, 22, 22, 26], fs=8.2)
R.B("模型 A：結果 ~ 象限＋案由＋金額＋程序；模型 B 再加專業、法院類型、法院、年度。MH-OR 與標準化 RR 用 v1 主分層的合格層，數字和 Phase 5 完全一致（81_4A_outcome_models.py 一致性檢查）。",
    "看「全勝」時，四組比較的方向在三種方法中都相同。看「至少部分勝訴」時，01 vs 00 例外："
    f"分層相減 {pp(tri[(tri.contrast == 'q01−q00') & (tri.definition == '至少部分勝訴') & (tri.strategy == 'S1')].adj_diff.iloc[0])} 個百分點、"
    f"MH-OR {M_.loc[('q01−q00', '至少部分勝訴'), 'MH_OR']:.2f}，logistic 卻是 {L.loc[('q01−q00', 'plaintiff_atleast', 'A')].OR:.2f} 和 {L.loc[('q01−q00', 'plaintiff_atleast', 'B')].OR:.2f}。"
    "這些數字都接近沒差別，所以方向會隨方法改變。勝算比（OR）和風險差（百分點）尺度不同，不能直接比大小；例如 10 vs 00 的 OR 約 4，對應約 25 個百分點的差距。",
    f"模型 C 加入象限×程序：被告有律師的關聯在小額程序最強（10 vs 00 OR {lp[(lp.contrast == 'q10−q00') & (lp.procedure == '小額')].OR.iloc[0]:.1f}，"
    f"通常程序 {lp[(lp.contrast == 'q10−q00') & (lp.procedure == '通常')].OR.iloc[0]:.1f}）；原告端在三種程序都差不多（01 vs 00 OR 約 0.67–0.69）。")

R.h("模型 A 的係數：案由、金額、程序各自的係數")
cf = read_csv(O / "logit_coefficients.csv", dtype={"level": str}, keep_default_na=False, na_values=[""])
cA = cf[(cf.model == "A") & (cf.outcome == "plaintiff_win")].set_index(["variable", cf[(cf.model == "A") & (cf.outcome == "plaintiff_win")].level.fillna("")])
R.P("模型 A 共估計 32 個係數：常數 1、律師狀態 3、案由 20、金額 6、程序 2。每個變數都有一類當參照組，係數為 0："
    "律師狀態＝雙方皆無、案由＝不當得利、金額＝1000萬以上、程序＝小額。係數是勝算對數的差，取指數就是 OR。下表為預測「原告全勝」的部分係數。")
show = [("quadrant", "01", "僅原告有律師（01 vs 00）"), ("cause_group", "分割共有物", "案由＝分割共有物"), ("cause_group", "信用卡及消費款", "案由＝信用卡及消費款"),
        ("cause_group", "借貸", "案由＝借貸"), ("cause_group", "損害賠償", "案由＝損害賠償"), ("amount_bin", "10萬以下", "金額＝10萬以下"),
        ("amount_bin", "50萬–150萬", "金額＝50萬–150萬"), ("procedure", "簡易", "程序＝簡易"), ("procedure", "通常", "程序＝通常")]
R.T([["變數", "係數", "OR", "95% CI"]] + [[nm_, f"{cA.loc[(v_, l_), 'coef']:+.3f}", f"{cA.loc[(v_, l_), 'OR']:.2f}", f"{cA.loc[(v_, l_), 'OR_lo']:.2f}–{cA.loc[(v_, l_), 'OR_hi']:.2f}"]
                                        for v_, l_, nm_ in show], [62, 28, 28, 40], fs=8.4)
inv = lambda v: 100 / (1 + np.exp(-v)); g_ = lambda v_, l_: cA.loc[(v_, l_), "coef"]
def ex_(ca, am, pr):
    z = g_("const", "") + g_("cause_group", ca) + g_("amount_bin", am) + g_("procedure", pr)
    return f"{ca}＋{am}＋{pr}：雙方皆無 {inv(z):.1f}%，僅原告有 {inv(z + g_('quadrant', '01')):.1f}%"
amt = cA.loc["amount_bin"]
R.B(f"<b>怎麼用</b>：把係數加總，再換成機率。{ex_('信用卡及消費款', '10萬以下', '小額')}；{ex_('損害賠償', '50萬–150萬', '通常')}。",
    f"<b>這代表什麼？</b>案由的係數最大，是最主要的干擾來源。金額的係數都接近 0（{amt.coef.min():+.2f} 到 {amt.coef.max():+.2f}），"
    "因為金額和程序高度重疊（V＝0.91），程序已涵蓋大部分資訊。",
    "案由、金額、程序的係數用來扣掉案件類型的差異，不是研究結論，也不宜單獨解讀。模型 A、B 與四種結果的完整係數見 logit_coefficients.csv。")

R.H("六、難案假設")
hm = hard[hard.cut.str.contains("主")].set_index(["difficulty", "contrast"])
R.P("思路架構假設二：律師的差別在「較不明朗」的案件比較大。難度以方案 B 找規律段的 00 案件原告全勝率定義（案由×金額格子；≥ 80% 或 ≤ 20% 為一面倒），在挑規律段比較，"
    "避免用同一批案件定義難度又比較結果。")
R.T([["難度", "比較", "有律師組件數", "占該類 %", "調整後差距", "95% CI"]] +
    [[k[0], k[1], n(r.n_a), f"{r.share_a_pct:.1f}", pp(r.adj_diff), f"{pp(r.ci_lo)}～{pp(r.ci_hi)}"] for k, r in hm.iterrows()], [24, 24, 28, 22, 26, 40], fs=8.4)
R.B(f"<b>原告端（01 vs 00）</b>：一面倒的案件差距 {pp(hm.loc[('一面倒', 'q01−q00'), 'adj_diff'])}，較不明朗的案件 {pp(hm.loc[('較不明朗', 'q01−q00'), 'adj_diff'])}，"
    "信賴區間不重疊。較不明朗的案件中，原告有律師的相對表現較好，方向符合假設；但兩類都仍是負差距，而且一面倒的案件中有律師組只占 3%。",
    f"<b>被告端（10 vs 00）</b>：一面倒 {pp(hm.loc[('一面倒', 'q10−q00'), 'adj_diff'])}、較不明朗 {pp(hm.loc[('較不明朗', 'q10−q00'), 'adj_diff'])}，兩類相近，不支持假設。",
    "所以假設只在原告端得到部分支持。門檻 70/30 的結果見 hard_case.csv；其他門檻在 WP4 檢查，最終測試會在 2023–2025 再檢查一次。")
th = read_csv(ROOT / "final_test/test_hard_case.csv").set_index(["difficulty", "contrast"]).adj_diff      # 最終測試後補記（60 產生，只讀）
R.P(f"<b>最終測試後補記（2026-12-17）</b>：2023–2025 的模式和上面不一致。原告端反過來，一面倒 {pp(th[('一面倒', 'q01−q00')])}、較不明朗 {pp(th[('較不明朗', 'q01−q00')])}；"
    f"被告端的大小順序也對調，一面倒 {pp(th[('一面倒', 'q10−q00')])}、較不明朗 {pp(th[('較不明朗', 'q10−q00')])}。"
    "兩段時期的結果不一致，所以<b>資料不支持難案假設</b>；上面的「部分支持」只是 2017–2022 當時的結論。見 final_test/final_test_report.pdf。")

R.H("七、由實驗定出的設定與下一步")
R.T([["設定", "決定", "依據"],
     ["4A 主分層", "維持案由×金額×程序（S1）", "S1、S2、S4、S5 四種方法結論一致；S1 可和 v1 直接比較"],
     ["三角驗證", "S2、S4、S5 並列報告；S3 列為「太粗」的對照", "S3 只能穩定分成 3 群，控制不了案由"],
     ["結局範圍", "主報告同時呈現 Mj（實體判決）與 M（全部結局）", "原告端結論依範圍而不同，兩者都要看"],
     ["凍結（WP5）", "4A 四組比較在 S1 下的調整後差距方向與大小；同時凍結 S2、S4、S5 作為對照", "決策紀錄 v2 V4、V8"]], [28, 70, 74], fs=8.4)
R.P("下一步：WP4 依決策紀錄 v2 V7 的網格檢查門檻敏感度，並做置換檢定。")
R.build()
print("輸出：", O / "stage4A_v2_report.pdf")
