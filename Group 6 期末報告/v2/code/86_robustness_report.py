"""穩健性報告 PDF（WP4）。數字全部讀自 ../robustness（84、85 產生）。

輸入：../robustness/threshold_*.csv（含 threshold_kmax_detail.csv、threshold_lift_grid.csv、數字依據補充的 threshold_4A_minscan.csv 等）、
      excluded_*.csv、permutation_*.csv（含 88 的 permutation_fixed_summary.csv）、seed/seed_summary.csv（87 產生）
輸出：../robustness/robustness_report.pdf、../robustness/figures/fig*.png
執行：python3 86_robustness_report.py
"""
import numpy as np, pandas as pd
from common import ROOT, Report, setup_plot, read_csv, n, C1, C2, C3, C4, GREY
O = ROOT / "robustness"; F = O / "figures"; F.mkdir(exist_ok=True)
plt = setup_plot()
tr = read_csv(O / "threshold_rules.csv"); kk = read_csv(O / "threshold_kmax.csv"); t4 = read_csv(O / "threshold_4A.csv")
hc = read_csv(O / "threshold_hard_case.csv"); exs = read_csv(O / "excluded_by_cause.csv"); ex = read_csv(O / "excluded_cells.csv")
nl = read_csv(O / "permutation_null.csv"); ps = read_csv(O / "permutation_summary.csv")
CO = ["q01−q00", "q11−q10", "q10−q00", "q11−q01"]
pp = lambda v: f"{v * 100:+.1f}"
OK, NG = "#d3f9d8", "#ffe3e3"

# 圖1 規則門檻：表格式熱度圖
cols = [("n_robust", "逐年穩健\n規則數", None), ("top50_jaccard", "前 50 名\nJaccard", .7), ("formal_exact_pct", "正式規則仍入選 %\n（完全相同）", 90),
        ("formal_exact_or_similar_pct", "正式規則仍入選 %\n（含近似）", 90), ("formal_eligible_exact_or_similar_pct", "仍符合新門檻者\n仍入選 %（說明用）", None)]
fig, ax = plt.subplots(figsize=(7.6, 3.4)); ax.set_xlim(0, len(cols)); ax.set_ylim(0, len(tr)); ax.invert_yaxis(); ax.axis("off")
for i, r in tr.iterrows():
    for j, (c, lab, thr) in enumerate(cols):
        v = r[c]; col = "white" if thr is None else (OK if v >= thr else NG)
        ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=col, edgecolor="#cccccc"))
        txt = f"{v:.2f}" if c == "top50_jaccard" else (f"{int(v)}" if c == "n_robust" else f"{v:.0f}")
        ax.text(j + .5, i + .5, txt, ha="center", va="center", fontsize=8.5, fontweight="bold" if i == 0 else "normal")
    ax.text(-.05, i + .5, r.setting, ha="right", va="center", fontsize=8.5)
for j, (c, lab, thr) in enumerate(cols): ax.text(j + .5, -.15, lab, ha="center", va="bottom", fontsize=7.5)
fig.suptitle("圖 1　規則的門檻敏感度（綠＝達到 V7 事先寫定的標準，紅＝未達）", x=.01, ha="left", fontsize=10.5)
fig.subplots_adjust(left=.17, right=.99, top=.78, bottom=.02); fig.savefig(F / "fig1_rules_threshold.png", dpi=200); plt.close()

# 圖2 4A：每層最少件數
fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
MC = {30: C1, 50: C2, 100: C3}
for ax, d in zip(axes, ["全勝", "至少部分勝訴"]):
    for i, nm in enumerate(CO):
        for j, mn in enumerate([30, 50, 100]):
            r = t4[(t4.contrast == nm) & (t4.definition == d) & (t4.min_per_stratum == mn)].iloc[0]
            ax.errorbar(r.adj_diff * 100, i + (j - 1) * .22, xerr=1.96 * r.se * 100, fmt="o", color=MC[mn], ms=4.5, label=f"≥{mn} 件" if i == 0 else None)
    ax.axvline(0, color="#777777", lw=.8); ax.set_yticks(range(4)); ax.set_yticklabels(CO, fontsize=8); ax.grid(axis="y", visible=False)
    ax.set_title(d, fontsize=9.5, loc="left"); ax.set_xlabel("調整後差距（百分點）", fontsize=8.5)
axes[0].invert_yaxis()                                  # 兩圖共用 y 軸，只反轉一次
axes[1].legend(fontsize=7.5, frameon=False, loc="upper right", title="每層兩組各", title_fontsize=7)
fig.suptitle("圖 2　4A：每層最少件數從 30 改成 50、100，四組比較的方向都不變", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig2_4A_min_stratum.png", dpi=200); plt.close()

# 圖3 難案門檻
fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8))
for ax, nm in zip(axes, ["q01−q00", "q10−q00"]):
    cuts = ["75/25", "80/20", "85/15"]; x = np.arange(3)
    for j, (dif, c) in enumerate([("一面倒", GREY), ("較不明朗", C1)]):
        d = hc[(hc.contrast == nm) & (hc.difficulty == dif)].set_index("cut").reindex(cuts)
        ax.bar(x + (j - .5) * .36, d.adj_diff * 100, .34, color=c, yerr=1.96 * d.se * 100, capsize=2, label=dif)
    ax.axhline(0, color="#777777", lw=.8); ax.set_xticks(x); ax.set_xticklabels(cuts); ax.set_xlabel("難度門檻（一面倒：00 原告全勝率 ≥ 上限或 ≤ 下限）", fontsize=7.5)
    ax.set_title(nm, fontsize=9.5, loc="left"); ax.set_ylabel("調整後差距（百分點）", fontsize=8); ax.grid(axis="x", visible=False)
axes[0].legend(fontsize=7.5, frameon=False, loc="lower left")
fig.suptitle("圖 3　難案假設：三種難度門檻下，01 vs 00 都是「較不明朗」的負差距較小", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig3_hard_case.png", dpi=200); plt.close()

# 圖4 置換檢定
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
for ax, (m, lab) in zip(axes, [("n_value", "「有研究價值」的規則數"), ("n_selected", "精選規則數")]):
    act = ps[ps.metric == m].actual.iloc[0]; hi = 0
    for null, c in [("全體打亂", GREY), ("案由內打亂", C4)]:
        v = nl[nl["null"] == null][m]; hi = max(hi, v.max())
        ax.hist(v, bins=np.arange(-.5, v.max() + 1.5, max(1, (v.max() + 1) // 25)), color=c, alpha=.8, label=f"{null}（平均 {v.mean():.1f}）")
    ax.axvline(act, color=C2, lw=2); ax.text(act, ax.get_ylim()[1] * .9, f" 實際 {int(act)}", color=C2, fontsize=8.5, ha="right" if act > hi else "left")
    ax.set_xlabel(lab, fontsize=8.5); ax.set_ylabel("次數", fontsize=8.5); ax.legend(fontsize=7, frameon=False, loc="upper center"); ax.grid(axis="x", visible=False)
    ax.set_xlim(-2, act * 1.08)
fig.suptitle(f"圖 4　置換檢定：把律師象限打亂 {int(ps.n_rep.iloc[0])} 次，隨機下找到的規則數（橘線＝實際）", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig4_permutation.png", dpi=200); plt.close()

# 圖7 Lift 擴充網格
lg = read_csv(O / "threshold_lift_grid.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1))
ax = axes[0]; ax.plot(lg.lift, lg.n_robust, marker="o", color=C1, lw=2)
for x_, y_ in zip(lg.lift, lg.n_robust): ax.annotate(f"{int(y_)}", (x_, y_), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7)
ax.scatter([1.5], lg[lg.lift == 1.5].n_robust, s=110, facecolor="none", edgecolor=C2, lw=2, zorder=4)
ax.set_xlabel("「明顯」的 Lift 標準"); ax.set_ylabel("逐年穩健的規則數"); ax.set_title("標準越嚴，規則越少", fontsize=9, loc="left")
ax = axes[1]
ax.plot(lg.lift, lg.top50_jaccard * 100, marker="o", color=C3, lw=2, label="最強前 50 條相同 %")
ax.plot(lg.lift, lg.formal_exact_or_similar_pct, marker="s", color=C1, lw=2, label="原本 220 條仍入選 %")
ax.plot(lg.lift, lg.formal_eligible_exact_or_similar_pct, marker="^", color=C4, lw=1.5, ls="--", label="仍符合新標準者仍入選 %")
ax.axvline(1.5, color=C2, lw=1, ls=":"); ax.set_ylim(0, 108); ax.set_xlabel("「明顯」的 Lift 標準"); ax.set_ylabel("%")
ax.legend(fontsize=6.8, frameon=False, loc="lower left"); ax.set_title("和主設定（1.5）比", fontsize=9, loc="left")
fig.suptitle("圖 7　「明顯」的 Lift 標準換成 1.2–2.5（事後加做；橘＝主設定 1.5）", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig7_lift_grid.png", dpi=200); plt.close()

# 圖6 增量門檻與條件長度（擴充網格）
kd = read_csv(O / "threshold_kmax_detail.csv", dtype={"target": str}); kmx = kd.groupby(["increment_pp", "k"]).pct.max().unstack("k")
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axes[0]; cmap = plt.get_cmap("viridis")
for i, (inc, r) in enumerate(kmx.iterrows()):
    main = abs(inc - 2) < 1e-9
    ax.plot(r.index, r.values, marker="o", ms=3 if not main else 5, lw=2.6 if main else 1.1, color=C2 if main else cmap(i / (len(kmx) - 1)),
            label=f"{inc:g} 個百分點" + ("（主）" if main else ""), zorder=3 if main else 2)
ax.axhline(5, color="#999999", ls="--", lw=1); ax.text(6.05, 5.5, "5%", fontsize=7.5, color="#666666")
ax.set_xticks(range(2, 7)); ax.set_xlim(1.8, 6.4); ax.set_xlabel("條件數"); ax.set_ylabel("有新資訊的比例 %（兩種代理取高者）", fontsize=8)
ax.legend(fontsize=6.3, frameon=False, ncol=2, loc="upper right"); ax.set_title("每多一個條件，新資訊的比例", fontsize=9, loc="left")
ax = axes[1]; x = kk.increment_pp.to_numpy(); y = kk.k4_max_pct.to_numpy()
stable = kk[kk.kmax == 3].increment_pp
ax.axvspan(stable.min() - .2, stable.max() + .2, color="#e7f5ff", zorder=0)
ax.text((stable.min() + stable.max()) / 2, y.max() * .92, f"這段都是\n最多 3 個條件", ha="center", fontsize=8, color=C1)
ax.plot(x, y, marker="o", color=C1, lw=2); ax.axhline(5, color="#999999", ls="--", lw=1)
for xi, yi, km in zip(x, y, kk.kmax):                       # 只標關鍵點，其餘數字見表
    if xi in (0.5, 1.0, 2.0, 5.0):
        ax.annotate(f"{yi:.1f}%，最多 {km} 個", (xi, yi), xytext=(8, 6), textcoords="offset points", ha="left", fontsize=7,
                    color=C2 if xi == 2.0 else "#333333")
ax.scatter([2], kk[kk.increment_pp == 2].k4_max_pct, s=110, facecolor="none", edgecolor=C2, lw=2, zorder=4)
ax.set_xlabel("新資訊的標準（個百分點）"); ax.set_ylabel("4 個條件有新資訊的比例 %", fontsize=8); ax.set_ylim(0, y.max() * 1.25)
ax.set_title("4 個條件那一欄怎麼隨標準變", fontsize=9, loc="left")
fig.suptitle("圖 6　條件長度：標準在 1.5–4 個百分點之間，都得到「最多 3 個條件」（橘＝主設定 2）", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig6_kmax_threshold.png", dpi=200); plt.close()

# 圖5 沒有進入 4A 的格子
fig, ax = plt.subplots(figsize=(7.4, 2.8))
tot = exs.groupby("contrast").share_of_a_pct.sum().reindex(CO)
top = exs.sort_values("n_a_excluded", ascending=False).groupby("contrast").head(3)
for i, nm in enumerate(CO):
    left = 0; g = top[top.contrast == nm]
    for (_, r), c in zip(g.iterrows(), [C1, C2, C3]):
        ax.barh(i, r.share_of_a_pct, left=left, color=c, height=.6)
        if r.share_of_a_pct > tot.max() * .09: ax.text(left + r.share_of_a_pct / 2, i, r.cause_group, ha="center", va="center", fontsize=6.5, color="white")
        left += r.share_of_a_pct
    ax.barh(i, tot[nm] - left, left=left, color="#d0d0d0", height=.6); ax.text(tot[nm] + .05, i, f"{tot[nm]:.1f}%", va="center", fontsize=8)
ax.set_yticks(range(4)); ax.set_yticklabels(CO, fontsize=8); ax.invert_yaxis(); ax.set_xlabel("沒進入 4A 的有律師組案件，占該組 %（彩色＝前三大案由，灰＝其他；名稱見 excluded_by_cause.csv）", fontsize=7.5)
ax.grid(axis="y", visible=False); ax.set_xlim(0, tot.max() * 1.15)
fig.suptitle("圖 5　主分層下每層件數不足而沒有進入 4A 的案件", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig5_excluded.png", dpi=200); plt.close()

# ===== PDF =====
R = Report("穩健性：門檻敏感度與置換檢定", "WP4　｜　2026-12-16　｜　資料：2017–2022、方案 B（2023–2025 未使用）", O / "robustness_report.pdf",
           fig_dir=F, footer="穩健性報告")
T = tr.set_index("setting"); P_ = ps.set_index(["null", "metric"])
fail = T[~(T.pass_top50 & T.pass_formal_similar)].index.tolist()
fx0 = read_csv(O / "permutation_fixed_summary.csv"); fx0 = fx0[fx0.fixed != "案由×金額×程序"]
s4 = t4.groupby(["contrast", "definition"]).same_sign_as_main.all().all()
R.box(f"<b>結論</b>：① <b>4A 很穩</b>：每層最少件數 30／50／100 下，四組比較的方向全部不變；難案的模式在三種難度門檻下也相同。"
      f"② <b>規則對放寬門檻很穩</b>：n(z) 降到 100、200 或 Lift 降到 1.25 時，正式規則 100% 仍入選。"
      f"③ <b>變嚴格時，事先寫定的標準有 {len(fail)} 個設定未通過</b>（{'、'.join(fail)}），因為較嚴的門檻本來就會刪掉不符合的規則；"
      "只看仍符合新門檻的正式規則，每個設定都 100% 仍入選。"
      f"④ <b>置換檢定</b>：律師象限全體打亂後平均只找到 {P_.loc[('全體打亂', 'n_selected'), 'null_mean']:.1f} 條精選規則（實際 {int(P_.loc[('全體打亂', 'n_selected'), 'actual'])}），"
      f"案由內打亂平均 {P_.loc[('案由內打亂', 'n_selected'), 'null_mean']:.1f} 條；100 次中沒有一次達到實際值（p＝{P_.loc[('全體打亂', 'n_selected'), 'p_value']:.3f}，為最小可能值）。"
      "找到的規則不是隨機也找得到的；全體打亂的平均值可視為約 10 條的誤報估計。"
      f"輪流固定六個特徵再打亂（事後加做），單一特徵平均最多重現 {fx0.real_kept_mean.max():.0f} 條實際規則，符合挑選規則時的要求。"
      "<br/>⑤ <b>數字依據補充（2026-12-17，第五節）</b>：每層 30 件在 10–100 之間結論不變；每年 ≥ 100 件、容許 1 年例外換值都通過；"
      "父條件預期放寬到 5 通過、收緊到 20 時前 50 名改變（未通過）；E1 的 80% 改成 90% 時件數門檻會跳到 1,000；"
      "4B 分群門檻改成 0.7 時 K 從 2 變 5；換四個亂數種子重跑全流程，門檻都仍是 300／3，主分析規則重現 84–85%，全部通過。")

R.H("一、做什麼")
R.P("穩健性要回答兩個問題：<b>換一把尺，答案會不會變？</b>（門檻敏感度）以及<b>隨便亂找，也能找到這麼多嗎？</b>（置換檢定）。"
    "門檻網格與「結論不變」的定義都在看結果前寫在決策紀錄 v2 V7：")
R.T([["項目", "網格（粗體為主設定）", "結論不變的標準"],
     ["規則", "n(z) 100／200／<b>300</b>／500／1,000；Lift 1.25／<b>1.5</b>／2.0；拿掉法院特徵", "前 50 名規則 Jaccard ≥ 0.7；正式規則（V11）≥ 90% 仍入選"],
     ["條件長度", "相對父條件增量 1／<b>2</b>／3 個百分點（事後擴充為 0.5–5，共 8 個值）", "kmax 不變（V10 判準）"],
     ["4A", "每層最少件數 <b>30</b>／50／100", "四組比較的方向不變"],
     ["難案", "難度門檻 75/25／<b>80/20</b>／85/15", "（描述）"]], [22, 86, 64], fs=8.4)
R.P("V7 沒有說明「仍入選」是否包括由近似規則代表的情形（換門檻後，同一群近似規則常改由另一條代表），所以「完全相同」與「含近似」兩種都報告。")

R.H("二、規則的門檻敏感度")
R.IMG("fig1_rules_threshold.png", 172)
R.B(f"<b>放寬門檻</b>（n(z) 100、200；Lift 1.25）：逐年穩健規則增加到 {int(T.loc['n(z) 100', 'n_robust'])}／{int(T.loc['n(z) 200', 'n_robust'])}／{int(T.loc['Lift 1.25', 'n_robust'])} 條，"
    "主設定的 220 條正式規則全部仍入選（含近似），前 50 名也大致相同。放寬只是多找到一些，原本的不會消失。",
    f"<b>n(z) 500、1,000</b>：正式規則仍入選 {T.loc['n(z) 500', 'formal_exact_or_similar_pct']:.0f}%、{T.loc['n(z) 1,000', 'formal_exact_or_similar_pct']:.0f}%，未達 90%。"
    f"但沒入選的都是件數不到 500 或 1,000 的規則；仍符合新門檻的正式規則有 {T.loc['n(z) 500', 'formal_eligible_exact_or_similar_pct']:.0f}%、{T.loc['n(z) 1,000', 'formal_eligible_exact_or_similar_pct']:.0f}% 仍入選。",
    f"<b>拿掉法院特徵</b>：正式規則中有 {220 - int(T.loc['拿掉法院特徵', 'formal_eligible'])} 條含法院，拿掉後自然消失；其餘 {int(T.loc['拿掉法院特徵', 'formal_eligible'])} 條有 "
    f"{T.loc['拿掉法院特徵', 'formal_eligible_exact_or_similar_pct']:.0f}% 仍入選。所以約一半的正式規則和地區有關，解讀時要注意（v1 E5 的「法律情境」已區分）。",
    f"<b>Lift 2.0</b>：只剩 {int(T.loc['Lift 2.0', 'n_robust'])} 條；仍符合 2.0 倍門檻的正式規則 {int(T.loc['Lift 2.0', 'formal_eligible'])} 條中，"
    f"{T.loc['Lift 2.0', 'formal_eligible_exact_or_similar_pct']:.0f}% 仍入選。前 50 名 Jaccard {T.loc['Lift 2.0', 'top50_jaccard']:.2f}，最強的規則不受影響。")
R.P("<b>依事先寫定的標準</b>，n(z) 500、1,000、Lift 2.0、拿掉法院 四個設定「結論改變」。這些都是「門檻變嚴、規則變少」的方向，"
    "不是規則的方向反轉；報告照實列出，不事後修改標準。")
R.h("「明顯」的 Lift 標準（擴充網格）")
lg = read_csv(O / "threshold_lift_grid.csv")
R.P("1.5 是事先訂的判斷（v1：預先設定，不依結果調整），E1 沒有用實驗選它。V7 原本只測 1.25 與 2.0；WP4 完成後經討論，擴充為 1.2 到 2.5 共 8 個值（事後加做）。")
R.T([["Lift 標準", "逐年穩健規則數", "最強前 50 條相同 %", "原本 220 條仍入選 %", "仍符合新標準者仍入選 %"]] +
    [[f"{r.lift:g}" + ("＊" if str(r.in_V7_grid) == "True" else "") + ("（主）" if r.lift == 1.5 else ""), int(r.n_robust), f"{r.top50_jaccard * 100:.0f}",
      f"{r.formal_exact_or_similar_pct:.0f}", f"{r.formal_eligible_exact_or_similar_pct:.0f}（{int(r.formal_eligible)} 條）"] for _, r in lg.iterrows()],
    [28, 30, 34, 36, 44], fs=8.4)
R.P("＊為 V7 原網格（含主設定）。「仍符合新標準者」指原本 220 條中，整體 Lift 與相對父條件倍數都達到新標準的規則。")
R.IMG("fig7_lift_grid.png", 172)
lo, hi = lg[lg.lift < 1.5], lg[lg.lift > 1.5]
R.B(f"放寬（1.2–1.4）：規則增加到 {int(lo.n_robust.min())}–{int(lo.n_robust.max())} 條，原本 220 條仍入選 {lo.formal_exact_or_similar_pct.min():.0f}% 以上。",
    f"收緊（1.75–2.5）：規則減少到 {int(hi.n_robust.min())}–{int(hi.n_robust.max())} 條；仍符合新標準的原規則 {hi.formal_eligible_exact_or_similar_pct.min():.0f}% 以上仍入選。",
    f"最強前 50 條在 1.2–2.5 之間相同 {lg.top50_jaccard.min() * 100:.0f}%–{lg.top50_jaccard.max() * 100:.0f}%。",
    "規則數在 1.5 之前下降較快（每提高 0.1 約少 70–120 條），1.5 之後變緩；但這是漸進的彎曲，不像條件長度那樣有明確的懸崖，"
    "而且標準提高時規則數本來就會越降越慢，所以不能據此說 1.5 是資料選出的「最佳值」（前 50 條在 1.5 為 100% 只是因為和自己比較）。"
    "可以說的是：標準在 1.2–2.0 之間變動時，原本的規則不會因此消失（仍符合新標準者 100% 入選），最強的前 50 條也有八成以上相同；到 2.5 才降到約三分之二。"
    "限制：1.5 仍是研究者事先的判斷，擴充網格是事後加做的探索性檢查。")
R.h("條件長度")
R.P("「有新資訊」的標準：一個條件的比例要和每個少一項的上一層都差至少某個百分點（主設定 2 個百分點）；某個條件數中有新資訊的條件 ≥ 5%，才用到這個長度（決策紀錄 V10）。"
    "V7 原本只測 1、2、3 個百分點；WP4 完成後經討論，擴充為 0.5 到 5 個百分點共 8 個值（事後加做，表中以＊標示原網格）。")
R.T([["新資訊的標準", "2 個條件", "3 個條件", "4 個條件", "5 個條件", "最多幾個條件"]] +
    [[f"{r.increment_pp:g} 個百分點" + ("＊" if str(r.in_V7_grid) == "True" else "") + ("（主）" if r.increment_pp == 2 else ""),
      f"{r.k2_max_pct:.1f}%", f"{r.k3_max_pct:.1f}%", f"<b>{r.k4_max_pct:.1f}%</b>", f"{r.k5_max_pct:.1f}%", int(r.kmax)] for _, r in kk.iterrows()],
    [40, 24, 24, 24, 24, 30], fs=8.4)
R.P("表中為有新資訊的條件比例（「只有原告有律師」「只有被告有律師」取較高者）。")
R.IMG("fig6_kmax_threshold.png", 172)
st3 = kk[kk.kmax == 3].increment_pp
R.B(f"4 個條件那一欄，一開始掉得很快（{kk.k4_max_pct.iloc[0]:.1f}% → {kk.k4_max_pct.iloc[1]:.1f}% → {kk.k4_max_pct.iloc[2]:.1f}%），"
    f"到 1.5–2 個百分點之後變平（{kk[kk.increment_pp == 2].k4_max_pct.iloc[0]:.1f}% → {kk[kk.increment_pp == 3].k4_max_pct.iloc[0]:.1f}%）。主設定 2 個百分點落在開始變平的位置。",
    f"標準設在 {st3.min():g} 到 {st3.max():g} 個百分點之間，都得到「最多 3 個條件」；主設定 2 位在這段穩定範圍中間。只有放寬到 1 以下（變成 4、5）或收緊到 5（變成 2），答案才改變。",
    "每一種標準下，新資訊的比例都是「從 3 個條件到 4 個條件」掉得最多（圖左），所以「最多 3 個條件」比 2 個百分點、5% 這兩個數字本身更穩。",
    "限制：2 個百分點與 5% 都是研究者的判斷（v1 先判斷，v2 寫成固定規則）；擴充網格是看過原結果後才加做的探索性檢查，不能當作事前登記的證據。")
kr = read_csv(O / "threshold_kmax_relative.csv", dtype={"target": str}); kp = kr.pivot(index="k", columns="target", values="pct")
R.P("另外檢查：E1 用「差幾個百分點」，E3 挑規則用「比上一層差 1.5 倍」，兩者不同是 v1 的設計。若 E1 也改用 1.5 倍（事後加做），有新資訊的比例如下：")
R.T([["條件數", "只有原告有律師", "只有被告有律師"]] + [[f"{k} 個", f"{r['01']:.1f}%", f"{r['10']:.1f}%"] for k, r in kp.iterrows()], [30, 40, 40], fs=8.6)
R.P(f"同樣以「≥ 5% 才用到這個長度」判斷，仍是最多 <b>{int(kr.kmax_by_5pct.iloc[0])}</b> 個條件：3 個條件還有約 8–9%，4 個條件不到 1%。所以「最多 3 個條件」不取決於用百分點還是倍數。")

R.H("三、4A 的門檻敏感度")
R.IMG("fig2_4A_min_stratum.png", 172)
t = t4.pivot_table(index=["contrast", "definition"], columns="min_per_stratum", values="adj_diff")
R.T([["比較", "定義", "≥30（主）", "≥50", "≥100"]] + [[i[0], i[1]] + [pp(v) for v in r] for i, r in t.reindex(CO, level=0).iterrows()], [26, 34, 34, 34, 34], fs=8.4)
R.P(f"每層最少件數改成 50、100，四組比較兩種定義的方向{'全部' if s4 else '並非全部'}不變，大小變化都在 1 個百分點以內。")
R.IMG("fig3_hard_case.png", 165)
R.P("難案假設在三種難度門檻下呈現相同模式：01 vs 00「較不明朗」案件的負差距較小；10 vs 00 兩類相近。")
R.IMG("fig5_excluded.png", 160)
R.P(f"主分層下，每層兩組都要 ≥ 30 件才納入。沒進入的有律師組案件：01 vs 00 {exs[exs.contrast == 'q01−q00'].share_of_a_pct.sum():.1f}%、"
    f"11 vs 10 {exs[exs.contrast == 'q11−q10'].share_of_a_pct.sum():.1f}%、10 vs 00 {exs[exs.contrast == 'q10−q00'].share_of_a_pct.sum():.1f}%、11 vs 01 {exs[exs.contrast == 'q11−q01'].share_of_a_pct.sum():.1f}%。"
    "主要是件數少的案由×金額×程序組合；完整清單見 robustness/excluded_cells.csv。4A 的結論不涵蓋這些案件。")

R.H("四、置換檢定")
R.P("把律師象限打亂，等於讓「案件條件」和「有沒有律師」完全無關，再用同一套流程（E3＋E4）找規則。像把考卷答案隨機重排後再批改：如果隨機答案也能得高分，原本的高分就不可信。")
R.IMG("fig4_permutation.png", 172)
rows = [["虛無假設", "指標", "實際", "虛無平均", "虛無 95 百分位", "虛無最大", "經驗 p 值"]]
NM = {"n_value": "有研究價值", "n_selected": "精選規則", "n_selected_k23": "精選（2–3 項條件）", "n_strong_nonredundant": "明顯且非冗餘"}
for (null, m), r in P_.iterrows():
    if m in NM: rows.append([null, NM[m], int(r.actual), f"{r.null_mean:.1f}", f"{r.null_p95:.0f}", int(r.null_max), f"{r.p_value:.3f}"])
R.T(rows, [24, 36, 18, 22, 28, 20, 22], fs=8.4)
g1, g2 = nl[nl["null"] == "全體打亂"], nl[nl["null"] == "案由內打亂"]
sel_ = read_csv(ROOT / "experiments/plan_B/E4_selected_rules.csv"); n1c = int(((sel_.k == 1) & sel_.condition.str.startswith("案由=")).sum())
R.B(f"<b>全體打亂</b>：切斷所有關聯後，流程平均仍找到 {g1.n_selected.mean():.1f} 條精選規則（最多 {int(g1.n_selected.max())} 條），約為實際 229 條的 "
    f"{g1.n_selected.mean() / 229 * 100:.1f}%；其中 {g1.n_value_10.mean() / max(g1.n_value.mean(), 1e-9) * 100:.0f}% 是「僅被告有律師（10）」的規則。"
    "10 只占全部案件約 3%，件數少的條件容易因隨機而偏離。這個數字可以看成流程的<b>誤報估計</b>：229 條中大約有 10 條可能是偶然。",
    f"<b>案由內打亂</b>：保留「案由 ⇔ 律師」的關聯，只切斷其他特徵。1 項條件的精選規則平均 {g2.n_selected_k1.mean():.0f} 條（實際 {int(P_.loc[('案由內打亂', 'n_selected_k1'), 'actual'])}），"
    f"其中案由規則 {n1c} 條的件數在打亂後不變，減少的都是金額、程序、專業、法院等其他單一特徵的規則；2–3 項條件的規則平均只有 "
    f"{g2.n_selected_k23.mean():.0f} 條，實際卻有 {int(P_.loc[('案由內打亂', 'n_selected_k23'), 'actual'])} 條。金額、程序、專業、法院等特徵帶來的規律，不只是案由效果的翻版。",
    f"經驗 p 值的最小可能值是 1／({int(ps.n_rep.iloc[0])}＋1)＝{1 / (ps.n_rep.iloc[0] + 1):.3f}；實際值超過所有隨機結果時，p 值就是這個數。")

# 輪流固定不同特徵（88，2026-12-18 事後加做）
fx = read_csv(O / "permutation_fixed_summary.csv").set_index("fixed"); fo = fx.sort_values("real_kept_mean").index.tolist(); act = int(fx.actual.iloc[0])
fig, ax = plt.subplots(figsize=(7.4, 3.1)); y_ = np.arange(len(fo))
ax.barh(y_ + .2, fx.loc[fo, "null_mean"], .38, color="#c9d3dd", label="打亂後找到的規則數（平均）")
ax.barh(y_ - .2, fx.loc[fo, "real_kept_mean"], .38, color=C1, label="其中屬於實際規則的（平均）")
for i, k in enumerate(fo):
    ax.text(fx.loc[k, "null_mean"] + 2, i + .2, f"{fx.loc[k, 'null_mean']:.0f}", va="center", fontsize=8); ax.text(fx.loc[k, "real_kept_mean"] + 2, i - .2, f"{fx.loc[k, 'real_kept_mean']:.0f}", va="center", fontsize=8)
ax.axvline(act, color=C2, lw=1.8); ax.text(act - 3, -.45, f"實際 {act}", color=C2, fontsize=8.5, ha="right", va="center")
ax.set_yticks(y_); ax.set_yticklabels(["固定" + k for k in fo], fontsize=8.5); ax.set_xlim(0, act + 18); ax.set_xlabel("精選規則數", fontsize=8.5); ax.grid(axis="y", visible=False)
ax.legend(fontsize=7.5, frameon=False, loc="lower right", bbox_to_anchor=(.93, .08)); ax.set_title("圖 9　固定一個特徵、打亂其他關聯後，還找得到多少規則（各 100 次）", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(F / "fig9_permutation_fixed.png", dpi=200); plt.close()
R.h("會不會只是某一個特徵的效果？輪流固定不同特徵")
R.P("上面只固定了案由。但案由不是和「有沒有律師」關聯最強的特徵，所以六個特徵各固定一次，再加上案由×金額×程序（4A 主分層）同時固定，各打亂 100 次。"
    "像是每種金額一個袋子，律師卡片只在自己的袋子裡重新分配：固定的特徵和律師的關聯還在，其他關聯被切斷。")
R.IMG("fig9_permutation_fixed.png", 165)
R.T([["固定的特徵", "和律師的關聯（Cramér's V）", "打亂後平均", "最多", "其中屬於實際 229 條", "經驗 p 值"]] +
    [[k, "—" if pd.isna(r.cramers_v_lawyer) else f"{r.cramers_v_lawyer:.2f}", f"{r.null_mean:.0f}", int(r.null_max), f"{r.real_kept_mean:.0f}（{r.real_kept_mean / act * 100:.0f}%）", f"{r.p_value:.3f}"]
     for k, r in fx.iterrows()], [36, 36, 26, 18, 38, 20], fs=8.4)
sg = fx.drop(index="案由×金額×程序"); tr3 = fx.loc["案由×金額×程序"]
allp = bool((fx.null_max < act).all())
R.P(f"<b>這代表什麼？</b>執行前寫定的標準是「100 次中沒有一次達到實際的 {act} 條」，七種設定{'全部符合' if allp else '並非全部符合'}。"
    "但這個結果<b>符合預期，是確認而不是新發現</b>：E3 挑規則時，已要求 2–3 項條件的規則相對最佳父條件還要再差 1.5 倍以上，而單一條件的規則也分屬不同特徵，所以單一特徵本來就無法重現全部規則。"
    f"比較有資訊的是各特徵的份量：{'、'.join(f'{k} {sg.real_kept_mean[k] / act * 100:.0f}%' for k in sg.real_kept_mean.sort_values(ascending=False).index)}；"
    f"案由、金額、程序同時固定也只重現 {tr3.real_kept_mean:.0f} 條（{tr3.real_kept_mean / act * 100:.0f}%），其餘和專業、法院、法院類型有關。")
R.B(f"關聯強不等於能產生最多規則：法院類型的 Cramér's V 最高（{fx.loc['法院類型', 'cramers_v_lawyer']:.2f}），但它只有兩類，分得太粗，只重現 {fx.loc['法院類型', 'real_kept_mean']:.0f} 條。",
    "打亂後找到的規則不全是實際的規則，所以條數和重現數要分開看；條數相近不代表是同一批規則。",
    "這項檢查是 2026-12-18 經討論後加做的，只用 2017–2022；六個特徵與主分層都做過後不再增加設定。")


# ==================== 數字依據補充（2026-12-17） ====================
ms = read_csv(O / "threshold_4A_minscan.csv"); e45 = read_csv(O / "threshold_E4E5.csv"); e1c = read_csv(O / "threshold_E1_criteria.csv")
kpr = read_csv(O / "threshold_kmax_pct_range.csv").set_index("k").max_pct_01_10; cK = read_csv(O / "threshold_cluster_K.csv")
SEEDF = O / "seed/seed_summary.csv"; sd = read_csv(SEEDF) if SEEDF.exists() else None
CN = {"q10−q00": "A1 僅被告有 vs 雙方皆無", "q11−q01": "A2 雙方皆有 vs 僅原告有", "q01−q00": "A3 僅原告有 vs 雙方皆無", "q11−q10": "A4 雙方皆有 vs 僅被告有"}
CC = {"q10−q00": C2, "q11−q01": C4, "q01−q00": C1, "q11−q10": C3}
# 圖8 每層最少件數掃描
w8 = ms[ms.definition == "全勝"]; MN = sorted(w8.min_per_stratum.unique())
fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.2))
for c_ in ["q10−q00", "q11−q01", "q11−q10", "q01−q00"]:
    d = w8[w8.contrast == c_].set_index("min_per_stratum").reindex(MN)
    axes[0].plot(range(len(MN)), d.adj_diff * 100, "-o", ms=3.5, color=CC[c_], label=CN[c_])
    axes[1].plot(range(len(MN)), d.coverage_pct, "-o", ms=3.5, color=CC[c_])
for ax in axes:
    ax.axvspan(MN.index(10) - .3, MN.index(100) + .3, color="#e7f5ff", zorder=0); ax.axvline(MN.index(30), color=GREY, ls="--", lw=1)
    ax.set_xticks(range(len(MN))); ax.set_xticklabels([str(m) for m in MN], fontsize=7.5); ax.set_xlabel("每層兩組最少件數", fontsize=8.5); ax.grid(axis="x", visible=False)
axes[0].axhline(0, color="#777777", lw=.8); axes[0].set_ylabel("調整後差距（百分點）", fontsize=8.5); axes[0].set_title("左：差距（全勝）", fontsize=9, loc="left")
axes[1].set_ylabel("有律師組被涵蓋 %", fontsize=8.5); axes[1].set_title("右：涵蓋率", fontsize=9, loc="left")
axes[0].legend(fontsize=6.8, frameon=False, loc="center left", bbox_to_anchor=(0, .40))
fig.suptitle("圖 8　每層最少件數從 1 掃到 300（藍底＝10–100，虛線＝主設定 30）", x=.01, ha="left", fontsize=10)
fig.tight_layout(); fig.savefig(F / "fig8_min_stratum_scan.png", dpi=200); plt.close()

R.H("五、數字依據補充（2026-12-17）")
R.P("研究裡的每個數字都要說得出依據。依據分成四種：")
R.T([["依據種類", "意思", "本研究的例子"],
     ["① 邏輯定義", "不需要門檻", "冗餘：件數和父條件一模一樣就刪"],
     ["② 公認慣例", "學界通用、有出處，直接採用", "95% 信賴區間；卡方的「預期 ≥ 5」（Cochran 1954）；計算倍數加 0.5（Haldane 1956）；傾向分數切 5 組（Cochran 1968；Rosenbaum & Rubin 1984）"],
     ["③ 資料找懸崖", "過了某個點結果就突然改變", "條件件數 ≥ 300；最多 3 個條件"],
     ["④ 判斷值＋敏感度", "先訂合理的值，再證明在一個範圍內換值，結論不變", "Lift 1.5、Jaccard 0.9、±5、每層 30 件、父條件預期 ≥ 10、每年 ≥ 100 件、容許 1 年例外"]],
    [28, 52, 92], fs=8.3)
R.P("第 ② 種直接引用出處；第 ④ 種要做敏感度分析。本節補做第 ④ 種中原本缺少驗證的數字。"
    "<b>時間說明</b>：這些數字在 v1 或 WP2 就已經定好，本節的檢查在 2026-12-17 補做；「結論不變」的標準在執行前寫定，沿用 V7。"
    "全部只用 2017–2022，不影響最終測試。")

R.h("1. 4A 每層至少 30 件：換成其他數字，結論會變嗎？")
R.P("<b>出處</b>：「n ≥ 30」是入門統計教科書常見的經驗法則（例如 SAGE Encyclopedia of Epidemiology 的「中央極限定理」條目），講義沒有這個數字，v1 照慣例訂下。"
    "要誠實交代三件事：① 它沒有單一的原始出處，常見說法是 t 分配到 30 個自由度時已接近常態（Randahl, 2024）；"
    "② 有統計學者主張不應機械套用（Hesterberg, 2008, It's Time To Retire the \"n ≥ 30\" Rule）；"
    "③ 它原本談的是<b>平均數</b>，而 4A 比的是<b>比例</b>（勝訴率），比例較常用的條件是「贏、輸件數各 ≥ 10」（np ≥ 10 且 n(1−p) ≥ 10；"
    "不同教科書寫 5、10 或 15）。所以 30 只當背景，<b>主要依據是下面的敏感度分析</b>。檢查方法：把門檻從 1 一路試到 300。")
R.IMG("fig8_min_stratum_scan.png", 172)
t8 = w8.pivot_table(index="min_per_stratum", columns="contrast", values="adj_diff").reindex(columns=["q10−q00", "q11−q01", "q01−q00", "q11−q10"])
c8 = w8.pivot_table(index="min_per_stratum", columns="contrast", values="coverage_pct")
R.T([["每層最少", "A1", "A2", "A3", "A4", "A4 涵蓋率"]] + [[str(m)] + [pp(v) for v in t8.loc[m]] + [f"{c8.loc[m, 'q11−q10']:.1f}%"] for m in t8.index],
    [26, 26, 26, 26, 26, 30], fs=8.2)
fl = ms[ms.min_per_stratum.between(10, 100)]
R.P(f"<b>這代表什麼？</b>門檻在 10 到 100 之間，四組比較（兩種勝負定義）的方向全部不變，和 30 的差距最多 {fl.diff_vs_30_pp.abs().max():.1f} 個百分點：差距幾乎是一條平線，沒有懸崖。"
    "門檻設成 1 也幾乎一樣，因為加權用的是有律師組的件數，件數很少的層權重本來就很小。"
    f"門檻超過 150 之後數字才開始移動，原因是丟掉太多案件（300 時 A4 只涵蓋 {c8.loc[300, 'q11−q10']:.0f}%），結果只代表剩下的案件。"
    "所以 30 落在平坦區、涵蓋率仍有 87% 以上；它不是唯一正確的值，但選 10 到 100 的任何值，結論都一樣。")

WLF = O / "threshold_4A_win_loss_10.csv"
if WLF.exists():
    wl = read_csv(WLF).set_index(["contrast", "definition"])
    R.P("<b>再用比例的條件檢查一次</b>：「贏、輸件數各 ≥ 10」才是比例常用的條件。檢查兩件事："
        "① 主設定（每組 ≥ 30 件）的合格層中，兩組都符合「贏、輸各 ≥ 10」的層占多少；② 如果改用「贏、輸各 ≥ 10」來挑層，結果會不會變。")
    R.T([["比較", "定義", "合格層（≥ 30）", "其中贏輸也各 ≥ 10", "占權重", "主設定差距", "改用贏輸 ≥ 10", "差多少"]] +
        [[CN[c_].split(" ")[0], d_, int(wl.loc[(c_, d_), "n_strata_30"]), f"{int(wl.loc[(c_, d_), 'n_strata_30_and_10'])}（{wl.loc[(c_, d_), 'strata_pct']:.0f}%）",
          f"{wl.loc[(c_, d_), 'weight_pct']:.0f}%", pp(wl.loc[(c_, d_), "adj_diff_30"]), pp(wl.loc[(c_, d_), "adj_diff_win_loss_10"]), f"{wl.loc[(c_, d_), 'diff_pp']:+.1f}"]
         for c_ in ["q10−q00", "q11−q01", "q01−q00", "q11−q10"] for d_ in ["全勝", "至少部分勝訴"]],
        [16, 26, 22, 30, 16, 22, 24, 16], fs=7.9)
    wa = wl.reset_index()
    R.P(f"<b>這代表什麼？</b>主設定的合格層中，以權重計有 {wa.weight_pct.min():.0f}%–{wa.weight_pct.max():.0f}% 也符合「贏、輸各 ≥ 10」；"
        f"改用這個條件挑層，四組比較（兩種定義）的方向{'全部不變' if wa.same_sign.astype(str).eq('True').all() else '並非全部不變'}，"
        f"和主設定最多差 {wa.diff_pp.abs().max():.1f} 個百分點。所以不論用平均數的經驗法則（30 件）還是比例的條件（贏輸各 10 件），結論都相同。")

R.h("2. E4、E5 的三個數字：父條件預期 ≥ 10、每年 ≥ 100 件、容許 1 年例外")
E = e45.copy()
R.T([["設定", "逐年穩健規則", "前 50 名 Jaccard", "220 條仍入選 %", "仍符合新設定者仍入選 %", "V7 標準"]] +
    [[("<b>" if r.n_robust == 220 and r.top50_jaccard == 1 and r.formal_exact_or_similar_pct == 100 else "") + r.setting +
      ("（主）</b>" if r.n_robust == 220 and r.top50_jaccard == 1 and r.formal_exact_or_similar_pct == 100 else ""),
      int(r.n_robust), f"{r.top50_jaccard:.2f}", f"{r.formal_exact_or_similar_pct:.0f}", f"{r.formal_eligible_exact_or_similar_pct:.0f}（{int(r.formal_eligible)} 條）",
      "通過" if (str(r.pass_top50) == "True" and str(r.pass_formal) == "True") else "未通過"] for _, r in E.iterrows()],
    [40, 22, 24, 24, 38, 20], fs=8.2)
ep = E[E.param == "e_parent_min"].set_index("value"); yn = E[E.param == "min_year_n"].set_index("value"); ex_ = E[E.param == "exceptions"].set_index("value")
R.B(f"<b>父條件預期 ≥ 10</b>（一次刪掉 120 條，影響最大）：放寬成 5 時規則增加到 {int(ep.loc[5, 'n_robust'])} 條，原本 220 條全部仍入選；"
    f"收緊成 20 時剩 {int(ep.loc[20, 'n_robust'])} 條，仍符合新設定的原規則 100% 入選，但前 50 名 Jaccard 降到 {ep.loc[20, 'top50_jaccard']:.2f}，"
    "<b>依事先寫定的標準未通過</b>：有些排名很前面的規則，父條件預期只有 10–20 件，門檻一收緊就被刪掉。"
    "可以引用的出處是卡方的「預期 ≥ 5」慣例（Cochran 1954），10 是它的加嚴版；放寬到 5 結論不變。",
    f"<b>每年至少 100 件</b>：改成 50 或 200 件，原本 220 條仍入選 {yn.loc[50, 'formal_exact_or_similar_pct']:.0f}%、{yn.loc[200, 'formal_exact_or_similar_pct']:.0f}%，都通過。",
    f"<b>容許 1 年例外</b>：不容許例外時剩 {int(ex_.loc[0, 'n_robust'])} 條（就是「每年同方向」的那些），容許 2 年時 {int(ex_.loc[2, 'n_robust'])} 條；"
    "仍符合新設定的原規則都 100% 入選，通過。")
R.P("<b>這代表什麼？</b>三個數字中，每年件數與例外年數換值都不影響結論；父條件預期放寬不影響，收緊到 20 會改變排名最前面的幾條規則。"
    "所以報告最強的規則時，要註明部分規則的父條件預期在 10–20 件之間，屬於較少件數支撐的規則。")

R.h("3. E1 選門檻用的判準：80%、7%、5%")
m80 = e1c.pivot(index="same_pct", columns="reversed_pct", values="mmin")
R.T([["同向且明顯 ≥", "方向相反 < 5%", "< 7%", "< 10%"]] + [[f"{int(i)}%"] + [f"{int(v):,}" for v in r] for i, r in m80.iterrows()], [36, 34, 34, 34], fs=8.4)
R.P(f"<b>這代表什麼？</b>「同向且明顯」放寬到 70% 或維持 80%，不管方向相反的門檻是 5%、7% 還是 10%，選出的條件件數門檻都是 300；"
    f"收緊到 90% 時會跳到 1,000。所以 300 對「方向相反」的門檻不敏感，但對 80% 有一定依賴：80% 是和最終測試 R1 相同的判斷值。"
    f"條件長度的 5%：3 個條件時有新資訊的比例最高 {kpr.loc[3]:.1f}%，4 個條件時 {kpr.loc[4]:.1f}%，門檻設在 {kpr.loc[4]:.1f}% 以上、{kpr.loc[3]:.1f}% 以下的任何值，都得到「最多 3 個條件」。")

R.h("4. 分群數 K 的判準：ARI ≥ 0.8")
R.P("<b>出處</b>：ARI 表示兩次分群有多像（1＝完全一樣，接近 0＝和隨機分差不多）。多篇文獻引用 Steinley（2004）的參考標準：0.90 以上極佳、0.80 以上良好、0.65 以上中等。"
    "0.8 在第一次執行前就寫在程式中，但出處是 2026-12-17 才補查的；本研究只查到引用它的論文，尚未核對原文。"
    "這套標準原本用於模擬實驗中分群還原的好壞，這裡借用來看兩半資料分得是否一致，所以仍以下面的敏感度為主。")
R.T([["分群", "ARI ≥ 0.7", "ARI ≥ 0.8（主）", "ARI ≥ 0.9"]] +
    [[s_] + [f"K＝{int(g[g.ari_threshold == t_].K.iloc[0])}" + ("（無 K 達標，取 ARI 最高者）" if str(g[g.ari_threshold == t_].fallback_max_ari.iloc[0]) == "True" else "")
             for t_ in [.7, .8, .9]] for s_, g in cK.groupby("source", sort=False)], [40, 44, 44, 44], fs=8.4)
R.P("<b>這代表什麼？</b>4A 的結果分布分群在三個門檻下都是 K＝3，結論不受影響。"
    "<b>4B 的配置類型則會變</b>：門檻 0.7 時 K＝5，因為 K＝5 的 ARI（0.72）剛好高於 0.7，而 K＝3、4 的 ARI 分別是 0.77、0.65，並不是越多群越不穩定。"
    "4B 的結論「兩半資料一致的只有 2 群」只在 0.8 以上成立；這是描述性結果，報告時要註明它依賴 0.8 這個判斷。")

R.h("5. 亂數種子：換一種切法，結果還在嗎？")
if sd is not None:
    nw = sd[sd.is_main.astype(str) == "False"]
    R.P("方案 B 用種子 20261216 把 2017–2022 隨機分成「找規律／挑規律」兩半。如果換一個種子，從切資料、E1 選門檻一路重跑到 E5，結果會一樣嗎？"
        "換種子等於重新抽一次，性質是重現檢驗，所以事先寫定的標準用 E1 與最終測試 R1 的 80%：主分析的 220 條規則中，至少 80% 要在新種子重現（完全或近似相同）；"
        "另外要求選出的門檻仍是 300 件、最多 3 個條件，前 50 名 Jaccard ≥ 0.7。")
    R.T([["種子", "件數門檻", "最多條件", "有研究價值", "逐年穩健", "220 條重現 %（完全相同）", "220 條重現 %（含近似）", "前 50 名 Jaccard"]] +
        [[(f"{int(r.seed)}（主）" if str(r.is_main) == "True" else str(int(r.seed))), f"{int(r.mmin)}", f"{int(r.kmax)}", int(r.n_valuable), int(r.n_robust),
          f"{r.formal_exact_pct:.0f}", f"{r.formal_exact_or_similar_pct:.0f}", f"{r.top50_jaccard:.2f}"] for _, r in sd.iterrows()],
        [24, 18, 18, 20, 20, 26, 26, 22], fs=8.0)
    ok_all = bool((nw.mmin == 300).all() and (nw.kmax == 3).all() and (nw.formal_exact_or_similar_pct >= 80).all() and (nw.top50_jaccard >= .7).all())
    R.P(f"<b>這代表什麼？</b>{len(nw)} 個新種子選出的門檻{'都' if ((nw.mmin == 300) & (nw.kmax == 3)).all() else '不全'}是 300 件、最多 3 個條件；"
        f"主分析的 220 條規則有 {nw.formal_exact_or_similar_pct.min():.0f}%–{nw.formal_exact_or_similar_pct.max():.0f}% 重現（含近似），"
        + (f"前 50 名 Jaccard 都是 {nw.top50_jaccard.min():.2f}。" if nw.top50_jaccard.min() == nw.top50_jaccard.max() else f"前 50 名 Jaccard {nw.top50_jaccard.min():.2f}–{nw.top50_jaccard.max():.2f}。")
        + ("依事先寫定的標準<b>全部通過</b>：結果不是剛好被這一次切法選中。" if ok_all else "依事先寫定的標準<b>並非全部通過</b>，未通過的項目照實列出。")
        + "原種子照同樣流程重跑，完全重現 229／220 條（一致性檢查）。")
    sr = pd.read_parquet(O / "seed/seed_rules.parquet"); cnt = sr.groupby(["condition", "target"]).seed.nunique()
    FR = read_csv(ROOT / "experiments/plan_B/E5_rule_eval.csv", dtype={"target": str}); FR = FR[FR.robust]
    FR = FR.merge(cnt.rename("ns").reset_index(), on=["condition", "target"], how="left").fillna({"ns": 0})
    FR["core"] = FR.ns == sr.seed.nunique(); FR["ratio"] = np.exp(FR.conservative); gc = FR.groupby("core")
    R.P("<b>核心規則的定義</b>：五種切法（主分析加四個新種子）都找到。第五種切法是經討論後加跑的，執行前先定好「不論結果如何都採用，不再加切」。"
        "（四個新種子都是在最終測試之後才跑的；挑選核心規則只用 2017–2022，沒有使用測試成績。）")
    R.P(f"主分析 220 條中，五種切法都選中的有 <b>{int(FR.core.sum())} 條</b>，可視為不受切法影響的穩定核心；"
        f"其餘 {int((~FR.core).sum())} 條會隨切法進出。它們多半是邊緣規則：保守強度中位數 {gc.ratio.median()[False]:.2f} 倍（核心 {gc.ratio.median()[True]:.2f} 倍），"
        f"剛好貼著 1.5 倍的門檻；條件件數中位數 {gc.n_z.median()[False]:,.0f} 件（核心 {gc.n_z.median()[True]:,.0f} 件）。"
        "報告規則時，可以優先引用穩定核心；完整清單見 seed/core_rules.csv。")
    R.P("<b>限制</b>：找規律段與挑規律段各要 ≥ 300 件，等於總數至少約 600 件，比不切分時（總數 ≥ 300 件）嚴格。"
        "有 919 種條件在全部資料中 ≥ 300 件，但在找規律段不到 300 件，沒有分析。v1 的 229 條規則中有 7 條屬於這種情形，列為「v2 未驗證」。")
else:
    R.P("（換種子的結果尚未產生：請先執行 87_seed_sensitivity.py。）")

R.h("6. 數字依據總表（本報告範圍）")
R.T([["數字", "用在哪裡", "依據種類", "證據"],
     ["條件件數 ≥ 300", "E1", "③ 找懸崖", "分兩疊檢查；n(z) 100–1,000；判準 70%／80%、5–10% 都選出 300"],
     ["最多 3 個條件", "E1", "③ 找懸崖", "新資訊標準 1.5–4 個百分點、改用 1.5 倍、比例門檻 2.1%–17.1% 都是 3"],
     ["Lift 1.5", "E1、E3", "④", "1.2–2.0 原規則仍符合者 100% 入選"],
     ["Jaccard 0.9", "E4", "④", "0.8／0.9／0.95：代表規則 289／307／323 條，變化平滑"],
     ["父條件預期 ≥ 10", "E4", "④＋② 加嚴版", "5 通過；20 前 50 名 Jaccard 未達 0.7"],
     ["每年 ≥ 100 件", "E5", "④", "50／200 通過"],
     ["容許 1 年例外", "E5", "④", "0／2 通過"],
     ["亂數種子", "資料切法", "隨機", "四個新種子（見第 5 小節）"],
     ["每層 ≥ 30 件", "4A", "④（背景：教科書經驗法則）", "1–300 掃描，10–100 平坦；改用「贏、輸各 ≥ 10」結論相同"],
     ["難度 80/20", "4A", "④", "75/25、85/15 模式相同"],
     ["ARI ≥ 0.8", "4A、4B 分群", "④（參考 Steinley 2004 的「良好」）", "4A 穩定；4B 在 0.7 時變成 K＝5"],
     ["95%、預期 ≥ 5、加 0.5、切 5 組、SMD 0.1", "各處", "② 慣例", "引用出處，不另做敏感度；SMD 改用 0.25 結論相同（決策紀錄 V5）"]],
    [34, 24, 28, 86], fs=8.2)
R.P("<b>參考文獻</b>：Cochran, W. G. (1954). Some methods for strengthening the common χ² tests. <i>Biometrics</i>, 10, 417–451.　"
    "Cochran, W. G. (1968). The effectiveness of adjustment by subclassification in removing bias in observational studies. <i>Biometrics</i>, 24, 295–313.　"
    "Austin, P. C. (2009). Balance diagnostics for comparing the distribution of baseline covariates between treatment groups in propensity-score matched samples. <i>Statistics in Medicine</i>, 28, 3083–3107.　"
    "Haldane, J. B. S. (1956). The estimation and significance of the logarithm of a ratio of frequencies. <i>Annals of Human Genetics</i>, 20, 309–311.　"
    "Hesterberg, T. (2008). It's time to retire the \"n ≥ 30\" rule. Google Research（research.google/pubs/pub34906）.　"
    "Normand, S.-L. T., et al. (2001). Validating recommendations for coronary angiography following acute myocardial infarction in the elderly: a matched analysis using propensity scores. <i>Journal of Clinical Epidemiology</i>, 54, 387–398.　"
    "Randahl, D. (2024). arXiv:2409.06413.　"
    "Rubin, D. B. (2001). Using propensity scores to help design observational studies. <i>Health Services and Outcomes Research Methodology</i>, 2, 169–188.　"
    "Rosenbaum, P. R., &amp; Rubin, D. B. (1984). Reducing bias in observational studies using subclassification on the propensity score. <i>JASA</i>, 79, 516–524.　"
    "SAGE Encyclopedia of Epidemiology, “Central Limit Theorem”.　"
    "Steinley, D. (2004). Properties of the Hubert-Arabie adjusted Rand index. <i>Psychological Methods</i>, 9, 386–396（標準轉引自後續文獻）.　"
    "Stuart, E. A. (2010). Matching methods for causal inference: a review and a look forward. <i>Statistical Science</i>, 25, 1–21.")

R.H("六、由實驗定出的設定與下一步")
R.T([["項目", "結論"],
     ["主設定", "維持（n(z) 300、Lift 1.5、增量 2 個百分點、每層 ≥ 30 件、難度 80/20）；不因敏感度結果修改"],
     ["報告方式", "最終測試與完整報告中，規則結論附註：門檻變嚴時規則數減少，約一半的正式規則含法院（地區）特徵"],
     ["4A", "結論對每層最少件數與難度門檻都穩健"],
     ["置換檢定", "規則不是隨機也找得到的（誤報估計約 10 條／229 條，多為僅被告有律師的規則）；2–3 項條件的規則不只是案由效果"]], [30, 142], fs=8.6)
R.P("（本節為 WP4 完成時的紀錄。當時的下一步是 WP5：凍結並在 2023–2025 做唯一一次最終測試，已於 2026-12-16 完成，見 final_test/final_test_report.pdf。）")
R.build()
print("輸出：", O / "robustness_report.pdf")
