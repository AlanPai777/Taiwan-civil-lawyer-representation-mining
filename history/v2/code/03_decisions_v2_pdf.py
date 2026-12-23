"""決策紀錄 v2 PDF：v2 和 v1 的差異、三段切分、分層變數的資料證據、事先設定的門檻網格與最終測試通過標準（草案），
以及 WP2、WP3 定出的設定（V11–V13）。

輸入：../data/segments_summary.csv、../experiments/strata/*.csv（由 01、02 產生）；
      V11–V13 另讀 ../experiments/plan_{B,A}/E5_rule_eval.csv（50 產生）與 ../stage4A/*.csv（80、81 產生）。
      這些檔案不存在時（例如只跑到 02），V11–V13 不會出現；跑完 50、80、81 後再重跑本程式。
輸出：../docs/decisions_v2.pdf、../docs/figures/fig*.png
執行：python3 03_decisions_v2_pdf.py
"""
import numpy as np, pandas as pd
from common import ROOT, STRATA, MIN_STRATUM, Report, setup_plot, read_csv, n, C1, C2, C3, C4, GREY
X = ROOT / "experiments" / "strata"; F = ROOT / "docs" / "figures"; F.mkdir(parents=True, exist_ok=True)
plt = setup_plot()
seg = read_csv(ROOT / "data/segments_summary.csv")
cv = read_csv(X / "cramers_v.csv"); fa = read_csv(X / "feature_association.csv")
oap = read_csv(X / "overlap_amount_procedure.csv").set_index("amount_bin"); otp = read_csv(X / "overlap_courttype_procedure.csv").set_index("procedure")
sub = read_csv(X / "strata_subsets.csv").fillna({"strata": ""}); gr = read_csv(X / "strata_greedy.csv").fillna({"strata": "", "added": ""})
bal = read_csv(X / "balance_smd.csv"); bs = read_csv(X / "balance_summary.csv")
FEAT = {"cause_group": "案由", "amount_bin": "金額", "procedure": "程序", "court_type": "法院類型", "specialty": "專業", "court": "法院", "end_year": "年度"}
CN = {"q01−q00": "01 vs 00（被告無律師，看原告有無）", "q11−q10": "11 vs 10（被告有律師，看原告有無）",
      "q10−q00": "10 vs 00（原告無律師，看被告有無）", "q11−q01": "11 vs 01（原告有律師，看被告有無）"}
CO = ["q01−q00", "q11−q10", "q10−q00", "q11−q01"]
pp = lambda v: f"{v * 100:+.1f}"
MAIN = "×".join(STRATA)
S = sub.set_index(["contrast", "strata"])
mv = cv[cv["sample"] == "main"].set_index("feature")

# 圖1 Cramér's V（主分析期長條；方案 A、B 各段為點）
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
order = mv.sort_values("V_L").index
for ax, col, c, t in [(axes[0], "V_L", C1, "和律師象限 L 的關聯（M）"), (axes[1], "V_W", C2, "和判決結果 W 的關聯（Mj）")]:
    y = np.arange(len(order)); ax.barh(y, mv.loc[order, col], color=c, alpha=.35, height=.62, label="2017–2022 全部")
    for k, mk, lab in [("B_find", "o", "方案 B 兩半"), ("B_select", "o", None), ("A_find", "^", "方案 A 兩段"), ("A_select", "^", None)]:
        s = cv[cv["sample"] == k].set_index("feature").loc[order, col]
        ax.scatter(s, y, marker=mk, s=16, color=c, zorder=3, label=lab)
    for yy, v in zip(y, mv.loc[order, col]): ax.text(v + .012, yy, f"{v:.2f}", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([FEAT[f] for f in order]); ax.set_xlim(0, .58); ax.set_title(t, loc="left", fontsize=10)
    ax.grid(axis="y", visible=False); ax.set_xlabel("Cramér's V（0＝無關，1＝完全決定）")
axes[1].legend(fontsize=7.5, frameon=False, loc="lower right")
fig.suptitle("圖 1　各特徵和 L、W 的關聯強度（點＝資料段各自計算，看是否穩定）", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig1_cramers_v.png", dpi=200); plt.close()

# 圖2 干擾地圖：V_L × V_W
fig, ax = plt.subplots(figsize=(6.2, 3.8))
for f, r in mv.iterrows():
    main = f in STRATA
    ax.scatter(r.V_L, r.V_W, s=70 if main else 40, color=C1 if main else GREY, zorder=3)
    ax.annotate(FEAT[f], (r.V_L, r.V_W), xytext=(6, 4), textcoords="offset points", fontsize=9, color=C1 if main else "#555555")
ax.axvline(.2, color="#bbbbbb", ls="--", lw=1); ax.axhline(.2, color="#bbbbbb", ls="--", lw=1)
ax.text(.53, .5, "同時影響\n有無律師與結果\n＝干擾因素", ha="right", va="top", fontsize=8.5, color="#555555")
ax.set_xlim(0, .55); ax.set_ylim(0, .52); ax.set_xlabel("和律師象限 L 的 Cramér's V"); ax.set_ylabel("和判決結果 W 的 Cramér's V")
ax.set_title("圖 2　干擾地圖：右上角的特徵最需要控制（藍＝4A 分層變數）", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig2_confounder_map.png", dpi=200); plt.close()

# 圖3 特徵之間的重疊（Cramér's V）＋ 重疊表
six = ["cause_group", "amount_bin", "procedure", "court_type", "specialty", "court"]
A = fa.pivot(index="f1", columns="f2", values="V").loc[six, six]
fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9), gridspec_kw={"width_ratios": [1.25, 1, .62]})
ax = axes[0]; ax.imshow(A, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
ax.set_xticks(range(6)); ax.set_yticks(range(6)); ax.set_xticklabels([FEAT[f] for f in six], rotation=45, ha="right", fontsize=8); ax.set_yticklabels([FEAT[f] for f in six], fontsize=8)
for i in range(6):
    for j in range(6): ax.text(j, i, f"{A.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if A.iloc[i, j] > .6 else "#333333")
ax.set_title("特徵兩兩的 Cramér's V", fontsize=9, loc="left")
ab = ["10萬以下", "10萬–50萬", "50萬–150萬", "150萬–500萬", "500萬–1000萬", "1000萬以上", "無金額"]; pr = ["小額", "簡易", "通常"]
P1 = oap.loc[ab, [f"pct_{p}" for p in pr]].to_numpy(); P2 = otp.loc[pr, ["pct_地方法院", "pct_簡易庭"]].to_numpy()
for ax, Pm, rl, cl, t in [(axes[1], P1, ab, pr, "金額 → 程序（列 %）"), (axes[2], P2, pr, ["地院", "簡易庭"], "程序 → 法院類型")]:
    ax.imshow(Pm, cmap="Oranges", vmin=0, vmax=100, aspect="auto"); ax.grid(False)
    ax.set_xticks(range(len(cl))); ax.set_xticklabels(cl, fontsize=8); ax.set_yticks(range(len(rl))); ax.set_yticklabels(rl, fontsize=7.5)
    for i in range(Pm.shape[0]):
        for j in range(Pm.shape[1]): ax.text(j, i, f"{Pm[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if Pm[i, j] > 60 else "#333333")
    ax.set_title(t, fontsize=9, loc="left")
fig.suptitle("圖 3　特徵之間的重疊：金額幾乎決定程序，程序幾乎決定法院類型", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig3_overlap.png", dpi=200); plt.close()

# 圖4 63 種分層組合：涵蓋率 × 調整後差距
fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.4))
for ax, nm in zip(axes.ravel(), CO):
    d = sub[sub.contrast == nm]; has = d.strata.str.contains("cause_group")
    ax.scatter(d[~has].coverage_pct, d[~has].adj_diff * 100, s=12, color=GREY, alpha=.6, label="不含案由")
    ax.scatter(d[has].coverage_pct, d[has].adj_diff * 100, s=12, color=C1, alpha=.7, label="含案由")
    r0 = d[d.k == 0].iloc[0]; rm = d[d.is_main.astype(str) == "True"].iloc[0]
    ax.scatter(r0.coverage_pct, r0.adj_diff * 100, marker="X", s=60, color="#333333", zorder=4, label="不分層")
    ax.scatter(rm.coverage_pct, rm.adj_diff * 100, marker="*", s=150, color=C2, zorder=5, label="案由×金額×程序")
    ax.axhline(0, color="#999999", lw=.8); ax.axvline(90, color="#bbbbbb", ls=":", lw=1)
    ax.set_title(CN[nm], fontsize=9, loc="left"); ax.set_xlim(20, 102)
    ax.set_xlabel("有律師組納入比較的比例 %", fontsize=8.5); ax.set_ylabel("調整後差距（百分點）", fontsize=8.5)
axes[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
fig.suptitle("圖 4　63 種分層組合的結果：含案由的組合（藍）聚在一起，星號落在這一群裡、涵蓋率仍高", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig4_subsets.png", dpi=200); plt.close()

# 圖5 逐步加入（change-in-estimate）
fig, axes = plt.subplots(1, 4, figsize=(7.6, 3.2), sharey=False)
for ax, nm in zip(axes, CO):
    d = gr[gr.contrast == nm]
    ax.plot(d.step, d.adj_diff * 100, marker="o", color=C1, lw=2)
    rm = S.loc[(nm, MAIN), "adj_diff"] * 100
    ax.axhline(rm, color=C2, ls="--", lw=1); ax.set_title(nm, fontsize=9, loc="left")
    ax.set_xticks(d.step); ax.set_xticklabels([("＋" if k else "") + t for k, t in zip(d.step, d.added_name)], rotation=50, ha="right", fontsize=7.5)
    for t, pl in zip(ax.get_xticklabels(), d.plateau.astype(str)):
        t.set_color("#aaaaaa" if pl == "True" else "#333333")
    lo, hi = (d.adj_diff * 100).min(), (d.adj_diff * 100).max(); pad = (hi - lo) * .25 + .5; ax.set_ylim(lo - pad, hi + pad)
axes[0].set_ylabel("調整後差距（百分點）", fontsize=8.5)
fig.suptitle("圖 5　每一步加入「讓差距變最多」的特徵（灰字＝變動 < 1 個百分點；橘虛線＝案由×金額×程序）", x=.01, ha="left", fontsize=10)
fig.tight_layout(); fig.savefig(F / "fig5_greedy.png", dpi=200); plt.close()

# 圖6 平衡檢查（love plot）：非分層變數，分層前 vs 分層後
fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.0), sharex=True)
for ax, nm in zip(axes, ["q01−q00", "q10−q00"]):
    d = bal[(bal.contrast == nm) & (~bal.in_strata)].copy(); d["ab"] = d.smd_before.abs()
    d = d.nlargest(14, "ab").iloc[::-1]; y = np.arange(len(d))
    ax.scatter(d.smd_before.abs(), y, color=GREY, s=18, label="分層前"); ax.scatter(d.smd_after.abs(), y, color=C1, s=22, label="分層後")
    for yy, b, a in zip(y, d.smd_before.abs(), d.smd_after.abs()): ax.plot([b, a], [yy, yy], color="#cccccc", lw=1, zorder=0)
    ax.axvline(.1, color=C2, ls="--", lw=1); ax.set_yticks(y); ax.set_yticklabels([f"{v}={l}" for v, l in zip(d.variable_name, d.level)], fontsize=7.5)
    ax.set_title(CN[nm], fontsize=8.5, loc="left"); ax.grid(axis="y", visible=False); ax.set_xlabel("|標準化差異 SMD|")
axes[0].legend(fontsize=8, frameon=False, loc="lower right")
fig.suptitle("圖 6　分層後，沒放進分層的特徵也大多平衡了（橘線 0.1 為常用門檻）", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig6_balance.png", dpi=200); plt.close()

# ===== PDF =====
R = Report("分析資料決策紀錄 v2", "民事第一審律師代理研究　｜　2026-12-16　｜　資料：Group 6 期末報告/data（唯讀）＋ v2/data", ROOT / "docs/decisions_v2.pdf",
           fig_dir=F, footer="分析資料決策紀錄 v2")
g = lambda nm, st, col="adj_diff": S.loc[(nm, st), col]
R.box("本文件是決策紀錄 v1 的升版。v1 的母體、結果標籤與特徵定義（D1–D9）<b>全部沿用、不修改</b>；v2 只新增下列決定：資料切法（V1–V4）、"
      "分層變數的資料證據（V5–V6）、事先設定的門檻網格與最終測試通過標準（V7–V8）、判決試讀規則（V9）、E1 重驗門檻的判準（V10），"
      "以及 WP2、WP3 定出的設定（V11–V13）。"
      "本文件中的所有數字都只用 2017–2022 計算；2023–2025 保留給最終測試。")

R.H("一、和 v1 的差異")
R.T([["項目", "v1", "v2", "為什麼改"],
     ["延伸期 2023–2025 的角色", "E3 要求規則在延伸期重現、E4 取兩期較弱者排序；4A 也在延伸期比較", "只在最後測試一次，事前不看", "v1 用延伸期挑過規則，延伸期結果就不是獨立驗證（像用期末考卷挑複習題）"],
     ["挑規則用的資料", "主分析期＋延伸期", "2017–2022 切成「找規律」與「挑規律」兩段", "找與挑分開，才能檢查規則是不是只在找的那份資料成立"],
     ["4A 分層變數", "案由×金額×程序（依研究者判斷）", "同上，另補資料證據；資料驅動分層做三角驗證（WP3）", "回答「為什麼是這三個」"],
     ["門檻", "各實驗分別決定", "敏感度網格事先寫定（V7）", "避免看到結果後再挑門檻"],
     ["母體、標籤、特徵", "D1–D9", "不變", "—"]], [30, 46, 46, 50], fs=8.4)

R.H("二、資料切法")
sb = seg.set_index(["plan", "segment"])
R.DEC("V1", "三段切分：找規律／挑規律／最終測試",
      "每件案件屬於三段之一：<b>找規律</b>（find：列舉條件、算 Lift）、<b>挑規律</b>（select：E1 重驗、E3 重現、E4 保守強度）、<b>最終測試</b>（test：2023–2025）。"
      "2023–2025 的代理與結果欄位在凍結文件提交前不讀取。",
      "DM_02 講義的 validation 與 test 要分開：用來做選擇的資料，不能再用來評估選擇的結果。v1 的延伸期同時擔任兩個角色。"
      "比喻：找規律是練習題，挑規律是模擬考，2023–2025 是期末考；期末考卷要封起來，最後才拆。",
      f"test 段 {n(sb.loc[('B', 'test'), 'n'])} 件（2023–2025 全部）。切分存在 v2/data/segments.parquet，只有案件 ID、年度與段別，不含結果。")
R.DEC("V2", "方案 B（主要）：2017–2022 隨機分半",
      f"每個終結年內以固定亂數種子（20261216）把案件隨機分成兩半：find {n(sb.loc[('B', 'find'), 'n'])} 件、select {n(sb.loc[('B', 'select'), 'n'])} 件。",
      "隨機分半讓兩段的組成相同，差異只來自隨機，最適合檢查「規律是不是運氣」。逐年分半讓兩段的年度分布完全一樣，E5 逐年檢查不受影響。",
      "每年兩段件數相同；同種子重跑結果相同，換種子結果不同（01_build_segments.py 一致性檢查）。")
R.DEC("V3", "方案 A（敏感度）：依時間切",
      f"find＝2017–2020（{n(sb.loc[('A', 'find'), 'n'])} 件）；select＝2021–2022（{n(sb.loc[('A', 'select'), 'n'])} 件）。",
      "依時間切比較接近實際使用情境（用過去預測未來），可以看規律會不會隨年代漂移。但 2021 年起僅原告有律師的比例上升（v1 E0），兩段組成不同，所以只當敏感度。",
      "兩方案都報告；結論不一致時，在限制章討論。")
R.T([["方案", "段", "件數", "年度"] + [str(y) for y in range(2017, 2023)]] +
    [[r.plan, {"find": "找規律", "select": "挑規律", "test": "最終測試"}[r.segment], n(r.n), r.years] +
     [n(getattr(r, f"_{i + 6}")) for i in range(6)] for r in seg.itertuples()], [12, 18, 20, 22] + [16.6] * 6, fs=8.2)
R.DEC("V4", "凍結規則",
      "WP2–WP4（E1–E5 重跑、4A v2、穩健性）全部定案後，產出凍結清單與 docs/preregistration.md（規則、分層方式、要算的數字、通過標準、檔案雜湊），"
      "由使用者<b>單獨提交</b>進 git，之後才執行最終測試。測試結果不論好壞都完整報告，不回頭修改凍結內容。",
      "git 提交會記錄時間，證明測試前就決定好了。",
      "程式層面：common.load_cases() 預設只回傳 2017–2022；只有 60_final_test.py 可以讀 2023–2025。")

R.H("三、分層變數的資料證據")
R.P("4A 比較「有律師組」和「對照組」的勝訴率時，要先把案件分層，讓兩組比的是同類案件。v1 用案由×金額×程序分層，理由是研究者判斷。"
    "這一章用四個問題檢查這個選擇：哪些特徵同時影響「有沒有律師」和「結果」？特徵之間是否重複？分層後差距是否穩定？沒放進分層的特徵是否也平衡了？")
R.h("3.1 哪些特徵是干擾因素")
R.IMG("fig1_cramers_v.png", 172)
R.IMG("fig2_confounder_map.png", 140)
st = cv[cv["sample"] != "main"].groupby("feature")[["V_L", "V_W"]].agg(lambda s: s.max() - s.min()).max(axis=1)
R.B(f"干擾因素要同時和 L、W 有關。<b>案由</b>和兩者的關聯都最強（V＝{mv.loc['cause_group', 'V_L']:.2f}／{mv.loc['cause_group', 'V_W']:.2f}），"
    f"程序（{mv.loc['procedure', 'V_L']:.2f}／{mv.loc['procedure', 'V_W']:.2f}）、金額（{mv.loc['amount_bin', 'V_L']:.2f}／{mv.loc['amount_bin', 'V_W']:.2f}）、"
    f"法院類型（{mv.loc['court_type', 'V_L']:.2f}／{mv.loc['court_type', 'V_W']:.2f}）次之。",
    f"專業、法院和兩者的關聯都弱（V ≤ {max(mv.loc[['specialty', 'court'], ['V_L', 'V_W']].max()):.2f}）；年度幾乎無關（≤ {mv.loc['end_year', ['V_L', 'V_W']].max():.2f}），所以不需要用年度分層。",
    f"在方案 A、B 的各段分別計算，V 最多相差 {st.max():.3f}：這個排序不是某一段資料的巧合。")
R.h("3.2 特徵之間的重疊")
R.IMG("fig3_overlap.png", 172)
R.B(f"金額和程序的 V＝{A.loc['amount_bin', 'procedure']:.2f}：10 萬以下有 {oap.loc['10萬以下', 'pct_小額']:.1f}% 是小額程序，10 萬–50 萬有 {oap.loc['10萬–50萬', 'pct_簡易']:.1f}% 是簡易程序，"
    f"50 萬以上約九成是通常程序（金額界線就是程序界線，見 v1 決策 D7）。",
    f"程序和法院類型的 V＝{A.loc['procedure', 'court_type']:.2f}：小額、簡易有 {otp.loc['小額', 'pct_簡易庭']:.1f}%、{otp.loc['簡易', 'pct_簡易庭']:.1f}% 在簡易庭，通常程序有 {otp.loc['通常', 'pct_地方法院']:.1f}% 在地方法院。"
    "所以分層已含程序時，再加法院類型幾乎沒有新資訊，只會切碎層。",
    "金額和程序重疊很高，但不完全相同：無金額案件分散在三種程序，同一程序內也有不同金額級距（例如通常程序包含 50 萬到 1000 萬以上）。")
R.h("3.3 換分層方式，差距穩定嗎")
R.P(f"把 6 個特徵的全部 63 種組合都拿來分層，各算一次 4A 的四組比較（每層兩組各 ≥ {MIN_STRATUM} 件才納入，以有律師組件數加權，同 v1）。")
R.IMG("fig4_subsets.png", 165)
rows = [["組合"] + CO]
for st_, lab in [("", "不分層"), ("cause_group", "只分案由"), ("cause_group×procedure", "案由×程序"), (MAIN, "<b>案由×金額×程序（主）</b>"),
                 ("cause_group×procedure×specialty", "案由×程序×專業"), ("cause_group×amount_bin×procedure×court_type×specialty×court", "6 個全部")]:
    rows.append([lab] + [f"{pp(g(nm, st_))}（{g(nm, st_, 'coverage_pct'):.0f}%）" for nm in CO])
R.T(rows, [44, 32, 32, 32, 32], fs=8.4)
R.P("表中為調整後差距（百分點），括號為有律師組納入比較的比例。")
d1 = g("q01−q00", "") - g("q01−q00", "cause_group"); d2 = g("q01−q00", "cause_group") - g("q01−q00", MAIN)
R.B(f"<b>案由是最關鍵的變數</b>：以 01 vs 00 為例，只分案由就讓差距從 {pp(g('q01−q00', ''))} 變成 {pp(g('q01−q00', 'cause_group'))}（變了 {d1 * 100:.1f} 個百分點）；"
    f"再加金額與程序又變 {d2 * 100:.1f} 個百分點。圖 4 中，含案由的組合（藍點）聚成一群，不含案由的（灰點）散在離 0 較遠處。",
    "案由×金額×程序（星號）落在藍點群中，而且涵蓋率仍高；再加更多特徵，差距變化不大，涵蓋率卻下降（6 個全部只剩約六成）。")
R.IMG("fig5_greedy.png", 172)
gq = gr[gr.step > 0]
R.B("圖 5 讓資料自己挑順序（change-in-estimate）：每一步加入讓差距變最多的特徵，但只考慮涵蓋率 ≥ 90% 的候選。"
    f"四組比較中有 {(gq[gq.step == 1].added == 'cause_group').sum()} 組第一步選案由；第二步多選程序或金額（兩者可互換，見 3.2）。",
    f"之後的變動多半 < 1 個百分點，只有 10 vs 00 加入專業時變動 {abs(gr[(gr.contrast == 'q10−q00') & (gr.added == 'specialty')].change.iloc[0]) * 100:.1f} 個百分點（醫療案件，見 3.4）。",
    f"<b>結論</b>：資料支持「案由＋程序（或金額）」這個核心。案由×金額×程序和資料挑出的終點差距在 "
    f"{max(abs(g(nm, MAIN) - gr[gr.contrast == nm].adj_diff.iloc[-1]) for nm in CO) * 100:.1f} 個百分點以內，繼續作為主分層。")
R.h("3.4 沒放進分層的特徵，平衡了嗎")
R.IMG("fig6_balance.png", 165)
nb = bs[~bs.in_strata.astype(str).eq("True")]
R.B("標準化差異（SMD）衡量兩組在某個特徵上差多少（比例差 ÷ 合併標準差）。|SMD| < 0.1 是傾向分數研究最常引用的平衡門檻"
    "（Normand et al., 2001, <i>J Clin Epidemiol</i> 54: 387–398；Austin, 2009, <i>Stat Med</i> 28: 3083–3107）；學界沒有唯一標準，"
    "也有較寬鬆的 0.25（Rubin, 2001；Stuart, 2010）。分層後的計算只用合格層，對照組依該層有律師組件數重新加權。",
    f"分層前，法院類型的 |SMD| 最高達 {nb[nb.variable == 'court_type'].max_abs_before.max():.2f}；分層後全部 ≤ {nb[nb.variable == 'court_type'].max_abs_after.max():.2f}。"
    f"法院（22 所）分層前最高 {nb[nb.variable == 'court'].max_abs_before.max():.2f}，分層後 ≤ {nb[nb.variable == 'court'].max_abs_after.max():.2f}。",
    f"仍超過 0.1 的只剩專業的少數類別（{int(nb.n_over_01_after.sum())} 個），主要是<b>醫療</b>：被告有律師的案件中醫療較多（10 vs 00 分層後 SMD 仍有 "
    f"{bal[(bal.contrast == 'q10−q00') & (bal.level == '醫療')].smd_after.iloc[0]:.2f}）。這和 v1 4B 的發現一致（醫療案件的被告多是醫院）。",
    f"換用 0.25 的門檻，分層後沒有任何特徵超過（最大 {nb.max_abs_after.max():.2f}）：兩種門檻的結論相同，只有醫療等專業類別略不平衡。")
R.DEC("V5", "4A 主分層維持案由×金額×程序",
      "主分層不變。WP3 的三角驗證另加「案由×程序×專業」（資料挑出的組合）與三種資料驅動分層（結果分布分群、propensity score、決策樹）。",
      "① 案由、程序、金額是和 L、W 關聯最強的特徵；② 案由是差距變化的主因，程序與金額可互換；③ 三者分層後，法院類型、法院都已平衡；"
      "④ 和資料挑出的組合相差很小，維持 v1 設定可以和 v1 結果直接比較。",
      "見 3.1–3.4 與 experiments/strata/*.csv。",
      "案由×程序×專業；再加法院（v1 已做）。")
R.DEC("V6", "分層變數的限制（寫進限制章）",
      "① <b>金額可能受律師影響</b>：請求金額由原告（或其律師）決定，律師可能改變請求金額，所以金額部分屬於「請律師之後」的變數；程序由金額決定，也受影響。"
      "② <b>層內選擇看不到</b>：同一層內，案件難易仍可能影響是否請律師（例如證據較弱的一方較可能請律師），分層無法排除。"
      "③ 醫療等專業案件分層後仍不平衡。",
      "分層只能處理看得到的差異。①② 是觀察資料的根本限制，只能用三角驗證與判決試讀（WP6）部分檢查。",
      "案由×程序×專業 結果和主分層並列；只分案由（不含金額）作為「排除律師影響金額」的對照。")

R.H("四、事先設定的門檻網格、通過標準與判準")
R.DEC("V7", "門檻敏感度網格（WP4）",
      "條件件數 n(z)：100／200／<b>300</b>／500／1,000；明顯集中 Lift：1.25／<b>1.5</b>／2.0；相對父條件增量：1／<b>2</b>／3 個百分點；"
      f"每層最少件數：<b>{MIN_STRATUM}</b>／50／100；難度門檻（一面倒／較不明朗）：75/25／<b>80/20</b>／85/15；另做「拿掉法院特徵」。粗體為主設定（同 v1）。",
      "網格在看結果之前寫定，避免挑門檻。範圍涵蓋 v1 各實驗討論過的候選值。",
      "「結論不變」事先定義為：4A 四組比較的調整後差距方向不變；前 50 名規則的 Jaccard ≥ 0.7；正式規則有 ≥ 90% 仍入選。")
R.DEC("V8", "最終測試的通過標準（定案，2026-12-16 由使用者確認）",
      "<b>R1</b>：方案 B 凍結規則中，2023–2025 件數 ≥ 300 者，相對父條件與 2017–2022 同方向 ≥ 80%（件數不足者不計入分母，另報告條數）。"
      "<b>A1、A2</b>（被告端 10 vs 00、11 vs 01）：主分層、全勝，與 2017–2022 同方向且 ≥ +10 個百分點。"
      "<b>A3、A4</b>（原告端 01 vs 00、11 vs 10）：主分層、全勝，|調整後差距| ≤ 5 個百分點。"
      "其餘（方案 A、仍明顯的比例、其他分層、至少部分勝訴、完整結局、難案、v1 規則）只描述；v1 規則標明非獨立。",
      "通過標準要在看到 test 段之前寫定，才算真正的測試。隨機猜方向的期望是 50%，80% 與 E1 的判準一致；"
      "原告端差距接近 0，方向容易因雜訊翻轉，所以判斷「仍然很小」而不是方向；被告端差距大，同時要求方向與量級。",
      "docs/preregistration.md（含凍結檔案與測試程式的 SHA-256）。")
R.DEC("V9", "判決試讀（WP6）",
      "抓取判決書全文前先徵求使用者同意，先試 1 件。編碼只記當事人類型（自然人、公司、醫院等），不記姓名。",
      "判決書能看到資料欄位看不到的「為什麼」，例如勝敗互見的實際意義、一造辯論是否常見；但涉及個人資料，需要事前同意與去識別化。",
      "v1 4B 的 80 件清單。")
R.DEC("V10", "E1 重驗門檻的判準（WP2）",
      "在找規律段內再切兩半（方案 B 隨機、方案 A 為 2017–2018／2019–2020）。<b>mmin</b>＝最小的 n(z) 級距下界，從這個級距起（含更大的級距），"
      "01 與 10 都有 ≥ 80% 的前半明顯條件在後半仍同向且明顯，且方向相反 < 7%。<b>kmax</b>＝最大的條件長度 k，至少一種代理有 ≥ 5% 的明顯、非冗餘條件"
      "相對每個父條件都多 ≥ 2 個百分點。",
      "v1 E1 以文字說明選擇 300 與 3 的理由（「前後半期一致率 81–95%、反轉低於 7%」「第 4 項以後幾乎沒有實質增量」）；v2 把這些理由寫成判準，"
      "在看方案 A、B 的結果之前（WP2 開始時）寫定，用程式套用。",
      "同一判準用在 v1 的資料上選出 300 與 3（11_E0_E1.py 一致性檢查），表示判準忠實反映 v1 的決定。")

# ---------- 五、WP2–WP3 定出的設定（讀 50、80、81 的輸出） ----------
EB, EA, S4A = ROOT / "experiments/plan_B/E5_rule_eval.csv", ROOT / "experiments/plan_A/E5_rule_eval.csv", ROOT / "stage4A"
if EB.exists() and EA.exists() and (S4A / "triangulation.csv").exists():
    eb, ea = read_csv(EB), read_csv(EA)
    ks = read_csv(S4A / "cluster_k_selection.csv"); ts = read_csv(S4A / "tree_depth_selection.csv"); tri = read_csv(S4A / "triangulation.csv")
    K = int(ks[ks.chosen].K.iloc[0]); D = int(ts[ts.chosen].depth.iloc[0])
    t = tri.set_index(["contrast", "definition", "strategy"]).adj_diff
    R.H("五、WP2–WP3 定出的設定")
    R.P("以下設定在 WP2（E1–E5 重跑）與 WP3（4A v2）中依事先寫定的判準產生，詳細結果見 experiments/E1_E5_v2_report.pdf 與 stage4A/stage4A_v2_report.pdf。"
        "WP5 凍結時以本章為準。")
    R.DEC("V11", "主要規則集合",
          f"<b>主要</b>：方案 B 的逐年穩健規則 {int(eb.robust.sum())} 條（{eb[eb.robust].condition.nunique()} 個條件；精選 {len(eb)} 條中「每年同方向」或「僅一年例外」者）。"
          f"<b>敏感度</b>：方案 A 的逐年穩健規則 {int(ea.robust.sum())} 條。兩者在 WP5 凍結，2023–2025 只測一次。",
          "隨機分半的兩段只差在隨機，最適合檢查規則是不是運氣；逐年穩健排除只在少數年份成立的規則。方案 A 依時間切，用來看規律是否隨年代漂移。",
          "E1–E5 v2 報告第六、七章；同一套程式用 v1 的輸入可完全重現 v1 的 229 條精選規則。")
    R.DEC("V12", "資料驅動分層的判準（WP3）",
          f"<b>結果分布分群</b>：K＝2–12 中，方案 B 兩半各分一次，取 ARI ≥ 0.8 的最大 K（結果 K＝{K}）。"
          f"<b>預後決策樹</b>：只用方案 B 找規律段的 00 案件配適（葉節點 ≥ 300 件），樹深取挑規律段 log-loss 最低者（結果深度 {D}）。"
          "<b>Propensity score</b>：每組比較各配適一次 logistic（案件條件＋年度），切五分位。",
          "判準在第一次執行前寫在程式中，避免依 4A 結果挑設定。"
          "<b>變更紀錄</b>：樹深的搜尋範圍原為 2–14，第一次執行時最低點落在邊界 14，表示真正的最低點可能更深，因此改為 2–30；"
          f"判準（log-loss 最低）不變。預後樹的 01 vs 00 全勝差距因此由 −4.8 變為 {t[('q01−q00', '全勝', 'S5')] * 100:+.1f} 個百分點。",
          f"結果分群只能穩定分成 {K} 群，01 vs 00 全勝差距 {t[('q01−q00', '全勝', 'S3')] * 100:+.1f}，明顯偏離其他方法（−3.5～−4.0）；"
          "列為「太粗、控制不了案由」的對照，不作為主要證據。")
    R.DEC("V13", "4A 的結局範圍與凍結內容",
          "<b>主分層</b>：維持案由×金額×程序（V5）。<b>結局範圍</b>：主報告同時呈現實體判決（Mj，兩種勝負定義）與全部結局（M，六類）。"
          "<b>凍結（WP5）</b>：四組比較在主分層下的調整後差距（方向與大小），並以案由×程序×專業、propensity score、預後樹三種分層作為對照；"
          "難案假設以方案 B 找規律段的 00 案件定義難度（80/20）。",
          "原告端的結論依結局範圍而不同：只看實體判決時，原告有律師的全勝率略低；把裁定駁回等全部結局算進來，原告有律師的勝訴比例反而較高，"
          "因為對照組有約兩成案件在判決前被駁回。兩者都要呈現，才不會只講一半的故事。",
          "4A v2 報告第三、四章；MH-OR 與標準化 RR 和 Phase 5 完全一致。")
    R.H("六、下一步")
    R.P("WP4（門檻敏感度、置換檢定）已完成，見 robustness/robustness_report.pdf。WP5：V8、V11、V13 的內容已凍結於 docs/preregistration.md，"
        "由使用者單獨提交後，才在 2023–2025 進行最終測試。")
else:
    R.H("五、下一步")
    R.P("WP2：依方案 A、B 重跑 E1–E5（先確認套用 v1 切法時能重現 185 條件／208 規則）。WP3：4A v2 三角驗證與多類別結果。兩者都只用 2017–2022。")
R.build()
print("輸出：", ROOT / "docs/decisions_v2.pdf")
