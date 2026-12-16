"""測試後探索分析報告 PDF（事後加做）。數字全部讀自 ../post_test（62 產生）與 ../final_test（60 產生）。

輸入：../post_test/ci_verdict.csv、yearly_4A.csv、evalue.csv；../final_test/test_4A.csv
輸出：../post_test/post_test_report.pdf、../post_test/figures/fig*.png
執行：python3 63_post_test_report.py
"""
import numpy as np, pandas as pd
from common import ROOT, MAIN, EXT, Report, setup_plot, read_csv, C1, C2, C3, C4, GREY

O = ROOT / "post_test"; F = O / "figures"; F.mkdir(exist_ok=True)
plt = setup_plot()
ci = read_csv(O / "ci_verdict.csv"); yl = read_csv(O / "yearly_4A.csv"); ev = read_csv(O / "evalue.csv")
t4 = read_csv(ROOT / "final_test/test_4A.csv")
pp = lambda v: "0.0" if abs(v) < .0005 else f"{v * 100:+.1f}"
NAME = {"A1": "A1 僅被告有 vs 雙方皆無（被告全勝）", "A2": "A2 雙方皆有 vs 僅原告有（被告全勝）",
        "A3": "A3 僅原告有 vs 雙方皆無（原告全勝）", "A4": "A4 雙方皆有 vs 僅被告有（原告全勝）"}
COL = {"A1": C2, "A2": C4, "A3": C1, "A4": C3}
YR = sorted(yl.year.unique())
w = yl[yl.definition == "全勝"].set_index(["code", "year"])
a3 = w.loc["A3"]; a3p = yl[(yl.code == "A3") & (yl.definition == "至少部分勝訴")].set_index("year")

# 圖1 逐年四組比較（主分層、全勝）
fig, ax = plt.subplots(figsize=(7.4, 4.3))
for k in ["A1", "A2", "A4", "A3"]:
    d = w.loc[k]
    ax.errorbar(d.index, d.adj_diff * 100, yerr=1.96 * d.se * 100, fmt="-o", ms=4, lw=1.4, capsize=2, color=COL[k], label=NAME[k])
ax.axvspan(2022.5, 2025.5, color="#fff4e6", zorder=0); ax.text(2024, 36, "最終測試段", ha="center", fontsize=8.5, color="#b0600a")
ax.axhspan(-5, 5, color="#e7f5ff", zorder=0); ax.axhline(10, color=C4, ls="--", lw=1); ax.axhline(0, color="#777777", lw=.8)
ax.set_xticks(YR); ax.set_xlim(2016.5, 2025.5); ax.set_ylim(-16, 39); ax.set_ylabel("調整後差距（百分點）")
ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.09), ncol=2); ax.grid(axis="x", visible=False)
ax.set_title("圖 1　逐年四組比較（主分層、全勝；誤差線＝95% 信賴區間；藍帶＝±5，虛線＝+10）", loc="left", fontsize=9.5)
fig.tight_layout(); fig.savefig(F / "fig1_yearly_4A.png", dpi=200); plt.close()

# 圖2 A3 拆成兩組
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1))
ax = axes[0]
ax.plot(YR, a3.rate_a_adj * 100, "-o", ms=4, color=C1, label="僅原告有律師（01）")
ax.plot(YR, a3.rate_c_adj * 100, "-s", ms=4, color=GREY, label="雙方皆無（00），同組成")
ax.axvspan(2022.5, 2025.5, color="#fff4e6", zorder=0); ax.set_xticks(YR); ax.set_xticklabels([str(y)[2:] for y in YR]); ax.set_ylim(44, 66)
ax.set_ylabel("原告全勝 %"); ax.legend(fontsize=7.5, frameon=False, loc="upper left"); ax.grid(axis="x", visible=False)
ax.set_title("左：兩組各自的原告全勝率", fontsize=9, loc="left")
ax = axes[1]
ax.plot(YR, a3.adj_diff * 100, "-o", ms=4, color=C1, label="全勝")
ax.plot(YR, a3p.adj_diff * 100, "--D", ms=4, color=C3, label="至少部分勝訴")
ax.axvspan(2022.5, 2025.5, color="#fff4e6", zorder=0); ax.axhspan(-5, 5, color="#e7f5ff", zorder=0); ax.axhline(0, color="#777777", lw=.8)
ax.set_xticks(YR); ax.set_xticklabels([str(y)[2:] for y in YR]); ax.set_ylabel("A3 調整後差距（百分點）"); ax.legend(fontsize=7.5, frameon=False, loc="lower left")
ax.grid(axis="x", visible=False); ax.set_title("右：兩種勝負定義的 A3", fontsize=9, loc="left")
fig.suptitle("圖 2　A3 的變化來自對照組：01 的全勝率持平，同組成的 00 上升", x=.01, ha="left", fontsize=10)
fig.tight_layout(); fig.savefig(F / "fig2_A3_decomposition.png", dpi=200); plt.close()

# ---------- PDF ----------
R = Report("測試後探索分析（事後加做）", f"民事第一審律師代理研究 v2　｜　2026-12-16　｜　資料：cases_M 2017–2025（最終測試後讀取）", O / "post_test_report.pdf",
           fig_dir=F, footer="測試後探索分析")
c3 = ci.set_index("code")
pre_y, post_y = a3.loc[2017:2022].adj_diff, a3.loc[2023:2025].adj_diff
R.box("<b>本報告是最終測試之後的檢討，不改變任何判定</b>：凍結的規則、分層方式、通過標準與 60_final_test.py 都沒有修改；"
      "A3 仍為「未通過」。三項分析都是事後加做，照實標示。<br/>"
      f"<b>結論</b>：① 改用 95% 信賴區間判斷，A1–A4 的結論和登記的點估計判法<b>完全相同</b>；A3 的區間是 {pp(c3.loc['A3', 'ci_lo'])} ～ {pp(c3.loc['A3', 'ci_hi'])}，"
      f"界線要放寬到 ±{c3.loc['A3', 'critical_threshold'] * 100:.1f} 才會通過。"
      f"② 逐年看，A3 在 2017–2022 介於 {pp(pre_y.max())} 到 {pp(pre_y.min())}，2023–2025 逐年擴大為 {'、'.join(pp(v) for v in post_y)}：是<b>逐年漸進</b>的變化，不是某一年突然跳動。"
      f"變化來自對照組：01 的原告全勝率持平（約 {a3.rate_a_adj.loc[2023:2025].mean() * 100:.0f}%），同組成的 00 從約 {a3.rate_c_adj.loc[2017:2022].mean() * 100:.0f}% 升到 {a3.rate_c_adj.loc[2025] * 100:.0f}%；"
      f"「至少部分勝訴」的 A3 每年都在 ±2 以內。"
      f"③ E-value：被告端（A1、A2）需要 RR 約 3.4–4.8 的未控制因素才能把關聯完全解釋掉；原告端（A3、A4）只要約 1.3–1.6。")

R.H("一、為什麼這樣做不算動到期末考")
R.P("最終測試已經執行，結果也已提交。現在讀 2023–2025 的資料是<b>檢討考卷</b>：看錯在哪裡，但不改分數、不重考。守住三條規則：")
R.B("凍結的內容不改：規則清單、通過標準、測試程式、判定結果都維持原樣。",
    "新分析另寫程式（62、63），報告標示「測試後探索分析」。",
    "不拿新發現回頭修改規則或分層後宣稱已驗證；若要修改，修改後的版本要等新資料（例如 2026 年）才能再測。")

R.H("二、信賴區間判法")
R.P("登記的通過標準只看點估計。比較嚴謹的做法是用整個 95% 信賴區間判斷：A1、A2 要求區間<b>下界</b> ≥ +10；A3、A4 要求<b>整個區間</b>在 ±5 以內。"
    "後者在統計上相當於等價檢定（TOST），而 TOST 通常用 90% 區間，所以這裡用 95% 是較嚴格的版本。")
R.T([["項目", "點估計", "95% 信賴區間", "登記判法（點估計）", "信賴區間判法", "臨界界線"]] +
    [[NAME[r.code], pp(r.adj_diff), f"{pp(r.ci_lo)} ～ {pp(r.ci_hi)}", "通過" if r.pass_point else "未通過", "通過" if r.pass_ci else "未通過",
      (f"下界 {pp(r.critical_threshold)}" if r.code in ("A1", "A2") else f"±{r.critical_threshold * 100:.1f}")] for r in ci.itertuples()],
    [52, 16, 30, 24, 22, 28], fs=8.2)
R.P("「臨界界線」：A1、A2 是信賴區間判法下還能通過的最高門檻；A3、A4 是能通過的最窄界線。四項的區間都只有 1–2 個百分點寬，而且都離界線很遠，"
    "所以兩種判法的結論相同。A3 要把界線放寬到約 ±10 才會通過，已經和被告端要求的 +10 一樣大，等於什麼差距都算「很小」。")
R.h("限制")
R.B("信賴區間只反映隨機誤差（件數多寡）。分層沒控制到的差異、年代變化都不在區間裡；本研究件數多，隨機誤差其實很小，真正大的不確定性來自這些地方。",
    "界線（±5、+10）仍是事先判斷，信賴區間不會讓它變得有依據。")

R.H("三、換分層方式：A3 的變化不是選錯分層造成的")
R.P("最終測試同時算了五種分層（S1–S5，見最終測試報告）。A3（原告全勝）兩期比較：")
s = t4[(t4.contrast == "q01−q00") & (t4.definition == "全勝")].set_index("strategy")
SN = {"S0": "S0 不分層（參考）", "S1": "S1 案由×金額×程序（主要）", "S2": "S2 案由×程序×專業", "S3": "S3 結果分群", "S4": "S4 傾向分數五分位", "S5": "S5 預後決策樹"}
R.T([["分層", "2017–2022", "2023–2025", "95% 信賴區間", "變化"]] +
    [[SN[k], pp(s.loc[k, "frozen_adj_diff"]), pp(s.loc[k, "adj_diff"]), f"{pp(s.loc[k, 'ci_lo'])} ～ {pp(s.loc[k, 'ci_hi'])}",
      pp(s.loc[k, "adj_diff"] - s.loc[k, "frozen_adj_diff"])] for k in SN], [54, 24, 24, 36, 22], fs=8.4)
d15 = (s.loc[["S1", "S2", "S3", "S4", "S5"], "adj_diff"] - s.loc[["S1", "S2", "S3", "S4", "S5"], "frozen_adj_diff"]) * 100
R.P(f"五種有分層的方式都變得更負，變化介於 {d15.min():+.1f} 到 {d15.max():+.1f} 個百分點。所以 A3 的變化在不同分層下都看得到。")

R.H("四、逐年 4A")
R.P("把 2017–2025 每一年分別計算（主分層 S1，兩組各 ≥ 30 件的層，以有律師組件數加權）。2017–2022 的六年合併後，和凍結的主分層數字完全相同（一致性檢查）。")
R.IMG("fig1_yearly_4A.png", 168)
R.T([["年"] + [str(y) for y in YR]] +
    [[k] + [pp(w.loc[(k, y), "adj_diff"]) for y in YR] for k in ["A1", "A2", "A3", "A4"]] +
    [["A3 至少部分"] + [pp(a3p.loc[y, "adj_diff"]) for y in YR]], [24] + [16.4] * 9, fs=8.0)
R.P(f"A3 在 2017–2022 於 {pp(pre_y.max())} 到 {pp(pre_y.min())} 之間起伏，2023 起逐年擴大（{'、'.join(pp(v) for v in post_y)}），每年的信賴區間寬度約 ±1.3。"
    f"A1 在 2024、2025 也變大（{pp(w.loc[('A1', 2024), 'adj_diff'])}、{pp(w.loc[('A1', 2025), 'adj_diff'])}）；A2 每年都在 +19 到 +21；A4 每年都在 ±5 以內。")
R.h("A3 的變化來自哪一組")
R.IMG("fig2_A3_decomposition.png", 168)
R.T([["年"] + [str(y) for y in YR],
     ["01 原告全勝 %"] + [f"{a3.loc[y, 'rate_a_adj'] * 100:.1f}" for y in YR],
     ["00（同組成）%"] + [f"{a3.loc[y, 'rate_c_adj'] * 100:.1f}" for y in YR],
     ["A3"] + [pp(a3.loc[y, "adj_diff"]) for y in YR]], [26] + [16.2] * 9, fs=8.0)
R.P("「同組成」是指 00 的比例依 01 的案由×金額×程序組成加權，兩列相減就是 A3。01 的原告全勝率九年都在約 48%–50% 之間；"
    "差距擴大，是因為和 01 同類型的 00 案件（雙方皆無律師）原告全勝率在 2023–2025 上升。"
    "同一期間 A1 變大，也是因為 00 的被告全勝率下降，兩者是同一件事的兩面：近年雙方都沒有律師的案件，原告更常全勝。"
    "「至少部分勝訴」的 A3 每年都在 ±2 以內，表示有律師的原告並沒有比較常輸，而是比較常「贏一部分」（判決試讀也看到這個現象）。")
R.P("<b>初步解讀（待組員確認）</b>：雙方皆無律師的案件原告全勝率上升，可能和案件組成在層內的變化（例如一造辯論比例）、"
    "或 2023 年前後的制度與實務變化有關；目前資料無法區分，列為後續待查。")

R.H("五、E-value：未控制的因素要多強，才能把關聯解釋掉")
R.P("E-value（VanderWeele & Ding, 2017）回答：如果有一個沒控制到的因素（例如「案件本身比較好打」），它和「有沒有律師」、和「勝訴」的關聯"
    "都要達到多少倍（風險比），才能把觀察到的關聯完全解釋掉。公式：E＝RR＋√(RR×(RR−1))；RR < 1 時先取倒數。"
    "RR 用主分層的標準化風險比（同 4A v2 的算法；2017–2022 的數字與 stage4A/mh_rr.csv 相同）。")
e = ev[ev.definition == "全勝"].set_index(["code", "period"])
R.T([["項目", "期間", "標準化 RR", "95% 信賴區間", "E-value", "E-value（區間）", "已控制因素造成的差別"]] +
    [[NAME[k], p, f"{e.loc[(k, p), 'std_RR']:.2f}", f"{e.loc[(k, p), 'RR_lo']:.2f} ～ {e.loc[(k, p), 'RR_hi']:.2f}", f"{e.loc[(k, p), 'E_value']:.2f}",
      f"{e.loc[(k, p), 'E_value_CI']:.2f}", f"{e.loc[(k, p), 'measured_shift']:.2f} 倍"] for k in ["A1", "A2", "A3", "A4"] for p in [MAIN, EXT]],
    [50, 20, 18, 26, 16, 20, 24], fs=7.9)
a1 = e.loc[("A1", MAIN)]
R.P(f"例子：A1（2017–2022）被告有律師時被告全勝 {a1.rate_a * 100:.1f}%，同組成的對照組 {a1.rate_c_std * 100:.1f}%，RR＝{a1.std_RR:.2f}，E-value＝{a1.E_value:.1f}。"
    f"意思是：一個未控制的因素必須在請律師的被告中多 {a1.E_value:.1f} 倍、而且讓勝訴率高 {a1.E_value:.1f} 倍（在已控制案由、金額、程序之後），才能把這個關聯完全解釋掉；比它弱的因素做不到。"
    "「E-value（區間）」是用信賴區間中最接近 1 的一端計算，代表連「關聯不是 0」都推翻所需的強度；區間包含 1 時為 1。")
R.P("<b>參考尺度</b>：最後一欄是「不分層 RR ÷ 分層後 RR」（取大除以小），代表已控制的案由×金額×程序把 RR 改變了多少倍。"
    f"A1 的已控制因素造成約 {a1.measured_shift:.1f} 倍的差別，比它的 E-value 小一些；也就是說，未控制的因素要比案由×金額×程序全部加起來還強，才能解釋掉 A1。"
    "原告端的 E-value 只有 1.3–1.6，和已控制因素造成的差別相近，表示原告端的小差距很容易被一個沒控制到的因素改變或推翻。")
R.h("限制")
R.B("E-value 只回答「要多強」，不回答「這樣的因素存不存在」；某個強度算不算合理，需要法律專業判斷。",
    "E-value 是因果推論的工具；本研究只主張關聯，這裡用來說明「如果有人想做因果解讀，結果有多容易被推翻」。",
    "公式假設未控制的因素和已分層的變數無關，而且只看一個因素；多個因素同時存在時，各自所需的強度可以較低。",
    "「已控制因素造成的差別」只是粗略的參考尺度，不是正式的比較基準。")

R.H("六、小結")
R.T([["項目", "結果", "對結論的影響"]] +
    [["信賴區間判法", "四項結論與點估計判法相同", "判定不受判法影響"],
     ["換分層方式", "A3 在五種分層下都變得更負", "A3 的變化不是分層方式造成的"],
     ["逐年 4A", "A3 自 2023 起逐年擴大，來自 00 原告全勝率上升；至少部分勝訴不變", "A3 未通過反映年代變化，原因待查"],
     ["E-value", "被告端約 3.4–4.8，原告端約 1.3–1.6", "被告端關聯穩固；原告端的小差距容易被推翻"]], [30, 76, 66], fs=8.6)
R.build()
print("輸出：", O / "post_test_report.pdf")
