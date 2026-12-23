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
e_all = ev[ev.definition == "全勝"].set_index(["code", "period"])
a1, a1t, a2 = e_all.loc[("A1", MAIN)], e_all.loc[("A1", EXT)], e_all.loc[("A2", MAIN)]
c_lo, c_hi = pp(c3.loc['A3', 'ci_lo']), pp(c3.loc['A3', 'ci_hi'])
r01 = a3.rate_a_adj; r00 = a3.rate_c_adj
R.box("<b>先說清楚</b>：這份報告是最終測試<b>之後</b>的檢討，三項分析都是事後加做。凍結的規則、通過標準和測試程式一個字都沒改，A3 仍然是「未通過」。<br/><br/>"
      "<b>三個問題，三個答案</b><br/>"
      f"① <b>A3 沒通過，會不會只是運氣？</b>不是。A3 的 95% 信賴區間是 {c_lo} ～ {c_hi}，就算取最樂觀的 {c_hi}，也超出 −5 的界線。其他三項換成信賴區間判斷，結果也都一樣。<br/>"
      f"② <b>A3 為什麼變大？是有律師的原告變差了嗎？</b>不是。有律師的原告全勝率九年都在 50% 左右；變的是對照組，雙方都沒律師的同類型案件，原告全勝率從約 {r00.loc[2017:2022].mean() * 100:.0f}% 升到 {r00.loc[2025] * 100:.1f}%。<br/>"
      f"③ <b>被告端的關聯，會不會是沒控制到的因素造成的？</b>有可能，但那個因素要相當強：E-value 約 3.4–4.8，也就是它和「請律師」、和「勝訴」的關聯都要達到 3.4–4.8 倍。原告端只要約 1.3–1.6 倍，容易被推翻。")

R.H("一、現在看 2023–2025，算不算偷看期末考？")
R.P("不算。期末考已經考完、成績也登記了（最終測試的結果已提交進 git）。現在做的是<b>檢討考卷</b>：看錯在哪裡，但不改分數、也不重考。我們守住三條規則：")
R.B("<b>不改分數</b>：規則清單、通過標準、測試程式、判定結果都維持原樣。",
    "<b>標示清楚</b>：新分析另寫程式（62、63），報告標示「測試後探索分析」。",
    "<b>不偷偷重考</b>：如果因為這裡的發現想修改規則或分層，修改後的版本要等新資料（例如 2026 年）才能再測，不能宣稱已經驗證過。")

R.H("二、A3 沒通過，會不會只是運氣？")
R.P("原本的通過標準只看一個數字（點估計），例如 A3 是 −9.0。有人可能會問：「會不會只是這三年的案件剛好比較特別，真正的差距其實在 −5 以內？」"
    "要回答這個問題，就替每個數字加上 <b>95% 信賴區間</b>，也就是「如果案件換一批，這個數字大概會落在哪個範圍」。")
R.T([["項目", "點估計", "95% 信賴區間", "原本判法（點估計）", "信賴區間判法", "臨界界線"]] +
    [[NAME[r.code], pp(r.adj_diff), f"{pp(r.ci_lo)} ～ {pp(r.ci_hi)}", "通過" if r.pass_point else "未通過", "通過" if r.pass_ci else "未通過",
      (f"下界 {pp(r.critical_threshold)}" if r.code in ("A1", "A2") else f"±{r.critical_threshold * 100:.1f}")] for r in ci.itertuples()],
    [52, 16, 30, 24, 22, 28], fs=8.2)
R.B(f"<b>A1、A2</b>：整個範圍都在 +20 以上，離 +10 的界線很遠。被告有律師時被告較常全勝，這個差距非常穩定。",
    f"<b>A3</b>：就算取最樂觀的一端（{c_hi}），也超出 −5。界線要放寬到 ±{c3.loc['A3', 'critical_threshold'] * 100:.1f} 才會通過，但那已經和被告端要求的 +10 差不多大，等於什麼差距都算「很小」。",
    "<b>A4</b>：整個範圍都在 ±5 以內，穩穩通過。")
R.P("<b>這代表什麼？</b>四項的範圍都只有 1–2 個百分點寬，而且都離界線很遠，所以換成信賴區間判斷，結論完全不變。A3 沒通過是真的發生了變化，不是運氣不好。")
R.P("<b>要注意</b>：信賴區間只管「件數夠不夠多」造成的誤差。分層沒控制到的差異、年代變化都不在這個範圍裡；界線（±5、+10）也仍然是事先判斷的數字。"
    "在統計上，「整個區間落在 ±5 內」相當於等價檢定（TOST）；TOST 通常用 90% 區間，這裡用 95% 比較嚴格。")

R.H("三、會不會是分層方式選錯了？")
R.P("A3 的數字是用「案由×金額×程序」分層算出來的。如果換一種分層方式，A3 還會變大嗎？最終測試其實同時算了五種分層：")
s = t4[(t4.contrast == "q01−q00") & (t4.definition == "全勝")].set_index("strategy")
SN = {"S0": "S0 不分層（參考）", "S1": "S1 案由×金額×程序（主要）", "S2": "S2 案由×程序×專業", "S3": "S3 結果分群", "S4": "S4 傾向分數五分位", "S5": "S5 預後決策樹"}
R.T([["分層", "2017–2022", "2023–2025", "95% 信賴區間", "變化"]] +
    [[SN[k], pp(s.loc[k, "frozen_adj_diff"]), pp(s.loc[k, "adj_diff"]), f"{pp(s.loc[k, 'ci_lo'])} ～ {pp(s.loc[k, 'ci_hi'])}",
      pp(s.loc[k, "adj_diff"] - s.loc[k, "frozen_adj_diff"])] for k in SN], [54, 24, 24, 36, 22], fs=8.4)
d15 = (s.loc[["S1", "S2", "S3", "S4", "S5"], "adj_diff"] - s.loc[["S1", "S2", "S3", "S4", "S5"], "frozen_adj_diff"]) * 100
R.P(f"<b>這代表什麼？</b>五種分層方式都往更負的方向移動，移動幅度在 {d15.max():+.1f} 到 {d15.min():+.1f} 個百分點之間。不管怎麼分層都看得到這個變化，所以問題不在分層方式。")

R.H("四、A3 是怎麼一年一年變大的？")
R.P("把 2017–2025 每一年分開算（主分層，算法和最終測試相同；2017–2022 六年合併後，和凍結的數字完全一樣）。")
R.IMG("fig1_yearly_4A.png", 168)
R.T([["年"] + [str(y) for y in YR]] +
    [[k] + [pp(w.loc[(k, y), "adj_diff"]) for y in YR] for k in ["A1", "A2", "A3", "A4"]] +
    [["A3 至少部分"] + [pp(a3p.loc[y, "adj_diff"]) for y in YR]], [24] + [16.4] * 9, fs=8.0)
R.P(f"A3 在 2017–2022 一直在 {pp(pre_y.max())} 到 {pp(pre_y.min())} 之間上下起伏，2023 年起一年比一年大：{'、'.join(pp(v) for v in post_y)}。"
    "<b>這是慢慢變大，不是某一年突然跳下去。</b>其他三項大致穩定：A2 每年都在 +19 到 +21，A4 每年都在 ±5 以內，A1 在 2024、2025 略為變大。")

R.h("找出「兇手」：是哪一組變了？")
R.P("看到 A3 變大，直覺可能會想：「是不是有律師的原告變差了？」A3 是兩組全勝率相減，所以把兩組分開來看：")
R.IMG("fig2_A3_decomposition.png", 168)
R.T([["年"] + [str(y) for y in YR],
     ["僅原告有律師 %"] + [f"{r01.loc[y] * 100:.1f}" for y in YR],
     ["雙方皆無（同類型）%"] + [f"{r00.loc[y] * 100:.1f}" for y in YR],
     ["A3（相減）"] + [pp(a3.loc[y, "adj_diff"]) for y in YR]], [30] + [15.8] * 9, fs=8.0)
R.B(f"<b>有律師的原告：幾乎沒變</b>。九年都在 50% 左右（{r01.loc[2017] * 100:.1f}% → {r01.loc[2018] * 100:.1f}% → … → {r01.loc[2025] * 100:.1f}%）。",
    f"<b>雙方都沒律師的同類型案件：一路往上</b>。原告全勝率在 2017–2022 約 {r00.loc[2017:2022].min() * 100:.0f}%–{r00.loc[2017:2022].max() * 100:.0f}%，2023 年起升到 "
    f"{'、'.join(f'{r00.loc[y] * 100:.1f}%' for y in [2023, 2024, 2025])}。",
    f"<b>兩者相減，差距自然被拉大</b>：以 2025 年為例，{r01.loc[2025] * 100:.1f}% − {r00.loc[2025] * 100:.1f}% ＝ {pp(a3.loc[2025, 'adj_diff'])}。")
R.P("<b>這代表什麼？</b>A3 變大，是因為對照組的原告越來越常全勝，不是有律師的原告變差。"
    "（「同類型」是指把雙方皆無律師的案件，依有律師組的案由×金額×程序組成重新加權，讓兩組比較的是同一類案件。）"
    "同一期間 A1 變大也是同一件事的另一面：雙方都沒律師時，被告全勝的比例下降了。")
R.h("換一個勝負標準：「至少部分勝訴」")
R.P("事前登記時就列了另一種勝負定義：「至少部分勝訴」，也就是贏一部分也算贏。用這個定義，A3 每年都在 ±2 以內（上表最後一列）。")
R.P("<b>這代表什麼？</b>有律師的原告並沒有比較常輸，而是比較常「贏一部分」，而不是「全部都贏」。判決試讀也看到同樣的現象：僅原告有律師的勝敗互見案件，很多實質上是全勝或大部分勝訴。")
R.P("<b>初步解讀（待組員確認）</b>：為什麼雙方都沒律師的原告越來越常全勝？可能和同一類案件內部的組成改變有關（例如一造辯論的比例），"
    "也可能和 2023 年前後的制度或實務變化有關。目前的資料分不出是哪一個，列為後續待查。")

R.H("五、被告端的關聯，會不會是沒控制到的因素造成的？")
R.P("這是觀察資料最常被問的問題：「請律師的被告，會不會本來手上的證據就比較強？如果是這樣，贏的原因是證據，不是律師。」"
    "我們沒辦法把所有因素都控制住，但可以算出：<b>這種沒控制到的因素要多強，才能把關聯完全解釋掉。</b>這個數字叫 E-value（VanderWeele & Ding, 2017）。")
R.h("怎麼算")
R.B("先算風險比 RR：有律師組的勝訴率 ÷ 同類型對照組的勝訴率（同 4A v2 的算法）。",
    "代入公式：E-value ＝ RR ＋ √(RR × (RR − 1))。RR 小於 1 時先取倒數。",
    "E-value 的意思：沒控制到的因素，必須和「有沒有律師」、和「勝訴」的關聯<b>都</b>達到這個倍數，才能把關聯完全解釋掉。")
R.h("例子：A1（2017–2022）")
R.P(f"被告有律師時，被告全勝 <b>{a1.rate_a * 100:.1f}%</b>；同類型、雙方都沒律師時，被告全勝 <b>{a1.rate_c_std * 100:.1f}%</b>。"
    f"RR ＝ {a1.rate_a * 100:.1f} ÷ {a1.rate_c_std * 100:.1f} ＝ {a1.std_RR:.2f}，E-value ＝ {a1.std_RR:.2f} ＋ √({a1.std_RR:.2f} × {a1.std_RR - 1:.2f}) ＝ <b>{a1.E_value:.1f}</b>。")
R.P(f"<b>這代表什麼？</b>假設真正的原因是「被告證據比較強」。這個因素要同時做到兩件事：在請律師的被告中，比沒請律師的被告多 {a1.E_value:.1f} 倍；"
    f"而且有這個因素的被告，勝訴率高 {a1.E_value:.1f} 倍。這兩件事都要在已經控制案由、金額、程序之後仍然成立，才能把關聯解釋掉。比這弱的因素做不到。")
R.h("所有項目")
R.T([["項目", "期間", "RR", "95% 信賴區間", "E-value", "E-value（區間）", "已控制因素造成的差別"]] +
    [[NAME[k], p, f"{e_all.loc[(k, p), 'std_RR']:.2f}", f"{e_all.loc[(k, p), 'RR_lo']:.2f} ～ {e_all.loc[(k, p), 'RR_hi']:.2f}", f"{e_all.loc[(k, p), 'E_value']:.2f}",
      f"{e_all.loc[(k, p), 'E_value_CI']:.2f}", f"{e_all.loc[(k, p), 'measured_shift']:.2f} 倍"] for k in ["A1", "A2", "A3", "A4"] for p in [MAIN, EXT]],
    [50, 20, 14, 26, 16, 20, 28], fs=7.9)
R.B("<b>被告端（A1、A2）</b>：E-value 約 3.4–4.8，需要相當強的因素才能解釋掉。",
    "<b>原告端（A3、A4）</b>：E-value 只有約 1.3–1.6，一個不太強的因素就可能讓差距消失或翻轉。",
    "「E-value（區間）」用信賴區間中最接近 1 的一端計算，代表連「關聯不是 0」都推翻所需的強度；區間包含 1 時為 1。")
R.h("4 倍算強還是弱？一個粗略的參考")
R.P(f"表格最後一欄是「不分層的 RR ÷ 分層後的 RR」，代表我們已經控制的案由×金額×程序，把 RR 改變了多少倍。"
    f"以 A1（2017–2022）為例：已控制的三個變數合起來，把 RR 改變了 <b>{a1.measured_shift:.1f} 倍</b>；而 E-value 是 <b>{a1.E_value:.1f}</b>。"
    f"白話說：一個沒控制到的因素，影響力大概要比案由、金額、程序三個合起來還大，才能把 A1 解釋掉。")
R.P(f"但這只是<b>粗略的對照</b>，兩個數字的算法不同，不能直接比大小。而且不是每一項都這樣：A2 的已控制因素只造成 {a2.measured_shift:.1f} 倍的差別，這個對照就不太有參考價值。")
R.h("限制")
R.B("E-value 只回答「要多強」，不回答「這樣的因素存不存在」。4 倍算不算合理，需要法律專業判斷。",
    "E-value 是因果推論的工具。本研究只主張關聯，這裡是說明「如果有人想做因果解讀，結果有多容易被推翻」。",
    "公式只考慮一個因素，並假設它和已分層的變數無關。多個因素同時存在時，每個因素所需的強度可以比較低。")

R.H("六、小結")
R.T([["問題", "答案", "一句話"]] +
    [["A3 沒通過，是運氣嗎？", f"不是。區間 {c_lo} ～ {c_hi}，整段都超出 −5", "換成信賴區間判斷，四項結論都不變"],
     ["是分層方式選錯了嗎？", "不是。五種分層都往更負的方向移動", "問題不在分層方式"],
     ["A3 為什麼變大？", f"有律師的原告持平在 50%；同類型的對照組升到 {r00.loc[2025] * 100:.0f}%", "有律師的原告沒有變差，變的是對照組"],
     ["改看「至少部分勝訴」呢？", "A3 每年都在 ±2 以內", "有律師的原告比較常「贏一部分」"],
     ["被告端會不會是隱藏因素造成的？", "E-value 約 3.4–4.8；原告端只有 1.3–1.6", "被告端要相當強的隱藏因素才能解釋掉；原告端很容易被推翻"]],
    [44, 66, 62], fs=8.4)
R.build()
print("輸出：", O / "post_test_report.pdf")
