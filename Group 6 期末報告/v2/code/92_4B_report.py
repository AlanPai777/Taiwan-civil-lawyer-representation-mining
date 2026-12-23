"""4B v2 報告 PDF：配置類型的資料驅動分群、判決試讀（100 件）。數字讀自 ../stage4B（90、91 與編碼檔）。

輸入：../stage4B/typology_*.csv、judgment_coding_A.csv、judgment_coding_guide.md（只引用修改紀錄）
輸出：../stage4B/stage4B_v2_report.pdf、../stage4B/figures/fig*.png
執行：python3 92_4B_report.py
"""
import numpy as np, pandas as pd
from common import ROOT, Report, setup_plot, read_csv, n, C1, C2, C3, C4, GREY
O = ROOT / "stage4B"; F = O / "figures"; F.mkdir(exist_ok=True)
plt = setup_plot()
ks = read_csv(O / "typology_k_selection.csv"); prof = read_csv(O / "typology_profiles.csv"); more = read_csv(O / "typology_profiles_more_k.csv")
ct = read_csv(O / "typology_vs_manual.csv").set_index("cluster"); met = read_csv(O / "typology_metrics.csv").set_index("metric").value
A = read_csv(O / "judgment_coding_A.csv", dtype=str).fillna("")
K = int(ks[ks.chosen].K.iloc[0])
PAT = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P10"]
PN = {"P1": "P1 分割共有物（僅原告有）", "P2": "P2 醫療（僅被告有）", "P3": "P3 保險（僅被告有）", "P4": "P4 信用卡 50–150 萬（僅原告有）",
      "P5": "P5 信用卡 50–150 萬（雙方皆無）", "P6": "P6 勞動（雙方皆有）", "P7": "P7 借貸勝敗互見（僅原告有）", "P8": "P8 借貸原告敗訴（僅被告有）",
      "P9": "P9 裁定駁回（雙方皆無）", "P10": "P10 勝敗互見 2023–2025（僅原告有）"}
INST = {"一般公司", "金融機構", "保險公司", "醫療機構", "政府機關", "管委會", "其他"}

# 圖1 分群：ARI 與群的組成
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw={"width_ratios": [1, 1.4]})
ax = axes[0]; ax.plot(ks.K, ks.ARI_B_halves, marker="o", color=C1, lw=2); ax.axhline(.8, color=C4, ls="--", lw=1)
ax.scatter([K], ks[ks.chosen].ARI_B_halves, s=120, facecolor="none", edgecolor=C2, lw=2, zorder=4)
ax.set_xlabel("群數 K"); ax.set_ylabel("ARI（方案 B 兩半）"); ax.set_ylim(0, 1); ax.set_title("群數怎麼選", fontsize=9.5, loc="left")
ax = axes[1]; rows = [(f"K＝{K} 群 {int(r.cluster)}（{int(r.n_cells)} 格）", r.p01, r.p10, r.p11) for _, r in prof.iterrows()]
rows += [(f"K＝{int(r.K)}：{r.top_causes.split('、')[0]}等（{int(r.n_cells)} 格）", r.p01, r.p10, r.p11) for _, r in more[more.K == K + 2].iterrows()]
for i, (lab, a, b, c) in enumerate(rows):
    ax.barh(i, a, color=C1, height=.6, label="01 僅原告有" if i == 0 else None)
    ax.barh(i, b, left=a, color=C2, height=.6, label="10 僅被告有" if i == 0 else None)
    ax.barh(i, c, left=a + b, color=C3, height=.6, label="11 雙方皆有" if i == 0 else None)
    ax.text(a + b + c + .8, i, f"{a + b + c:.0f}%", va="center", fontsize=7.5)
ax.axhline(len(prof) - .5, color="#999999", lw=.8, ls=":")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=7); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("有律師的三種象限 %（依件數加權）", fontsize=8); ax.set_xlim(0, 85)
ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3)
ax.set_title(f"各群的四象限（上：K＝{K}；下：K＝{K + 2}，只描述）", fontsize=9, loc="left")
fig.suptitle(f"圖 1　配置類型分群：兩半資料一致的只有 K＝{K}（有律師多／少）", x=.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "fig1_typology.png", dpi=200); plt.close()

# 圖2 分群 vs 人工類型
cols = sorted(ct.columns, key=lambda c: ("低中高".index(c[3]), c))
M = ct[cols].to_numpy() / ct.to_numpy().sum() * 100
fig, ax = plt.subplots(figsize=(7.4, 2.4)); ax.imshow(M, cmap="Blues", aspect="auto", vmin=0, vmax=M.max()); ax.grid(False)
ax.set_xticks(range(len(cols))); ax.set_xticklabels([c.replace("密集度", "").replace("・", "\n") for c in cols], fontsize=7.5)
ax.set_yticks(range(len(ct))); ax.set_yticklabels([f"群 {i}" for i in ct.index], fontsize=8.5)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if M[i, j] > 0: ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7.5, color="white" if M[i, j] > M.max() * .6 else "#333333")
ax.set_title("圖 2　資料分群（列）× v1 人工類型（欄：密集度・方向），格內為案件 %", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(F / "fig2_vs_manual.png", dpi=200); plt.close()

# 圖3 各樣態：一造辯論、機構當事人
g = A.groupby("pattern")
st = pd.DataFrame({"一造辯論": g.apply(lambda d: (d.一造辯論 == "是").sum() / max((d.一造辯論 != "不適用").sum(), 1) * 100),
                   "原告為機構": g.apply(lambda d: d.原告類型.isin(INST).mean() * 100), "被告為機構": g.apply(lambda d: d.被告類型.isin(INST).mean() * 100),
                   "可判讀件數": g.apply(lambda d: (d.一造辯論 != "不適用").sum())}).reindex(PAT)
fig, ax = plt.subplots(figsize=(7.4, 3.2)); x = np.arange(len(PAT))
for j, (c, col) in enumerate([("一造辯論", C2), ("原告為機構", C1), ("被告為機構", C3)]):
    ax.bar(x + (j - 1) * .27, st[c], .26, color=col, label=c)
ax.set_xticks(x); ax.set_xticklabels([p for p in PAT], fontsize=8); ax.set_ylabel("%"); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20))
ax.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper center")
ax.grid(axis="x", visible=False)
ax.set_title("圖 3　各樣態的一造辯論比例（排除裁定）與機構當事人比例（每樣態 10 件）", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(F / "fig3_patterns.png", dpi=200); plt.close()

# 圖4 勝敗互見的實質
SUB = ["實質全勝", "大部分勝訴", "約半", "大部分敗訴", "無法判斷"]; SC = [C3, "#8ce99a", C4, "#c92a2a", "#d0d0d0"]
mx = A[A.勝敗互見實質 != "不適用"].copy(); mx["grp"] = np.where(mx.pattern.isin(["P7", "P10"]), "僅原告有律師（P7、P10）", "其他樣態（P3、P4、P5、P6）")
tb = pd.crosstab(mx.grp, mx.勝敗互見實質).reindex(columns=SUB, fill_value=0)
fig, ax = plt.subplots(figsize=(7.2, 2.0))
for i, (lab, r) in enumerate(tb.iterrows()):
    left = 0
    for c, col in zip(SUB, SC):
        v = r[c]; ax.barh(i, v, left=left, color=col, height=.6, label=c if i == 0 else None)
        if v: ax.text(left + v / 2, i, str(v), ha="center", va="center", fontsize=8)
        left += v
ax.set_yticks(range(len(tb))); ax.set_yticklabels(tb.index, fontsize=8); ax.invert_yaxis(); ax.set_xlabel("件數"); ax.grid(axis="y", visible=False)
ax.legend(fontsize=7, frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(.5, 1.0))
ax.set_title("圖 4　「勝敗互見」的實質：依訴訟費用由被告負擔的比例分級", loc="left", fontsize=10, pad=18)
fig.tight_layout(); fig.savefig(F / "fig4_mixed_substance.png", dpi=200); plt.close()

# ===== PDF =====
R = Report("4B v2：配置類型分群與判決試讀", "法律資源配置 v2　｜　2026-12-16　｜　分群：2017–2022；判決試讀：v1 80 件＋v2 新增 20 件", O / "stage4B_v2_report.pdf",
           fig_dir=F, footer="4B v2 報告")
p710 = tb.loc["僅原告有律師（P7、P10）"]; n710 = int(p710.sum())
cons = A.律師欄位與判決一致.value_counts()
p9 = A[(A.pattern == "P9")].裁定駁回原因.value_counts()
R.box(f"<b>結論</b>：① 依四象限比例分群，兩半資料一致的只有 <b>{K} 群</b>（有律師多／少），對應 v1 人工類型的「密集度」；"
      f"「偏原告／偏被告」的方向在資料中不穩定（Inverse purity {met['Inverse purity（人工類型→群，依案件數）']:.2f}、ARI {met['ARI（群 vs 人工類型，格子）']:.2f}）。"
      f"② 判決試讀 100 件：資料的律師欄位與判決書 <b>{int(cons.get('一致', 0))}/100 一致</b>。"
      f"③ 僅原告有律師的「勝敗互見」{n710} 件中，<b>{int(p710['實質全勝'])} 件實質全勝</b>、{int(p710['大部分勝訴'])} 件大部分勝訴："
      "形式上的「一部敗訴」多來自多列被告、先備位聲明、違約金酌減，這可以解釋最終測試 A3 的「全勝」差距擴大。"
      f"④ 雙方皆無律師的裁定駁回，10 件中 {int(p9.get('未繳裁判費', 0))} 件是<b>未繳裁判費</b>，屬程序原因。"
      "⑤ 信用卡、分割共有物多為一造辯論：被告不到庭，從判決結果看不出有無律師的差異。"
      "<b>③–⑤ 及第二章的機制說明是編碼者 A（Claude）的初步解讀，待具法律背景的組員確認（stage4B/review_checklist.md）。</b>")

R.H("一、配置類型的資料驅動分群")
R.P(f"v1 4B 用人工規則把案件分成「密集度（高／中／低）×單方方向（偏原告／偏被告／與整體相近）」。這裡改用資料：以案由×金額×程序的格子（2017–2022 件數 ≥ 300，"
    f"{int(met['涵蓋案件 %（件數 ≥ 300 的格子）']):d}% 案件）為單位，依 01、10、11 的比例做 K-means，K 用和 4A 相同的判準（方案 B 兩半 ARI ≥ 0.8 的最大 K）。")
R.IMG("fig1_typology.png", 172)
R.IMG("fig2_vs_manual.png", 165)
R.B(f"資料只穩定分出兩群：群 1（{int(prof.iloc[0].n_cells)} 格，有律師 {prof.iloc[0].any_pct:.1f}%，借貸、信用卡為主）與群 2（{int(prof.iloc[1].n_cells)} 格，有律師 {prof.iloc[1].any_pct:.1f}%）。",
    f"和人工類型比較（DM_07 外部指標）：Inverse purity {met['Inverse purity（人工類型→群，依案件數）']:.2f}，表示每個人工類型幾乎完整落在同一群，「密集度」有資料支持；"
    f"Purity {met['Purity（群→人工類型，依案件數）']:.2f}、ARI {met['ARI（群 vs 人工類型，格子）']:.2f}，表示同一群內混著多種方向，「方向」這一維資料分不穩。",
    f"多分幾群（只描述）：K＝{K + 1} 先分出「中密度」，K＝{K + 2} 再把高密度分成「偏原告」（所有權、分割共有物）與其他。"
    f"換方法（Ward）的一致度 ARI {met['ARI（K-means vs Ward）']:.2f}；依時間切的一致度 {met[f'ARI（方案 A 2017–2020 vs 2021–2022，K＝{K}）']:.2f}。")
R.P("<b>初步建議（待組員確認，清單 R7）</b>：完整報告中，4B 的配置類型以「密集度」為主；「方向」維度改寫成描述（例如分割共有物偏原告、醫療保險偏被告），"
    "有明確制度原因的方向是否保留為類型，由組員判斷。")

R.H("二、判決試讀")
R.h("2.1 做法")
R.B("抽樣：沿用 v1 4B 的 8 種樣態（各 10 件），另加 v2 要查證的 2 種：P9 雙方皆無律師的裁定駁回（4A 對照組約兩成在判決前被駁回）、"
    "P10 僅原告有律師的勝敗互見（2023–2025，最終測試 A3 未通過）。",
    "取得：經使用者同意，從司法院裁判書查詢網站下載 100 件（每件間隔 3 秒），只存在本機、不進 git。",
    "編碼：編碼者 A（Claude）閱讀全文（長件讀當事人欄、主文、主張、抗辯與結論）。程式先抽結構化欄位作為初稿，人工核對後修正；"
    "早期 20 件的程式結果另存 auto_* 欄位以便比較。只記類型與簡短描述，不記姓名。",
    "編碼指引在試讀過程修改三次（新增人數、部分被告、勝敗互見實質等），修改紀錄寫在 judgment_coding_guide.md。")
R.h("2.2 資料品質")
R.B(f"律師欄位：{int(cons.get('一致', 0))} 件與判決書一致，{int(cons.get('不一致', 0))} 件不一致（判決書顯示另一方也有律師，資料未記錄），四象限的基礎資料大致可信。",
    "結果標籤：另有 2 件資料結果與判決書不同（1 件資料為裁定駁回、判決書為實體判決；1 件資料為勝敗互見、判決書為全部准許）。",
    "程式解析和人工判讀在早期 20 件中有 11 處不同（例如把上訴說明中的「裁判費」誤當成駁回原因、把醫療案件的醫師當主要被告），所以改為人工閱讀全文。")
R.h("2.3 各樣態的機制")
R.IMG("fig3_patterns.png", 160)
MECH = {"P1": "共有人眾多（最多逾百人），多數不到庭；律師主要處理繼承登記補正、承受訴訟與分割方案；全部准予分割",
        "P2": "原告多為病人或家屬（未委任律師），被告為醫院與醫師；被告律師主張符合醫療常規、已簽同意書、無因果關係；判決全部駁回",
        "P3": "多數為個人告保險公司（除外責任、告知義務、時效），全部敗訴；也有保險公司為原告、被告為個人且委任律師的情形",
        "P4": "銀行或債權受讓公司為原告並委任律師，被告未到庭，一造辯論全部勝訴",
        "P5": "與 P4 相同的案件與結果，但銀行以員工為訴訟代理人；有無律師不影響結果",
        "P6": "勞資雙方都有律師；爭點為解僱、退休金、加班費、職災；結果分散",
        "P7": "律師常多列被告、提出先備位聲明；法院依職權酌減違約金",
        "P8": "被告律師提出時效、冒名借款、贈與、賭債等抗辯，原告（多未委任律師）全部敗訴",
        "P9": "多為未繳裁判費（含支付命令異議後未補繳），屬程序駁回，非實體敗訴",
        "P10": "車禍、配偶權、保險代位等損害賠償，法院常酌減金額；也有多列被告、先備位聲明"}
R.T([["樣態", "一造辯論 %", "原告為機構 %", "被告為機構 %", "主要機制（初步解讀，清單 R4–R6）"]] +
    [[PN[p], f"{st.loc[p, '一造辯論']:.0f}（{int(st.loc[p, '可判讀件數'])} 件）" if st.loc[p, "可判讀件數"] else "—", f"{st.loc[p, '原告為機構']:.0f}", f"{st.loc[p, '被告為機構']:.0f}", MECH[p]]
     for p in PAT], [36, 20, 18, 18, 80], fs=7.8)
R.P("一造辯論 % 只算判決（排除裁定）。每樣態只有 10 件，比例僅供描述。「主要機制」欄是 Claude 依判決內容的歸納，不是統計結果。")
R.h("2.4 勝敗互見的實質（回應最終測試 A3）")
R.IMG("fig4_mixed_substance.png", 160)
R.P(f"最終測試中，01 vs 00 的「全勝」差距擴大，但「至少部分勝訴」不變；有律師的原告更常是勝敗互見。判決試讀顯示：僅原告有律師的勝敗互見 {n710} 件中，"
    f"{int(p710['實質全勝'])} 件訴訟費用 ≥ 90% 由被告負擔（實質全勝），{int(p710['大部分勝訴'])} 件大部分勝訴，只有 {int(p710['大部分敗訴'])} 件大部分敗訴。"
    "<b>初步解讀（待組員確認，清單 R1–R3）</b>：形式上的「一部敗訴」常來自多列被告、先位與備位聲明，或法院依職權酌減違約金，"
    "所以「全勝」這個二分定義可能低估有律師原告的實際結果。是否把原告端的主要定義改為「至少部分勝訴」，由全組決定；"
    "以訴訟費用負擔比例判斷實質勝訴程度的做法，也請組員確認。")
R.h("2.5 裁定駁回的原因（回應 4A 的完整結局）")
pr = A[A.pattern == "P9"].裁定駁回原因.value_counts()
R.P(f"P9 的 10 件：未繳裁判費 {int(pr.get('未繳裁判費', 0))} 件（多件是支付命令經債務人異議轉為訴訟後，債權人未補繳）、起訴狀不合法 {int(pr.get('起訴不合法', 0))} 件、"
    f"支付命令異議逾期 {int(pr.get('其他', 0))} 件。4A v2 發現對照組（雙方皆無）約兩成在判決前被裁定駁回；"
    "<b>初步解讀（待組員確認，清單 R5）</b>：這多半是程序原因，不是案件本身輸了；但未繳裁判費也可能是評估勝算低而放棄，或當事人不熟悉程序，意義不同。")

R.H("三、限制與下一步")
R.B("目前只有編碼者 A（Claude）。需要組員擔任編碼者 B 獨立編碼（先不看 A 的答案），再以 91_judgment_pilot.py 計算 Cohen's kappa，討論不一致處。",
    "本報告的解讀與建議都是初步的，整理在 stage4B/review_checklist.md（R1–R7），請具法律背景的組員逐點確認後，再寫入完整報告。",
    "樣本依樣態抽樣，每樣態 10 件，比例不能推論到全體案件。",
    "編碼者 A 讀長件時只讀關鍵段落，律師角色、請律師原因等文字欄位是摘要與推測，已標明「推測」。",
    "判決書全文存在本機（plan_do_not_git/判決全文/），不進 git；編碼檔只含類型與簡短描述。")
R.P("下一步：WP7 白話總結與 v2 完整報告，把 4A 原告端的主要定義、勝敗互見的實質、配置類型以密集度為主等結論寫入。")
R.build()
print("輸出：", O / "stage4B_v2_report.pdf")
