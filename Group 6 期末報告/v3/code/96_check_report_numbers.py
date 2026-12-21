"""報告數字對帳：從結果檔重新算出報告草稿中的數字，排成和報告相同的寫法，檢查是否出現在草稿裡。

每一項檢查是「草稿檔 + 一段應該出現的文字」。文字由結果檔算出，不手抄。
找不到時印出 FAIL 和應該出現的文字，方便對照草稿修正。

輸入：../report/draft/*.md、../../data/cases_M.parquet、../../data/reconciliation.csv、v3 的 experiments、final_test、stage4A、stage4B、robustness 結果檔、
      ../../../plan_do_not_git/Related_Works/司法統計_地方法院民事第一審終結情形_按年別_09-08.odt（官方統計，只在本機）
輸出：螢幕（PASS／FAIL 清單）。最後一段另檢查引用編號和參考文獻表是否一致。
執行：python3 96_check_report_numbers.py
"""
import re, zipfile
import numpy as np, pandas as pd
from common import ROOT, V1, Checks, read_csv

D = ROOT / "report/draft"
TXT = {p.name[:2]: p.read_text(encoding="utf-8") for p in D.glob("0*.md") if p.name != "00_outline.md"}
norm = lambda s: re.sub(r"\s+", "", s)
ck = Checks()


def has(ch, snippet, desc=None):
    ok = norm(snippet) in norm(TXT[ch])
    ck.ok(f"[第 {ch} 檔] {desc or snippet}" + ("" if ok else f"　→ 應出現：{snippet}"), ok)


n = lambda v: f"{int(round(v)):,}"
p1 = lambda v: f"{v:.1f}%"
pp = lambda v: f"{v * 100:+.1f}".replace("-", "−")
f2 = lambda v: f"{v:.2f}"
rd = lambda f, **k: read_csv(ROOT / f, **k)

# ---------- 第四章：表 4.1 研究母體 ----------
rc = read_csv(V1 / "data/reconciliation.csv")
for _, r in rc.iterrows():
    if r.排除件數 > 0:
        has("04", f"{n(r.排除件數)} | {n(r.剩餘件數)}", f"表 4.1 {r.步驟}")
for lab, v in [("M₀", 1133021), ("M", 1073085), ("Mj", 935285)]:
    has("04", f"**{n(v)}**", f"表 4.1 {lab} 合計")

# ---------- 第四章：表 4.2 終結情形（2017） ----------
M = pd.read_parquet(V1 / "data/cases_M.parquet", columns=["end_year", "period", "quadrant", "procedure", "termination_mode", "in_Mj", "result", "cause_group"])
m17 = M[M.end_year == 2017].termination_mode.value_counts()
for lab, key in [("判決", "實體判決"), ("裁定駁回", "裁定駁回"), ("移送管轄", "移送管轄"), ("撤回", "撤回")]:
    has("04", f"| {lab} | ", f"表 4.2 列名 {lab}")
    has("04", f"| {n(m17[key])} |", f"表 4.2 本研究 {lab} {n(m17[key])}")
has("04", f"{n(m17['和解或調解'])}（和解與調解合計）", "表 4.2 和解與調解合計")
has("04", f"| {n((M.end_year == 2017).sum())} |", "表 4.2 本研究合計")
odt = V1.parent / "plan_do_not_git/Related_Works/司法統計_地方法院民事第一審終結情形_按年別_09-08.odt"
if odt.exists():
    xml = zipfile.ZipFile(odt).read("content.xml").decode("utf-8")
    t = re.sub(r"<text:s[^>]*/>", " ", xml); t = re.sub(r"</text:p>|</table:table-cell>", "|", t); t = re.sub(r"\|+", "|", re.sub(r"<[^>]+>", "", t))
    row = t[t.index("民國106年 2017"):].split("|")[1:16]          # 官方檔以空格分千位，例如 151 879
    off = {"合計": row[0], "撤回": row[1], "判決": row[2], "和解": row[6], "裁定駁回": row[9], "移送管轄": row[10], "調解成立": row[11]}
    for k, v in off.items():
        has("04", f"{n(int(v.replace(' ', '')))}", f"表 4.2 官方統計 {k} {v}")

# ---------- 第四章：表 4.3、4.4 代理情形 ----------
Mm = M[M.period == "主分析期"] if "主分析期" in set(M.period) else M[M.end_year <= 2022]
has("04", f"分母是 {n(len(Mm))} 件")
for q in ["00", "01", "10", "11"]:
    c = (Mm.quadrant == q).sum()
    has("04", f"{n(c)} | {p1(c / len(Mm) * 100)}", f"表 4.3 代理情形 {q}")
ct = pd.crosstab(Mm.procedure, Mm.quadrant, normalize="index") * 100
for pr in ["小額", "簡易", "通常"]:
    has("04", f"| {pr} | {n((Mm.procedure == pr).sum())} | " + " | ".join(p1(ct.loc[pr, q]) for q in ["00", "01", "10", "11"]) + " |", f"表 4.4 {pr}")

# ---------- 第一章：辛普森悖論的例子 ----------
J = Mm[Mm.in_Mj & Mm.quadrant.isin(["00", "01"])]
w = J.groupby("quadrant").result.apply(lambda s: (s == "原告勝訴").mean() * 100)
has("01", f"原告全部勝訴的比例是 {p1(w['00'])}")
has("01", f"原告有律師時卻只有 {p1(w['01'])}")
pc = pd.crosstab(J.quadrant, J.procedure, normalize="index") * 100
has("01", f"有 {p1(pc.loc['01', '通常'])} 是金額較大的通常程序")
has("01", f"只有 {p1(pc.loc['00', '通常'])} 是通常程序")
has("01", f"{p1((Mm.quadrant == '00').mean() * 100)} 的案件原告和被告都沒有律師")
has("01", f"雙方都沒有律師的比例更高達 {p1(ct.loc['小額', '00'])}")

# ---------- 4A：表 6.6、6.7 ----------
tri = rd("stage4A/triangulation.csv").set_index(["contrast", "definition", "strategy"])
t4 = rd("final_test/test_4A.csv").set_index(["contrast", "definition", "strategy"])
for c, lab in [("q01−q00", "01 vs 00"), ("q11−q10", "11 vs 10"), ("q10−q00", "10 vs 00"), ("q11−q01", "11 vs 01")]:
    g = lambda s, d="全勝": tri.loc[(c, d, s)]
    s1 = g("S1"); rest = [g(s).adj_diff for s in ["S2", "S3", "S4", "S5"]]
    has("06", f"{lab} |", f"表 6.6 列 {lab}")
    has("06", f"{pp(g('S0').adj_diff)} |", f"表 6.6 {lab} S0")
    has("06", f"{pp(s1.adj_diff)}**（{pp(s1.ci_lo)} 到 {pp(s1.ci_hi)}）" if c in ("q10−q00", "q11−q01") else f"{pp(s1.adj_diff)}（{pp(s1.ci_lo)} 到 {pp(s1.ci_hi)}）", f"表 6.6 {lab} S1 與信賴區間")
    has("06", f"| {pp(t4.loc[(c, '全勝', 'S1')].adj_diff)} |", f"表 6.6 {lab} 2023–2025")
for c, d, v in [("q10−q00", "至少部分勝訴", None), ("q11−q01", "至少部分勝訴", None)]:
    has("06", f"{pp(tri.loc[(c, d, 'S1')].adj_diff)}", f"6.4.2 {c} 至少部分勝訴")
has("06", f"變成 {pp(tri.loc[('q01−q00', '至少部分勝訴', 'S1')].adj_diff)}", "6.4.2 01 vs 00 至少部分勝訴")
hc = rd("stage4A/hard_case.csv"); hc = hc[hc.cut.str.startswith("80/20")].set_index(["difficulty", "contrast"])
for c, lab in [("q01−q00", "01 vs 00（原告端）"), ("q10−q00", "10 vs 00（被告端）")]:
    has("06", f"| {lab} | {pp(hc.loc[('一面倒', c)].adj_diff)} | {pp(hc.loc[('較不明朗', c)].adj_diff)} |", f"表 6.7 {lab}")
th = rd("final_test/test_hard_case.csv").set_index(["difficulty", "contrast"])
has("06", f"一面倒的案件差距是 {pp(th.loc[('一面倒', 'q01−q00')].adj_diff)}，較不明朗的案件是 {pp(th.loc[('較不明朗', 'q01−q00')].adj_diff)}")

# ---------- 規則探勘：表 6.2–6.5 ----------
E3 = pd.read_parquet(ROOT / "experiments/plan_B/E3_rules.parquet"); fam = E3[E3.sel_in_family]
E4 = rd("experiments/plan_B/E4_selected_rules.csv", dtype={"target": str}); E5 = rd("experiments/plan_B/E5_rule_eval.csv", dtype={"target": str}); R = E5[E5.robust]
for v, d in [(len(E3), "候選規則"), (len(fam), "進入檢定"), (int((fam.sel_replicated == "同方向").sum()), "同方向"),
             (int((E3.value_class == "有研究價值").sum()), "通過檢定"), (len(E4), "E4"), (len(R), "E5")]:
    has("06", f"{n(v)}", f"表 6.2 {d} {v}")
ok_ = fam[(fam.sel_replicated == "同方向")]; fail = ok_[~ok_.sel_holm_pass]
st_ = np.exp(np.abs(np.log(fail.sel_lift_vs_parent)))
has("06", f"中位數是 {np.median(st_):.2f} 倍", "6.2.1 未通過規則的倍數中位數")
has("06", f"中位數只有 {fail.sel_o.median():.0f} 件", "6.2.1 未通過規則的件數中位數")
for q, k in [("01", 72), ("10", 50)]:
    has("06", f"有關的有 {int((R.target == q).sum())} 條", f"6.2.2 {q} 條數")
has("06", f"一項條件有 {int((R.k == 1).sum())} 條，兩項有 {int((R.k == 2).sum())} 條，三項有 {int((R.k == 3).sum())} 條")
TR = rd("final_test/test_rules.csv", dtype={"target": str}); TR = TR[TR.set == "v3 B（主要）"].set_index("rule_id")
for q, tbl in [("01", "表 6.3"), ("10", "表 6.4")]:
    for ty in ["強化型・集中", "強化型・缺乏"]:
        top = R[(R.target == q) & (R.類型 == ty)].nlargest(5, "conservative")
        for r in top.itertuples():
            cond = r.condition.replace(" & ", " ∧ ").replace("=", "＝").replace("萬–", " 萬到 ").replace("150萬到500萬", "150 萬到 500 萬")
            row = f"{n(r.n_z)} | {f2(r.lift)} | {f2(r.lift_vs_parent)} | {f2(r.sel_lift_vs_parent)} | {f2(TR.loc[r.rule_id].test_lift_vs_parent)} |"
            has("06", row, f"{tbl} {q} {ty} {r.condition}")
TS = rd("final_test/test_rules_summary.csv"); TS = TS[TS.group == "全部"].set_index("set")
for s_, lab in [("v3 B（主要）", "隨機分半（主要）"), ("v3 A（敏感度）", "依年份切分（敏感度）")]:
    r = TS.loc[s_]
    has("06", f"| {lab} | {int(r.n_frozen)} | {int(r.n_enough)} |", f"表 6.5 {lab} 條數")
    has("06", f"{r.same_direction_pct:.1f}%", f"表 6.5 {lab} 同方向"); has("06", f"{r.still_strong_pct:.1f}%", f"表 6.5 {lab} 仍明顯"); has("06", f"| {r.median_ratio_strength:.2f} |", f"表 6.5 {lab} 中位數")
bad = TR[TR.enough & ~TR.same_direction.astype(bool)]
for r in bad.itertuples():
    has("06", f"{r.frozen_lift_vs_parent:.2f} 倍", f"6.3 反轉規則 {r.condition} 原倍數"); has("06", f"{r.test_lift_vs_parent:.2f} 倍", f"6.3 反轉規則 {r.condition} 新倍數")

# ---------- 配置類型：表 6.8 ----------
pr = rd("stage4B/typology_profiles.csv"); ks = rd("stage4B/typology_k_selection.csv")
for r in pr.itertuples():
    has("06", f"| {int(r.n_cells)} | {n(r.n_cases)} | {p1(r.p00)} | {p1(r.p01)} | {p1(r.p10)} | {p1(r.p11)} |", f"表 6.8 第 {r.cluster} 群")
has("06", f"{ks[ks.chosen].ARI_B_halves.iloc[0]:.3f}", "6.5 ARI")
has("06", f"把 {int(pr.n_cells.sum())} 個件數至少 300 件", "6.5 格子數")

# ---------- 問題探討：表 6.9–6.12 ----------
CS = rd("robustness/compare_stages.csv").set_index("version")
has("06", f"| 置換檢定：打亂後平均仍找到的規則 | {CS.loc['v2', 'perm_null_mean_selected']:.1f} | {CS.loc['v3', 'perm_null_mean_selected']:.2f} |", "表 6.9 置換檢定")
has("06", f"| 最終測試：同方向的比例 | {CS.loc['v2', 'test_same_direction_pct']:.1f}% | {CS.loc['v3', 'test_same_direction_pct']:.1f}% |", "表 6.9 同方向")
has("06", f"| 最終測試：仍然明顯的比例 | {CS.loc['v2', 'test_still_strong_pct']:.1f}% | {CS.loc['v3', 'test_still_strong_pct']:.1f}% |", "表 6.9 仍明顯")
has("06", f"| 規則名單（逐年穩健） | {int(CS.loc['v2', 'e5_robust'])} | {int(CS.loc['v3', 'e5_robust'])} |", "表 6.9 規則名單")
TT = rd("robustness/threshold_rules.csv").set_index("setting")
for s_, lab in [("n(z) 100", "最少件數 100"), ("n(z) 200", "最少件數 200"), ("n(z) 500", "最少件數 500"), ("n(z) 1,000", "最少件數 1,000"),
                ("Lift 1.25", "明顯門檻 1.25 倍"), ("Lift 2.0", "明顯門檻 2.0 倍"), ("拿掉法院特徵", "拿掉法院特徵")]:
    r = TT.loc[s_]; pct = r.formal_exact_or_similar_pct
    has("06", f"| {lab} | {int(r.n_robust)} | {r.top50_jaccard:.2f} | {pct:.1f}% |" if pct % 1 else f"| {lab} | {int(r.n_robust)} | {r.top50_jaccard:.2f} | {pct:.0f}% |", f"表 6.10 {lab}")
SD = rd("robustness/seed/seed_summary.csv")
for r in SD.itertuples():
    has("06", f"| {int(r.mmin)} | {int(r.kmax)} | {int(r.n_robust)} | " + (f"{r.formal_exact_or_similar_pct:.1f}%" if r.formal_exact_or_similar_pct % 1 else f"{r.formal_exact_or_similar_pct:.0f}%") + f" | {r.top50_jaccard:.2f} |", f"表 6.11 種子 {r.seed}")
core = rd("robustness/seed/core_rules.csv")
has("06", f"五種切法都找到的規則有 {int(core.core.sum())} 條")
FX = rd("robustness/permutation_fixed_summary.csv").set_index("fixed")
for k, lab in [("案由", "案由"), ("金額", "金額"), ("程序", "程序"), ("專業", "專業類別"), ("法院類型", "法院類型"), ("法院", "法院"), ("案由×金額×程序", "案由 × 金額 × 程序")]:
    r = FX.loc[k]; has("06", f"| {lab} | {r.null_mean:.1f} | {int(r.null_max)} | {r.real_kept_mean:.1f} |", f"表 6.12 {lab}")
PS = rd("robustness/permutation_summary.csv").set_index(["null", "metric"])
has("06", f"平均只找到 {PS.loc[('全體打亂', 'n_selected'), 'null_mean']:.2f} 條規則，最多 {int(PS.loc[('全體打亂', 'n_selected'), 'null_max'])} 條")
has("06", f"平均找到 {PS.loc[('案由內打亂', 'n_selected'), 'null_mean']:.1f} 條，最多 {int(PS.loc[('案由內打亂', 'n_selected'), 'null_max'])} 條")

# ---------- 判決試讀：6.6.5 ----------
A = read_csv(ROOT / "stage4B/judgment_coding_A.csv", dtype=str).fillna("")
has("06", f"有 {int((A.律師欄位與判決一致 == '一致').sum())} 件和判決書一致")
mx = A[A.pattern.isin(["P7", "P10"])].勝敗互見實質.value_counts()
has("06", f"結果有 {mx.get('實質全勝', 0)} 件實質全勝、{mx.get('大部分勝訴', 0)} 件大部分勝訴、{mx.get('約半', 0)} 件約一半、{mx.get('大部分敗訴', 0)} 件大部分敗訴、{mx.get('無法判斷', 0)} 件無法判斷")
p9 = A[A.pattern == "P9"].裁定駁回原因.value_counts()
has("06", f"{p9.get('未繳裁判費', 0)} 件是沒有繳納裁判費", "6.6.5 未繳裁判費")
for p, lab in [("P1", "分割共有物，只有原告有律師"), ("P4", "信用卡 50 到 150 萬，只有原告有律師"), ("P5", "信用卡 50 到 150 萬，雙方都沒有律師"),
               ("P7", "借貸，只有原告有律師，勝敗互見"), ("P8", "借貸，只有被告有律師，原告敗訴"), ("P10", "只有原告有律師，勝敗互見（2023 到 2025 年）")]:
    has("06", f"| {lab} | {int((A[A.pattern == p].一造辯論 == '是').sum())} 件 |", f"表 6.13 {lab} 一造辯論")
mc = rd("stage4A/multiclass.csv"); mc = mc[mc.contrast == "q01−q00"].pivot_table(index="outcome", columns="group", values="pct")
has("06", "約有兩成被裁定駁回", "6.6.5 對照組裁定駁回約兩成（" + f"{mc.loc['裁定駁回', '對照組（加權到有律師組的組成）']:.1f}%）")
has("06", f"只有約 {mc.loc['裁定駁回', '有律師組（合格層）']:.0f}%", "6.6.5 有律師組裁定駁回")

# ---------- 附錄 B、D ----------
has("09", f"{len(R)} 條", "附錄 B 規則數")
has("09", f"| 逐年穩健的規則名單 | 208 條 | {int(CS.loc['v2', 'e5_robust'])} 條 | {int(CS.loc['v3', 'e5_robust'])} 條 |", "表 D.1 規則名單")
has("09", f"| 五種切法都找到的核心規則 | 不適用 | {int(CS.loc['v2', 'core_5_seeds'])} 條 | {int(CS.loc['v3', 'core_5_seeds'])} 條 |", "表 D.1 核心規則")
v1r = read_csv(V1 / "results/規則評估表.csv"); has("09", f"| 合併相似規則後的規則 | {len(v1r)} 條 |", "表 D.1 v1 合併相似規則後的規則")
ck.ok("表 D.1 v1 逐年穩健 208 條＝v1 規則評估表", int(v1r.逐年穩定.isin(["每年同方向", "僅一年例外"]).sum()) == 208)
DR = rd("robustness/compare_dropped_reason.csv"); DR = DR[DR.table == "挑規律段件數"]
for r in DR.itertuples():
    lab = r.select_n_z.replace("–", " 到 ").replace("1000", "1,000").replace("2999", "2,999").replace("≥3000", "3,000 以上")
    has("09", f"| {lab} | {int(r.v2_rules)} | {int(r.kept_in_v3)} | {int(r.dropped)} |", f"表 D.2 {lab}")
dd = read_csv(ROOT / "experiments/E4_dedup_sensitivity.csv"); dd = dd[(dd.plan == "B") & dd.e_parent_min.isna()].set_index("jaccard").n_rep
has("09", f"{int(dd[0.8])}、{int(dd[0.9])}、{int(dd[0.95])} 條", "表 A.1 Jaccard 敏感度")

# ---------- 摘要與第七章：和正文一致 ----------
for ch in ["00", "07"]:
    has(ch, f"{CS.loc['v3', 'test_same_direction_pct']:.1f}%", "最終測試同方向")
    has(ch, f"{CS.loc['v3', 'perm_null_mean_selected']:.2f} 條規則", "置換檢定")
    has(ch, f"{len(R)} 條", "規則名單條數")
has("07", f"核心規則有 {int(core.core.sum())} 條")
has("07", f"{CS.loc['v3', 'test_still_strong_pct']:.1f}% 仍然明顯")

# ---------- 跨章節重複引用的數字 ----------
s1d = [tri.loc[(c, "全勝", "S1")].adj_diff * 100 for c in ["q10−q00", "q11−q01"]]
lo_, hi_ = int(round(min(s1d))), int(round(max(s1d)))
s25 = [tri.loc[(c, "全勝", s)].adj_diff * 100 for c in ["q10−q00", "q11−q01"] for s in ["S1", "S2", "S3", "S4", "S5"]]
for ch in ["00", "01", "07"]:
    has(ch, f"約 {lo_} 到 {hi_} 個百分點", f"被告端差距範圍（S1 實際 {min(s1d):.1f}–{max(s1d):.1f}）")
for ch in ["01", "06", "07"]:
    has(ch, f"{int(np.floor(min(s25)))} 到 {int(np.ceil(max(s25)))} 個百分點", f"被告端五種分層範圍（實際 {min(s25):.1f}–{max(s25):.1f}）")
s0 = -tri.loc[("q01−q00", "全勝", "S0")].adj_diff * 100; s1 = -tri.loc[("q01−q00", "全勝", "S1")].adj_diff * 100
for ch in ["00", "01", "06", "07"]:
    has(ch, f"{s0:.1f}", f"原告端不分層 {s0:.1f}"); has(ch, f"{s1:.1f}", f"原告端分層後 {s1:.1f}")
share1 = pr.loc[pr.p00.idxmax(), "n_cases"] / pr.n_cases.sum() * 100
has("06", "約六成四", f"第一群占全部格子案件 {share1:.1f}%"); has("07", "約六成四", f"第一群占全部格子案件 {share1:.1f}%")
EV = rd("post_test/evalue.csv"); EV = EV[EV.definition == "全勝"]
dfd, pla = EV[EV.code.isin(["A1", "A2"])].E_value, EV[EV.code.isin(["A3", "A4"])].E_value
ck.ok(f"第七章 E 值「約 3.4 到 4.8」（實際 {dfd.min():.2f}–{dfd.max():.2f}）", 3.4 <= dfd.min() < 3.5 and 4.75 <= dfd.max() < 4.85 and "約 3.4 到 4.8" in TXT["07"])
ck.ok(f"第七章 E 值「約 1.3 到 1.6」（實際 {pla.min():.2f}–{pla.max():.2f}）", 1.25 <= pla.min() < 1.35 and 1.55 <= pla.max() < 1.65 and "約 1.3 到 1.6" in TXT["07"])
EF = rd("robustness/threshold_E4E5.csv")
ck.ok(f"6.6.2「前 50 名重疊都在 0.8 以上」（實際最小 {EF.top50_jaccard.min():.4f}）", EF.top50_jaccard.min() >= .8 and "前 50 名重疊都在 0.8 以上" in TXT["06"])
has("06", f"主要規則有 {int(np.floor(EF.formal_eligible_exact_or_similar_pct.min()))}% 以上仍被找到", "6.6.2 E4、E5 門檻的主要規則")
nw = SD[~SD.is_main.astype(str).eq("True")]
ck.ok(f"6.6.3「前 50 名的重疊都在 0.8 以上」（實際最小 {nw.top50_jaccard.min():.4f}）", nw.top50_jaccard.min() >= .8 and "前 50 名的重疊都在 0.8 以上" in TXT["06"])
has("06", f"占主要規則名單的 {core.core.mean() * 100:.0f}%", "6.6.3 核心規則比例")
# ---------- 第四章：前處理的數字 ----------
PRE = V1.parent / "data_preprocessing/deliverables"
rcc = read_csv(PRE / "summaries/reconciliation_case_counts.csv", header=None, names=["k", "v"])
has("04", f"把 {n(int(rcc[rcc.k == '解析出的紀錄數'].v.iloc[0]))} 筆紀錄合併成", "4.1 原始紀錄數")
arc = read_csv(PRE / "inventory/A1_raw_archive_list.csv"); has("04", f"共 {int((arc.kind == 'case_data').sum())} 個壓縮檔", "4.1 案件資料壓縮檔數")
has("04", "真正互相矛盾的重複案件只有 11 件", "4.1 內容矛盾的重複（前處理 README）")
# ---------- 6.2 金額小、催收性質案件的比例範圍；組合數量的說法 ----------
FR = rd("final_test/frozen_rules_v3_B.csv")
small = FR[FR.condition.isin(["案由=信用卡及消費款", "案由=公用事業費用", "案由=借貸", "金額=10萬以下"])]
has("06", f"比例都只有全部案件的 {small.lift.min() * 100:.1f}% 到 {small.lift.max() * 100:.1f}%", f"6.2 小額催收案件的比例範圍（{len(small)} 條單項規則）")
cond = pd.read_parquet(ROOT / "experiments/conditions/B_find.parquet", columns=["k", "n_z"])
ck.ok(f"「上萬種組合」：項數 ≤ 3 的條件有 {(cond.k <= 3).sum():,} 種", (cond.k <= 3).sum() >= 10000 and all("上萬種" in TXT[c] for c in ["00", "01", "02", "03"]))
ck.ok(f"第五章「數千種」：實際檢查的條件（項數 ≤ 3、件數 ≥ 300）有 {((cond.k <= 3) & (cond.n_z >= 300)).sum():,} 種", 1000 <= ((cond.k <= 3) & (cond.n_z >= 300)).sum() < 10000 and "從數千種案件特徵的組合中" in TXT["05"])
# ---------- 第五章：門檻的理由 ----------
st = rd("experiments/E0_E1/E1_stability.csv", dtype={"target": str}); st = st[(st.plan == "B") & (st.target == "10")].set_index("n_bin")
has("05", f"只有 {st.same_strong_pct['100–299']:.1f}% 的條件仍然同方向而且明顯，方向相反的也有 {st.reversed_pct['100–299']:.1f}%", "5.2.2 100 到 299 件")
has("05", f"10 的兩個比例變成 {st.same_strong_pct['300–999']:.1f}% 和 {st.reversed_pct['300–999']:.1f}%", "5.2.2 300 到 999 件")
ln = rd("experiments/E0_E1/E1_length.csv", dtype={"target": str}); ln = ln[ln.plan == "B"].set_index(["k", "target"]).pct
has("05", f"三項條件中還有 {ln[3, '01']:.1f}%（01）和 {ln[3, '10']:.1f}%（10）提供新資訊，四項條件只剩 {ln[4, '01']:.1f}% 和 {ln[4, '10']:.1f}%", "5.2.3 三項與四項")
e1 = rd("robustness/threshold_E1_criteria.csv"); ck.ok("5.2.2 70% 與 80% 都選 300 件，90% 選 1,000 件", set(e1[e1.same_pct <= 80].mmin) == {300} and set(e1[e1.same_pct == 90].mmin) == {1000})
ms_ = rd("robustness/threshold_mmin_by_strength.csv").set_index("strength").mmin; ck.ok("5.2.2 明顯門檻 1.2–1.75 倍選 300 件，2 倍 1,000 件，2.5 倍 3,000 件", set(ms_.loc[1.2:1.75]) == {300} and ms_[2.0] == 1000 and ms_[2.5] == 3000)
has("05", f"換成 1.2 到 1.75 倍，仍然選出 {ms_[1.75]} 件，換成 2 倍會變成 {ms_[2.0]:,} 件，換成 2.5 倍會變成 {ms_[2.5]:,} 件", "5.2.2 明顯門檻與最少件數")
has("05", "最少件數在 1.75 倍以下仍是 300 件，2 倍以上變成 1,000 件以上 |", "表 5.7 明顯門檻與最少件數")
km = rd("robustness/threshold_kmax.csv").set_index("increment_pp").kmax; ck.ok("5.2.3 1 到 3 個百分點都是 3 項，0.5 是 4 項，4 以上是 2 項", set(km.loc[1:3]) == {3} and km[0.5] == 4 and set(km.loc[4:]) == {2})
mn = rd("robustness/threshold_kmax_min_n.csv").set_index("min_n").kmax; ck.ok("5.2.3 與表 5.7：只看 100 件仍是 3 項，30 件是 4 項", mn[300] == 3 and mn[100] == 3 and mn[30] == 4)
ms = rd("robustness/threshold_4A_minscan.csv"); ms = ms[(ms.definition == "全勝") & ms.min_per_stratum.between(10, 100)]
ck.ok(f"每層 10 到 100 件，差距變化不到 0.8 個百分點（最大 {ms.diff_vs_30_pp.abs().max():.2f}）", len(ms) > 0 and ms.diff_vs_30_pp.abs().max() < .8 and "變化都不到 0.8 個百分點" in TXT["05"] and "差距變化不到 0.8 個百分點" in TXT["05"])
e4 = rd("robustness/threshold_E4E5.csv"); ck.ok("合併與逐年檢查換值都達到標準", e4.pass_top50.all() and e4.pass_formal.all())
fb = rd("robustness/threshold_E1_fine_bins.csv", dtype={"target": str}); fb = fb[fb.target == "10"].set_index("n_from").same_strong_pct
has("05", f"在 250 到 299 件是 {fb[250]:.1f}%，到 300 到 399 件上升到 {fb[300]:.1f}%，第一次超過標準。400 到 499 件又略降到 {fb[400]:.1f}%，之後各級都在 80% 以上", "5.2.2 細分件數")
ck.ok(f"5.2.2 細分 {len(fb)} 級，300 件前都不到 80%，500 件後都達 80%", len(fb) == 14 and (fb.loc[:299] < 80).all() and (fb.loc[500:] >= 80).all())
# ---------- 5.9 門檻的其他選擇（表 5.7） ----------
tr = rd("robustness/threshold_rules.csv").set_index("setting"); fk = "formal_exact_or_similar_pct"; tl = rd("robustness/threshold_lift_grid.csv")
has("05", f"100 到 500 件時，仍找回 {tr.loc[['n(z) 100', 'n(z) 200', 'n(z) 500'], fk].min():.1f}% 以上的主要規則，1,000 件時為 {tr.loc['n(z) 1,000', fk]:.1f}%", "表 5.7 最少件數")
has("05", f"放寬時仍找回 {tl[tl.lift < 1.5][fk].min():.1f}% 以上", "表 5.7 明顯門檻放寬"); ck.ok("表 5.7 提高門檻時符合者全部找回", (tl[tl.lift > 1.5].formal_eligible_exact_or_similar_pct == 100).all() and (tl.lift != 1.5).sum() == 7)
for prm, lab in [("e_parent_min", "父條件預期件數 | 10 件 | 5、20 件"), ("min_year_n", "每年最少件數 | 100 件 | 50、200 件"), ("exceptions", "容許例外的年數 | 1 年 | 0、2 年")]:
    has("05", f"| {lab} | 仍找回 {e4[e4.param == prm][fk].min():.1f}% 以上 |", f"表 5.7 {lab[:8]}")
kk = rd("robustness/threshold_kmax.csv").set_index("increment_pp").kmax; ck.ok("表 5.7 項數標準：共 7 種其他值，寬鬆 4 項、嚴格 2 項", len(kk) == 8 and set(kk[kk.index < 1]) == {4} and kk[5.0] == 2)
ck.ok("表 5.7 每層件數：共 10 種其他值", rd("robustness/threshold_4A_minscan.csv").min_per_stratum.nunique() == 11)
allv = list(tr.drop("主設定")[fk][["n(z) 100", "n(z) 200", "n(z) 500", "n(z) 1,000", "拿掉法院特徵"]]) + list(tl[tl.lift != 1.5][fk]) + list(e4[~e4.setting.isin(["父條件預期 ≥ 10", "每年最少 100 件", "容許 1 年例外"])][fk])
ck.ok(f"圖 6.12：{len(allv)} 種換法中 {sum(v < 90 for v in allv)} 種沒有達到 90%", len(allv) == 18 and sum(v < 90 for v in allv) == 5 and "沒有達到標準的有 5 種" in TXT["06"])
# ---------- 5.7.3 五種分層方式 ----------
tv = rd("stage4A/triangulation.csv"); tv = tv[(tv.contrast == "q01−q00") & (tv.definition == "全勝")].set_index("strategy")
for k, nm in [("S1", "研究者選定"), ("S2", "資料挑出的特徵"), ("S3", "結局的比例"), ("S4", "模型預測的機率"), ("S5", "模型找出的條件")]: has("05", f"| {nm} | {int(tv.n_strata[k])} |", f"表 5.6 {k} 類數")
cpf = rd("stage4A/cluster_profiles.csv").set_index("cluster"); psm = rd("stage4A/ps_summary.csv").set_index("contrast").loc["q01−q00"]; sh = lambda k: psm[f"q{k}_n_a"] / (psm[f"q{k}_n_a"] + psm[f"q{k}_n_c"]) * 100
has("05", f"第一群的原告在 {cpf.loc[1, 'pct_原告勝訴']:.1f}% 的案件中勝訴，第三群則以勝敗互見最多，占 {cpf.loc[3, 'pct_勝敗互見']:.1f}%", "5.7.3 S3")
has("05", f"機率最低的一組只有 {sh(1):.1f}% 的案件是原告有律師，最高的一組有 {sh(5):.1f}%", "5.7.3 S4")
ccl = rd("stage4A/cluster_cells.csv").set_index("cell").cluster; ck.ok("5.7.3 借貸和分割共有物的例子在同一群", ccl["借貸|10萬–50萬|簡易"] == ccl["分割共有物|150萬–500萬|通常"] == 1)
gr = rd("experiments/strata/strata_greedy.csv"); ck.ok("5.7.3 三組比較依序選出案由、程序、專業", sum(list(g.sort_values("step").added_name[1:4]) == ["案由", "程序", "專業"] for _, g in gr.groupby("contrast")) == 3)
has("06", f"01 vs 00 是 −{-tv.adj_diff['S3'] * 100:.1f}，其他四種在 −{-tv.adj_diff[['S1', 'S2', 'S4', 'S5']].min() * 100:.1f} 到 −{-tv.adj_diff[['S1', 'S2', 'S4', 'S5']].max() * 100:.1f} 之間", "6.4.1 S3 的差別")
# ---------- 6.2.2 各案由 ----------
cq = pd.crosstab(M[M.end_year <= 2022].cause_group, M[M.end_year <= 2022].quadrant, normalize="index") * 100
has("06", f"信用卡及消費款是 {cq['00'].max():.1f}%，公司事件只有 {cq['00'].min():.1f}%", "6.2.2 案由的差別"); has("06", f"則以保險事件的 {cq['10'].max():.1f}% 最高", "6.2.2 只有被告有律師最高")
ck.ok("6.2.2 案由名稱與三成的說法", (cq["00"].idxmax(), cq["00"].idxmin(), cq["10"].idxmax()) == ("信用卡及消費款", "公司事件", "保險事件") and set(cq.index[cq["01"] > 30]) == {"分割共有物", "抵押權", "委任"})
# ---------- 最終測試的打亂與檢定、5%、配置類型的換值 ----------
nu = rd("post_test/rules_test_null.csv").same_direction_pct; fi = rd("post_test/rules_test_fisher.csv"); bad = fi[~fi.holm_pass]
has("06", f"打亂 {len(nu):,} 次。打亂之後，平均有 {nu.mean():.1f}% 的規則碰巧同方向，和丟硬幣差不多。最高的一次也只有 {nu.max():.1f}%", "6.3 打亂"); has("06", f"{len(fi)} 條中有 {int(fi.holm_pass.sum())} 條通過。沒有通過的 {len(bad)} 條中，{int((~bad.same_direction).sum())} 條就是方向相反的規則，另外 {int(bad.same_direction.sum())} 條方向相同", "6.3 檢定")
my = fi[(fi.condition == "案由=抵押權") & (fi.target == 10)].iloc[0]; has("06", f"「案由＝抵押權 ⇒ 10」從 {my.frozen_lift_vs_parent:.2f} 倍降到 {my.test_lift_vs_parent:.2f} 倍", "6.3 抵押權"); ck.ok("6.3 抵押權沒有通過檢定，反向的 3 條都沒有通過", not my.holm_pass and not fi[~fi.same_direction].holm_pass.any())
k3, k4 = max(ln[3, "01"], ln[3, "10"]), max(ln[4, "01"], ln[4, "10"]); has("05", f"三項條件的比例是 {k3:.1f}%，四項是 {k4:.1f}%", "5.2.3 5% 換值"); ck.ok("5.2.3 標準 1% 到 9% 都選 3 項，0.1% 以下才選 4 項", k4 < 1 and k3 >= 9 and round(k4, 1) == .1 and ln[5].max() < .1)
ty = rd("robustness/threshold_typology_cells.csv").set_index("min_cell_n"); ck.ok("6.5 第一群占 63% 到 65%、99% 以上案件同群、50 與 1,000 件選出三群", ty.cluster1_share_pct.between(63, 65).all() and ty.same_cluster_cases_pct.min() > 99 and set(ty.index[ty.K_by_rule == 3]) == {50, 1000} and set(ty.K_by_rule) == {2, 3})
wd = rd("stage4B/typology_metrics.csv").set_index("metric").value["ARI（K-means vs Ward）"]; has("06", f"和原本結果的一致程度是 {wd:.3f}", "6.5 Ward")
ck.ok("第六章 6.3 不再使用 80% 判準", "80% 標準" not in TXT["06"] and "比例要 ≥ 80%" not in TXT["05"])
# ---------- S1 到 S5 的設定依據、平衡與結果 ----------
CO4 = ["q01−q00", "q11−q10", "q10−q00", "q11−q01"]; ad = lambda c, st_, d="全勝": tri.loc[(c, d, st_)].adj_diff
for st_, nm in [("S0", "S0 不分層"), ("S1", "S1 主要分層"), ("S2", "S2 換特徵"), ("S3", "S3 結局分群"), ("S4", "S4 傾向分數"), ("S5", "S5 決策樹")]:
    b_ = "**" if st_ == "S1" else ""; has("06", "| " + " | ".join(f"{b_}{x}{b_}" for x in [nm] + [pp(ad(c, st_)) for c in CO4]) + " |", f"表 6.7 {st_}")
df_ = lambda st_: max(abs(round(ad(c, st_) * 100, 1) - round(ad(c, "S1") * 100, 1)) for c in CO4); ck.ok(f"6.4.1 S2、S5 和 S1 的最大差（{df_('S2'):.1f}、{df_('S5'):.1f}）、S4 的 10 vs 00 大 3.1", df_("S2") < 2 and df_("S5") <= 1.0 + 1e-9 and round(ad("q10−q00", "S4") * 100 - ad("q10−q00", "S1") * 100, 1) == 3.1)
ck.ok("6.4.1 五種方式方向都相同", all(len({np.sign(ad(c, f"S{k}")) for k in range(1, 6)}) == 1 for c in CO4))
gg = rd("experiments/strata/strata_greedy.csv"); g1 = gg[gg.contrast == "q01−q00"].set_index("step").adj_diff; su = rd("experiments/strata/strata_subsets.csv").fillna({"strata": ""}); s1_ = su[(su.contrast == "q01−q00") & (su.k == 1) & (su.strata != "cause_group")].adj_diff
has("05", f"第一步加入案由，差距從 {pp(g1[0])} 縮小到 {pp(g1[1])}", "5.7.3 S2"); has("05", f"第二步選程序，差距變成 {pp(g1[2])}。第三步選專業類別，差距是 {pp(g1[3])}", "5.7.3 S2"); ck.ok("5.7.3 其他五個特徵的差距都在 −21 以下", len(s1_) == 5 and s1_.max() < -.21)
need = {c: next((int(r.step) for r in g.sort_values("step").iloc[::-1].itertuples() if r.step and abs(r.change) >= .01), 0) for c, g in gg.groupby("contrast")}; ck.ok(f"5.7.3 只有 10 vs 00 需要第三個特徵，11 vs 10 選金額和案由（{need}）", need["q10−q00"] == 3 and need["q01−q00"] == 2 and need["q11−q01"] < 3 and gg[(gg.contrast == "q11−q10") & (gg.step > 0)].added_name.tolist() == ["金額", "案由"])
kk_ = rd("stage4A/cluster_k_selection.csv").set_index("K").ARI; has("05", f"分成兩群是 {kk_[2]:.3f}，三群是 {kk_[3]:.3f}，四群就掉到 {kk_[4]:.3f}", "5.7.3 S3"); ck.ok("表 5.7 四群以上都不到 0.8", (kk_.loc[4:] < .8).all() and kk_.index.max() == 12)
td = rd("stage4A/tree_depth_selection.csv").set_index("depth"); ck.ok("5.7.3 S5：28 層誤差最小、172 片葉子、20 層以上誤差相差不到 0.001", td.logloss_select.idxmin() == 28 and td.n_leaves[28] == 172 and td.logloss_select.loc[20:].max() - td.logloss_select.min() < .001 and (td.index.min(), td.index.max()) == (2, 30)); ck.ok("5.7.3 樹的第一個問題是損害賠償", "損害賠償" in (ROOT / "stage4A/tree_rules.txt").read_text(encoding="utf-8").split("\n")[0])
bl = rd("stage4A/strata_balance.csv"); bp = bl.pivot(index="strategy", columns="contrast", values="max_abs_smd"); has("05", f"標準化差異高達 {bp.loc['S0', 'q01−q00']:.2f}", "5.7.3 平衡"); has("05", f"最大的差異在 {bp.loc['S1'].min():.2f} 到 {bp.loc['S1'].max():.2f} 之間", "5.7.3 平衡 S1"); has("05", f"S3 的差異仍在 {bp.loc['S3'].min():.2f} 到 {bp.loc['S3'].max():.2f} 之間", "5.7.3 平衡 S3")
ck.ok("5.7.3 平衡：S1 剩下的差異都來自專業類別，S0 的 01 vs 00 是程序，63 個類別", set(bl[bl.strategy == "S1"].max_feature) == {"專業類別"} and bl[(bl.strategy == "S0") & (bl.contrast == "q01−q00")].max_feature.iloc[0] == "程序" and set(bl.n_levels) == {63}); ck.ok("5.7.3 平衡：S4 兩組約 0.1、兩組約 0.5，S2、S5 都小於不分層的六成", all(round(bp.loc["S4", c], 1) == .1 for c in ["q11−q10", "q11−q01"]) and all(round(bp.loc["S4", c], 1) == .5 for c in ["q01−q00", "q10−q00"]) and (bp.loc[["S2", "S5"]] < .6 * bp.loc["S0"]).all().all())
ck.ok("5.7.3 S2 剩下的差異是金額", set(bl[bl.strategy == "S2"].max_feature) == {"金額"})
mh = rd("stage4A/mh_rr.csv").set_index(["contrast", "definition"]).MH_OR; lo_ = rd("stage4A/logit_or.csv"); lo_ = lo_[lo_.model == "A"].set_index(["contrast", "outcome"]).OR
has("06", f"Mantel–Haenszel 勝算比是 {mh['q10−q00', '全勝']:.2f} 和 {mh['q11−q01', '全勝']:.2f}，邏輯斯迴歸是 {lo_['q10−q00', 'defendant_win']:.2f} 和 {lo_['q11−q01', 'defendant_win']:.2f}", "6.4.1 勝算比"); has("06", f"01 vs 00 是 {mh['q01−q00', '全勝']:.2f} 和 {lo_['q01−q00', 'plaintiff_win']:.2f}，11 vs 10 是 {mh['q11−q10', '全勝']:.2f} 和 {lo_['q11−q10', 'plaintiff_win']:.2f}", "6.4.1 勝算比")
has("06", f"Mantel–Haenszel 勝算比是 {mh['q01−q00', '至少部分勝訴']:.2f}，邏輯斯迴歸是 {lo_['q01−q00', 'plaintiff_atleast']:.2f}", "6.4.2 勝算比")
from scipy.stats import hypergeom as _hg
_c = pd.read_parquet(ROOT / "experiments/conditions/B_select.parquet").set_index("condition"); _p, _z = _c.loc["專業=保險"], _c.loc["專業=保險 & 法院=臺北地方法院"]; _pr = _hg.cdf(30, _p.n_z, _p.n10, _z.n_z) - _hg.cdf(7, _p.n_z, _p.n10, _z.n_z)
ck.ok(f"5.4.2 碰巧大多落在 8 到 30 件之間（{_pr * 100:.1f}%）", _pr > .99 and "大多落在 8 到 30 件之間" in TXT["05"])
# ---------- 圖：檔案存在、編號連續、正文有提到 ----------
nfig = 0
for c in sorted(TXT):
    cap = re.findall(r"^!\[圖 ([\dA-G]+)\.(\d+)：[^\]]*\]\(\.\./figures/([^)]+)\)", TXT[c], re.M); nfig += len(cap)
    if not cap: continue
    prose = re.sub(r"^!\[.*$", "", TXT[c], flags=re.M)
    ck.ok(f"[第 {c} 檔] {len(cap)} 張圖：檔案都在、編號連續、正文都有提到", [int(x[1]) for x in cap] == list(range(1, len(cap) + 1)) and all((ROOT / "report/figures" / x[2]).exists() for x in cap)
          and all(re.search(rf"圖 {x[0]}\.{x[1]}(?!\d)", prose) for x in cap))
ck.ok(f"草稿中的圖片語法都有被檢查到（{nfig} 張）", nfig == sum(len(re.findall(r"^!\[", t, re.M)) for t in TXT.values()))
for c in sorted(TXT):
    tb = re.findall(r"^\*\*表 ([\dA-G]+)\.(\d+)：", TXT[c], re.M)
    if not tb or c == "09": continue
    prose = re.sub(r"^\*\*表 .*$", "", TXT[c], flags=re.M)
    ck.ok(f"[第 {c} 檔] {len(tb)} 張表：編號連續、正文都有提到", [int(x[1]) for x in tb] == list(range(1, len(tb) + 1)) and all(re.search(rf"表 {x[0]}\.{x[1]}(?!\d)", prose) for x in tb))
# ---------- 引用：編號制 [1]、[2, 3]、[12, p. 2185] ----------
body = {k: re.sub(r"<!--.*?-->", "", v, flags=re.S) for k, v in TXT.items()}
listed = [int(x) for x in re.findall(r"^\[(\d+)\] ", body["08"], re.M)]
cited = set()
for k, v in body.items():
    if k == "08": continue
    for grp in re.findall(r"\[(\d+(?:, ?\d+)*)(?:, (?:p\. |註 )[^\]]+)?\]", v): cited |= {int(x) for x in grp.split(",")}
ck.ok(f"參考文獻編號從 1 連續到 {len(listed)}", listed == list(range(1, len(listed) + 1)))
ck.ok(f"正文引用的編號都在參考文獻中（{sorted(cited - set(listed)) or '無缺漏'}）", cited <= set(listed))
ck.ok(f"參考文獻每一筆都被正文引用（{sorted(set(listed) - cited) or '無多餘'}）", set(listed) <= cited)
old = [(k, m.group(0)) for k, v in body.items() if k != "08" for m in re.finditer(r"[（(](?:[A-Z][^（）()，,]*|[\u4e00-\u9fff]{2,4})[，,] ?(?:19|20)\d\d[ab]?[）)]|[A-Za-z\u4e00-\u9fff]（(?:19|20)\d\d[ab]?）", v)
       if "轉引自" not in v[m.start():m.end() + 12]]
ck.ok(f"正文沒有殘留作者年份的引用（{old[:3] or '無'}）", not old)
# ---------- 4.7 兩半的組成（99_split_balance.py） ----------
SB = rd("data/split_balance.csv"); q00 = SB[(SB.feature == "代理情形") & (SB.category == "00")].iloc[0]
has("04", f"兩半的比例最多只差 {SB.diff_pp.abs().max():.2f} 個百分點。例如雙方都沒有律師的比例，找規律段是 {q00.find_pct:.2f}%，挑規律段是 {q00.select_pct:.2f}%", "4.7 兩半的組成")
SS = rd("data/split_balance_seeds.csv"); has("04", f"換成 6.6.3 節另外 4 種切法，兩半最多也只差 {SS[SS.seed != 20261216].max_diff_pp.max():.2f} 個百分點", "4.7 其他切法的組成")
ck.report()
