"""例子對帳：第三到第六章的舉例，從資料重新算出數字，檢查是否和草稿的文字相同。

96 檢查結果表的數字，這支程式檢查說明用的例子（臺北保險規則、分層的例子等）。

輸入：../report/draft/03_problem.md、04_data.md、05_method.md、06_results.md，../../data/cases_M.parquet，../data/segments.parquet，
      ../experiments/conditions/B_*.parquet，../experiments/plan_B/，../final_test/test_rules.csv，../stage4B/typology_cells.csv
輸出：螢幕（PASS／FAIL 清單）
執行：python3 98_check_report_examples.py
"""
import numpy as np, pandas as pd
from common import ROOT, V1, MIN_STRATUM, CONTRASTS, Checks, read_csv, outcome_flags, strat_est
from rules import fisher_one_sided

D = ROOT / "report/draft"; T = {c: (D / f).read_text(encoding="utf-8") for c, f in [("03", "03_problem.md"), ("04", "04_data.md"), ("05", "05_method.md"), ("06", "06_results.md")]}; ck = Checks()


def has(c, s, d): ck.ok(f"[{c}] {d}：{s[:70]}", s in T[c])


def sci(p):
    e = int(np.floor(np.log10(p))); return f"{p / 10 ** e:.1f} \\times 10^{{{e}}}"


sg = lambda v, d=1: (f"+{v:.{d}f}" if v >= 0 else f"−{-v:.{d}f}")
CN = {s: pd.read_parquet(ROOT / f"experiments/conditions/B_{s}.parquet").set_index("condition") for s in ["find", "select", "find_a", "find_b"]}
F, S, FA, FB = CN["find"], CN["select"], CN["find_a"], CN["find_b"]
A, INS, TPE = "專業=保險 & 法院=臺北地方法院", "專業=保險", "法院=臺北地方法院"; pct = lambda c, k, q="10": c.loc[k, f"n{q}"] / c.loc[k, "n_z"] * 100
tot = lambda c, q: c[c.features == "案由"][f"n{q}"].sum() / c[c.features == "案由"].n_z.sum() * 100
E = pd.read_parquet(ROOT / "experiments/plan_B/E3_rules.parquet"); E["target"] = E.target.astype(str).str.zfill(2); R = E.set_index(["condition", "target"])
# ---------- 5.2 ----------
c = "專業=消費 & 法院=臺南地方法院"
has("05", f"在找規律段只有 {F.n_z[c]} 件。把找規律段隨機分成兩半後，前一半的 {FA.n_z[c]} 件中有 {FA.n10[c]} 件只有被告有律師，比例是 {pct(FA, c):.1f}%，約為全部案件的 {pct(FA, c) / tot(FA, '10'):.0f} 倍", "5.2.2 消費臺南")
ck.ok("[05] 5.2.2 消費臺南後一半 37 件中 0 件", FB.n_z[c] == 37 and FB.n10[c] == 0 and "後一半的 37 件中卻一件都沒有" in T["05"])
has("05", f"「專業＝醫療」有 {F.n_z['專業=醫療']} 件，前一半的比例是 {pct(FA, '專業=醫療'):.1f}%，後一半是 {pct(FB, '專業=醫療'):.1f}%，兩半都遠高於全部案件的 {tot(F, '10'):.1f}%", "5.2.2 醫療")
a, i, t = pct(F, A), pct(F, INS), pct(F, TPE)   # 臺北保險的比例，第三章的例子還會用到
# 5.2.3 嘉義的例子（修正 5 之後，每一層都至少 300 件）
CY, MID, AB, ABC = "法院=嘉義地方法院", "金額=50萬–150萬", "金額=50萬–150萬 & 法院=嘉義地方法院", "法院=嘉義地方法院 & 程序=通常 & 金額=50萬–150萬"
key = lambda s: " & ".join(sorted(s.split(" & "))); FK = F.rename(index=key); g = lambda k, q="01": pct(FK, key(k), q); nn = lambda k: FK.n_z[key(k)]
has("05", f"「法院＝嘉義地方法院 ∧ 金額＝50 萬到 150 萬」有 {nn(AB):,} 件，只有原告有律師的比例是 {g(AB):.1f}%。它的兩個父條件是「法院＝嘉義地方法院」的 {g(CY):.1f}% 和「金額＝50 萬到 150 萬」的 {g(MID):.1f}%，分別高出 {int(g(AB) - g(CY))} 和 {int(g(AB) - g(MID))} 個百分點以上", "5.2.3 嘉義兩項")
has("05", f"三項條件有 {nn(ABC):,} 件，比例是 {g(ABC):.1f}%，相差不到 1 個百分點", "5.2.3 嘉義三項"); ck.ok("[05] 嘉義每一層都至少 300 件，三項只差不到 1 個百分點", min(nn(AB), nn(ABC)) >= 300 and abs(g(ABC) - g(AB)) < 1)
has("05", f"本來就有 {nn(ABC) / nn(AB) * 100:.1f}% 走通常程序", "5.2.3 嘉義通常程序"); has("05", f"從 {g(AB, '10'):.1f}% 變成 {g(ABC, '10'):.1f}%，幾乎沒有改變", "5.2.3 嘉義 10")
ck.ok("[05] 嘉義兩項是逐年穩健的規則", bool(read_csv(ROOT / "experiments/plan_B/E5_rule_eval.csv", dtype={"target": str}).query("condition == @AB and target == '01'").robust.iloc[0]))
has("05", f"例如「專業＝保險 ∧ 法院＝臺北地方法院 ∧ 程序＝通常」只有 {F.n_z['程序=通常 & 專業=保險 & 法院=臺北地方法院']} 件", "5.2.4 不到 300 件")
# ---------- 第三章、第四章 ----------
rr = lambda par: (r10 + .5) / (nz * F.n10[par] / F.n_z[par] + .5); r10, nz = F.n10[A], F.n_z[A]
has("03", f"有 {nz} 件，其中 {r10} 件只有被告有律師。所有保險案件中，這個比例是 {i:.2f}%", "3.2 倍數"); has("03", f"應該約有 {nz * i / 100:.1f} 件，實際卻有 {r10} 件，所以倍數是（{r10} ＋ 0.5）÷（{nz * i / 100:.1f} ＋ 0.5）＝ {rr(INS):.2f}", "3.2 倍數")
has("03", f"和「專業＝保險」相比是 {rr(INS):.2f} 倍，和「法院＝臺北地方法院」相比是 {rr(TPE):.2f} 倍", "3.2 最佳父條件"); ck.ok("[03] Δ 的簡化例子：0.8×(−10)+0.2×5＝−7", .8 * -10 + .2 * 5 == -7)
less = [1 - b_ / a_ for a_, b_ in [(100462, 86483), (9487, 8374), (5978, 5599)]]; has("04", f"大約少 {min(less) * 100:.0f}% 到 {max(less) * 100:.0f}%", "4.4 和官方統計的差別")
# ---------- 5.3 ----------
w = F[(F.k <= 3) & (F.n_z >= 300)].k.value_counts()
has("05", f"一項條件 {w[1]} 個、兩項 {w[2]} 個、三項 {w[3]:,} 個，共 {w.sum():,} 個條件", "5.3 條件數")
r = F.loc[A]; has("05", f"在找規律段有 {r.n_z} 件，其中雙方都沒有律師的有 {r.n00} 件，只有原告有律師的有 {r.n01} 件，只有被告有律師的有 {r.n10} 件，雙方都有律師的有 {r.n11} 件", "5.3 四種件數")
N = F[F.features == "案由"].n_z.sum(); has("05", f"{r.n10} ÷ {N:,}，約 {r.n10 / N * 100:.3f}%。如果把門檻設為 0.1%，就要有至少 {int(np.ceil(N * .001))} 件", "5.3 支持度")
# ---------- 5.4：表 5.1、表 5.2、檢定與校正 ----------
vc = E.value_class.value_counts(); V = {"1. 不是冗餘": "冗餘", "2. 明顯": "近獨立", "3. 有新資訊": "由父條件解釋", "4. 挑規律段件數足夠": "明顯且有新資訊（挑規律段件數不足）", "5. 挑規律段同方向": "明顯且有新資訊（挑規律段反轉）", "6. 通過統計檢定": "明顯且有新資訊（挑規律段未通過檢定）", "全部通過": "有研究價值"}
EX = {"1. 不是冗餘": ("案由=信用卡及消費款 & 專業=一般", "01"), "2. 明顯": ("程序=簡易", "10"), "3. 有新資訊": ("專業=一般 & 法院類型=簡易庭", "01"), "4. 挑規律段件數足夠": ("案由=保險事件 & 法院類型=簡易庭", "01"),
      "5. 挑規律段同方向": ("案由=借貸 & 法院類型=簡易庭 & 法院=新北地方法院", "10"), "6. 通過統計檢定": ("專業=其他專業", "10"), "全部通過": (A, "10")}
for k, v in V.items():
    cc, q = EX[k]; has("05", f"| {k} | {vc[v]:,} | {cc.replace(' & ', ' ∧ ').replace('=', '＝')} ⇒ {q} |", "表 5.1"); ck.ok(f"[05] 表 5.1 例子的分類正確（{k}）", R.value_class[(cc, q)] == v)
x = lambda k: R.loc[EX[k]]
has("05", f"兩個條件都是 {F.n_z['案由=信用卡及消費款']:,} 件", "表 5.1 冗餘"); ck.ok("[05] 信用卡全為一般案件", F.n_z["案由=信用卡及消費款"] == F.n_z["案由=信用卡及消費款 & 專業=一般"])
has("05", f"提升度 {x('2. 明顯').lift:.2f}，和全部案件幾乎一樣", "表 5.1 近獨立"); has("05", f"提升度 {x('3. 有新資訊').lift:.2f} 看似特別，但和「法院類型＝簡易庭」相比是 {x('3. 有新資訊').lift_vs_parent:.2f} 倍", "表 5.1 父條件")
ck.ok("[05] 表 5.1 最佳父條件是簡易庭", x("3. 有新資訊").best_parent == "法院類型=簡易庭"); ck.ok("[05] 表 5.1 挑規律段不到 300 件", x("4. 挑規律段件數足夠").sel_n_z < 300 and x("4. 挑規律段件數足夠").n_z == 315)
y = x("5. 挑規律段同方向"); has("05", f"找規律段是 {y.lift_vs_parent:.2f} 倍，挑規律段變成 {y.sel_lift_vs_parent:.2f} 倍", "表 5.1 反轉"); y = x("6. 通過統計檢定"); has("05", f"挑規律段是 {y.sel_lift_vs_parent:.2f} 倍，但件數少，校正後的 p 值是 {y.sel_p_holm:.3f}", "表 5.1 檢定")
s, p = S.loc[A], S.loc[INS]; on, oz = p.n10 - s.n10, p.n_z - s.n_z
for lab, m_, n_ in [("臺北地方法院", s.n10, s.n_z), ("其他法院", on, oz), ("合計", p.n10, p.n_z)]: has("05", f"| {lab} | {m_} | {n_ - m_:,} | {n_:,} | {m_ / n_ * 100:.1f}% |", "表 5.2")
ck.ok("[05] 預期約 18 件", round(s.n_z * p.n10 / p.n_z) == 18); p1, p2 = [fisher_one_sided(s.n10, s.n_z, S.n10[c], S.n_z[c], True) for c in [INS, TPE]]
has("05", f"和「專業＝保險」比較的 p 值是 ${sci(p1)}$，和「法院＝臺北地方法院」比較的 p 值是 ${sci(p2)}$", "5.4.2 兩個 p 值"); ck.ok("[05] 最大的 p 值和規則表相同", np.isclose(max(p1, p2), R.sel_p[(A, "10")], rtol=1e-6))
G = E[E.sel_in_family].sort_values("sel_p").reset_index(drop=True); rk = lambda cq: G.index[(G.condition == cq[0]) & (G.target == cq[1])][0] + 1; m = len(G)
has("05", f"排在第 {rk((A, '10'))} 位，要乘以 {m} − {rk((A, '10'))} ＋ 1 ＝ {m - rk((A, '10')) + 1}。校正後是 ${sci(R.sel_p_holm[(A, '10')])}$", "5.4.2 Holm 通過")
o = ("專業=其他專業", "10"); has("05", f"挑規律段的 {R.sel_n_z[o]} 件中有 {R.sel_o[o]} 件，約是預期的 2 倍，p 值是 {R.sel_p[o]:.4f}", "5.4.2 其他專業"); has("05", f"它排在第 {rk(o)} 位，要乘以 {m - rk(o) + 1}，校正後變成 {R.sel_p_holm[o]:.3f}", "5.4.2 Holm 沒通過"); ck.ok("[05] 424 × 0.05 約 21", round(m * .05) == 21)
# ---------- 5.5 ----------
L1, L2 = "案由=借貸 & 金額=10萬以下", "案由=借貸 & 程序=小額"; b = [c for c in F.index[F.k == 3] if set(c.split(" & ")) == {"案由=借貸", "金額=10萬以下", "程序=小額"}][0]; I = F.n_z[b]; Jc = I / (F.n_z[L1] + F.n_z[L2] - I)
fill = {"@@I@@": f"{I:,}", "@@J@@": f"{Jc:.3f}"}; has("05", f"分別有 {F.n_z[L1]:,} 件和 {F.n_z[L2]:,} 件，同時符合的有 {I:,} 件，Jaccard 係數是 {Jc:.3f}", "5.5.1 合併")
DD = pd.read_parquet(ROOT / "experiments/plan_B/E4_dedup_clusters.parquet"); DD["target"] = DD.target.astype(str).str.zfill(2); nm = DD.set_index("rule_id").condition
rep = lambda c, q: nm[DD.cluster_rep[(DD.condition == c) & (DD.target == q)].iloc[0]]
ck.ok("[05] 借貸小額併入借貸 10 萬以下，[06] 小額併入 10 萬以下", rep(L2, "10") == L1 and rep("程序=小額", "01") == "金額=10萬以下")
w_ = ("案由=委任", "10"); has("05", f"在找規律段是 {R.lift_vs_parent[w_]:.2f} 倍，在挑規律段只剩 {R.sel_lift_vs_parent[w_]:.2f} 倍", "5.5.2 委任")
# ---------- 5.6：表 5.3 ----------
M = pd.read_parquet(V1 / "data/cases_M.parquet", columns=["case_id", "end_year", "quadrant", "cause_group", "amount_bin", "procedure", "specialty", "court", "in_Mj", "result"]); Z = M[M.end_year <= 2022]; T2 = M[M.end_year >= 2023]


def yearly(par, sub):
    g, h = Z[par(Z)], Z[par(Z) & sub(Z)]; n, o_ = h.groupby("end_year").size(), (h.quadrant == "10").groupby(h.end_year).sum(); pp = (g.quadrant == "10").groupby(g.end_year).mean()
    return (o_ + .5) / (n * pp + .5), o_ / n * 100


ya, _ = yearly(lambda d: d.specialty == "保險", lambda d: d.court == "臺北地方法院"); yb, pb = yearly(lambda d: d.cause_group == "買賣", lambda d: d.court == "桃園地方法院")
for key, v, rule in [("@@YA@@", ya, "專業＝保險 ∧ 法院＝臺北地方法院 ⇒ 10"), ("@@YB@@", yb, "案由＝買賣 ∧ 法院＝桃園地方法院 ⇒ 10")]: fill[key] = " | ".join(f"{q:.2f}" for q in v); has("05", f"| {rule} | {fill[key]} |", "表 5.3")
ck.ok(f"[05] 臺北保險每年都在 2.8 倍以上（{ya.min():.3f}）", ya.min() >= 2.8 and "六年都在 2.8 倍以上" in T["05"]); ck.ok("[05] 買賣桃園只有三年大於 1，2019 年 16.5%", (yb > 1).sum() == 3 and round(pb[2019], 1) == 16.5 and pb.drop(2019).max() < 5.1)
ev = read_csv(ROOT / "experiments/plan_B/E5_rule_eval.csv"); ck.ok("[05] 逐年檢查只排除買賣桃園", ev[~ev.robust].condition.tolist() == ["案由=買賣 & 法院=桃園地方法院"])
TR = read_csv(ROOT / "final_test/test_rules.csv"); TR = TR[TR.set == "v3 B（主要）"]; u = TR[(TR.condition == A) & (TR.target == 10)].iloc[0]; has("05", f"結果在新資料的 {u.test_n_z} 件中是 {u.test_lift_vs_parent:.2f} 倍", "5.6.2 臺北保險")
# ---------- 5.7：表 5.5 ----------
KY = ["cause_group", "amount_bin", "procedure"]; Jz = Z[Z.in_Mj.astype(bool)]


def strata(q1, win):
    d = Jz[Jz.quadrant.isin(["00", q1])]; g = d.assign(w=win(d)).groupby(KY + ["quadrant"], observed=True).w.agg(["sum", "count"]).unstack("quadrant"); return g


g = strata("01", lambda d: d.result == "原告勝訴"); ok = (g[("count", "00")] >= MIN_STRATUM) & (g[("count", "01")] >= MIN_STRATUM); tn = g[("count", "01")][ok].sum(); rows = []
for k, lab in [(("損害賠償", "50萬–150萬", "通常"), "損害賠償、50 萬到 150 萬、通常程序"), (("所有權及占有", "50萬–150萬", "通常"), "所有權及占有、50 萬到 150 萬、通常程序"), (("分割共有物", "50萬–150萬", "通常"), "分割共有物、50 萬到 150 萬、通常程序")]:
    q = g.loc[k]; pa, pc, na = q[("sum", "01")] / q[("count", "01")] * 100, q[("sum", "00")] / q[("count", "00")] * 100, q[("count", "01")]; rows.append(f"| {lab} | {int(na):,} | {pa:.1f}% | {pc:.1f}% | {sg(pa - pc)} | {na / tn * 100:.1f}% |")
fill["@@STR@@"] = "\n".join(rows); has("05", fill["@@STR@@"], "表 5.5"); has("05", f"占 {int(ok.sum())} 層總件數 {int(tn):,} 件的 7.0%", "5.7.2 權重"); q = g.loc[("公用事業費用", "10萬以下", "小額")]; has("05", f"沒有律師的有 {int(q[('count', '00')]):,} 件，有律師的只有 {int(q[('count', '01')])} 件", "5.7.2 不合格層")
seg = pd.read_parquet(ROOT / "data/segments.parquet", columns=["case_id", "seg_B"]); fz = Jz.merge(seg, on="case_id"); fz = fz[(fz.seg_B == "find") & (fz.quadrant == "00")]; hw = (fz.result == "原告勝訴").groupby([fz.cause_group.astype(str), fz.amount_bin.astype(str)]).mean() * 100
has("05", f"「信用卡及消費款、10 萬到 50 萬」的原告全勝率是 {hw['信用卡及消費款', '10萬–50萬']:.1f}%", "5.7.4"); has("05", f"「租賃、10 萬以下」是 {hw['租賃', '10萬以下']:.1f}%", "5.7.4")
ck.ok("[06] 難案例子的分類", 20 < hw["損害賠償", "50萬–150萬"] < 80 and all(hw["信用卡及消費款", a_] >= 80 for a_ in ["10萬以下", "10萬–50萬", "50萬–150萬"]))
TC = read_csv(ROOT / "stage4B/typology_cells.csv").set_index("cell"); z = TC.loc["信用卡及消費款|10萬–50萬|簡易"]; has("05", f"這一格有 {z.n:,} 件，{z.p00 * 100:.1f}% 雙方都沒有律師", "5.8"); z = TC.loc["分割共有物|150萬–500萬|通常"]; has("05", f"有 {z.n:,} 件，只有原告有律師的占 {z.p01 * 100:.1f}%，雙方都沒有律師的只占 {z.p00 * 100:.1f}%", "5.8")
ck.ok("[05] 5.8 兩格在不同群", TC.cluster["信用卡及消費款|10萬–50萬|簡易"] != TC.cluster["分割共有物|150萬–500萬|通常"])
# ---------- 第六章 ----------
has("06", f"從 5,048 條中排除了 {len(E) - m:,} 條", "6.2.1"); has("06", f"挑規律段的 {R.sel_n_z[o]} 件中有 {R.sel_o[o]} 件只有被告有律師，預期約有 {R.sel_n_z[o] * tot(S, '10') / 100:.0f} 件", "6.2.1 其他專業")
ck.ok("[06] 分割共有物每 100 件約 40 件、信用卡每 1,000 件不到 5 件、全部約 8 與 82", round(pct(F, "案由=分割共有物", "01")) == 40 and pct(F, "案由=信用卡及消費款", "01") * 10 < 5 and round(tot(F, "01")) == 8 and round(tot(F, "01") * 10) == 82)
has("06", f"約為全部案件的 {R.lift[(INS, '10')]:.2f} 倍", "6.2.2 保險"); sh = lambda d, f_, q: (d[f_(d)].quadrant == q).mean() * 100; lo = lambda d: d.amount_bin == "10萬以下"; kl = lambda d: lo(d) & (d.court == "基隆地方法院")
has("06", f"全國 10 萬元以下的案件有 {sh(Z, lo, '01'):.2f}% 只有原告有律師，基隆地方法院只有 {sh(Z, kl, '01'):.2f}%", "6.3 基隆"); has("06", f"全國是 {sh(T2, lo, '01'):.2f}%，基隆是 {sh(T2, kl, '01'):.2f}%", "6.3 基隆新年份"); md = lambda d: d.specialty == "醫療"; has("06", f"兩段期間的比例是 {sh(Z, md, '10'):.1f}% 和 {sh(T2, md, '10'):.1f}%", "6.3 醫療")
h = strata("10", lambda d: d.result == "原告敗訴").loc[("損害賠償", "10萬–50萬", "簡易")]; a0, a1 = h[("sum", "00")] / h[("count", "00")] * 100, h[("sum", "10")] / h[("count", "10")] * 100
has("06", f"被告沒有律師的 {int(h[('count', '00')]):,} 件中，被告全勝的比例是 {a0:.1f}%。被告有律師的 {int(h[('count', '10')]):,} 件中，比例是 {a1:.1f}%，相差 {a1 - a0:.1f} 個百分點", "6.4.1 分層例子")
k2 = ("所有權及占有", "50萬–150萬", "通常"); h = strata("01", lambda d: d.result.isin(["原告勝訴", "勝敗互見"])); rt = lambda t_, q: t_[("sum", q)] / t_[("count", q)] * 100
f1, f0, p1_, p0_ = rt(g, "01"), rt(g, "00"), rt(h, "01"), rt(h, "00")
has("06", f"原告有律師的勝訴比例是 {f1[k2]:.1f}%，沒有律師的是 {f0[k2]:.1f}%，有律師的低了 {f0[k2] - f1[k2]:.1f} 個百分點。改成至少部分勝訴，有律師的是 {p1_[k2]:.1f}%，沒有律師的是 {p0_[k2]:.1f}%，有律師的反而高了 {p1_[k2] - p0_[k2]:.1f} 個百分點", "6.4.2 換定義")
has("06", f"{int(ok.sum())} 個合格層中，有 {int(((f1 < f0) & (p1_ > p0_) & ok).sum())} 層是這樣的情形", "6.4.2 反轉層數")
z = TC.loc["借貸|10萬以下|小額"]; has("06", f"{z.n:,} 件中有 {z.p00 * 100:.1f}% 雙方都沒有律師", "6.5"); ck.ok("[06] 借貸小額是第一群最大的一格", TC[TC.cluster == 1].n.idxmax() == "借貸|10萬以下|小額"); z = TC.loc["損害賠償|150萬–500萬|通常"]; has("06", f"{z.n:,} 件中只有 {z.p00 * 100:.1f}% 雙方都沒有律師，雙方都有律師的占 {z.p11 * 100:.1f}%", "6.5")
ck.ok("[06] 重疊 0.7 等於至少 42 條相同", 42 / (100 - 42) >= .7 > 41 / (100 - 41)); has("06", f"「案由＝票據 ⇒ 01」的 {R.lift_vs_parent[('案由=票據', '01')]:.2f} 倍", "6.6.2 票據")
ap = (D / "09_appendix.md").read_text(encoding="utf-8").split("\n"); core = lambda c_, q: [l for l in ap if f"| {c_} | {q} |" in l][0].rstrip(" |").endswith("✓")
ck.ok("[06] 核心規則的例子", core("案由＝分割共有物", "01") and core("專業＝醫療", "10") and core("專業＝保險 ∧ 法院＝臺北地方法院", "10") and not core("案由＝租賃 ∧ 法院類型＝地方法院", "01"))
# ---------- 6.4.1：逐年差距（2017–2022 的範圍與新年份），由案件資料重算，並和 post_test 的結果檔比對 ----------
JY = outcome_flags(M[M.in_Mj.astype(bool)].copy()); JY["cell"] = JY[KY].astype(str).agg("|".join, axis=1)
YR = {nm_: {y: strat_est(d, a_, c_, y_, "cell")["adj_diff"] * 100 for y, d in JY.groupby("end_year")} for nm_, _, a_, c_, y_, _ in CONTRASTS}
yg = read_csv(ROOT / "post_test/yearly_4A.csv"); yg = yg[yg.definition == "全勝"]; ck.ok("[06] 重算的逐年差距＝post_test/yearly_4A.csv", len(yg) == 36 and all(abs(YR[r.contrast][r.year] - r.adj_diff * 100) < .01 for r in yg.itertuples()))
rg = {k: (min(v[y] for y in range(2017, 2023)), max(v[y] for y in range(2017, 2023))) for k, v in YR.items()}; nw = {k: [v[y] for y in (2023, 2024, 2025)] for k, v in YR.items()}
for k, pre in [("q11−q01", "過去六年在"), ("q10−q00", "過去在"), ("q01−q00", "過去在")]: has("06", f"{pre} {sg(rg[k][0])} 到 {sg(rg[k][1])} 之間，新的三年是 {sg(nw[k][0])}、{sg(nw[k][1])} 和 {sg(nw[k][2])}", f"6.4.1 逐年 {k}")
ck.ok("[06] 11 vs 01、11 vs 10 的新年份都在範圍內", all(round(rg[k][0], 1) <= round(v, 1) <= round(rg[k][1], 1) for k in ["q11−q01", "q11−q10"] for v in nw[k]))
ck.ok("[06] 10 vs 00 後兩年大於過去每一年，第一年在範圍內", all(v > rg["q10−q00"][1] for v in nw["q10−q00"][1:]) and nw["q10−q00"][0] <= rg["q10−q00"][1])
Y1 = {nm_: [strat_est(d, a_, c_, y_, "cell", 1)["adj_diff"] * 100 for _, d in JY.groupby("end_year")] for nm_, _, a_, c_, y_, _ in CONTRASTS}; z_ = Y1["q01−q00"][6:]
has("06", f"01 vs 00 在新的三年是 {sg(z_[0])}、{sg(z_[1])} 和 {sg(z_[2])}，一樣逐年擴大", "6.4.1 不限制件數"); ck.ok("[06] 不限制件數時，被告端的新年份都不小於過去的最小值，01 vs 00 每年超出範圍", all(min(Y1[k][6:]) >= min(Y1[k][:6]) for k in ["q10−q00", "q11−q01"]) and max(z_) < min(Y1["q01−q00"][:6]))
ck.ok("[06] 01 vs 00 每年超出範圍而且逐年擴大", rg["q01−q00"][0] > nw["q01−q00"][0] > nw["q01−q00"][1] > nw["q01−q00"][2])
TF = read_csv(ROOT / "final_test/test_4A.csv"); TF = TF[(TF.strategy == "S1") & (TF.definition == "全勝")].set_index("contrast"); ck.ok("[06] 01 vs 00 合計擴大一倍以上、10 vs 00 合計小於過去每一年", TF.adj_diff["q01−q00"] / TF.frozen_adj_diff["q01−q00"] > 2 and TF.frozen_adj_diff["q10−q00"] * 100 < rg["q10−q00"][0])
has_ap = lambda s_, d_: ck.ok(f"[附錄] {d_}：{s_[:60]}", s_ in "\n".join(ap)); TFp = TF.adj_diff * 100; has_ap(f"被告端的兩組比較是 {sg(TFp['q10−q00'])} 和 {sg(TFp['q11−q01'])}，都通過。原告端的 11 vs 10 是 {sg(TFp['q11−q10'])}，通過。原告端的 01 vs 00 是 {sg(TFp['q01−q00'])}，沒有通過", "附錄 E 判定")
vd = read_csv(ROOT / "final_test/verdict.csv"); ck.ok("[附錄] 判定和 verdict.csv 相同", vd["pass"].tolist() == [True, True, True, False, True])
ck.ok("正文（第一到七章）不再使用 10 與 5 個百分點的判準", not any(w_ in (D / f_).read_text(encoding="utf-8") for f_ in ["01_introduction.md", "05_method.md", "06_results.md", "07_conclusion.md"] for w_ in ["事先設定的 10 個", "事先設定的 5 個", "至少 10 個百分點", "5 個百分點以內", "超出事先設定"]))
if __name__ == "__main__":
    import sys
    if "--fill" in sys.argv:      # 只在草稿還有 @@ 佔位符時使用
        for c, f_ in [("05", "05_method.md"), ("06", "06_results.md")]:
            s_ = T[c]
            for k, v in fill.items(): s_ = s_.replace(k, v)
            (D / f_).write_text(s_, encoding="utf-8")
        print("已填入佔位符，請再執行一次檢查")
    else: ck.report()
