"""v3：複製 v2 02，程式邏輯不變，輸出寫到 v3/experiments/strata。這支程式不讀規則名單，預期結果和 v2 完全相同，最後逐欄比對 v2 的 CSV。

以下為 v2 原說明。分層變數證據：為什麼 4A 用「案由×金額×程序」分層。只用主分析期 2017–2022。

輸入：../data/cases_M.parquet（經 common.load_cases，只回傳 2017–2022）、../data/segments.parquet、
      ../history/v1/stage4A/4A_2_分層方式.csv（只用來確認 contrast 與 v1 一致）
輸出：../experiments/strata/ 下
      cramers_v.csv              各特徵與代理象限 L（M）、結果 W（Mj）的 Cramér's V；主分析期與方案 A、B 各段分別計算
      feature_association.csv    特徵兩兩之間的 Cramér's V（M）
      overlap_amount_procedure.csv、overlap_courttype_procedure.csv　重疊表（件數與列百分比）
      strata_subsets.csv         6 個特徵的 63 種組合各自分層後的 4A 調整後差距、合格層數、涵蓋率（Mj）
      strata_greedy.csv          依「調整後差距變化最大」逐步加入特徵的順序（change-in-estimate；候選須涵蓋率 ≥ 90%）
      balance_smd.csv、balance_summary.csv　分層前後兩組在各特徵的標準化差異（SMD）
執行：python3 02_strata_evidence.py
"""
from itertools import combinations
import numpy as np, pandas as pd
from scipy.stats.contingency import association
from common import ROOT, V1, MAIN, STRATA, CONTRASTS, MIN_STRATUM, load_cases, load_segments, outcome_flags, contrast, \
    Checks, write_csv, read_csv
O = ROOT / "experiments" / "strata"; O.mkdir(parents=True, exist_ok=True)
FEAT = {"cause_group": "案由", "amount_bin": "金額", "procedure": "程序", "court_type": "法院類型", "specialty": "專業", "court": "法院"}
SIX = list(FEAT)
M = load_cases(["case_id", "end_year", "quadrant", "in_Mj", "result"] + SIX)
for plan in "BA":
    M = M.merge(load_segments(plan).rename(columns={"segment": f"seg_{plan}"}), on="case_id", how="left")
for c in SIX:
    M[c] = M[c].astype("category")
J = outcome_flags(M[M.in_Mj])
V = lambda x, y: association(pd.crosstab(x, y).to_numpy(), method="cramer")

# ① Cramér's V：特徵 ↔ L（M）、特徵 ↔ W（Mj）
SAMPLES = [("main", "2017–2022 全部", None, None), ("B_find", "方案 B 找規律", "seg_B", "find"), ("B_select", "方案 B 挑規律", "seg_B", "select"),
           ("A_find", "方案 A 2017–2020", "seg_A", "find"), ("A_select", "方案 A 2021–2022", "seg_A", "select")]
rows = []
for key, lab, col, val in SAMPLES:
    m = M if col is None else M[M[col] == val]; j = J if col is None else J[J[col] == val]
    for f in SIX + ["end_year"]:
        rows.append({"sample": key, "sample_name": lab, "feature": f, "feature_name": FEAT.get(f, "年度"),
                     "V_L": V(m[f], m.quadrant), "V_W": V(j[f], j.result), "n_M": len(m), "n_Mj": len(j)})
cv = write_csv(pd.DataFrame(rows).round(4), O / "cramers_v.csv")
cv = read_csv(O / "cramers_v.csv")

# ② 特徵之間的重疊
rows = [{"f1": a, "f2": b, "V": V(M[a], M[b]) if a != b else 1.0} for a in SIX for b in SIX]
write_csv(pd.DataFrame(rows).round(4), O / "feature_association.csv")
for name, r, c in [("overlap_amount_procedure", "amount_bin", "procedure"), ("overlap_courttype_procedure", "procedure", "court_type")]:
    t = pd.crosstab(M[r], M[c]); pct = t.div(t.sum(axis=1), axis=0) * 100
    out = t.add_prefix("n_").join(pct.round(1).add_prefix("pct_")); out.insert(0, "total", t.sum(axis=1))
    write_csv(out.reset_index(), O / f"{name}.csv")

# ③ 63 種分層組合 × 4 組比較（Mj）
rows = []
for nm, fix, a, c, y, _ in CONTRASTS:
    r0 = contrast(J, a, c, y, None)
    rows.append({"contrast": nm, "outcome": y, "k": 0, "strata": "", "adj_diff": r0["raw_diff"], "coverage_pct": 100.0, "n_strata": 1})
    for k in range(1, 7):
        for st in combinations(SIX, k):
            r = contrast(J, a, c, y, list(st))
            rows.append({"contrast": nm, "outcome": y, "k": k, "strata": "×".join(st), "adj_diff": r["adj_diff"],
                         "coverage_pct": r["coverage_pct"], "n_strata": r["n_strata"]})
sub = pd.DataFrame(rows)
sub["strata_name"] = sub.strata.map(lambda s: "×".join(FEAT[x] for x in s.split("×")) if s else "不分層")
sub["is_main"] = sub.strata == "×".join(STRATA)
write_csv(sub.round(5), O / "strata_subsets.csv")

# ④ change-in-estimate 逐步加入：每一步加入讓調整後差距變動最大的特徵。
#    涵蓋率掉太多時，差距變動來自「比較對象換了」而不是排除干擾，所以候選須讓有律師組涵蓋率 ≥ COV_MIN；
#    變動 < PLATEAU 視為已持平。
COV_MIN, PLATEAU = 90.0, 0.01
key_of = lambda fs: "×".join(x for x in SIX if x in fs)
rows = []
for nm in sub.contrast.unique():
    s = sub[sub.contrast == nm].set_index("strata"); cur = []; prev = s.loc["", "adj_diff"]
    rows.append({"contrast": nm, "step": 0, "added": "", "added_name": "不分層", "strata": "", "adj_diff": prev, "change": np.nan,
                 "coverage_pct": 100.0, "plateau": False})
    for step in range(1, 7):
        cand = {f: s.loc[key_of(cur + [f])] for f in SIX if f not in cur and s.loc[key_of(cur + [f]), "coverage_pct"] >= COV_MIN}
        if not cand:
            break
        f = max(cand, key=lambda f: abs(cand[f].adj_diff - prev)); cur.append(f); r = cand[f]
        rows.append({"contrast": nm, "step": step, "added": f, "added_name": FEAT[f], "strata": key_of(cur), "adj_diff": r.adj_diff,
                     "change": r.adj_diff - prev, "coverage_pct": r.coverage_pct, "plateau": abs(r.adj_diff - prev) < PLATEAU})
        prev = r.adj_diff
greedy = write_csv(pd.DataFrame(rows).round(5), O / "strata_greedy.csv")

# ⑤ 平衡檢查：分層前（全部）與分層後（合格層，對照組權重＝該層有律師組件數／對照組件數）的 SMD
#    門檻 0.1：傾向分數研究常用的慣例（Normand et al., 2001；Austin, 2009）；另有較寬鬆的 0.25（Rubin, 2001；Stuart, 2010）
BAL = SIX + ["end_year"]
X = pd.get_dummies(J[BAL].astype(str), prefix_sep="=").astype(float)
rows = []
for nm, fix, a, c, y, _ in CONTRASTS:
    d = J[J.quadrant.isin([a, c])]
    key = d[STRATA].astype(str).agg("|".join, axis=1)
    cnt = pd.crosstab(key, d.quadrant); ok = cnt.index[(cnt[a] >= MIN_STRATUM) & (cnt[c] >= MIN_STRATUM)]
    ta, tc = (d.quadrant == a).to_numpy(), (d.quadrant == c).to_numpy(); el = key.isin(ok).to_numpy()
    w = key.map((cnt[a] / cnt[c])).to_numpy()
    x = X.loc[d.index].to_numpy()
    pa0, pc0 = x[ta].mean(0), x[tc].mean(0)
    sd = np.sqrt((pa0 * (1 - pa0) + pc0 * (1 - pc0)) / 2)
    pa1 = x[ta & el].mean(0); pc1 = (x[tc & el] * w[tc & el, None]).sum(0) / w[tc & el].sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        s0 = np.where(sd > 0, (pa0 - pc0) / sd, 0.0); s1 = np.where(sd > 0, (pa1 - pc1) / sd, 0.0)
    for col, b, af, p1, p2 in zip(X.columns, s0, s1, pa0, pc0):
        var, lev = col.split("=", 1)
        rows.append({"contrast": nm, "variable": var, "variable_name": FEAT.get(var, "年度"), "level": lev, "in_strata": var in STRATA,
                     "p_a": p1, "p_c": p2, "smd_before": b, "smd_after": af})
bal = pd.DataFrame(rows); write_csv(bal.round(5), O / "balance_smd.csv")
bs = (bal.assign(ab=bal.smd_before.abs(), aa=bal.smd_after.abs())
      .groupby(["contrast", "variable", "variable_name", "in_strata"], sort=False)
      .agg(levels=("level", "size"), max_abs_before=("ab", "max"), max_abs_after=("aa", "max"),
           n_over_01_before=("ab", lambda v: int((v > .1).sum())), n_over_01_after=("aa", lambda v: int((v > .1).sum()))).reset_index())
write_csv(bs.round(4), O / "balance_summary.csv")

pd.set_option("display.width", 220)
print(cv[cv["sample"] == "main"][["feature_name", "V_L", "V_W"]].to_string(index=False))
print(pd.read_csv(O / "strata_greedy.csv", encoding="utf-8-sig")[["contrast", "step", "added", "adj_diff", "change", "coverage_pct", "plateau"]].round(4).to_string(index=False))
print(bs[~bs.in_strata].round(3).to_string(index=False))

# ---------- 一致性檢查 ----------
ck = Checks()
ck.ok("只用 2017–2022（沒有讀到 2023–2025）", (M.period == MAIN).all() and M.end_year.between(2017, 2022).all())
ck.ok("M 主分析期 713,878 件、資料段全部對上", len(M) == 713_878 and M.seg_B.isin(["find", "select"]).all() and M.seg_A.isin(["find", "select"]).all())
v1 = read_csv(V1 / "stage4A/4A_2_分層方式.csv")
LAB = {"不分層": "", "只分案由": "cause_group", "只分金額": "amount_bin", "只分程序": "procedure", "只分法院": "court",
       "案由×金額×程序（主）": "×".join(STRATA)}
ss = sub.set_index(["contrast", "strata"])
dev = [abs(ss.loc[(r.比較, LAB[r.分層]), "adj_diff"] - r.差距) for r in v1.itertuples() if r.分層 in LAB]
ck.ok(f"contrast 與 v1 4A_2 一致（{len(dev)} 格，誤差 < 6e-5）", len(dev) == 24 and max(dev) < 6e-5)
rest = v1[v1.分層 == "再加法院"]
dev2 = [abs(contrast(J, a, c, y, STRATA + ["court"])["adj_diff"] - rest[rest.比較 == nm].差距.iloc[0]) for nm, _, a, c, y, _ in CONTRASTS]
ck.ok("「再加法院」也與 v1 一致", max(dev2) < 6e-5)
ref = {"cause_group": (.304, .476), "amount_bin": (.329, .212), "procedure": (.379, .207), "court_type": (.458, .240),
       "specialty": (.139, .126), "court": (.083, .128), "end_year": (.021, .039)}
mv = cv[cv["sample"] == "main"].set_index("feature")
ck.ok("Cramér's V 與先前現場計算一致（±0.001）", all(abs(mv.loc[f, "V_L"] - l) < .001 and abs(mv.loc[f, "V_W"] - w) < .001 for f, (l, w) in ref.items()))
ck.ok("63 種組合 × 4 組比較（＋不分層）", len(sub) == 64 * 4)
ck.ok("分層變數在合格層內完全平衡（SMD＝0）", bal[bal.in_strata].smd_after.abs().max() < 1e-9)
from common import same_as_v2
same_as_v2("experiments/strata", ck)
ck.report()
