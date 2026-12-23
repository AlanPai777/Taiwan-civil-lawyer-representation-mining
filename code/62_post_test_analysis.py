"""v3：複製 v2 62，程式邏輯不變，輸入改讀 v3 的最終測試與 4A 結果。不讀規則名單，預期和 v2 完全相同，最後逐欄比對。

以下為 v2 原說明。測試後探索分析（WP5 之後，事後加做）：信賴區間判法、逐年 4A、E-value。

最終測試（60_final_test.py）已執行且結果已提交；本程式**不改變**任何凍結內容與判定結果，只做檢討：
  ① 信賴區間判法：A1–A4 改用 95% 信賴區間判斷（A1、A2 下界 ≥ +10；A3、A4 整個區間在 ±5 內），與登記的點估計判法並列。
     另算「臨界界線」：信賴區間判法下，剛好會通過的界線是多少。
  ② 逐年 4A：2017–2025 每年分別算四組比較（主分層 S1＝案由×金額×程序，兩組各 ≥ 30 件的層），看 A3 怎麼變。
  ③ E-value（VanderWeele & Ding, 2017）：標準化 RR（主分層，同 81 的算法），算出未控制的因素要多強才能把關聯完全解釋掉。
     另附「已控制的因素造成多大差別」（不分層 RR ÷ 分層後 RR）當參考尺度。
2023–2025 的資料在最終測試後讀取（include_test=True），只用於描述與檢討，不回頭修改規則、分層或通過標準。

輸入：cases_M（2017–2025，include_test=True）、../final_test/test_4A.csv、../final_test/frozen_4A.csv、../stage4A/mh_rr.csv
輸出：../post_test/ 下 ci_verdict.csv、yearly_4A.csv、evalue.csv
執行：python3 62_post_test_analysis.py
"""
import numpy as np, pandas as pd
from common import ROOT, MAIN, EXT, STRATA, CONTRASTS, MIN_STRATUM, load_cases, outcome_flags, strat_est, Checks, write_csv, read_csv

FT = ROOT / "final_test"; O = ROOT / "post_test"; O.mkdir(exist_ok=True)
CODE = {"q10−q00": "A1", "q11−q01": "A2", "q01−q00": "A3", "q11−q10": "A4"}
DEF_THR, PLA_MARGIN = .10, .05                         # 登記的界線（preregistration.md 第 5 節）

M = load_cases(["case_id", "end_year", "quadrant", "in_Mj", "result"] + STRATA, include_test=True)
for c in STRATA: M[c] = M[c].astype(str)
J = outcome_flags(M[M.in_Mj]).reset_index(drop=True)
J["cell"] = J[STRATA].agg("|".join, axis=1)
PER = {MAIN: J[J.period == MAIN], EXT: J[J.period == EXT]}

# ---------- ① 信賴區間判法 ----------
t4 = read_csv(FT / "test_4A.csv"); s1 = t4[(t4.strategy == "S1") & (t4.definition == "全勝")].set_index("contrast")
rows = []
for nm, fix, a, c, y, _ in CONTRASTS:
    r = strat_est(PER[EXT], a, c, y, "cell"); code = CODE[nm]
    if code in ("A1", "A2"):
        pass_pt, pass_ci = r["adj_diff"] >= DEF_THR, r["ci_lo"] >= DEF_THR
        rule, crit = "≥ +10", r["ci_lo"]                       # 信賴區間判法下能通過的最大界線
    else:
        pass_pt, pass_ci = abs(r["adj_diff"]) <= PLA_MARGIN, (r["ci_lo"] >= -PLA_MARGIN) and (r["ci_hi"] <= PLA_MARGIN)
        rule, crit = "±5 以內", max(abs(r["ci_lo"]), abs(r["ci_hi"]))  # 信賴區間判法下能通過的最小界線
    rows.append({"code": code, "contrast": nm, "rule": rule, "adj_diff": r["adj_diff"], "se": r["se"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                 "pass_point": bool(pass_pt), "pass_ci": bool(pass_ci), "critical_threshold": crit})
ci = write_csv(pd.DataFrame(rows).sort_values("code").round(6), O / "ci_verdict.csv")

# ---------- ② 逐年 4A ----------
def split_rates(d, a, c, y, key="cell", mn=MIN_STRATUM):
    """合格層內、以有律師組件數加權的兩組比例（兩者相減＝strat_est 的 adj_diff），看差距的變化來自哪一組。"""
    g = d[d.quadrant.isin([a, c])].groupby([key, "quadrant"], observed=True)[y].agg(["sum", "count"]).unstack("quadrant")
    na, nc = g[("count", a)].fillna(0), g[("count", c)].fillna(0); ok = (na >= mn) & (nc >= mn); w = na[ok] / na[ok].sum()
    return {"rate_a_adj": float((w * g[("sum", a)][ok] / na[ok]).sum()), "rate_c_adj": float((w * g[("sum", c)][ok] / nc[ok]).sum())}


rows = []
for yr, g in J.groupby("end_year"):
    for nm, fix, a, c, y1, y2 in CONTRASTS:
        for y, d in [(y1, "全勝"), (y2, "至少部分勝訴")]:
            r = strat_est(g, a, c, y, "cell")
            raw = g[g.quadrant == a][y].mean() - g[g.quadrant == c][y].mean()
            rows.append({"year": int(yr), "period": MAIN if yr <= 2022 else EXT, "code": CODE[nm], "contrast": nm, "definition": d, **r, **split_rates(g, a, c, y), "raw_diff": raw})
yl = write_csv(pd.DataFrame(rows).round(6), O / "yearly_4A.csv")


# ---------- ③ E-value ----------
def evalue(rr):
    """VanderWeele & Ding (2017) 的 E-value（風險比）；RR < 1 先取倒數。"""
    rr = 1 / rr if rr < 1 else rr
    return rr + np.sqrt(rr * (rr - 1))


rows = []
for per, d0 in PER.items():
    for nm, fix, a, c, y1, y2 in CONTRASTS:
        for y, defn in [(y1, "全勝"), (y2, "至少部分勝訴")]:
            d = d0[d0.quadrant.isin([a, c])]
            g = d.groupby(["cell", "quadrant"])[y].agg(["sum", "count"]).unstack("quadrant")
            na, nc = g[("count", a)].fillna(0), g[("count", c)].fillna(0); ok = (na >= MIN_STRATUM) & (nc >= MIN_STRATUM)
            na, nc, sa, sc = na[ok], nc[ok], g[("sum", a)][ok], g[("sum", c)][ok]
            pa_s, pc_s, w = sa / na, sc / nc, na / na.sum()
            pa, pc = sa.sum() / na.sum(), (w * pc_s).sum()               # 同 81：有律師組實際比例 ÷ 對照組標準化比例
            var_pa = (na * pa_s * (1 - pa_s)).sum() / na.sum() ** 2
            var_pc = (w ** 2 * pc_s * (1 - pc_s) / nc).sum()
            rr = pa / pc; se = np.sqrt(var_pa / pa ** 2 + var_pc / pc ** 2)
            lo, hi = np.exp(np.log(rr) - 1.96 * se), np.exp(np.log(rr) + 1.96 * se)
            crude = d[d.quadrant == a][y].mean() / d[d.quadrant == c][y].mean()
            e_ci = 1.0 if lo <= 1 <= hi else evalue(lo if rr > 1 else hi)
            rows.append({"period": per, "code": CODE[nm], "contrast": nm, "definition": defn, "rate_a": pa, "rate_c_std": pc,
                         "std_RR": rr, "RR_lo": lo, "RR_hi": hi, "E_value": evalue(rr), "E_value_CI": e_ci,
                         "crude_RR": crude, "measured_shift": max(crude, rr) / min(crude, rr), "n_strata": int(ok.sum())})
ev = write_csv(pd.DataFrame(rows).round(6), O / "evalue.csv")

pd.set_option("display.width", 230)
print(ci.to_string(index=False))
print(yl[yl.definition == "全勝"].pivot_table(index="year", columns="code", values="adj_diff").mul(100).round(1).to_string())
print(ev.round(3).to_string(index=False))

# ---------- 一致性檢查 ----------
ck = Checks()
ck.ok("① 2023–2025 主分層全勝＝最終測試 test_4A（4 組，誤差 < 1e-6）",
      all(abs(r.adj_diff - s1.loc[r.contrast, "adj_diff"]) < 1e-6 and abs(r.ci_lo - s1.loc[r.contrast, "ci_lo"]) < 1e-6 for r in ci.itertuples()))
ck.ok("① 點估計判法＝最終測試 verdict.csv", list(ci.sort_values("code").pass_point) ==
      [bool(v) for v in read_csv(FT / "verdict.csv").set_index("criterion")["pass"].reindex(
          ["4A 被告端 q10−q00", "4A 被告端 q11−q01", "4A 原告端 q01−q00", "4A 原告端 q11−q10"])])
F4 = read_csv(FT / "frozen_4A.csv"); fs1 = F4[(F4["item"] == "4A") & (F4.strategy == "S1")].set_index(["contrast", "definition"])
chk = [abs(strat_est(PER[MAIN], a, c, y, "cell")["adj_diff"] - fs1.loc[(nm, d), "adj_diff"]) < 1e-6
       for nm, fix, a, c, y1, y2 in CONTRASTS for y, d in [(y1, "全勝"), (y2, "至少部分勝訴")]]
ck.ok("② 2017–2022 合併計算＝凍結的主分層數字（8 格）", all(chk))
ck.ok("② 逐年：9 年 × 4 組 × 2 種定義都有結果", len(yl) == 9 * 4 * 2 and yl.adj_diff.notna().all())
ck.ok("② 逐年：兩組比例相減＝調整後差距", np.allclose(yl.rate_a_adj - yl.rate_c_adj, yl.adj_diff, atol=1e-5))
mh = read_csv(ROOT / "stage4A/mh_rr.csv").set_index(["contrast", "definition"])
ck.ok("③ 2017–2022 標準化 RR＝stage4A/mh_rr.csv（8 格，相對誤差 < 1e-4）",
      all(abs(r.std_RR / mh.loc[(r.contrast, r.definition), "std_RR"] - 1) < 1e-4 for r in ev[ev.period == MAIN].itertuples()))
ck.ok("③ E-value 公式：RR＝2 時為 3.414", abs(evalue(2) - (2 + np.sqrt(2))) < 1e-12 and abs(evalue(.5) - evalue(2)) < 1e-12)
ck.ok("③ E-value（信賴區間）≤ E-value（點估計）", (ev.E_value_CI <= ev.E_value + 1e-12).all())
from common import same_as_v2
same_as_v2("post_test", ck)
ck.report()
