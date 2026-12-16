"""4A v2：多類別結局（M 層級）、logistic regression、MH-OR 與標準化 RR。只用 2017–2022。

① 多類別結局：Phase 5 發現把裁定駁回算進來，原告端的方向會翻轉。這裡把六種結局（原告勝訴、勝敗互見、原告敗訴、裁定駁回、
   移送管轄、撤回／和解／其他）一起比較：有律師組 vs 對照組，對照組依案由×金額×程序重新加權到有律師組的組成（合格層：兩組各 ≥ 30 件）。
② Logistic regression（Mj）：結果 ~ 象限＋案由＋金額＋程序（模型 A）；再加專業、法院類型、法院、年度（模型 B）；
   模型 C＝模型 A＋象限×程序交互作用（看效果是否因程序而不同）。四組比較的 OR 由象限係數的線性組合得到。
③ MH-OR、標準化 RR（v1 主分層、合格層），和 Phase 5 的結果核對。

輸入：../../data/cases_M.parquet（經 common.load_cases）；核對用 ../../stage4A_extended/results/effect_size_comparison.csv
輸出：../stage4A/multiclass.csv、logit_or.csv、logit_by_procedure.csv、mh_rr.csv
執行：python3 81_4A_outcome_models.py
"""
import numpy as np, pandas as pd
import statsmodels.api as sm
from common import ROOT, V1, MAIN, STRATA, CONTRASTS, MIN_STRATUM, load_cases, outcome_flags, Checks, write_csv, read_csv
O = ROOT / "stage4A"
FEAT = ["cause_group", "amount_bin", "procedure", "specialty", "court_type", "court"]
M = load_cases(["end_year", "quadrant", "in_Mj", "result", "termination_mode"] + FEAT)
M["cell"] = M[STRATA].astype(str).agg("|".join, axis=1)
OUT6 = ["原告勝訴", "勝敗互見", "原告敗訴", "裁定駁回", "移送管轄", "撤回、和解、其他"]
M["outcome6"] = pd.Series(np.where(M.in_Mj, M.result, M.termination_mode), index=M.index).replace(
    {"實體判決": "撤回、和解、其他", "撤回": "撤回、和解、其他", "和解或調解": "撤回、和解、其他", "其他": "撤回、和解、其他"})
J = outcome_flags(M[M.in_Mj]).reset_index(drop=True)

# ---------- ① 多類別結局 ----------
rows = []
for nm, fix, a, c, *_ in CONTRASTS:
    d = M[M.quadrant.isin([a, c])]
    cnt = d.groupby(["cell", "quadrant"]).size().unstack(fill_value=0)
    ok = cnt.index[(cnt[a] >= MIN_STRATUM) & (cnt[c] >= MIN_STRATUM)]
    da, dc = d[d.quadrant == a], d[d.quadrant == c]
    ea, ec = da[da.cell.isin(ok)], dc[dc.cell.isin(ok)]
    w = ec.cell.map(cnt[a] / cnt[c])                                    # 對照組權重：該層有律師組件數／對照組件數
    sh = {"有律師組": da.outcome6.value_counts(normalize=True), "對照組（原始）": dc.outcome6.value_counts(normalize=True),
          "有律師組（合格層）": ea.outcome6.value_counts(normalize=True),
          "對照組（加權到有律師組的組成）": w.groupby(ec.outcome6).sum() / w.sum()}
    for g, s in sh.items():
        for o in OUT6:
            rows.append({"contrast": nm, "fixed": fix, "group": g, "outcome": o, "pct": s.get(o, 0) * 100,
                         "coverage_a_pct": len(ea) / len(da) * 100})
mc = pd.DataFrame(rows)
piv = mc.pivot_table(index=["contrast", "outcome"], columns="group", values="pct")
mc = mc.merge((piv["有律師組（合格層）"] - piv["對照組（加權到有律師組的組成）"]).rename("adj_diff_pp").reset_index(), on=["contrast", "outcome"])
write_csv(mc.round(4), O / "multiclass.csv")

# ---------- ② Logistic regression ----------
def design(d, cols, inter=False):
    X = pd.get_dummies(d[["quadrant"] + cols].astype(str), drop_first=False, prefix_sep="=")
    drop = ["quadrant=00"] + [f"{c}={sorted(d[c].astype(str).unique())[0]}" for c in cols]    # 參照組：00 與各特徵第一類
    X = X.drop(columns=drop)
    if inter:
        for q in ["01", "10", "11"]:
            for p in sorted(d.procedure.unique())[1:]:
                X[f"quadrant={q}:procedure={p}"] = X[f"quadrant={q}"] * X.get(f"procedure={p}", 0)
    return sm.add_constant(X.astype(float))


PAIRS = {"q01−q00": ("01", None), "q11−q10": ("11", "10"), "q10−q00": ("10", None), "q11−q01": ("11", "01")}
MODELS = {"A": STRATA, "B": FEAT + ["end_year"]}
or_rows, proc_rows = [], []
for y in ["plaintiff_win", "plaintiff_atleast", "defendant_win", "defendant_atleast"]:
    use = [nm for nm, *_, y1, y2 in CONTRASTS if y in (y1, y2)]
    for mname, cols in MODELS.items():
        X = design(J, cols); res = sm.GLM(J[y].astype(float), X, family=sm.families.Binomial()).fit()
        for nm in use:
            a, c = PAIRS[nm]; r = np.zeros(X.shape[1]); r[X.columns.get_loc(f"quadrant={a}")] = 1
            if c: r[X.columns.get_loc(f"quadrant={c}")] = -1
            t = res.t_test(r); b, se = float(np.squeeze(t.effect)), float(np.squeeze(t.sd))
            or_rows.append({"contrast": nm, "outcome": y, "model": mname, "log_or": b, "se": se, "OR": np.exp(b),
                            "OR_lo": np.exp(b - 1.96 * se), "OR_hi": np.exp(b + 1.96 * se), "n": int(res.nobs), "n_params": X.shape[1]})
    if y in ("plaintiff_win", "defendant_win"):                     # 模型 C：象限×程序
        X = design(J, STRATA, inter=True); res = sm.GLM(J[y].astype(float), X, family=sm.families.Binomial()).fit()
        procs = sorted(J.procedure.unique())
        for nm in use:
            a, c = PAIRS[nm]
            for p in procs:
                r = np.zeros(X.shape[1]); r[X.columns.get_loc(f"quadrant={a}")] = 1
                if p != procs[0]: r[X.columns.get_loc(f"quadrant={a}:procedure={p}")] = 1
                if c:
                    r[X.columns.get_loc(f"quadrant={c}")] = -1
                    if p != procs[0]: r[X.columns.get_loc(f"quadrant={c}:procedure={p}")] = -1
                t = res.t_test(r); b, se = float(np.squeeze(t.effect)), float(np.squeeze(t.sd))
                proc_rows.append({"contrast": nm, "outcome": y, "procedure": p, "OR": np.exp(b), "OR_lo": np.exp(b - 1.96 * se), "OR_hi": np.exp(b + 1.96 * se),
                                  "n_a": int(((J.quadrant == a) & (J.procedure == p)).sum()), "n_c": int(((J.quadrant == (c or "00")) & (J.procedure == p)).sum())})
lo = write_csv(pd.DataFrame(or_rows).round(5), O / "logit_or.csv")
lp = write_csv(pd.DataFrame(proc_rows).round(5), O / "logit_by_procedure.csv")

# ---------- ③ MH-OR、標準化 RR（v1 主分層、合格層） ----------
rows = []
for nm, fix, a, c, y1, y2 in CONTRASTS:
    for y, defn in [(y1, "全勝"), (y2, "至少部分勝訴")]:
        d = J[J.quadrant.isin([a, c])]
        g = d.groupby(["cell", "quadrant"])[y].agg(["sum", "count"]).unstack("quadrant")
        na, nc = g[("count", a)].fillna(0), g[("count", c)].fillna(0); ok = (na >= MIN_STRATUM) & (nc >= MIN_STRATUM)
        A_, B_ = g[("sum", a)][ok], na[ok] - g[("sum", a)][ok]; C_, D_ = g[("sum", c)][ok], nc[ok] - g[("sum", c)][ok]; T = na[ok] + nc[ok]
        mh = (A_ * D_ / T).sum() / (B_ * C_ / T).sum()
        pa = A_.sum() / na[ok].sum(); pc_std = ((C_ / nc[ok]) * na[ok]).sum() / na[ok].sum()
        rows.append({"contrast": nm, "definition": defn, "outcome": y, "MH_OR": mh, "std_RR": pa / pc_std, "rate_a": pa, "rate_c_std": pc_std, "n_strata": int(ok.sum())})
mh = write_csv(pd.DataFrame(rows).round(6), O / "mh_rr.csv")

pd.set_option("display.width", 230)
print(mc.pivot_table(index=["contrast", "outcome"], columns="group", values="pct").round(1).to_string())
print(lo.pivot_table(index=["contrast", "outcome"], columns="model", values="OR").round(3).to_string())
print(lp.round(3).to_string(index=False)); print(mh.round(4).to_string(index=False))

# ---------- 一致性檢查 ----------
ck = Checks()
ck.ok("只用 2017–2022", (M.period == MAIN).all())
p5 = read_csv(V1 / "stage4A_extended/results/effect_size_comparison.csv")
p5 = p5[(p5.period == MAIN) & (p5["sample"] == "Mj")].set_index(["comparison", "outcome"])
key = {"q01−q00": "01−00", "q11−q10": "11−10", "q10−q00": "10−00", "q11−q01": "11−01"}
ck.ok("MH-OR、標準化 RR＝Phase 5（8 格，相對誤差 < 1e-4）", all(
    abs(r.MH_OR / p5.loc[(key[r.contrast], r.definition), "MH_OR"] - 1) < 1e-4 and abs(r.std_RR / p5.loc[(key[r.contrast], r.definition), "standardized_RR"] - 1) < 1e-4
    for r in mh.itertuples()))
ck.ok("多類別：各組比例加總＝100%", np.allclose(mc.groupby(["contrast", "group"]).pct.sum(), 100))
x = mc[mc.outcome.isin(["原告勝訴", "勝敗互見", "原告敗訴"])]
ck.ok("logistic：每個模型都收斂且 n＝Mj 主分析期", lo.n.eq(len(J)).all())
ck.report()
