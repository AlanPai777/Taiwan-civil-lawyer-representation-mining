"""五種分層方式的特徵平衡：分層前後，有律師組和沒有律師組的六個案件特徵差多少。只用 2017–2022 的 Mj。

標準化差異 SMD＝（有律師組比例 − 沒有律師組比例）/ sqrt((p1(1−p1)＋p0(1−p0))/2)，每個特徵的每個類別各算一個（共 63 個）。
分母固定用分層前的值，這樣分層前後才能比較。分層後的沒有律師組，依「該層有律師件數 ÷ 沒有律師件數」加權，
和調整後差距的權重相同。只計入兩組都至少 30 件的層。慣例：絕對值 0.1 以下算平衡。
S3、S4、S5 的分層照 80 的做法重建，並用調整後差距和 80 的結果檔核對。

輸入：cases_M（經 load_cases）、../data/segments.parquet、../stage4A/cluster_cells.csv、tree_depth_selection.csv、triangulation.csv、
      ../experiments/strata/balance_summary.csv（核對 S1）
輸出：../stage4A/strata_balance.csv（每種分層 × 每組比較）、strata_balance_detail.csv（每個類別）
執行：python3 81b_strata_balance.py
"""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from common import ROOT, STRATA, CONTRASTS, MIN_STRATUM, load_cases, load_segments, outcome_flags, strat_est, Checks, read_csv, write_csv

O = ROOT / "stage4A"; FEAT = ["cause_group", "amount_bin", "procedure", "specialty", "court_type", "court"]
NAME = dict(zip(FEAT, ["案由", "金額", "程序", "專業類別", "法院類型", "法院"]))
M = load_cases(["case_id", "end_year", "quadrant", "in_Mj", "result", "termination_mode"] + FEAT).merge(load_segments("B"), on="case_id", how="left")
J = outcome_flags(M[M.in_Mj]).reset_index(drop=True); txt = J[FEAT].astype(str); J["S0"] = "all"; J["S1"] = J[STRATA].astype(str).agg("|".join, axis=1)
J["S2"] = J[["cause_group", "procedure", "specialty"]].astype(str).agg("|".join, axis=1); J["S3"] = J.S1.map(read_csv(O / "cluster_cells.csv").set_index("cell").cluster)
X = pd.get_dummies(txt, prefix_sep="=").astype(np.uint8); fit = ((J.quadrant == "00") & (J.segment == "find")).to_numpy()
ds = read_csv(O / "tree_depth_selection.csv"); DEPTH = int(ds[ds.chosen].depth.iloc[0])
J["S5"] = DecisionTreeClassifier(max_depth=DEPTH, min_samples_leaf=300, random_state=0).fit(X[fit], J.result[fit]).apply(X)
XP = pd.get_dummies(J[FEAT + ["end_year"]].astype(str), prefix_sep="=", drop_first=True).astype(np.float32)
tri = read_csv(O / "triangulation.csv"); tri = tri[tri.definition == "全勝"].set_index(["contrast", "strategy"]).adj_diff
xv = X.to_numpy(np.float32); var = np.array([c.split("=")[0] for c in X.columns]); lev = [c.split("=", 1)[1] for c in X.columns]; rows, det, err = [], [], []
for nm, _, a, c, y, _ in CONTRASTS:
    ix = np.flatnonzero(J.quadrant.isin([a, c])); d = J.iloc[ix].copy(); t = (d.quadrant == a).to_numpy(); x = xv[ix]
    ps = LogisticRegression(alpha=1e-4, max_iter=3000).fit(XP.iloc[ix], t.astype(int)).predict_proba(XP.iloc[ix])[:, 1]; d["S4"] = pd.qcut(ps, 5, labels=False, duplicates="drop") + 1
    p1, p0 = x[t].mean(0, dtype=float), x[~t].mean(0, dtype=float); sd = np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
    for s in ["S0", "S1", "S2", "S3", "S4", "S5"]:
        n = pd.crosstab(d[s], t).rename(columns={False: "c", True: "a"}); n = n[(n.a >= MIN_STRATUM) & (n.c >= MIN_STRATUM)]; w = d[s].map(n.a / n.c).to_numpy(float); ok = ~np.isnan(w); cc = ~t & ok
        m1 = x[t & ok].mean(0, dtype=float); m0 = (x[cc] * w[cc, None]).sum(0, dtype=float) / w[cc].sum(); z = np.divide(m1 - m0, sd, out=np.zeros_like(sd), where=sd > 0); az = np.abs(z); k = az.argmax()
        rows.append({"contrast": nm, "strategy": s, "max_abs_smd": az.max(), "max_feature": NAME[var[k]], "max_level": lev[k], "n_over_01": int((az > .1).sum()), "n_levels": len(az), "mean_abs_smd": az.mean()})
        det += [{"contrast": nm, "strategy": s, "feature": NAME[v], "level": l, "smd": q} for v, l, q in zip(var, lev, z)]
        err.append(abs(strat_est(d, a, c, y, s)["adj_diff"] - tri[(nm, s)]))
R = write_csv(pd.DataFrame(rows).round(4), O / "strata_balance.csv"); write_csv(pd.DataFrame(det).round(4), O / "strata_balance_detail.csv"); print(R.to_string(index=False))
ck = Checks(); ck.ok(f"24 格的調整後差距都和 80 的結果相同（最大誤差 {max(err):.1e}）", max(err) < 1e-5)
b = read_csv(ROOT / "experiments/strata/balance_summary.csv"); b = b[b.variable != "end_year"].groupby("contrast")[["max_abs_before", "max_abs_after"]].max(); q = R.pivot(index="contrast", columns="strategy", values="max_abs_smd")
ck.ok("S0、S1 的最大差異＝02 的平衡檢查", (abs(q.S0 - b.max_abs_before) < 2e-4).all() and (abs(q.S1 - b.max_abs_after) < 2e-4).all()); ck.report()
