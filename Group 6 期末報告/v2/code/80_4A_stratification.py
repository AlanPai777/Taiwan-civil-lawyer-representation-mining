"""4A v2：資料驅動分層與三角驗證、難案假設。只用 2017–2022。

分層方式（每種都不用「有律師組的結果」決定怎麼分）：
  S0 不分層
  S1 案由×金額×程序（v1 主分層）
  S2 案由×程序×專業（決策紀錄 v2 V5，資料挑出的組合）
  S3 結果分布分群：案由×金額×程序的格子，依「雙方皆無律師（00）」案件的完整結局比例做加權 K-means；
     K 由方案 B 兩半各分一次的 ARI 決定（事先寫定：ARI ≥ 0.8 的最大 K）
  S4 Propensity score 五分位：logistic 估 P(有律師組 | 案件條件)，每組比較各估一次
  S5 預後決策樹：以 00 案件預測判決結果（三類），葉節點為層；只用方案 B 找規律段配適，樹深由挑規律段的 log-loss 決定
四組比較、兩種勝負定義（全勝／至少部分勝訴），調整後差距附標準誤（層內二項變異加權合併）。
難案假設（v1 4A_5 改版）：難度以方案 B 找規律段 00 案件的原告全勝率定義（案由×金額），在挑規律段比較。

輸入：../../data/cases_M.parquet（經 common.load_cases）、../data/segments.parquet；核對用 v1 ../../stage4A/4A_1_主比較.csv
輸出：../stage4A/ 下
      triangulation.csv           分層方式 × 比較 × 勝負定義：調整後差距、標準誤、95% 信賴區間、層數、涵蓋率
      cluster_k_selection.csv     K 與 ARI（方案 B 兩半）
      cluster_profiles.csv        各群的 00 案件結局比例、格子數、案件數、主要案由
      cluster_cells.csv           每個格子屬於哪一群
      ps_summary.csv              各組比較的 propensity score 模型摘要與五分位件數
      tree_depth_selection.csv    樹深與挑規律段 log-loss
      tree_leaves.csv             葉節點規則、件數、00 案件結局比例
      hard_case.csv               難案假設
執行：python3 80_4A_stratification.py
"""
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, log_loss, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from common import ROOT, V1, MAIN, STRATA, CONTRASTS, MIN_STRATUM, OUTCOME_NAME, load_cases, load_segments, outcome_flags, contrast, \
    Checks, write_csv, read_csv
O = ROOT / "stage4A"; O.mkdir(exist_ok=True)
SEED = 0
FEAT = ["cause_group", "amount_bin", "procedure", "specialty", "court_type", "court"]
M = load_cases(["case_id", "end_year", "quadrant", "in_Mj", "result", "termination_mode"] + FEAT)
M = M.merge(load_segments("B"), on="case_id", how="left")
M["cell"] = M[STRATA].astype(str).agg("|".join, axis=1)
J = outcome_flags(M[M.in_Mj]).reset_index(drop=True)


def outcome6(d):
    """M 層級的完整結局（6 類）。"""
    o = np.where(d.in_Mj, d.result, d.termination_mode)
    return pd.Series(o, index=d.index).replace({"實體判決": "撤回、和解、其他", "撤回": "撤回、和解、其他", "和解或調解": "撤回、和解、其他", "其他": "撤回、和解、其他"})


OUT6 = ["原告勝訴", "勝敗互見", "原告敗訴", "裁定駁回", "移送管轄", "撤回、和解、其他"]
M["outcome6"] = outcome6(M)


def strat_est(d, a, c, y, key, mn=MIN_STRATUM):
    """調整後差距（以有律師組件數加權，同 v1）與標準誤。key 為分層欄位名稱。"""
    sub = d[d.quadrant.isin([a, c])]
    g = sub.groupby([key, "quadrant"], observed=True)[y].agg(["sum", "count"]).unstack("quadrant")
    na, nc = g[("count", a)].fillna(0), g[("count", c)].fillna(0)
    ok = (na >= mn) & (nc >= mn)
    pa, pc = (g[("sum", a)] / na)[ok], (g[("sum", c)] / nc)[ok]; w = na[ok] / na[ok].sum()
    est = float((w * (pa - pc)).sum())
    se = float(np.sqrt((w ** 2 * (pa * (1 - pa) / na[ok] + pc * (1 - pc) / nc[ok])).sum()))
    return {"adj_diff": est, "se": se, "ci_lo": est - 1.96 * se, "ci_hi": est + 1.96 * se, "n_strata": int(ok.sum()),
            "coverage_pct": na[ok].sum() / (sub.quadrant == a).sum() * 100, "n_a": int((sub.quadrant == a).sum()), "n_c": int((sub.quadrant == c).sum())}


# ---------- S3 結果分布分群 ----------
def cell_profiles(d):
    t = pd.crosstab(d.cell, d.outcome6).reindex(columns=OUT6, fill_value=0)
    return t.div(t.sum(axis=1), axis=0), t.sum(axis=1)


def kmeans(X, w, k):
    return KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X, sample_weight=w)


M00 = M[M.quadrant == "00"]
halves = {s: cell_profiles(M00[M00.segment == s]) for s in ["find", "select"]}
common = halves["find"][1].index[(halves["find"][1] >= MIN_STRATUM)].intersection(halves["select"][1].index[(halves["select"][1] >= MIN_STRATUM)])
rows = []
for k in range(2, 13):
    lab = {}
    for s in ["find", "select"]:
        X, w = halves[s][0].loc[common], halves[s][1].loc[common]
        lab[s] = kmeans(X.to_numpy(), w.to_numpy(), k).labels_
    rows.append({"K": k, "ARI": adjusted_rand_score(lab["find"], lab["select"]), "n_cells": len(common)})
ksel = pd.DataFrame(rows)
K = int(ksel[ksel.ARI >= .8].K.max()) if (ksel.ARI >= .8).any() else int(ksel.loc[ksel.ARI.idxmax(), "K"])
ksel["chosen"] = ksel.K == K
write_csv(ksel.round(4), O / "cluster_k_selection.csv")
prof, size = cell_profiles(M00)
fit_cells = size.index[size >= MIN_STRATUM]
km = kmeans(prof.loc[fit_cells].to_numpy(), size.loc[fit_cells].to_numpy(), K)
# 依群的原告勝訴比例排序重新編號（1＝原告最常勝）
order = np.argsort(-km.cluster_centers_[:, 0]); relabel = {old: new + 1 for new, old in enumerate(order)}
all_cells = M.cell.unique()
P_all = prof.reindex(all_cells)
lab = pd.Series(np.nan, index=all_cells)
has = P_all.notna().all(axis=1)
lab[has] = [relabel[x] for x in km.predict(P_all[has].to_numpy())]      # 00 件數 < 30 的格子歸到最近的群
cells = pd.DataFrame({"cell": all_cells, "cluster": lab.values, "n00": size.reindex(all_cells).fillna(0).astype(int).values,
                      "fitted": pd.Index(all_cells).isin(fit_cells)})
cells["n_M"] = cells.cell.map(M.cell.value_counts())
write_csv(cells, O / "cluster_cells.csv")
M["S3"] = M.cell.map(dict(zip(cells.cell, cells.cluster)))
cp = []
for c_, g in M[M.quadrant == "00"].groupby("S3"):
    sh = g.outcome6.value_counts(normalize=True).reindex(OUT6, fill_value=0) * 100
    top = M[M.S3 == c_].cause_group.value_counts(normalize=True).head(3)
    cp.append({"cluster": int(c_), "n_cells": int((cells.cluster == c_).sum()), "n_M": int((M.S3 == c_).sum()), "n00": len(g),
               **{f"pct_{o}": sh[o] for o in OUT6}, "top_causes": "、".join(f"{i} {v * 100:.0f}%" for i, v in top.items()),
               "pct_procedure_小額": (M[M.S3 == c_].procedure == "小額").mean() * 100})
write_csv(pd.DataFrame(cp).round(2), O / "cluster_profiles.csv")

# ---------- S5 預後決策樹（只用方案 B 找規律段的 00 案件配適） ----------
XJ = pd.get_dummies(J[FEAT].astype(str), prefix_sep="=").astype(np.uint8)
y3 = J.result.to_numpy()
f00 = ((J.quadrant == "00") & (J.segment == "find")).to_numpy(); s00 = ((J.quadrant == "00") & (J.segment == "select")).to_numpy()
rows = []
for dep in range(2, 31):
    t = DecisionTreeClassifier(max_depth=dep, min_samples_leaf=300, random_state=SEED).fit(XJ[f00], y3[f00])
    rows.append({"depth": dep, "logloss_select": log_loss(y3[s00], t.predict_proba(XJ[s00]), labels=t.classes_), "n_leaves": t.get_n_leaves()})
tsel = pd.DataFrame(rows); DEPTH = int(tsel.loc[tsel.logloss_select.idxmin(), "depth"]); tsel["chosen"] = tsel.depth == DEPTH
write_csv(tsel.round(5), O / "tree_depth_selection.csv")
tree = DecisionTreeClassifier(max_depth=DEPTH, min_samples_leaf=300, random_state=SEED).fit(XJ[f00], y3[f00])
J["S5"] = tree.apply(XJ)
lv = J[J.quadrant == "00"].groupby("S5").result.value_counts(normalize=True).unstack(fill_value=0) * 100
lv = lv.join(J.groupby("S5").size().rename("n_Mj")).join(J[J.quadrant == "00"].groupby("S5").size().rename("n00"))
write_csv(lv.reset_index().round(2), O / "tree_leaves.csv")
(O / "tree_rules.txt").write_text(export_text(tree, feature_names=list(XJ.columns), max_depth=4, show_weights=False), encoding="utf-8")

# ---------- S4 propensity score（每組比較各估一次；特徵不含結果） ----------
XP = pd.get_dummies(J[FEAT + ["end_year"]].astype(str), prefix_sep="=", drop_first=True).astype(np.float32)
ps_rows = []
for nm, fix, a, c, y, _ in CONTRASTS:
    idx = J.index[J.quadrant.isin([a, c])]
    ya = (J.loc[idx, "quadrant"] == a).astype(int)
    lr = LogisticRegression(alpha=1e-4, max_iter=3000).fit(XP.loc[idx], ya)
    ps = pd.Series(lr.predict_proba(XP.loc[idx])[:, 1], index=idx)
    J.loc[idx, f"PS_{nm}"] = ps; J.loc[idx, f"S4_{nm}"] = pd.qcut(ps, 5, labels=False, duplicates="drop") + 1
    q = J.loc[idx].groupby([f"S4_{nm}", "quadrant"]).size().unstack()
    ps_rows.append({"contrast": nm, "n": len(idx), "auc": roc_auc_score(ya, ps), "mean_ps_a": ps[ya == 1].mean(), "mean_ps_c": ps[ya == 0].mean(),
                    **{f"q{int(k)}_n_a": int(q.loc[k, a]) for k in q.index}, **{f"q{int(k)}_n_c": int(q.loc[k, c]) for k in q.index}})
write_csv(pd.DataFrame(ps_rows).round(4), O / "ps_summary.csv")

# ---------- 三角驗證 ----------
J["S1"] = J.cell; J["S2"] = J[["cause_group", "procedure", "specialty"]].astype(str).agg("|".join, axis=1)
J["S3"] = J.cell.map(dict(zip(cells.cell, cells.cluster)))
SNAME = {"S0": "不分層", "S1": "案由×金額×程序（v1 主分層）", "S2": "案由×程序×專業", "S3": f"結果分布分群（K＝{K}）",
         "S4": "Propensity score 五分位", "S5": f"預後決策樹（深度 {DEPTH}）"}
J["S0"] = "all"
rows = []
for nm, fix, a, c, y, y2 in CONTRASTS:
    for yy, defn in [(y, "全勝"), (y2, "至少部分勝訴")]:
        for s in SNAME:
            key = f"S4_{nm}" if s == "S4" else s
            r = strat_est(J, a, c, yy, key)
            rows.append({"contrast": nm, "fixed": fix, "definition": defn, "outcome": yy, "strategy": s, "strategy_name": SNAME[s], **r})
tri = write_csv(pd.DataFrame(rows).round(6), O / "triangulation.csv")

# ---------- 難案假設（v1 4A_5 改版：找規律段定義難度，挑規律段比較） ----------
cell2 = ["cause_group", "amount_bin"]
Jf, Js = J[J.segment == "find"], J[J.segment == "select"]
base = Jf[Jf.quadrant == "00"].groupby(cell2, observed=True).plaintiff_win.agg(["mean", "count"]); base = base[base["count"] >= MIN_STRATUM]
rows = []
for cut in [(.8, .2), (.7, .3)]:
    labd = base["mean"].map(lambda v: "一面倒" if (v >= cut[0] or v <= cut[1]) else "較不明朗").rename("difficulty").reset_index()
    ds = Js.merge(labd, on=cell2, how="inner"); ds["cell2"] = ds[cell2].astype(str).agg("|".join, axis=1)
    for k, g in ds.groupby("difficulty"):
        for nm, fix, a, c, y, _ in [CONTRASTS[0], CONTRASTS[2]]:
            r = strat_est(g, a, c, y, "cell2")
            rows.append({"cut": f"{int(cut[0] * 100)}/{int(cut[1] * 100)}" + ("（主）" if cut[0] == .8 else "（敏感度）"), "difficulty": k, "contrast": nm,
                         "outcome": y, "share_a_pct": r["n_a"] / len(g) * 100, **r})
hard = write_csv(pd.DataFrame(rows).round(6), O / "hard_case.csv")

pd.set_option("display.width", 230); pd.set_option("display.max_columns", 20)
print(ksel.round(3).to_string(index=False)); print(pd.DataFrame(cp).round(1).to_string(index=False))
print(tsel.round(4).to_string(index=False)); print(pd.DataFrame(ps_rows).round(3).iloc[:, :5].to_string(index=False))
print(tri.assign(d=tri.adj_diff * 100, lo=tri.ci_lo * 100, hi=tri.ci_hi * 100)
      .pivot_table(index=["contrast", "definition"], columns="strategy", values="d").round(2).to_string())
print(tri.pivot_table(index=["contrast", "definition"], columns="strategy", values="coverage_pct").round(1).to_string())
print(hard[["cut", "difficulty", "contrast", "n_a", "share_a_pct", "adj_diff", "se", "coverage_pct"]].round(4).to_string(index=False))

# ---------- 一致性檢查 ----------
ck = Checks()
ck.ok("只用 2017–2022", (M.period == MAIN).all() and M.end_year.max() <= 2022)
v1m = read_csv(V1 / "stage4A/4A_1_主比較.csv"); v1m = v1m[(v1m.期間 == MAIN) & v1m.結果.isin(["原告全勝", "被告全勝"])].set_index("比較")
t1 = tri[(tri.strategy == "S1") & (tri.definition == "全勝")].set_index("contrast")
ck.ok("S1＝v1 4A 主比較的調整後差距（4 組，誤差 < 6e-5）", all(abs(t1.loc[nm, "adj_diff"] - v1m.loc[nm, "調整後差距"]) < 6e-5 for nm, *_ in CONTRASTS))
ck.ok("strat_est＝common.contrast（S1、S2 全部 16 格）", all(
    abs(r.adj_diff - contrast(J, a, c, r.outcome, STRATA if r.strategy == "S1" else ["cause_group", "procedure", "specialty"])["adj_diff"]) < 1e-6
    for nm, _, a, c, *_ in CONTRASTS for r in tri[(tri.contrast == nm) & tri.strategy.isin(["S1", "S2"])].itertuples()))   # CSV 已四捨五入到 1e-6
t0 = tri[tri.strategy == "S0"]
ck.ok("S0＝原始差距", all(abs(r.adj_diff - contrast(J, a, c, r.outcome, None)["raw_diff"]) < 1e-6 for nm, _, a, c, *_ in CONTRASTS for r in t0[t0.contrast == nm].itertuples()))
ck.ok("預後樹只用方案 B 找規律段的 00 案件配適", f00.sum() == ((J.quadrant == "00") & (J.segment == "find")).sum() and tree.tree_.n_node_samples[0] == f00.sum())
ck.ok("結果分布分群：每個有 00 案件的格子都有群", cells[cells.n00 > 0].cluster.notna().all())
ck.ok(f"K＝{K} 由事先寫定的判準選出（ARI ≥ 0.8 的最大 K）", bool(ksel.loc[ksel.K == K, "ARI"].iloc[0] >= .8) or not (ksel.ARI >= .8).any())
ck.ok("三角驗證：6 種分層 × 4 組 × 2 定義", len(tri) == 48)
ck.report()
