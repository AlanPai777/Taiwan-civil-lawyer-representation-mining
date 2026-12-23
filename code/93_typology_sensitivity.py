"""配置類型的換值檢查：每格最少件數 300 換成 50、100、200、500、1,000，看分群會不會改變。只用 2017–2022。

分群方法和 90 相同（標準化、件數加權 K-means，K 取兩半 ARI ≥ 0.8 的最大值，都不到時取 ARI 最大的 K）。
另外固定分成兩群，和主設定比較有多少格子、多少案件仍在同一群。

輸入：cases_M（經 load_cases）、../data/segments.parquet、../stage4B/typology_cells.csv、typology_k_selection.csv
輸出：../robustness/threshold_typology_cells.csv
執行：python3 93_typology_sensitivity.py
"""
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from common import ROOT, STRATA, QUADS, load_cases, load_segments, Checks, read_csv, write_csv

FEAT = ["p01", "p10", "p11"]; M = load_cases(["case_id", "quadrant"] + STRATA).merge(load_segments("B"), on="case_id"); M["cell"] = M[STRATA].astype(str).agg("|".join, axis=1)


def profile(d):
    t = pd.crosstab(d.cell, d.quadrant).reindex(columns=QUADS, fill_value=0); n = t.sum(axis=1); return pd.DataFrame({"n": n, **{f"p{q}": t[q] / n for q in QUADS}})


km = lambda X, w, k: KMeans(n_clusters=k, n_init=20, random_state=0).fit(X, sample_weight=w).labels_
PA = profile(M); H0 = {s: profile(M[M.segment == s]) for s in ["find", "select"]}; TC = read_csv(ROOT / "stage4B/typology_cells.csv").set_index("cell"); main = TC.cluster == 1; rows = []
for m in [50, 100, 200, 300, 500, 1000]:
    P = PA[PA.n >= m]; mu, sd = P[FEAT].mean(), P[FEAT].std(); Z = lambda d: ((d[FEAT] - mu) / sd).to_numpy()
    H = {s: H0[s].reindex(P.index) for s in H0}; ok = H["find"].n.notna() & H["select"].n.notna()
    ari = {k: adjusted_rand_score(*[km(Z(H[s][ok]), H[s].n[ok].to_numpy(), k) for s in H]) for k in range(2, 11)}; good = [k for k, v in ari.items() if v >= .8]; K = max(good) if good else max(ari, key=ari.get)
    lab = km(Z(P), P.n.to_numpy(), 2); one = pd.Series(lab == np.argmax([P.p00[lab == c].mean() for c in (0, 1)]), index=P.index); g = P[one]; j = main.index.intersection(P.index); same = main[j] == one[j]
    rows.append({"min_cell_n": m, "n_cells": len(P), "coverage_pct": P.n.sum() / len(M) * 100, "K_by_rule": K, "rule_met": bool(good), "ARI_K2": ari[2], "cluster1_share_pct": g.n.sum() / P.n.sum() * 100, "cluster1_p00_pct": (g.p00 * g.n).sum() / g.n.sum() * 100,
                 "same_cluster_cells_pct": same.mean() * 100, "same_cluster_cases_pct": PA.n[j][same].sum() / PA.n[j].sum() * 100})
R = write_csv(pd.DataFrame(rows).round(4), ROOT / "robustness/threshold_typology_cells.csv"); print(R.to_string(index=False)); r = R[R.min_cell_n == 300].iloc[0]; ck = Checks()
ks = read_csv(ROOT / "stage4B/typology_k_selection.csv"); ck.ok("300 件的結果＝90 的主設定", r.K_by_rule == 2 and r.same_cluster_cells_pct == 100 and r.n_cells == len(TC) and abs(r.ARI_K2 - ks[ks.K == 2].ARI_B_halves.iloc[0]) < 1e-3); ck.report()
