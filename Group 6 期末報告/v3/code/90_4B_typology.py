"""v3：複製 v2 90，程式邏輯不變，輸出寫到 v3/stage4B。這支程式不讀規則名單，預期結果和 v2 完全相同，最後逐欄比對 v2 的 CSV。

以下為 v2 原說明。4B v2 ①：配置類型的資料驅動分群，和 v1 人工類型（密集度×單方方向）比較。只用 2017–2022。

單位：案由×金額×程序的格子（2017–2022 件數 ≥ 300）。特徵：各格的 01、10、11 比例（標準化）。
分群：以件數加權的 K-means；K 取方案 B 兩半各分一次 ARI ≥ 0.8 的最大 K（同決策紀錄 v2 V12 的判準）。
另以 Ward 階層式分群（同 K）檢查換方法是否一致；以方案 A 兩段（2017–2020／2021–2022）檢查時間穩定。
人工類型：照 v1 code/90_4B.py 的規則套到格子上——
  密集度：有律師比例相對整體 ≥ 1.5 倍＝高、≤ 1/1.5＝低、其他＝中；
  單方方向：Ds＝(01−10)/(01+10) 比整體高 0.1 以上＝偏原告、低 0.1 以上＝偏被告、其他＝與整體相近。
外部指標（DM_07 Part 3）：contingency table、Purity（依案件數加權）、ARI、NMI。

輸入：cases_M（經 load_cases）、../data/segments.parquet
輸出：../stage4B/ 下 typology_k_selection.csv、typology_cells.csv、typology_profiles.csv、typology_vs_manual.csv、typology_metrics.csv、
      typology_profiles_more_k.csv（K 比判準多 1、2 群時的樣貌，只描述）
執行：python3 90_4B_typology.py
"""
import numpy as np, pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from common import ROOT, MAIN, STRATA, QUADS, load_cases, load_segments, Checks, write_csv
O = ROOT / "stage4B"; O.mkdir(exist_ok=True)
SEED, NMIN, STRONG = 0, 300, 1.5
M = load_cases(["case_id", "quadrant"] + STRATA)
for p in "BA":
    M = M.merge(load_segments(p).rename(columns={"segment": f"seg_{p}"}), on="case_id")
M["cell"] = M[STRATA].astype(str).agg("|".join, axis=1)
b = M.quadrant.value_counts(normalize=True).reindex(QUADS)
DS_ALL = (b["01"] - b["10"]) / (b["01"] + b["10"])


def profile(d):
    t = pd.crosstab(d.cell, d.quadrant).reindex(columns=QUADS, fill_value=0); n = t.sum(axis=1); p = t.div(n, axis=0)
    out = pd.DataFrame({"n": n, **{f"p{q}": p[q] for q in QUADS}})
    out["any"] = 1 - out.p00; out["Ds"] = (t["01"] - t["10"]) / (t["01"] + t["10"]).replace(0, np.nan)
    return out


def manual_type(pr):
    la = pr["any"] / (1 - b["00"])
    dens = np.where(la >= STRONG, "高", np.where(la <= 1 / STRONG, "低", "中"))
    dirn = np.where(pr.Ds > DS_ALL + .1, "偏原告", np.where(pr.Ds < DS_ALL - .1, "偏被告", "與整體相近"))
    return pd.Series([f"密集度{a}・{c}" for a, c in zip(dens, dirn)], index=pr.index)


FEAT = ["p01", "p10", "p11"]
P = profile(M); P = P[P.n >= NMIN]
mu, sd = P[FEAT].mean(), P[FEAT].std()
Z = lambda pr: ((pr[FEAT] - mu) / sd).to_numpy()
km = lambda X, w, k: KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X, sample_weight=w)

# K 的選擇：方案 B 兩半
H = {s: profile(M[M.seg_B == s]).reindex(P.index) for s in ["find", "select"]}
rows = []
for k in range(2, 11):
    lab = {s: km(Z(H[s]), H[s].n.to_numpy(), k).labels_ for s in H}
    rows.append({"K": k, "ARI_B_halves": adjusted_rand_score(lab["find"], lab["select"]), "n_cells": len(P)})
ks = pd.DataFrame(rows); K = int(ks[ks.ARI_B_halves >= .8].K.max()) if (ks.ARI_B_halves >= .8).any() else int(ks.loc[ks.ARI_B_halves.idxmax(), "K"])
ks["chosen"] = ks.K == K

# 最終分群（2017–2022 全部），依「有律師比例」由低到高重新編號
fit = km(Z(P), P.n.to_numpy(), K)
order = np.argsort([P["any"][fit.labels_ == c].mean() for c in range(K)]); relabel = {old: i + 1 for i, old in enumerate(order)}
P["cluster"] = [relabel[x] for x in fit.labels_]
P["cluster_ward"] = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(Z(P))
P["manual_type"] = manual_type(P)
A = {s: profile(M[M.seg_A == s]).reindex(P.index) for s in ["find", "select"]}
labA = {s: km(Z(A[s]), A[s].n.to_numpy(), K).labels_ for s in A}
ks["ARI_A_time"] = np.where(ks.chosen, adjusted_rand_score(labA["find"], labA["select"]), np.nan)
write_csv(ks.round(4), O / "typology_k_selection.csv")
P = P.reset_index().rename(columns={"index": "cell"}); P[["cause_group", "amount_bin", "procedure"]] = P.cell.str.split("|", expand=True)
write_csv(P.round(5), O / "typology_cells.csv")

# 各群的樣貌
rows = []
for c, g in P.groupby("cluster"):
    w = g.n / g.n.sum(); top = g.groupby("cause_group").n.sum().sort_values(ascending=False)
    rows.append({"cluster": int(c), "n_cells": len(g), "n_cases": int(g.n.sum()), **{f"p{q}": float((g[f"p{q}"] * w).sum()) * 100 for q in QUADS},
                 "any_pct": float((g["any"] * w).sum()) * 100, "top_causes": "、".join(f"{i} {v / g.n.sum() * 100:.0f}%" for i, v in top.head(3).items()),
                 "main_manual_type": g.groupby("manual_type").n.sum().idxmax(), "main_manual_share": g.groupby("manual_type").n.sum().max() / g.n.sum() * 100})
prof = write_csv(pd.DataFrame(rows).round(2), O / "typology_profiles.csv")

# 只描述：多分 1、2 群時，新的群長什麼樣子（不改變上面依判準選出的 K）
rows = []
for k in [K + 1, K + 2]:
    lab = km(Z(P), P.n.to_numpy(), k).labels_
    for c in range(k):
        g = P[lab == c]; w = g.n / g.n.sum(); top = g.groupby("cause_group").n.sum().sort_values(ascending=False)
        rows.append({"K": k, "cluster_raw": c, "n_cells": len(g), "n_cases": int(g.n.sum()), **{f"p{q}": float((g[f"p{q}"] * w).sum()) * 100 for q in ["01", "10", "11"]},
                     "any_pct": float((g["any"] * w).sum()) * 100, "Ds": float((g.Ds.fillna(0) * w).sum()),
                     "top_causes": "、".join(top.head(3).index), "main_manual_type": g.groupby("manual_type").n.sum().idxmax()})
write_csv(pd.DataFrame(rows).sort_values(["K", "any_pct"]).round(3), O / "typology_profiles_more_k.csv")

# 外部指標
ct = P.pivot_table(index="cluster", columns="manual_type", values="n", aggfunc="sum", fill_value=0)
write_csv(ct.reset_index(), O / "typology_vs_manual.csv")
purity = ct.max(axis=1).sum() / ct.values.sum(); inv_purity = ct.max(axis=0).sum() / ct.values.sum()
met = pd.DataFrame([
    {"metric": "Purity（群→人工類型，依案件數）", "value": purity},
    {"metric": "Inverse purity（人工類型→群，依案件數）", "value": inv_purity},
    {"metric": "ARI（群 vs 人工類型，格子）", "value": adjusted_rand_score(P.manual_type, P.cluster)},
    {"metric": "NMI（群 vs 人工類型，格子）", "value": normalized_mutual_info_score(P.manual_type, P.cluster)},
    {"metric": "ARI（K-means vs Ward）", "value": adjusted_rand_score(P.cluster, P.cluster_ward)},
    {"metric": f"ARI（方案 B 兩半，K＝{K}）", "value": float(ks[ks.chosen].ARI_B_halves.iloc[0])},
    {"metric": f"ARI（方案 A 2017–2020 vs 2021–2022，K＝{K}）", "value": float(ks[ks.chosen].ARI_A_time.iloc[0])},
    {"metric": "人工類型數（格子層級）", "value": P.manual_type.nunique()},
    {"metric": "涵蓋案件 %（件數 ≥ 300 的格子）", "value": P.n.sum() / len(M) * 100}])
write_csv(met.round(4), O / "typology_metrics.csv")

pd.set_option("display.width", 230)
print(ks.round(3).to_string(index=False)); print(prof.round(1).to_string(index=False)); print(ct.to_string()); print(met.round(3).to_string(index=False))

ck = Checks()
ck.ok("只用 2017–2022", (M.period == MAIN).all())
ck.ok(f"K＝{K} 由事先寫定的判準選出（ARI ≥ 0.8 的最大 K）", bool(ks[ks.chosen].ARI_B_halves.iloc[0] >= .8) or not (ks.ARI_B_halves >= .8).any())
ck.ok("每個格子恰屬一群、一個人工類型", P.cluster.notna().all() and P.manual_type.notna().all() and P.cell.is_unique)
ck.ok("列聯表加總＝格子件數加總", ct.values.sum() == P.n.sum())
from common import same_as_v2
same_as_v2("stage4B", ck)
ck.report()
