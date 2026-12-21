"""資料切分的檢查：找規律段和挑規律段的組成是否相同。

2017 到 2022 年的案件在每一年內隨機分成兩半（報告 4.7 節）。這支程式比較兩半在四種代理情形和六個特徵上，
每一個類別的比例，算出兩半相差多少百分點。

另外用 87_seed_sensitivity.py 的另外 4 個種子（同樣的切法函式）重切，檢查換切法後兩半是否也一樣。

輸入：../data/segments.parquet、../../data/cases_M.parquet
輸出：../data/split_balance.csv（主要切法：每個特徵的每個類別，兩半的比例和差距）
      ../data/split_balance_seeds.csv（五種切法：每個特徵中兩半相差最多的百分點）
執行：python3 99_split_balance.py
"""
import numpy as np, pandas as pd
from common import ROOT, V1, Checks, write_csv

FEAT = {"quadrant": "代理情形", "cause_group": "案由", "amount_bin": "金額", "procedure": "程序", "specialty": "專業類別", "court_type": "法院類型", "court": "法院"}
seg = pd.read_parquet(ROOT / "data/segments.parquet", columns=["case_id", "seg_B"])
M = pd.read_parquet(V1 / "data/cases_M.parquet", columns=["case_id", "end_year"] + list(FEAT)).merge(seg, on="case_id")
M = M[M.seg_B.isin(["find", "select"])]
rows = []
for f, name in FEAT.items():
    t = pd.crosstab(M[f].astype(str), M.seg_B, normalize="columns") * 100
    for k, r in t.iterrows(): rows.append(dict(feature=name, category=k, find_pct=round(r["find"], 3), select_pct=round(r["select"], 3), diff_pp=round(r["find"] - r["select"], 3)))
out = write_csv(pd.DataFrame(rows), ROOT / "data/split_balance.csv")
g = out.assign(a=out.diff_pp.abs()).groupby("feature").a.max().round(2)
print("各特徵中，兩半比例相差最多的類別（百分點）：", g.to_dict())


def split_half(d, seed, labels=("find", "select")):
    """和 87_seed_sensitivity.py 相同：每年內依 case_id 排序後以種子洗牌、對半切。"""
    rng = np.random.default_rng(seed); o = pd.Series(labels[1], index=d.index, dtype=object)
    for y in sorted(d.end_year.unique()):
        idx = d.index[d.end_year == y].to_numpy(); idx = idx[np.argsort(d.loc[idx, "case_id"].to_numpy(), kind="stable")]
        idx = rng.permutation(idx); o.loc[idx[: len(idx) // 2]] = labels[0]
    return o


A = M.drop(columns="seg_B").reset_index(drop=True); S = []
for seed in (20261216, 1, 2, 3, 4):
    sg = split_half(A, seed)
    if seed == 20261216: same = bool((sg.values == M.reset_index(drop=True).seg_B.values).all())
    for f, name in FEAT.items():
        t = pd.crosstab(A[f].astype(str), sg, normalize="columns") * 100; S.append(dict(seed=seed, feature=name, max_diff_pp=round(float((t["find"] - t["select"]).abs().max()), 3)))
S = write_csv(pd.DataFrame(S), ROOT / "data/split_balance_seeds.csv"); print("五種切法，兩半相差最多（百分點）：", S.groupby("seed").max_diff_pp.max().to_dict())
ck = Checks(); yr = pd.crosstab(M.end_year, M.seg_B)
ck.ok("兩半件數相同", (M.seg_B == "find").sum() == (M.seg_B == "select").sum())
ck.ok("每一年內兩半件數相同", (yr["find"] == yr["select"]).all())
ck.ok("每個類別兩半相差都不到 0.3 個百分點", out.diff_pp.abs().max() < .3)
ck.ok("重切的主要切法和 segments.parquet 完全相同", same)
ck.ok("另外 4 種切法，每個類別兩半相差也都不到 0.5 個百分點", S.max_diff_pp.max() < .5)
ck.report()
