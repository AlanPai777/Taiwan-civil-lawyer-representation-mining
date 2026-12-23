"""最少件數的補充檢查：把 E1 的五級件數切得更細，看「前半明顯的條件在後半仍成立」的比例怎麼隨件數變化。

只用來說明 300 件附近的變化，不改變 E1 的判準和選擇。算法直接呼叫 rules.stability，只換件數的分級。
方案 B 的找規律段（和 11 相同的資料），不使用挑規律段和 2023–2025。

輸入：../experiments/conditions/B_find.parquet、B_find_a.parquet、B_find_b.parquet、../experiments/E0_E1/E1_stability.csv
輸出：../robustness/threshold_E1_fine_bins.csv
執行：python3 83_E1_fine_bins.py
"""
import numpy as np, pandas as pd
import rules
from rules import metrics, redundancy, stability, base_of
from common import ROOT, Checks, read_csv, write_csv

EDGES = [30, 50, 75, 100, 150, 200, 250, 300, 400, 500, 700, 1000, 2000, 3000, np.inf]


def load(f):
    c = pd.read_parquet(ROOT / f"experiments/conditions/{f}.parquet"); r = base_of(c)
    return metrics(c, *r)


C, Ca, Cb = redundancy(load("B_find")), load("B_find_a"), load("B_find_b"); ck = Checks()
keys = ["n_conditions", "n_strong_first", "same_strong_pct", "reversed_pct"]
old = read_csv(ROOT / "experiments/E0_E1/E1_stability.csv", dtype={"target": str}); old = old[old.plan == "B"].reset_index(drop=True)
ck.ok("原本五級的結果和 E1 相同", np.allclose(stability(C, Ca, Cb)[keys].to_numpy(float), old[keys].to_numpy(float)))
rules.NBINS = EDGES; rules.NLAB = [str(e) for e in EDGES[:-1]]
F = stability(C, Ca, Cb).rename(columns={"n_bin": "n_from"}); F["n_from"] = F.n_from.astype(int); F["n_to"] = F.n_from.map({a: (b - 1 if np.isfinite(b) else np.nan) for a, b in zip(EDGES, EDGES[1:])})
write_csv(F, ROOT / "robustness/threshold_E1_fine_bins.csv"); print(F.to_string(index=False))
ck.ok("細分後各級條件數的總和不變", F.groupby("target").n_conditions.sum().tolist() == old.groupby("target").n_conditions.sum().tolist()); ck.report()
