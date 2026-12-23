"""v3：照 v2 10 重跑（不改邏輯），並檢查結果與 v2 完全相同（重現性）。

以下為 v2 原說明。依資料段精確列舉所有條件 z（1–6 個特徵的值組合），計數四象限。只用 2017–2022。

輸入：../data/cases_M.parquet（經 common.load_cases）、../data/segments.parquet；
      ../history/v1/experiments/conditions_main.parquet（v1，只用來核對）
輸出：../experiments/conditions/{tag}.parquet，tag：
      main（2017–2022 全部，核對 v1 用）
      B_find、B_select、B_find_a、B_find_b（方案 B；find_a/b＝找規律段再隨機分半，給 E1 重驗門檻）
      A_find、A_select、A_find_a、A_find_b（方案 A；find_a/b＝2017–2018／2019–2020）
執行：python3 10_enumerate_conditions.py
"""
import time
import numpy as np, pandas as pd
from common import ROOT, V1, V2, MAIN, load_cases, load_segments, Checks
from rules import FEAT, Q, enumerate_conditions
O = ROOT / "experiments" / "conditions"; O.mkdir(parents=True, exist_ok=True)
SEED_HALF = 20261217                                   # 找規律段再分半用（和 01 的種子不同）
M = load_cases(["case_id", "end_year", "quadrant"] + [c for _, c in FEAT])
for _, c in FEAT: M[c] = M[c].astype("category")
for plan in "BA":
    M = M.merge(load_segments(plan).rename(columns={"segment": f"seg_{plan}"}), on="case_id", how="left")


def halves_B(d, seed):
    """找規律段在每年內再隨機分半（同 01 的做法）。"""
    rng = np.random.default_rng(seed); h = pd.Series("b", index=d.index)
    for y in sorted(d.end_year.unique()):
        idx = d.index[d.end_year == y].to_numpy(); idx = idx[np.argsort(d.loc[idx, "case_id"].to_numpy(), kind="stable")]
        idx = rng.permutation(idx); h.loc[idx[: len(idx) // 2]] = "a"
    return h


fB = M[M.seg_B == "find"]; hB = halves_B(fB, SEED_HALF)
fA = M[M.seg_A == "find"]
DATA = {"main": M,
        "B_find": fB, "B_select": M[M.seg_B == "select"], "B_find_a": fB[hB == "a"], "B_find_b": fB[hB == "b"],
        "A_find": fA, "A_select": M[M.seg_A == "select"], "A_find_a": fA[fA.end_year <= 2018], "A_find_b": fA[fA.end_year >= 2019]}
C = {}
for tag, d in DATA.items():
    t0 = time.time(); c = enumerate_conditions(d); C[tag] = c
    c.to_parquet(O / f"{tag}.parquet", index=False)
    print(f"{tag:9s} 案件 {len(d):>7,}  條件 {len(c):>6,}  {time.time() - t0:.1f}s")

ck = Checks()
ck.ok("只用 2017–2022", (M.period == MAIN).all() and M.end_year.max() <= 2022)
v1 = pd.read_parquet(V1 / "experiments/conditions_main.parquet")
cols = ["condition", "k", "features"] + [f"n{q}" for q in Q] + ["n_z"]
a = C["main"][cols].sort_values("condition").reset_index(drop=True); b = v1[cols].sort_values("condition").reset_index(drop=True)
ck.ok(f"main 列舉與 v1 conditions_main 完全相同（{len(b):,} 個條件）", a.equals(b))
for plan in "BA":
    s = C[f"{plan}_find"].set_index("condition")[[f"n{q}" for q in Q]].add(C[f"{plan}_select"].set_index("condition")[[f"n{q}" for q in Q]], fill_value=0)
    ck.ok(f"方案 {plan}：找規律＋挑規律＝main（每個條件的四象限）", s.reindex(a.condition).astype(int).to_numpy().tolist() == a[[f"n{q}" for q in Q]].to_numpy().tolist())
    s = C[f"{plan}_find_a"].set_index("condition")[[f"n{q}" for q in Q]].add(C[f"{plan}_find_b"].set_index("condition")[[f"n{q}" for q in Q]], fill_value=0)
    f = C[f"{plan}_find"].set_index("condition")[[f"n{q}" for q in Q]]
    ck.ok(f"方案 {plan}：找規律兩半相加＝找規律", s.reindex(f.index).astype(int).equals(f))
ck.ok("方案 B 找規律兩半件數相差 ≤ 6（每年 ≤ 1）", abs(len(DATA["B_find_a"]) - len(DATA["B_find_b"])) <= 6)
for tag in DATA:
    ck.ok(f"v3 {tag} 與 v2 完全相同（重現性）", C[tag].sort_values("condition").reset_index(drop=True).equals(
        pd.read_parquet(V2 / "experiments/conditions" / f"{tag}.parquet").sort_values("condition").reset_index(drop=True)))
ck.report()
