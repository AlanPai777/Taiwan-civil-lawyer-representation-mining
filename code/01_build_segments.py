"""v3：複製 v2 01，重建資料切分到 v3/data，最後檢查和 v2 的 segments.parquet 完全相同。

以下為 v2 原說明。資料段：把 M 的每件案件分到「找規律 find／挑規律 select／最終測試 test」。

輸入：../data/cases_M.parquet（只讀 case_id、period、end_year；2023–2025 只取 ID 與年度，不讀任何結果或代理欄位）
輸出：../data/segments.parquet（case_id、end_year、seg_B、seg_A）、../data/segments_summary.csv
執行：python3 01_build_segments.py

方案 B（主要）：2017–2022 在每個終結年內，以固定亂數種子隨機分成兩半，前半為 find、後半為 select（各年比例相同，E5 逐年檢查不受影響）。
方案 A（敏感度）：2017–2020 為 find、2021–2022 為 select。
兩方案的 test 都是 2023–2025。
"""
from pathlib import Path
import numpy as np, pandas as pd
from common import ROOT, V2, CASES_M, SEGMENTS, MAIN, EXT, Checks, write_csv
D = ROOT / "data"; D.mkdir(exist_ok=True)
SEED = 20261216                                        # 固定種子：重跑結果相同
M = pd.read_parquet(CASES_M, columns=["case_id", "period", "end_year"])


def split_B(df, seed):
    rng = np.random.default_rng(seed)
    seg = pd.Series("test", index=df.index, dtype=object)
    for y in sorted(df.loc[df.period == MAIN, "end_year"].unique()):
        idx = df.index[(df.period == MAIN) & (df.end_year == y)].to_numpy()
        idx = idx[np.argsort(df.loc[idx, "case_id"].to_numpy(), kind="stable")]   # 先依 ID 排序，不受讀檔順序影響
        idx = rng.permutation(idx); h = len(idx) // 2
        seg.loc[idx[:h]] = "find"; seg.loc[idx[h:]] = "select"
    return seg


S = M[["case_id", "end_year"]].copy()
S["seg_B"] = split_B(M, SEED)
S["seg_A"] = np.where(M.period == EXT, "test", np.where(M.end_year <= 2020, "find", "select"))
S = S.astype({"seg_B": "category", "seg_A": "category"})
S.to_parquet(SEGMENTS, index=False)

rows = []
for plan in ["seg_B", "seg_A"]:
    for seg in ["find", "select", "test"]:
        g = S[S[plan] == seg]
        rows.append({"plan": plan[-1], "segment": seg, "n": len(g), "years": f"{g.end_year.min()}–{g.end_year.max()}",
                     **{str(y): int((g.end_year == y).sum()) for y in range(2017, 2026)}})
summ = write_csv(pd.DataFrame(rows), D / "segments_summary.csv")
print(summ.to_string(index=False))

ck = Checks()
ck.ok("case_id 唯一且與 M 一一對應", S.case_id.is_unique and len(S) == len(M) == 1_073_085)
for plan in ["seg_B", "seg_A"]:
    ck.ok(f"{plan}：三段加總＝M", S[plan].value_counts().sum() == len(M))
    ck.ok(f"{plan}：test＝2023–2025 全部（359,207）", ((S[plan] == "test") == (M.period == EXT)).all() and (S[plan] == "test").sum() == 359_207)
b = S[S.seg_B != "test"].groupby(["end_year", "seg_B"], observed=True).size().unstack()
ck.ok("方案 B：每年兩半相差 ≤ 1 件", (b["select"] - b["find"]).between(0, 1).all())
ck.ok("方案 B：重跑結果相同（同種子）", split_B(M, SEED).equals(S.seg_B.astype(object)))
ck.ok("方案 B：換種子結果不同（確實隨機）", not split_B(M, SEED + 1).equals(S.seg_B.astype(object)))
ck.ok("方案 A：find＝2017–2020、select＝2021–2022",
      S.loc[S.seg_A == "find", "end_year"].between(2017, 2020).all() and S.loc[S.seg_A == "select", "end_year"].between(2021, 2022).all())
old = pd.read_parquet(V2 / "data/segments.parquet")
ck.ok("v3 切分＝v2 切分（case_id、end_year、seg_B、seg_A 逐列相同）",
      old.case_id.equals(S.case_id) and all(old[c].astype(str).equals(S[c].astype(str)) for c in ["end_year", "seg_B", "seg_A"]))
ck.ok("寫入的是目前版本的 data/，不是舊版", SEGMENTS.parent == ROOT / "data" and V2 not in SEGMENTS.parents)
ck.report()
