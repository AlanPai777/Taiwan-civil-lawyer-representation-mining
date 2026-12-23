"""精確列舉所有合法條件 z（1–6 個特徵的值組合），計數四象限。
輸出 ../experiments/conditions_{期間}.parquet。之後的 E0/E1 都讀這個檔。"""
from pathlib import Path
from itertools import combinations
import time, resource
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
FEAT = [("案由", "cause_group"), ("金額", "amount_bin"), ("程序", "procedure"), ("專業", "specialty"), ("法院類型", "court_type"), ("法院", "court")]
Q = ["00", "01", "10", "11"]
M = pd.read_parquet(ROOT / "data/cases_M.parquet", columns=[c for _, c in FEAT] + ["quadrant", "period", "end_year"])
for _, c in FEAT: M[c] = M[c].astype("category")
def enumerate_conditions(d):
    rows = []
    for k in range(1, len(FEAT) + 1):
        for sub in combinations(FEAT, k):
            cols = [c for _, c in sub]
            t = d.groupby(cols + ["quadrant"], observed=True).size().unstack("quadrant", fill_value=0).reindex(columns=Q, fill_value=0)
            t = t[t.sum(axis=1) > 0]
            idx = t.index.to_frame(index=False) if isinstance(t.index, pd.MultiIndex) else t.index.to_frame(index=False, name=cols[0])
            cond = idx.apply(lambda r: " & ".join(f"{n}={r[c]}" for n, c in sub), axis=1)
            rows.append(pd.DataFrame({"condition": cond.values, "k": k, "features": "+".join(n for n, _ in sub),
                                      **{f"n{q}": t[q].values for q in Q}}))
    out = pd.concat(rows, ignore_index=True)
    out["n_z"] = out[[f"n{q}" for q in Q]].sum(axis=1)
    return out
log = []
for tag, d in [("main", M[M.period == "2017–2022"]), ("ext", M[M.period == "2023–2025"]),
               ("main_a", M[M.end_year.between(2017, 2019)]), ("main_b", M[M.end_year.between(2020, 2022)])]:
    t0 = time.time(); c = enumerate_conditions(d); sec = time.time() - t0
    c.to_parquet(ROOT / f"experiments/conditions_{tag}.parquet", index=False)
    log.append((tag, len(d), len(c), round(sec, 1)))
    print(tag, "案件", len(d), "條件", len(c), f"{sec:.1f}s", c.groupby("k").size().to_dict())
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2  # macOS: bytes
pd.DataFrame(log, columns=["資料", "案件數", "條件數", "列舉秒數"]).assign(峰值記憶體MB=round(peak)).to_csv(ROOT / "experiments/E0/E0_列舉成本.csv", index=False, encoding="utf-8-sig")
print("峰值記憶體 MB", round(peak))
