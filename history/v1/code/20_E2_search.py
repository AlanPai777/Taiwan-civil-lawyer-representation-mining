"""E2 單一搜尋方法（獨立子程序執行，量測時間與峰值記憶體）。
用法：python3 20_E2_search.py <方法> <門檻> [期間]
  A <kmin>   通用 FIM：完整 transactions 上 FP-Growth，保留含代理項目的項目集，產生 z⇒ℓ
  B <kmin>   代理限定 FIM：在 Mℓ 內 FP-Growth 找 z（件數即 n(z,ℓ)），再回 M 取 n(z)；kmin 可寫 cat1pct＝1%×n(ℓ)
  Cenum <m>  條件搜尋（列舉）：groupby 列舉所有 k≤3 條件，n(z)≥m，計數四象限
  Cfim <m>   條件搜尋（FIM）：只用條件項目做 FP-Growth（n(z)≥m），再回 M 計數四象限
A、B 讀 transactions.jsonl.gz；C 讀 cases_M.parquet。"""
import sys, time, gzip, json, resource
from pathlib import Path
from itertools import combinations
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "experiments/E2/runs"
KMAX = 3; TARGET = ["01", "10"]; Q = ["00", "01", "10", "11"]
FEAT = [("案由", "cause_group"), ("金額", "amount_bin"), ("程序", "procedure"), ("專業", "specialty"), ("法院類型", "court_type"), ("法院", "court")]
ORDER = {n: i for i, (n, _) in enumerate(FEAT)}
method, thr = sys.argv[1], sys.argv[2]; period = sys.argv[3] if len(sys.argv) > 3 else "2017–2022"
tag = f"{method}_{thr}" + ("" if period == "2017–2022" else "_ext")
canon = lambda items: " & ".join(sorted(items, key=lambda s: ORDER[s.split("=")[0]]))
t0 = time.perf_counter()

def load_transactions():
    rows = []
    with gzip.open(ROOT / "data/transactions.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)
            if t["period"] == period: rows.append(t["items"])
    return rows
def onehot(rows):
    df = pd.DataFrame(rows)
    return pd.get_dummies(df, prefix="", prefix_sep="").astype(bool)
def cells_from_M():
    M = pd.read_parquet(ROOT / "data/cases_M.parquet", columns=[c for _, c in FEAT] + ["quadrant", "period"])
    M = M[M.period == period]
    for n, c in FEAT: M[c] = n + "=" + M[c].astype(str)
    cells = M.groupby([c for _, c in FEAT] + ["quadrant"]).size().unstack("quadrant", fill_value=0).reindex(columns=Q, fill_value=0).reset_index()
    return M, cells
def count_on_cells(cells, conds):
    """回 M 計數：conds 為 item tuple 清單；回傳每個條件的四象限件數。"""
    item_mask = {}
    for _, c in FEAT:
        for v in cells[c].unique(): item_mask[v] = (cells[c] == v).to_numpy()
    Qm = cells[Q].to_numpy()
    out = np.zeros((len(conds), 4), dtype=np.int64)
    for i, z in enumerate(conds):
        m = item_mask[z[0]].copy()
        for it in z[1:]: m &= item_mask[it]
        out[i] = Qm[m].sum(axis=0)
    return out

if method == "A":
    from mlxtend.frequent_patterns import fpgrowth
    X = onehot(load_transactions()); N = len(X); k = int(thr)
    fi = fpgrowth(X, min_support=(k - 0.5) / N, use_colnames=True, max_len=KMAX + 1)
    fi["n"] = (fi.support * N).round().astype(int)
    sup = {frozenset(s): n for s, n in zip(fi.itemsets, fi.n)}
    rows = []
    for s, n in sup.items():
        ag = [i for i in s if i.startswith("代理=")]
        if len(ag) != 1 or ag[0][3:] not in TARGET or len(s) < 2: continue
        z = s - {ag[0]}; rows.append((canon(z), ag[0][3:], sup[frozenset(z)], n, len(z)))
    res = pd.DataFrame(rows, columns=["condition", "target", "n_z", "o", "k"])
elif method == "B":
    from mlxtend.frequent_patterns import fpgrowth
    rows_all = load_transactions(); _, cells = cells_from_M()
    nl = {q: sum(1 for r in rows_all if r[-1] == f"代理={q}") for q in Q}
    res = []
    for q in TARGET:
        k = round(0.01 * nl[q]) if thr == "cat1pct" else int(thr)
        sub = [r[:-1] for r in rows_all if r[-1] == f"代理={q}"]; X = onehot(sub); Nl = len(X)
        fi = fpgrowth(X, min_support=(k - 0.5) / Nl, use_colnames=True, max_len=KMAX)
        conds = [tuple(sorted(s, key=lambda x: ORDER[x.split("=")[0]])) for s in fi.itemsets]
        cnt = count_on_cells(cells, conds)
        res.append(pd.DataFrame({"condition": [" & ".join(c) for c in conds], "target": q, "n_z": cnt.sum(axis=1),
                                 "o": (fi.support * Nl).round().astype(int).values, "k": [len(c) for c in conds]}))
    res = pd.concat(res, ignore_index=True)
elif method == "Cenum":
    M, _ = cells_from_M(); m = int(thr); parts = []
    for k in range(1, KMAX + 1):
        for sub in combinations([c for _, c in FEAT], k):
            t = M.groupby(list(sub) + ["quadrant"], observed=True).size().unstack("quadrant", fill_value=0).reindex(columns=Q, fill_value=0)
            t = t[t.sum(axis=1) >= m]
            if not len(t): continue
            idx = t.index.to_frame(index=False) if k > 1 else t.index.to_frame(index=False, name=sub[0])
            parts.append(pd.DataFrame({"condition": idx.agg(" & ".join, axis=1).values, "k": k, **{f"n{q}": t[q].values for q in Q}}))
    res = pd.concat(parts, ignore_index=True)
elif method == "Cfim":
    from mlxtend.frequent_patterns import fpgrowth
    M, cells = cells_from_M(); m = int(thr)
    X = pd.get_dummies(M[[c for _, c in FEAT]], prefix="", prefix_sep="").astype(bool); N = len(X)
    fi = fpgrowth(X, min_support=(m - 0.5) / N, use_colnames=True, max_len=KMAX)
    conds = [tuple(sorted(s, key=lambda x: ORDER[x.split("=")[0]])) for s in fi.itemsets]
    cnt = count_on_cells(cells, conds)
    res = pd.DataFrame({"condition": [" & ".join(c) for c in conds], "k": [len(c) for c in conds], **{f"n{q}": cnt[:, i] for i, q in enumerate(Q)}})
    assert (res[[f"n{q}" for q in Q]].sum(axis=1).values == (fi.support * N).round().astype(int).values).all(), "四象限加總≠n(z)"
sec = time.perf_counter() - t0
res.to_parquet(OUT / f"{tag}.parquet", index=False)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
json.dump({"method": method, "threshold": thr, "period": period, "rows": len(res), "seconds": round(sec, 2), "peak_MB": round(peak)},
          open(OUT / f"{tag}.json", "w"), ensure_ascii=False)
print(tag, len(res), f"{sec:.1f}s", f"{peak:.0f}MB")
