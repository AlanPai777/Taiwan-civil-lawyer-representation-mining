"""E0 基準分布、E1 門檻敏感度。只用主分析期（2017–2022）做探索；延伸期只出基準分布。"""
from pathlib import Path
from itertools import combinations
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent; X = ROOT / "experiments"
E0, E1 = X / "E0", X / "E1"
def csv(df, p): df.to_csv(p, index=False, encoding="utf-8-sig"); return df
Q = ["00", "01", "10", "11"]; TARGET = ["01", "10"]
M = pd.read_parquet(ROOT / "data/cases_M.parquet")
FEAT = [("案由", "cause_group"), ("金額", "amount_bin"), ("程序", "procedure"), ("專業", "specialty"), ("法院類型", "court_type"), ("法院", "court")]

# ================= E0 =================
t = pd.crosstab([M.period, M.end_year], M.quadrant).reindex(columns=Q)
e0a = t.assign(合計=t.sum(axis=1)); 
for q in Q: e0a[f"{q}%"] = (t[q] / t.sum(axis=1) * 100).round(2)
csv(e0a.reset_index(), E0 / "E0_象限_年度.csv")
t = pd.crosstab(M.period, M.quadrant).reindex(columns=Q)
csv(t.assign(合計=t.sum(axis=1), **{f"{q}%": (t[q] / t.sum(axis=1) * 100).round(2) for q in Q}).reset_index(), E0 / "E0_象限_期間.csv")
rows = []
for n, c in FEAT:
    vc = M[M.period == "2017–2022"][c].value_counts()
    rows.append((n, c, len(vc), int(vc.min()), vc.idxmin(), int((vc < 1000).sum()), int(M[c].isna().sum())))
csv(pd.DataFrame(rows, columns=["特徵", "欄位", "類別數", "最小類別件數", "最小類別", "不足1000件的類別數", "缺失"]), E0 / "E0_特徵規模.csv")

def metrics(c, N, nq):
    c = c.copy()
    for q in Q:
        c[f"p{q}"] = c[f"n{q}"] / c.n_z
        c[f"e{q}"] = c.n_z * nq[q] / N
        c[f"lift{q}"] = c[f"n{q}"] / c[f"e{q}"]
        c[f"delta{q}"] = c[f"p{q}"] - nq[q] / N
    c["D"] = c.p01 - c.p10
    return c
cond = {}
for tag, per in [("main", "2017–2022"), ("ext", "2023–2025"), ("main_a", None), ("main_b", None)]:
    c = pd.read_parquet(X / f"conditions_{tag}.parquet")
    N = int(c[c.k == 1].groupby("features").n_z.sum().iloc[0]); nq = {q: int(c[c.features == "案由"][f"n{q}"].sum()) for q in Q}
    cond[tag] = (metrics(c, N, nq), N, nq)
C, N, nq = cond["main"]
single = C[C.k == 1][["condition", "n_z"] + [f"n{q}" for q in Q] + [f"p{q}" for q in Q] + ["lift01", "lift10", "D"]].copy()
for q in Q: single[f"p{q}"] = (single[f"p{q}"] * 100).round(2)
csv(single.round(3), E0 / "E0_單一特徵四象限_主分析期.csv")
# 條件規模
card = {n: M[c].nunique() for n, c in FEAT}
rows = []
for k in range(1, 7):
    theo = sum(np.prod([card[n] for n, _ in sub]) for sub in combinations(FEAT, k))
    ck = C[C.k == k]
    rows.append((k, int(theo), len(ck), *(int((ck.n_z >= m).sum()) for m in [30, 100, 300, 1000]), int((ck.n01 == 0).sum()), int((ck.n10 == 0).sum())))
e0s = csv(pd.DataFrame(rows, columns=["條件長度k", "理論組合數", "實際出現", "n(z)≥30", "n(z)≥100", "n(z)≥300", "n(z)≥1000", "01零共現", "10零共現"]), E0 / "E0_條件規模_主分析期.csv")
csv(pd.read_csv(E0 / "E0_列舉成本.csv"), E0 / "E0_列舉成本.csv")

# ================= E1 =================
# 冗餘：與某個少一項的父條件案件集合完全相同（n(z) 相同即相同，因為子集）；增量：與父條件的比例差最小值
key = {frozenset(s.split(" & ")): i for i, s in enumerate(C.condition)}
nz = C.n_z.values; p01, p10 = C.p01.values, C.p10.values
red = np.zeros(len(C), bool); inc01 = np.full(len(C), np.nan); inc10 = np.full(len(C), np.nan)
for i, s in enumerate(C.condition):
    items = s.split(" & ")
    if len(items) < 2: continue
    par = [key[frozenset(items[:j] + items[j+1:])] for j in range(len(items))]
    red[i] = any(nz[p] == nz[i] for p in par)
    inc01[i] = min(abs(p01[i] - p01[p]) for p in par); inc10[i] = min(abs(p10[i] - p10[p]) for p in par)
C["redundant"] = red; C["min_increment01"] = inc01; C["min_increment10"] = inc10
C.to_parquet(E1 / "conditions_main_metrics.parquet", index=False)

def strong(l): return np.where(l >= 1.5, "明顯集中", np.where(l <= 1/1.5, "明顯缺乏", "其他"))
tau = 0.001 * N
REF = {q: C[(C.n_z >= 30) & ~C.redundant & (strong(C[f"lift{q}"]) != "其他")] for q in TARGET}
settings = []
for v in [1, 10, 30, 100, round(.001*N), round(.005*N), round(.01*N)]:
    settings.append(("A 統一共現門檻 kmin", f"{v:,}" + ("（MinSup 0.1%）" if v == round(.001*N) else "（MinSup 0.5%）" if v == round(.005*N) else "（MinSup 1%）" if v == round(.01*N) else ""), {q: C[f"n{q}"] >= v for q in TARGET}))
for r in [.001, .005, .01, .05]:
    settings.append(("B 類別比例門檻 kmin(ℓ)", f"{r:.1%}×n(ℓ)：01≥{round(r*nq['01']):,}／10≥{round(r*nq['10']):,}", {q: C[f"n{q}"] >= max(1, round(r*nq[q])) for q in TARGET}))
for m in [1, 30, 100, 300, 1000, 3000]:
    settings.append(("C 條件件數門檻 mmin", f"{m:,}", {q: C.n_z >= m for q in TARGET}))
rows = []
for fam, val, masks in settings:
    for q in TARGET:
        s = C[masks[q]]; st = strong(s[f"lift{q}"]); ref = REF[q]
        kept = ref.index.isin(s.index)
        rows.append({"方案": fam, "門檻": val, "代理": q, "候選數": len(s), "正向(o>e)": int((s[f"n{q}"] > s[f"e{q}"]).sum()),
                     "負向(o<e)": int((s[f"n{q}"] < s[f"e{q}"]).sum()), "零共現": int((s[f"n{q}"] == 0).sum()),
                     "零共現且e≥5": int(((s[f"n{q}"] == 0) & (s[f"e{q}"] >= 5)).sum()),
                     "低頻(s<0.1%)": int((s[f"n{q}"] < tau).sum()), "明顯集中": int((st == "明顯集中").sum()), "明顯缺乏": int((st == "明顯缺乏").sum()),
                     "冗餘比例%": round(s.redundant.mean() * 100, 1) if len(s) else np.nan,
                     "參考集合涵蓋率_集中%": round(kept[strong(ref[f"lift{q}"]) == "明顯集中"].mean() * 100, 1),
                     "參考集合涵蓋率_缺乏%": round(kept[strong(ref[f"lift{q}"]) == "明顯缺乏"].mean() * 100, 1)})
e1 = csv(pd.DataFrame(rows), E1 / "E1_門檻敏感度.csv")

# 穩定性：主分析期前後兩半（2017–2019 vs 2020–2022），依 n(z) 分組
Ca, Na, nqa = cond["main_a"]; Cb, Nb, nqb = cond["main_b"]
j = C[["condition", "n_z", "k", "redundant"]].merge(Ca[["condition", "n01", "e01", "n10", "e10"]], on="condition").merge(Cb[["condition", "n01", "e01", "n10", "e10"]], on="condition", suffixes=("_a", "_b"))
bins = [30, 100, 300, 1000, 3000, np.inf]; lab = ["30–99", "100–299", "300–999", "1000–2999", "≥3000"]
j["n_bin"] = pd.cut(j.n_z, bins, right=False, labels=lab)
rows = []
for q in TARGET:
    la = (j[f"n{q}_a"] + .5) / (j[f"e{q}_a"] + .5); lb = (j[f"n{q}_b"] + .5) / (j[f"e{q}_b"] + .5)
    j[f"dlog{q}"] = np.abs(np.log(la / lb)); j[f"sa{q}"] = strong(la); j[f"sb{q}"] = strong(lb)
    for b, g in j[j.n_bin.notna() & ~j.redundant].groupby("n_bin", observed=True):
        sg = g[g[f"sa{q}"] != "其他"]
        rows.append({"代理": q, "n(z)": b, "條件數": len(g), "Lift 對數差中位數": round(g[f"dlog{q}"].median(), 3),
                     "前半明顯者數": len(sg), "後半同向且明顯%": round((sg[f"sa{q}"] == sg[f"sb{q}"]).mean() * 100, 1) if len(sg) else np.nan,
                     "後半方向相反%": round(((sg[f"sa{q}"] == "明顯集中") & (g.loc[sg.index, f"n{q}_b"] < g.loc[sg.index, f"e{q}_b"]) |
                                         (sg[f"sa{q}"] == "明顯缺乏") & (g.loc[sg.index, f"n{q}_b"] > g.loc[sg.index, f"e{q}_b"])).mean() * 100, 1) if len(sg) else np.nan})
stab = csv(pd.DataFrame(rows), E1 / "E1_穩定性_依條件件數.csv")

# 條件長度 kmax：各長度新增的明顯、非冗餘、且相對父條件有實質增量（≥2 個百分點）的候選
rows = []
for k in range(1, 7):
    ck = C[(C.k == k) & (C.n_z >= 100)]
    for q in TARGET:
        sk = ck[(strong(ck[f"lift{q}"]) != "其他") & ~ck.redundant]
        inc = sk[f"min_increment{q}"]
        rows.append({"k": k, "代理": q, "n(z)≥100 條件數": len(ck), "明顯且非冗餘": len(sk),
                     "相對每個父條件都≥2個百分點": int((inc >= .02).sum()) if k > 1 else len(sk),
                     "比例%": round(((inc >= .02).mean() if k > 1 else 1) * 100, 1) if len(sk) else np.nan})
kk = csv(pd.DataFrame(rows), E1 / "E1_條件長度.csv")

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
for f in ["E0_象限_期間.csv", "E0_特徵規模.csv", "E0_條件規模_主分析期.csv"]: print("\n##", f); print(pd.read_csv(E0 / f).to_string(index=False))
print("\n## 單一特徵（主分析期，依 lift01 排序前後）"); s = single.sort_values("lift01"); print(s[["condition", "n_z", "p01", "p10", "lift01", "lift10"]].to_string(index=False))
print("\n## E1"); print(e1.to_string(index=False)); print(stab.to_string(index=False)); print(kk.to_string(index=False))
print("N", N, nq, "冗餘條件比例", round(C.redundant.mean()*100, 1))
