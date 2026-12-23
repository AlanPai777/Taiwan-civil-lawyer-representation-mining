"""E6 抽樣判斷：壓力測試（全量成本上限）＋條件式抽樣比較（Recall／Precision／穩定性）。
參考集合 C_M：主分析期、k≤3、n(z)≥300、非冗餘、明顯集中或缺乏的 (z,ℓ) 規則（ℓ=01、10）。"""
from pathlib import Path
from itertools import combinations
import time, resource, subprocess, sys, json
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent; X = ROOT / "experiments"; E6 = X / "E6"
def csv(df, p): df.to_csv(p, index=False, encoding="utf-8-sig"); return df
Q = ["00", "01", "10", "11"]; TARGET = ["01", "10"]; STRONG = 1.5
FEAT = ["cause_group", "amount_bin", "procedure", "specialty", "court_type", "court"]
NAME = dict(zip(FEAT, ["案由", "金額", "程序", "專業", "法院類型", "法院"]))
M = pd.read_parquet(ROOT / "data/cases_M.parquet", columns=FEAT + ["quadrant", "period"])
M = M[M.period == "2017–2022"].reset_index(drop=True)
for c in FEAT: M[c] = NAME[c] + "=" + M[c].astype(str)
for c in FEAT + ["quadrant"]: M[c] = M[c].astype("category")
N = len(M); nl = M.quadrant.value_counts().reindex(Q); b = nl / N

def enumerate_w(d, w, kmax=3):
    """加權列舉：回傳每個條件的四象限（加權）件數。"""
    d = d.assign(w=w); parts = []
    for k in range(1, kmax + 1):
        for sub in combinations(FEAT, k):
            t = d.groupby(list(sub) + ["quadrant"], observed=True).w.sum().unstack("quadrant", fill_value=0).reindex(columns=Q, fill_value=0)
            idx = t.index.to_frame(index=False) if k > 1 else t.index.to_frame(index=False, name=sub[0])
            parts.append(pd.DataFrame({"condition": idx.astype(str).agg(" & ".join, axis=1).values, **{q: t[q].values for q in Q}}))
    o = pd.concat(parts, ignore_index=True); o["n_z"] = o[Q].sum(axis=1); return o
def strong_rules(c, mmin, base, redundant=None):
    c = c[c.n_z >= mmin]
    if redundant is not None: c = c[~c.condition.isin(redundant)]
    out = set()
    for q in TARGET:
        l = (c[q] / c.n_z) / base[q]
        out |= {(z, q, "集中") for z in c.condition[l >= STRONG]} | {(z, q, "缺乏") for z in c.condition[l <= 1 / STRONG]}
    return out

# ---------- 參考集合（全量） ----------
t0 = time.perf_counter(); full = enumerate_w(M, 1.0); t_full = time.perf_counter() - t0
red = set(pd.read_parquet(X / "E2/E2_四象限配對主紀錄.parquet").query("redundant").condition)
CM = strong_rules(full, 300, b, red)
# 精選規則（E5 正式 208 條）的方向集合
RE = pd.read_csv(ROOT / "results/規則評估表.csv", dtype={"target": str})
robust = RE[RE.逐年穩定.isin(["每年同方向", "僅一年例外"])]
CR = {(r.condition, r.target, "集中" if r.lift > 1 else "缺乏") for r in robust.itertuples()}
CR_in = CR & CM   # 精選規則中屬於 C_M 定義範圍者（反差型在全體方向上可能不屬明顯）

# ---------- 壓力測試 ----------
stress = []
for kmax, mmin in [(3, 300), (3, 30), (4, 30), (6, 1)]:
    t0 = time.perf_counter(); c = enumerate_w(M, 1.0, kmax); sec = time.perf_counter() - t0
    stress.append({"最大條件項數": kmax, "最低條件件數": mmin, "條件數": int((c.n_z >= mmin).sum()), "秒": round(sec, 1)})
stress = pd.DataFrame(stress); stress["峰值記憶體MB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2)
csv(stress, E6 / "E6_壓力測試.csv")

# ---------- 抽樣比較 ----------
rng = np.random.default_rng(20261211); REPS = 20; rows = []; found = {}
def evaluate(design, rate, rep, S, Bset):
    inter = S & CM
    r = {"設計": design, "抽樣比例": rate, "重複": rep, "候選數": len(S), "Recall": len(inter) / len(CM), "Precision": len(inter) / len(S) if S else np.nan}
    for q in TARGET:
        cq = {x for x in CM if x[1] == q}; r[f"Recall_{q}"] = len(S & cq) / len(cq)
    for dirn in ["集中", "缺乏"]:
        cd = {x for x in CM if x[2] == dirn}; r[f"Recall_{dirn}"] = len(S & cd) / len(cd)
    r["Recall_精選規則"] = len(S & CR_in) / len(CR_in)
    r["方向顛倒數"] = len({(z, q) for z, q, d in S} & {(z, q) for z, q, d in CM} - {(z, q) for z, q, d in S & CM})
    return r
for rate in [.05, .1, .3, .5]:
    for rep in range(REPS):
        t0 = time.perf_counter(); idx = rng.random(N) < rate; d = M[idx]
        c = enumerate_w(d, 1.0 / rate); sec = time.perf_counter() - t0
        bs = d.quadrant.value_counts(normalize=True).reindex(Q)
        S = strong_rules(c, 300, bs, red); r = evaluate("簡單隨機", rate, rep, S, bs); r["秒"] = sec; rows.append(r); found.setdefault(("簡單隨機", rate), []).append(S)
# 依象限分層：每象限抽同樣件數（不均等機率），比較加權與不加權
per = 10000
for rep in range(REPS):
    idx = np.concatenate([rng.choice(np.where(M.quadrant == q)[0], per, replace=False) for q in Q]); d = M.iloc[idx]
    w = d.quadrant.map(lambda q: nl[q] / per).astype(float).to_numpy()
    for nm, ww, base in [("象限分層・加權", w, b), ("象限分層・不加權", np.ones(len(d)) * (N / len(d)), pd.Series(.25, index=Q))]:
        t0 = time.perf_counter(); c = enumerate_w(d, ww); sec = time.perf_counter() - t0
        S = strong_rules(c, 300, base, red); r = evaluate(nm, round(len(d) / N, 3), rep, S, base); r["秒"] = sec; rows.append(r); found.setdefault((nm, 0), []).append(S)
R = pd.DataFrame(rows)
# 穩定性：同設計各次發現集合的平均 Jaccard
stab = {}
for k, sets in found.items():
    js = [len(a & c) / len(a | c) for i, a in enumerate(sets) for c in sets[i + 1:] if a | c]
    stab[k] = np.mean(js)
summ = R.groupby(["設計", "抽樣比例"]).agg(**{c: (c, "mean") for c in ["候選數", "Recall", "Precision", "Recall_01", "Recall_10", "Recall_集中", "Recall_缺乏", "Recall_精選規則", "方向顛倒數", "秒"]},
                                          Recall_最小=("Recall", "min")).reset_index()
summ["重複間Jaccard"] = [stab[(d, r if not d.startswith("象限") else 0)] for d, r in zip(summ.設計, summ.抽樣比例)]
summ = csv(summ.round(3), E6 / "E6_抽樣比較.csv"); csv(R.round(4), E6 / "E6_抽樣比較_每次.csv")
json.dump({"全量列舉秒": round(t_full, 2), "C_M": len(CM), "C_M_01": sum(1 for x in CM if x[1] == "01"), "C_M_10": sum(1 for x in CM if x[1] == "10"),
           "精選規則_屬C_M": len(CR_in), "精選規則_208": len(CR), "重複次數": REPS, "分層每象限": per}, open(E6 / "E6_參數.json", "w"), ensure_ascii=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(stress.to_string(index=False)); print(summ.to_string(index=False)); print(json.load(open(E6 / "E6_參數.json")))
