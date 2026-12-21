"""v3：複製 v2 rules.py，唯一的方法改變是 E3 在挑規律段加入條件式 Fisher 精確檢定與 Holm 校正
（v3/docs/preregistration_v3.md 第 2 節）。classify_E3(test=False) 與 v2 完全相同，供重現性檢查。

以下為 v2 原說明。E0–E5 的規則探勘邏輯（照 v1 code/10、11、21 第 5 步、30、40、50 逐行改寫成函式）。

v1 的「主分析期／延伸期」在 v2 換成「找規律段／挑規律段」：
  第一段（find）：列舉條件、算 Lift、相對父條件。
  第二段（select；v1 為延伸期）：重現檢查（E3）、保守強度（E4）。欄名前綴由參數 sec 決定（v1＝"ext_"，v2＝"sel_"）。
函式只做計算，不讀檔；10、11、30、40、50 呼叫這裡，並用 v1 的輸入重跑一次，確認結果和 v1 相同。
"""
from itertools import combinations
import numpy as np, pandas as pd
from scipy.stats import hypergeom

FEAT = [("案由", "cause_group"), ("金額", "amount_bin"), ("程序", "procedure"), ("專業", "specialty"), ("法院類型", "court_type"), ("法院", "court")]
ORDER = [n for n, _ in FEAT]
COL = dict(FEAT)
Q = ["00", "01", "10", "11"]; TARGET = ["01", "10"]
STRONG = 1.5; LS = np.log(STRONG); MMIN = 300; KMAX = 3
ALPHA = 0.05                                           # v3：Holm 的 α（事前登記）


# ---------- v3：檢定與多重比較 ----------
def fisher_one_sided(a, nz, pq, pn, greater):
    """條件式 Fisher 精確檢定（單尾）。父條件 P 內共 pn 件、其中 pq 件屬象限 q；z（P 的子集）有 nz 件、其中 a 件屬 q。
    greater=True 檢定 z 比 P 的其餘案件更集中於 q（右尾），False 檢定更缺乏（左尾）。即超幾何分布的尾機率。"""
    if greater:
        return float(hypergeom.sf(a - 1, pn, pq, nz))
    return float(hypergeom.cdf(a, pn, pq, nz))


def holm(p):
    """Holm 校正後的 p 值（不需要假設檢定之間獨立）。p 為一維陣列，NaN 不計入。"""
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = ~np.isnan(p); v = p[ok]; m = len(v)
    if m == 0: return out
    o = np.argsort(v, kind="stable"); adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * v[o]))
    r = np.empty(m); r[o] = adj; out[ok] = r; return out


def bh(p):
    """Benjamini–Hochberg 校正後的 p 值（偽發現率）。只供穩健性並列報告。"""
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = ~np.isnan(p); v = p[ok]; m = len(v)
    if m == 0: return out
    o = np.argsort(v, kind="stable"); adj = v[o] * m / (np.arange(m) + 1)
    adj = np.minimum(1, np.minimum.accumulate(adj[::-1])[::-1]); r = np.empty(m); r[o] = adj; out[ok] = r; return out


# ---------- 10：列舉（v1 10_enumerate_conditions.py） ----------
def enumerate_conditions(d, kmax=6):
    rows = []
    for k in range(1, kmax + 1):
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


def base_of(c):
    """由 k=1 的「案由」條件取 N 與各象限件數（同 v1 11_E0_E1.py；所有案件恰有一個案由）。"""
    a = c[c.features == "案由"]
    return int(a.n_z.sum()), {q: int(a[f"n{q}"].sum()) for q in Q}


# ---------- 11：E1（v1 11_E0_E1.py） ----------
def metrics(c, N, nq):
    c = c.copy()
    for q in Q:
        c[f"p{q}"] = c[f"n{q}"] / c.n_z; c[f"e{q}"] = c.n_z * nq[q] / N
        c[f"lift{q}"] = c[f"n{q}"] / c[f"e{q}"]; c[f"delta{q}"] = c[f"p{q}"] - nq[q] / N
    c["D"] = c.p01 - c.p10
    return c


def redundancy(C):
    """冗餘：與某個少一項的父條件 n(z) 相同；增量：與父條件比例差的最小值。C 須含全部父條件。"""
    key = {frozenset(s.split(" & ")): i for i, s in enumerate(C.condition)}
    nz = C.n_z.values; p01, p10 = C.p01.values, C.p10.values
    red = np.zeros(len(C), bool); inc01 = np.full(len(C), np.nan); inc10 = np.full(len(C), np.nan)
    for i, s in enumerate(C.condition):
        items = s.split(" & ")
        if len(items) < 2: continue
        par = [key[frozenset(items[:j] + items[j + 1:])] for j in range(len(items))]
        red[i] = any(nz[p] == nz[i] for p in par)
        inc01[i] = min(abs(p01[i] - p01[p]) for p in par); inc10[i] = min(abs(p10[i] - p10[p]) for p in par)
    C = C.copy(); C["redundant"] = red; C["min_increment01"] = inc01; C["min_increment10"] = inc10
    return C


def strong(l):
    return np.where(l >= STRONG, "明顯集中", np.where(l <= 1 / STRONG, "明顯缺乏", "其他"))


NBINS = [30, 100, 300, 1000, 3000, np.inf]; NLAB = ["30–99", "100–299", "300–999", "1000–2999", "≥3000"]


def stability(C, Ca, Cb):
    """C：要決定門檻的資料（n(z) 以它為準）；Ca、Cb：它的兩半。前半明顯者在後半是否同向且明顯。"""
    j = C[["condition", "n_z", "k", "redundant"]].merge(Ca[["condition", "n01", "e01", "n10", "e10"]], on="condition") \
        .merge(Cb[["condition", "n01", "e01", "n10", "e10"]], on="condition", suffixes=("_a", "_b"))
    j["n_bin"] = pd.cut(j.n_z, NBINS, right=False, labels=NLAB)
    rows = []
    for q in TARGET:
        la = (j[f"n{q}_a"] + .5) / (j[f"e{q}_a"] + .5); lb = (j[f"n{q}_b"] + .5) / (j[f"e{q}_b"] + .5)
        j[f"dlog{q}"] = np.abs(np.log(la / lb)); j[f"sa{q}"] = strong(la); j[f"sb{q}"] = strong(lb)
        for b, g in j[j.n_bin.notna() & ~j.redundant].groupby("n_bin", observed=True):
            sg = g[g[f"sa{q}"] != "其他"]
            rev = ((sg[f"sa{q}"] == "明顯集中") & (g.loc[sg.index, f"n{q}_b"] < g.loc[sg.index, f"e{q}_b"]) |
                   (sg[f"sa{q}"] == "明顯缺乏") & (g.loc[sg.index, f"n{q}_b"] > g.loc[sg.index, f"e{q}_b"]))
            rows.append({"target": q, "n_bin": b, "n_conditions": len(g), "median_abs_log_diff": round(g[f"dlog{q}"].median(), 3),
                         "n_strong_first": len(sg), "same_strong_pct": round((sg[f"sa{q}"] == sg[f"sb{q}"]).mean() * 100, 1) if len(sg) else np.nan,
                         "reversed_pct": round(rev.mean() * 100, 1) if len(sg) else np.nan})
    return pd.DataFrame(rows)


def length_table(C, inc_pp=.02, min_n=MMIN):
    """各條件長度中，明顯、非冗餘、且相對每個父條件都有 ≥ inc_pp 增量的比例。
    min_n：只看件數 ≥ min_n 的條件。v1、v2 用 100 件，v3 修正 5 改用最少件數（300 件），讓「最少件數 → 最多項數」的順序一致。"""
    rows = []
    for k in range(1, 7):
        ck = C[(C.k == k) & (C.n_z >= min_n)]
        for q in TARGET:
            sk = ck[(strong(ck[f"lift{q}"]) != "其他") & ~ck.redundant]; inc = sk[f"min_increment{q}"]
            rows.append({"k": k, "target": q, "n_conditions_min_n": len(ck), "min_n": min_n, "strong_nonredundant": len(sk),
                         "increment_2pp": int((inc >= inc_pp).sum()) if k > 1 else len(sk),
                         "pct": round(((inc >= inc_pp).mean() if k > 1 else 1) * 100, 1) if len(sk) else np.nan})
    return pd.DataFrame(rows)


# 事先寫定的門檻判準（由 v1 E1 的文字轉成規則；決策紀錄 v2 V10）
def choose_mmin(st, same=80.0, rev=7.0):
    """最小的 n(z) 級距下界：兩種代理都「後半同向且明顯 ≥ same%」且「方向相反 < rev%」，且更大的級距也都符合。"""
    ok = st.groupby("n_bin", observed=True).apply(lambda g: bool((g.same_strong_pct >= same).all() and (g.reversed_pct < rev).all()))
    ok = ok.reindex(NLAB)
    for i, lab in enumerate(NLAB):
        if ok.iloc[i:].all():
            return int(NBINS[i])
    return None


def choose_kmax(lt, pct=5.0):
    """最大的 k：至少一種代理有 ≥ pct% 的明顯非冗餘條件，相對每個父條件都有 ≥ 2 個百分點增量。"""
    ok = lt.groupby("k").pct.max() >= pct
    return int(ok[ok].index.max())


# ---------- 30 前置：四象限配對主紀錄（v1 21_E2_compare.py 第 5 步） ----------
def build_master(fc, sc, b, b2, sec="sel_", mmin=MMIN, kmax=KMAX):
    """fc：第一段全部條件計數；sc：第二段全部條件計數（可為 None）；b、b2：兩段各象限整體比例。"""
    c = fc[(fc.k <= kmax) & (fc.n_z >= mmin)].copy().sort_values(["k", "condition"]).reset_index(drop=True)
    c["z_id"] = [f"z{i:04d}" for i in range(1, len(c) + 1)]
    P = c[["z_id", "condition", "k", "features", "n_z"] + [f"n{q}" for q in Q]].copy()
    for q in Q:
        P[f"p{q}"] = P[f"n{q}"] / P.n_z; P[f"lift{q}"] = P[f"p{q}"] / b[q]; P[f"delta{q}"] = P[f"p{q}"] - b[q]
    key = dict(zip(P.condition, P.index)); red = []; inc = {q: [] for q in TARGET}
    for s in P.condition:
        it = s.split(" & ")
        par = [key[" & ".join(it[:j] + it[j + 1:])] for j in range(len(it))] if len(it) > 1 else []
        i = key[s]
        red.append(any(P.n_z[p] == P.n_z[i] for p in par))
        for q in TARGET: inc[q].append(min(abs(P[f"p{q}"][i] - P[f"p{q}"][p]) for p in par) if par else np.nan)
    P["redundant"] = red; P["min_increment01"] = inc["01"]; P["min_increment10"] = inc["10"]
    if sc is not None:
        s2 = sc.set_index("condition").reindex(P.condition)
        for q in Q: P[f"{sec}n{q}"] = s2[f"n{q}"].fillna(0).astype(int).values
        P[f"{sec}n_z"] = P[[f"{sec}n{q}" for q in Q]].sum(axis=1)
        for q in TARGET: P[f"{sec}lift{q}"] = np.where(P[f"{sec}n_z"] > 0, P[f"{sec}n{q}"] / P[f"{sec}n_z"].replace(0, np.nan) / b2[q], np.nan)
        P[f"{sec}enough"] = P[f"{sec}n_z"] >= mmin
    for q in TARGET:
        P[f"strength{q}"] = np.where(P[f"lift{q}"] >= STRONG, "明顯集中", np.where(P[f"lift{q}"] <= 1 / STRONG, "明顯缺乏", "近獨立"))
    return P


# ---------- 30：E3（v1 30_E3.py） ----------
def classify_E3(P, N, b, b2, sec="sel_", seg="挑規律段", trad_min=None, mmin=MMIN, strong_thr=STRONG,
                test=True, N2=None, nq2=None, alpha=ALPHA):
    """每個條件 × 代理一列：最佳父條件、相對父條件、第二段重現、研究價值分類。
    trad_min：傳統 MinSup 0.1% 的共現件數門檻（v1＝714）；共現 ≥ 此值即「傳統門檻也找得到」。
    strong_thr：「明顯」的 Lift 門檻，同時用於相對父條件的倍數（v1＝1.5；WP4 敏感度用 1.25、2.0）。
    v3：test=True 時，對每個直接父條件做單尾條件式 Fisher 檢定（方向依找規律段的最佳父條件），取最大 p 值，
    再對「進入挑規律段檢查的候選」做 Holm 校正；N2、nq2 為挑規律段的總件數與各象限件數（父條件＝全部案件時用）。
    test=False 時與 v2 完全相同。"""
    if test and (N2 is None or nq2 is None):
        raise ValueError("test=True 需要 N2、nq2（挑規律段的總件數與各象限件數）")
    ls = np.log(strong_thr)
    key = dict(zip(P.condition, P.index)); rows = []
    for i, r in P.iterrows():
        it = r.condition.split(" & ")
        parents = [key[" & ".join(it[:j] + it[j + 1:])] for j in range(len(it))] if len(it) > 1 else [None]
        for q in TARGET:
            o, nz, oe, nze = r[f"n{q}"], r.n_z, r[f"{sec}n{q}"], r[f"{sec}n_z"]
            best = None
            for p in parents:
                pp = b[q] if p is None else P.at[p, f"p{q}"]
                ppe = b2[q] if p is None else (P.at[p, f"{sec}n{q}"] / P.at[p, f"{sec}n_z"] if P.at[p, f"{sec}n_z"] else np.nan)
                e_par = nz * pp; ratio = (o + .5) / (e_par + .5)
                if best is None or abs(np.log(ratio)) < abs(np.log(best[1])):
                    best = ("全部案件" if p is None else P.at[p, "condition"], ratio, e_par, pp, ppe)
            par, ratio, e_par, pp, ppe = best
            e_par2 = nze * ppe if nze else np.nan
            ratio2 = (oe + .5) / (e_par2 + .5) if nze else np.nan
            pmax = np.nan
            if test and nze >= mmin:
                greater = ratio > 1; ps = []
                for p in parents:
                    pq, pn = (nq2[q], N2) if p is None else (P.at[p, f"{sec}n{q}"], P.at[p, f"{sec}n_z"])
                    ps.append(fisher_one_sided(int(oe), int(nze), int(pq), int(pn), greater))
                pmax = max(ps)
            rows.append({"z_id": r.z_id, "condition": r.condition, "k": r.k, "target": q, "n_z": nz, "o": o,
                         "e": nz * b[q], "lift": r[f"lift{q}"], "redundant": r.redundant,
                         "best_parent": par, "p_parent": pp, "e_parent": e_par, "lift_vs_parent": ratio,
                         f"{sec}n_z": nze, f"{sec}o": oe, f"{sec}lift": r[f"{sec}lift{q}"], f"{sec}lift_vs_parent": ratio2,
                         f"{sec}p": pmax})
    D = pd.DataFrame(rows)
    D["frequency"] = np.where(D.o >= 0.001 * N, "高頻", "低頻")
    D["strength"] = np.where(D.lift >= strong_thr, "明顯集中", np.where(D.lift <= 1 / strong_thr, "明顯缺乏", "近獨立"))
    D["zero"] = D.o == 0
    D["zero_meaningful_global"] = D.zero & (D.e >= 5); D["zero_meaningful_parent"] = D.zero & (D.e_parent >= 5)
    D["in_traditional"] = (D.o >= trad_min) if trad_min is not None else np.nan
    D["novel_vs_parent"] = np.abs(np.log(D.lift_vs_parent)) >= ls
    D[f"{sec}enough"] = D[f"{sec}n_z"] >= mmin
    same_dir = np.sign(np.log(D.lift_vs_parent)) == np.sign(np.log(D[f"{sec}lift_vs_parent"]))
    D[f"{sec}replicated"] = np.where(~D[f"{sec}enough"], f"{seg}件數不足", np.where(same_dir, "同方向", "方向相反"))
    if test:
        fam = ~D.redundant & (D.strength != "近獨立") & D.novel_vs_parent & D[f"{sec}enough"]   # 進入挑規律段檢查的候選
        D[f"{sec}in_family"] = fam
        D[f"{sec}p_holm"] = holm(np.where(fam, D[f"{sec}p"], np.nan)); D[f"{sec}p_bh"] = bh(np.where(fam, D[f"{sec}p"], np.nan))
        D[f"{sec}holm_pass"] = fam & (D[f"{sec}p_holm"] <= alpha); D[f"{sec}bh_pass"] = fam & (D[f"{sec}p_bh"] <= alpha)
        passed = D[f"{sec}holm_pass"].to_numpy()
    else:
        passed = np.ones(len(D), bool)
    D["value_class"] = np.select(
        [D.redundant, D.strength == "近獨立", ~D.novel_vs_parent, D[f"{sec}replicated"] == f"{seg}件數不足",
         (D[f"{sec}replicated"] == "同方向") & passed, D[f"{sec}replicated"] == "同方向"],
        ["冗餘", "近獨立", "由父條件解釋", f"明顯且有新資訊（{seg}件數不足）", "有研究價值", f"明顯且有新資訊（{seg}未通過檢定）"],
        f"明顯且有新資訊（{seg}反轉）")
    D["parent_direction"] = np.where(D.lift_vs_parent > 1, "比父條件集中", "比父條件缺乏")
    D["value_type"] = np.where(D.value_class != "有研究價值", "", np.where((D.lift > 1) == (D.lift_vs_parent > 1), "強化型（與全體同方向）", "反差型（與全體方向相反）"))
    return D


VALUE_ORDER = lambda seg: ["冗餘", "近獨立", "由父條件解釋", f"明顯且有新資訊（{seg}件數不足）", f"明顯且有新資訊（{seg}反轉）",
                           f"明顯且有新資訊（{seg}未通過檢定）", "有研究價值"]


# ---------- 40：E4 保守強度與近似重複（v1 40_E4.py 的選規則部分） ----------
def jaccard(a, b_, na, nb, NZ):
    ia = dict(x.split("=", 1) for x in a.split(" & ")); ib = dict(x.split("=", 1) for x in b_.split(" & "))
    if any(k in ib and ib[k] != v for k, v in ia.items()): return 0.0
    u = {**ia, **ib}; key = " & ".join(f"{k}={u[k]}" for k in ORDER if k in u)
    inter = NZ.get(key, 0); return inter / (na + nb - inter)


def dedup(V, thr, NZ):
    V = V.sort_values(["k", "n_z"], ascending=[True, False]).reset_index(drop=True)
    rep = [-1] * len(V)
    for i in range(len(V)):
        if rep[i] != -1: continue
        rep[i] = i
        for j in range(i + 1, len(V)):
            if rep[j] != -1 or V.target[j] != V.target[i] or (V.lift_vs_parent[j] > 1) != (V.lift_vs_parent[i] > 1): continue
            if jaccard(V.condition[i], V.condition[j], V.n_z[i], V.n_z[j], NZ) >= thr: rep[j] = i
    V["cluster_rep"] = [V.rule_id[r] for r in rep]; V["is_rep"] = np.array([r == i for i, r in enumerate(rep)], dtype=bool)   # v3：沒有規則時也要是布林欄
    return V


def select_E4(D, NZ, sec="sel_", thr=.9, e_parent_min=10):
    """D：classify_E3 的輸出。回傳 (精選規則 R, 近似重複分群 V, 敏感度表)。"""
    D = D.copy()
    D["rule_id"] = D.z_id + "⇒" + D.target
    D["abs_log_lift"] = np.abs(np.log((D.o + .5) / (D.e + .5))); D["abs_log_parent"] = np.abs(np.log(D.lift_vs_parent))
    sgn = np.sign(np.log(D.lift_vs_parent)) == np.sign(np.log(D[f"{sec}lift_vs_parent"]))
    D["conservative"] = np.where(D[f"{sec}enough"] & sgn, np.minimum(D.abs_log_parent, np.abs(np.log(D[f"{sec}lift_vs_parent"]))), 0)
    D["cause"] = D.condition.str.extract(r"案由=([^&]+)")[0].str.strip().fillna("（無案由）")
    val = D[D.value_class == "有研究價值"].copy()
    sens = []
    for t in [.8, .9, .95]:
        v = dedup(val.copy(), t, NZ)
        sens.append({"jaccard": t, "e_parent_min": None, "n_rules": len(v), "n_rep": int(v.is_rep.sum()),
                     "n01": int((v.is_rep & (v.target == "01")).sum()), "n10": int((v.is_rep & (v.target == "10")).sum())})
    V = dedup(val[val.e_parent >= e_parent_min].copy(), thr, NZ)
    V["cluster_size"] = V.groupby("cluster_rep").rule_id.transform("size")
    R = V[V.is_rep].copy()
    sens.append({"jaccard": thr, "e_parent_min": e_parent_min, "n_rules": int((val.e_parent >= e_parent_min).sum()), "n_rep": len(R),
                 "n01": int((R.target == "01").sum()), "n10": int((R.target == "10").sum())})
    R["類型"] = np.where(R.value_type.str.startswith("反差"), "反差型", np.where(R.lift_vs_parent > 1, "強化型・集中", "強化型・缺乏"))
    R = R.sort_values(["target", "類型", "conservative"], ascending=[True, True, False])
    R["排名"] = R.groupby(["target", "類型"]).cumcount() + 1
    return R, V, pd.DataFrame(sens)


# ---------- 30＋40 一次跑完（WP4 敏感度、置換檢定用） ----------
def pipeline(fc, sc, NZ, mmin=MMIN, kmax=KMAX, strong_thr=STRONG, test=True):
    """fc、sc：找規律段與挑規律段的條件計數（至少含 k ≤ kmax）。回傳 (主紀錄 P, E3 分類 D, 精選規則 R)。"""
    (N, nq), (N2, nq2) = base_of(fc), base_of(sc)
    b, b2 = {q: nq[q] / N for q in Q}, {q: nq2[q] / N2 for q in Q}
    P = build_master(fc, sc, b, b2, sec="sel_", mmin=mmin, kmax=kmax)
    D = classify_E3(P, N, b, b2, sec="sel_", trad_min=round(.001 * N), mmin=mmin, strong_thr=strong_thr, test=test, N2=N2, nq2=nq2)
    R, _, _ = select_E4(D, NZ, sec="sel_")
    return P, D, R


def drop_feature(c, name):
    """拿掉含某特徵的條件（等於列舉時不用這個特徵）。"""
    return c[~c.condition.str.contains(rf"(?:^| ){name}=", regex=True)].reset_index(drop=True)


# ---------- 50：E5 逐年穩定（v1 50_E5.py 第 4 步） ----------
def mask_of(M, cond):
    m = np.ones(len(M), bool)
    for it in cond.split(" & "):
        k, v = it.split("=", 1); m &= (M[COL[k]].astype(str) == v).to_numpy()
    return m


def yearly_E5(R, M, min_year_n=100):
    """M：要檢查的年度範圍的案件（v2 只含 2017–2022）。逐年「相對父條件」方向是否與第一段相同。"""
    cache = {}
    get = lambda c: cache.setdefault(c, mask_of(M, c))
    yrs = sorted(M.end_year.unique()); EY = M.end_year.to_numpy(); QQ = M.quadrant.to_numpy(); rows = []
    for r in R.itertuples():
        mz = get(r.condition); mp = np.ones(len(M), bool) if r.best_parent == "全部案件" else get(r.best_parent)
        want = r.lift_vs_parent > 1; ok = tot = 0; lo, hi = np.inf, -np.inf
        for y in yrs:
            zy = mz & (EY == y); py = mp & (EY == y); nz, npar = zy.sum(), py.sum()
            if nz < min_year_n or npar == 0: continue
            pp = (QQ[py] == r.target).mean(); e = nz * pp
            if e + (QQ[zy] == r.target).sum() == 0: continue
            ratio = ((QQ[zy] == r.target).sum() + .5) / (e + .5)
            tot += 1; ok += (ratio > 1) == want; lo, hi = min(lo, ratio), max(hi, ratio)
        rows.append({"rule_id": r.rule_id, "years_valid": tot, "years_same": ok,
                     "yearly_ratio_min": lo if tot else np.nan, "yearly_ratio_max": hi if tot else np.nan})
    ys = pd.DataFrame(rows)
    ys["yearly"] = np.where(ys.years_valid == 0, "件數不足", np.where(ys.years_same == ys.years_valid, "每年同方向",
                            np.where(ys.years_same >= ys.years_valid - 1, "僅一年例外", "多年不一致")))
    ys["robust"] = ys.yearly.isin(["每年同方向", "僅一年例外"])
    return ys
