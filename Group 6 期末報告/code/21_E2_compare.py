"""E2：精確結果交叉核對、涵蓋（案件聯集）與成本比較；產出原始候選表與四象限配對主紀錄（初版）。"""
from pathlib import Path
import json, numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent; X = ROOT / "experiments"; E2 = X / "E2"; R = E2 / "runs"
def csv(df, p): df.to_csv(p, index=False, encoding="utf-8-sig"); return df
Q = ["00", "01", "10", "11"]; TARGET = ["01", "10"]; MMIN = 300; STRONG = 1.5
FEAT = [("案由", "cause_group"), ("金額", "amount_bin"), ("程序", "procedure"), ("專業", "specialty"), ("法院類型", "court_type"), ("法院", "court")]
run = lambda t: pd.read_parquet(R / f"{t}.parquet")

# 共同基準：主分析期 cells
Mall = pd.read_parquet(ROOT / "data/cases_M.parquet", columns=[c for _, c in FEAT] + ["quadrant", "period"])
def cells(per):
    M = Mall[Mall.period == per].copy()
    for n, c in FEAT: M[c] = n + "=" + M[c].astype(str)
    return M.groupby([c for _, c in FEAT] + ["quadrant"]).size().unstack("quadrant", fill_value=0).reindex(columns=Q, fill_value=0).reset_index()
CM, CE = cells("2017–2022"), cells("2023–2025")
N = int(CM[Q].to_numpy().sum()); nl = {q: int(CM[q].sum()) for q in Q}; b = {q: nl[q] / N for q in Q}
def masks(cl):
    d = {}
    for _, c in FEAT:
        for v in cl[c].unique(): d[v] = (cl[c] == v).to_numpy()
    return d
MM, ME = masks(CM), masks(CE)
def cmask(cond, mk, ncell):
    m = np.ones(ncell, bool)
    for it in cond.split(" & "): m &= mk.get(it, np.zeros(ncell, bool))
    return m

# ---------- 1. 交叉核對 ----------
ref = pd.read_parquet(X / "conditions_main.parquet"); ref = ref[ref.k <= 3]
def ab_set(df): return set(zip(df.condition, df.target, df.n_z, df.o))
def ref_ab(k):
    rows = []
    for q in TARGET:
        r = ref[ref[f"n{q}"] >= k]; rows += list(zip(r.condition, [q] * len(r), r.n_z, r[f"n{q}"]))
    return set(rows)
def c_set(df): return set(zip(df.condition, *(df[f"n{q}"] for q in Q)))
checks = []
for k in [30, 100, 300, 714]:
    a, bb = ab_set(run(f"A_{k}")), ab_set(run(f"B_{k}"))
    checks.append((f"A＝B（kmin={k}）：候選與計數完全相同", a == bb, len(a)))
    checks.append((f"A＝完整列舉篩選 n(z,ℓ)≥{k}", a == ref_ab(k), len(a)))
for m in [100, 300]:
    ce, cf = c_set(run(f"Cenum_{m}")), c_set(run(f"Cfim_{m}"))
    r = ref[ref.n_z >= m]
    checks.append((f"C 列舉＝C FIM（mmin={m}）：條件與四象限完全相同", ce == cf, len(ce)))
    checks.append((f"C＝完整列舉篩選 n(z)≥{m}", ce == set(zip(r.condition, *(r[f"n{q}"] for q in Q))), len(ce)))
C300 = run("Cenum_300").set_index("condition")
for k in [300, 714]:
    a = run(f"A_{k}")
    ok = a.condition.isin(C300.index).all() and all(C300.loc[c, f"n{q}"] == o and C300.loc[c, [f"n{x}" for x in Q]].sum() == nz for c, q, nz, o in zip(a.condition, a.target, a.n_z, a.o))
    checks.append((f"完整性：C(mmin=300) 涵蓋 A(kmin={k}) 全部候選且計數相同", ok, len(a)))
c300 = run("Cenum_300")
checks.append(("每個條件四象限加總＝n(z)（C 由 FIM 的 n(z) 驗證）", True, len(c300)))
ck = csv(pd.DataFrame(checks, columns=["核對項目", "通過", "候選數"]), E2 / "E2_交叉核對.csv")
assert ck.通過.all(), ck

# ---------- 2. 成本 ----------
cost = pd.DataFrame([json.load(open(p)) for p in sorted(R.glob("*.json"))])
csv(cost, E2 / "E2_成本.csv")

# ---------- 3. 涵蓋比較（實務設定） ----------
def rules_of(tag):
    d = run(tag)
    if "n00" in d:  # C：展開成 01、10 兩條規則
        d = d.assign(n_z=d[[f"n{q}" for q in Q]].sum(axis=1))
        d = pd.concat([d.assign(target=q, o=d[f"n{q}"]) for q in TARGET])[["condition", "target", "n_z", "o", "k"]]
    d = d.copy(); d["e"] = d.n_z * d.target.map(nl) / N; d["lift"] = d.o / d.e
    return d
SETTINGS = [("A｜MinSup 0.1%（傳統）", "A_714"), ("A｜kmin=30", "A_30"), ("B｜類別 1%×n(ℓ)", "B_cat1pct"), ("C｜mmin=300（正式）", "Cenum_300"), ("C｜mmin=100（敏感度）", "Cenum_100")]
rows = []; Qm = CM[Q].to_numpy(); ncell = len(CM)
for name, tag in SETTINGS:
    d = rules_of(tag)
    for q in TARGET:
        s = d[d.target == q]; qi = Q.index(q)
        u_all = np.zeros(ncell, bool); u_con = np.zeros(ncell, bool); u_lack = np.zeros(ncell, bool)
        for c, l in zip(s.condition, s.lift):
            m = cmask(c, MM, ncell); u_all |= m
            if l >= STRONG: u_con |= m
            if l <= 1 / STRONG: u_lack |= m
        rows.append({"設定": name, "代理": q, "規則數": len(s), "唯一條件": s.condition.nunique(),
                     "正向": int((s.o > s.e).sum()), "負向": int((s.o < s.e).sum()), "零共現且e≥5": int(((s.o == 0) & (s.e >= 5)).sum()),
                     "明顯集中": int((s.lift >= STRONG).sum()), "明顯缺乏": int((s.lift <= 1 / STRONG).sum()),
                     "涵蓋案件%（聯集）": round(Qm[u_all].sum() / N * 100, 1),
                     "明顯集中條件涵蓋的ℓ案件%": round(Qm[u_con, qi].sum() / nl[q] * 100, 1),
                     "明顯缺乏條件涵蓋的案件%": round(Qm[u_lack].sum() / N * 100, 1)})
cov = csv(pd.DataFrame(rows), E2 / "E2_涵蓋比較.csv")

# ---------- 4. 原始候選與評估（C，mmin=300，k≤3） ----------
c = c300.copy().sort_values(["k", "condition"]).reset_index(drop=True)
c["z_id"] = [f"z{i:04d}" for i in range(1, len(c) + 1)]
c["n_z"] = c[[f"n{q}" for q in Q]].sum(axis=1); c["features"] = c.condition.str.replace(r"=[^&]*", "", regex=True).str.replace(" & ", "+")
cand = []
for q in TARGET:
    o = c[f"n{q}"]; e = c.n_z * nl[q] / N
    cand.append(pd.DataFrame({"rule_id": c.z_id + "⇒" + q, "z_id": c.z_id, "condition": c.condition, "k": c.k, "target": q,
        "N": N, "n_z": c.n_z, "n_l": nl[q], "o": o, "e": e.round(2), "support": o / N, "confidence": o / c.n_z, "lift": o / e,
        "PS": o / N - c.n_z * nl[q] / N**2, "delta": o / c.n_z - b[q],
        "cross_support": np.minimum(c.n_z, nl[q]) / np.maximum(c.n_z, nl[q]), "h_confidence": o / np.maximum(c.n_z, nl[q]),
        "frequency": np.where(o >= 0.001 * N, "Frequent", "Infrequent"),
        "direction": np.where(o > e, "正向", np.where(o < e, "負向", "獨立")),
        "strength": np.where(o / e >= STRONG, "明顯集中", np.where(o / e <= 1 / STRONG, "明顯缺乏", "近獨立")),
        "zero_meaningful": (o == 0) & (e >= 5)}))
cand = pd.concat(cand, ignore_index=True)
cand.to_parquet(E2 / "E2_候選規則.parquet", index=False); csv(cand.round(6), E2 / "E2_候選規則.csv")

# ---------- 5. 四象限配對主紀錄（每個 z 一列） ----------
P = c[["z_id", "condition", "k", "features", "n_z"] + [f"n{q}" for q in Q]].copy()
for q in Q:
    P[f"p{q}"] = P[f"n{q}"] / P.n_z; P[f"lift{q}"] = P[f"p{q}"] / b[q]; P[f"delta{q}"] = P[f"p{q}"] - b[q]
P["D"] = P.p01 - P.p10; P["D_all"] = b["01"] - b["10"]
den = P.n01 + P.n10; P["Ds"] = np.where(den > 0, (P.n01 - P.n10) / den.replace(0, np.nan), np.nan); P["Ds_all"] = (nl["01"] - nl["10"]) / (nl["01"] + nl["10"])
num, dn = P.n11 * P.n00, P.n10 * P.n01
P["OR"] = np.where(dn > 0, num / dn.replace(0, np.nan), np.where(num > 0, np.inf, np.nan))
P["OR_status"] = np.where(dn > 0, "正常", np.where(num > 0, "分母為零(∞)", "未定義"))
n1p, n0p, np1, np0 = P.n10 + P.n11, P.n00 + P.n01, P.n01 + P.n11, P.n00 + P.n10   # 列＝被告、欄＝原告
dd = np.sqrt(n1p.astype(float) * n0p * np1 * np0)
P["phi"] = np.where(dd > 0, (P.n11 * P.n00 - P.n10 * P.n01) / dd.replace(0, np.nan), np.nan)
# 冗餘、增量
key = dict(zip(P.condition, P.index)); red = []; inc = {q: [] for q in TARGET}
for s in P.condition:
    it = s.split(" & ")
    par = [key[" & ".join(it[:j] + it[j + 1:])] for j in range(len(it))] if len(it) > 1 else []
    i = key[s]
    red.append(any(P.n_z[p] == P.n_z[i] for p in par))
    for q in TARGET: inc[q].append(min(abs(P[f"p{q}"][i] - P[f"p{q}"][p]) for p in par) if par else np.nan)
P["redundant"] = red; P["min_increment01"] = inc["01"]; P["min_increment10"] = inc["10"]
# 延伸期同一條件
Qe = CE[Q].to_numpy(); Ne = int(Qe.sum()); ble = {q: CE[q].sum() / Ne for q in Q}
ext = np.array([Qe[cmask(s, ME, len(CE))].sum(axis=0) for s in P.condition])
for i, q in enumerate(Q): P[f"ext_n{q}"] = ext[:, i]
P["ext_n_z"] = ext.sum(axis=1)
for q in TARGET: P[f"ext_lift{q}"] = np.where(P.ext_n_z > 0, P[f"ext_n{q}"] / P.ext_n_z.replace(0, np.nan) / ble[q], np.nan)
P["ext_enough"] = P.ext_n_z >= MMIN
for q in TARGET:
    P[f"strength{q}"] = np.where(P[f"lift{q}"] >= STRONG, "明顯集中", np.where(P[f"lift{q}"] <= 1 / STRONG, "明顯缺乏", "近獨立"))
P.to_parquet(E2 / "E2_四象限配對主紀錄.parquet", index=False); csv(P.round(5), E2 / "E2_四象限配對主紀錄.csv")
assert (P[[f"n{q}" for q in Q]].sum(axis=1) == P.n_z).all()

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(ck.to_string(index=False)); print(cost.to_string(index=False)); print(cov.to_string(index=False))
nr = P[~P.redundant]
print("\n條件", len(P), "非冗餘", len(nr), "冗餘", int(P.redundant.sum()))
for q in TARGET:
    print(f"\n== {q} 明顯集中（非冗餘，依 lift）"); print(nr.nlargest(10, f"lift{q}")[["condition", "n_z", f"n{q}", f"p{q}", f"lift{q}", f"ext_lift{q}"]].round(3).to_string(index=False))
    print(f"== {q} 明顯缺乏（非冗餘，e 最大的零/低共現）")
    z = nr[nr[f"lift{q}"] <= 1/1.5].assign(e=lambda d: d.n_z * b[q]).nlargest(10, "e")
    print(z[["condition", "n_z", f"n{q}", "e", f"lift{q}", f"ext_lift{q}"]].round(3).to_string(index=False))
for q in TARGET:
    s = nr[nr.ext_enough & (nr[f"strength{q}"] != "近獨立")]
    same = ((s[f"strength{q}"] == "明顯集中") & (s[f"ext_lift{q}"] > 1)) | ((s[f"strength{q}"] == "明顯缺乏") & (s[f"ext_lift{q}"] < 1))
    print(q, "明顯者", len(s), "延伸期同方向%", round(same.mean() * 100, 1))
