"""兩階段分析。輸入 ../data/cases_M.parquet（先跑 build_data.py），輸出到 ../tables/。勝敗定義為候選版本。"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
from mlxtend.frequent_patterns import fpgrowth

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "tables"
def save(df, name): df.to_csv(T / name, index=False, encoding="utf-8-sig"); return df

M = pd.read_parquet(ROOT / "data/cases_M.parquet")
M["amt"] = M.amount_bin_legal.fillna("金額缺失")
M["year"] = M.end_year.astype(int)
COMBOS = ["雙方無", "僅原告", "僅被告", "雙方有"]
SUB = ["勝訴", "敗訴", "勝敗互見"]

# ---------- 第二階段：代理分布（母體 M） ----------
def dist(col, name):
    c = pd.crosstab([M.period, M[col]], M.lawyer_combo)[COMBOS]
    n = c.sum(axis=1)
    out = (c.div(n, axis=0) * 100).round(2).add_suffix("%")
    out.insert(0, "n", n)
    return save(out.reset_index(), name)
for col, name in [("cause_group", "S2_代理分布_案由.csv"), ("amt", "S2_代理分布_金額.csv"),
                  ("year", "S2_代理分布_年度.csv"), ("court_type", "S2_代理分布_法院類型.csv"),
                  ("court", "S2_代理分布_法院.csv")]:
    dist(col, name)
save(pd.crosstab(M.period, M.lawyer_combo, margins=True).reset_index(), "S2_代理組合件數.csv")
save(pd.crosstab(M.outcome_sequence, M.period, margins=True).sort_values("All", ascending=False).reset_index(), "S0_終結情形組合.csv")

# ---------- 第一階段：樣本定義 ----------
J = M[M.outcome_sequence.isin(SUB)].copy()                     # 主版本：單一標籤實體結果
J["res"] = J.outcome_sequence
labs = M.outcome_sequence.str.split(">").map(lambda L: sorted({x for x in L if x in SUB}))
J2 = M[labs.map(len).eq(1)].copy()                             # 替代版：只含一種實體標籤，可伴隨撤回等
J2["res"] = labs[J2.index].str[0]
save(pd.DataFrame([(p, int((M.period == p).sum()), int((J.period == p).sum()), int((J2.period == p).sum()))
                   for p in ["main", "extension"]], columns=["period", "M", "Mj主版本", "Mj替代版"]), "S1_樣本數.csv")
save(pd.DataFrame([(p, c, len(g), *((g.res == r).mean() * 100 for r in ["勝訴", "勝敗互見", "敗訴"]))
                   for (p, c), g in J.groupby(["period", "lawyer_combo"])],
                  columns=["period", "代理組合", "n", "原告全勝%", "勝敗互見%", "被告全勝%"]).round(2), "S1_代理與結果.csv")

# 四組固定一方的比較：(名稱, 對照組, 有律師組, 看哪一方)
CONTRASTS = [("被告無律師時，原告請律師", "雙方無", "僅原告", "P"),
             ("被告有律師時，原告請律師", "僅被告", "雙方有", "P"),
             ("原告無律師時，被告請律師", "雙方無", "僅被告", "D"),
             ("原告有律師時，被告請律師", "僅原告", "雙方有", "D")]
def win(res, side, mode):
    full = res.eq("勝訴" if side == "P" else "敗訴")
    return full if mode == "全勝" else full | res.eq("勝敗互見")

def contrast(d, ctrl, trt, y, strata, min_n=30):
    """分層比較；回傳 dict。y 為布林欄位名。權重=有律師組的件數。"""
    g = d[d.lawyer_combo.isin([ctrl, trt])]
    raw1, raw0 = g[g.lawyer_combo == trt][y], g[g.lawyer_combo == ctrl][y]
    t = g.groupby(strata + ["lawyer_combo"], observed=True)[y].agg(["sum", "size"]).unstack("lawyer_combo").dropna()
    if len(t) == 0 or ("sum", ctrl) not in t or ("sum", trt) not in t: return None
    a, n1 = t[("sum", trt)], t[("size", trt)]
    c, n0 = t[("sum", ctrl)], t[("size", ctrl)]
    keep = (n1 >= min_n) & (n0 >= min_n)
    if not keep.any(): return None
    a, n1, c, n0 = (x[keep].astype(float) for x in (a, n1, c, n0))
    p1, p0, w = a / n1, c / n0, n1 / n1.sum()
    diff = (w * (p1 - p0)).sum()
    se = np.sqrt((w**2 * (p1*(1-p1)/n1 + p0*(1-p0)/n0)).sum())
    # Mantel-Haenszel OR 與 Robins-Breslow-Greenland 信賴區間
    b, dd = n1 - a, n0 - c
    N = n1 + n0
    R, S = a*dd/N, b*c/N
    P, Q = (a+dd)/N, (b+c)/N
    Rs, Ss = R.sum(), S.sum()
    orv = Rs / Ss
    v = (P*R).sum()/(2*Rs**2) + (P*S + Q*R).sum()/(2*Rs*Ss) + (Q*S).sum()/(2*Ss**2)
    return {"原始_對照%": raw0.mean()*100, "原始_有律師%": raw1.mean()*100, "原始差pp": (raw1.mean()-raw0.mean())*100,
            "分層_對照%": (w*p0).sum()*100, "分層_有律師%": (w*p1).sum()*100, "分層差pp": diff*100,
            "差_CI低": (diff-1.96*se)*100, "差_CI高": (diff+1.96*se)*100,
            "OR_MH": orv, "OR_CI低": np.exp(np.log(orv)-1.96*np.sqrt(v)), "OR_CI高": np.exp(np.log(orv)+1.96*np.sqrt(v)),
            "納入有律師件數": int(n1.sum()), "涵蓋率%": n1.sum()/len(raw1)*100,
            "格子數": int(keep.sum()), "有律師較高格子數": int((p1 > p0).sum())}

def run(d, mode, strata, extra):
    rows = []
    for per, g in d.groupby("period"):
        g = g.copy()
        for name, ctrl, trt, side in CONTRASTS:
            g["y"] = win(g.res, side, mode)
            r = contrast(g, ctrl, trt, "y", strata)
            if r: rows.append({**extra, "period": per, "比較": name, **r})
    return rows
BASE = ["cause_group", "amt"]
main_rows = run(J, "全勝", BASE, {"版本": "主版本"})
save(pd.DataFrame(main_rows).round(3), "S1_四組比較.csv")
rob = (main_rows
       + run(J, "至少部分勝訴", BASE, {"版本": "至少部分勝訴"})
       + run(J2, "全勝", BASE, {"版本": "納入伴隨撤回等的案件"})
       + run(J, "全勝", BASE + ["court_type", "year"], {"版本": "再分法院類型與年度"})
       + run(J[~J.is_remand & ~J.is_continued_trial & ~J.is_mediation_arbitration & J.has_counterclaim.eq(0)], "全勝", BASE, {"版本": "排除更審/續審/調解仲裁/反訴"})
       + run(J[~J.cause_group.eq("其他")], "全勝", BASE, {"版本": "排除案由其他"}))
save(pd.DataFrame(rob).round(3), "S1_穩健性.csv")

# 各案由（金額分層）
rows = []
for per in ["main", "extension"]:
    for cause, g in J[J.period == per].groupby("cause_group"):
        m = M[(M.period == per) & (M.cause_group == cause)]
        for name, ctrl, trt, side in CONTRASTS:
            h = g.copy(); h["y"] = win(h.res, side, "全勝")
            r = contrast(h, ctrl, trt, "y", ["amt"])
            if r and r["納入有律師件數"] >= 100:
                rows.append({"period": per, "案由": cause, "M件數": len(m), "雙方無律師%": m.lawyer_combo.eq("雙方無").mean()*100, "比較": name, **r})
save(pd.DataFrame(rows).round(3), "S1_各案由比較.csv")

# ---------- 難度檢驗：主分析期雙方無定義格子，延伸期檢驗 ----------
ref = J[(J.period == "main") & (J.lawyer_combo == "雙方無")]
cell = ref.groupby(BASE).res.agg(n="size", p=lambda s: s.eq("勝訴").mean())
cell = cell[cell.n >= 30]
rows = []
for hi in [0.8, 0.7]:
    kind = pd.Series(np.where((cell.p >= hi) | (cell.p <= 1-hi), "一面倒", "較不明朗"), index=cell.index, name="難度")
    ext = J[J.period == "extension"].join(kind, on=BASE)
    for k, g in ext.dropna(subset=["難度"]).groupby("難度"):
        for name, ctrl, trt, side in CONTRASTS:
            h = g.copy(); h["y"] = win(h.res, side, "全勝")
            r = contrast(h, ctrl, trt, "y", BASE)
            if r: rows.append({"門檻": f"{int(hi*100)}/{int(100-hi*100)}", "難度": k, "比較": name, **r})
    if hi == 0.8: save(cell.assign(難度=kind).reset_index().round(4), "S1_難度分類格子.csv")
save(pd.DataFrame(rows).round(3), "S1_難度檢驗_延伸期.csv")
# 難度與請律師比例（猜想的另一面）
mm = M.join(pd.Series(np.where((cell.p >= .8) | (cell.p <= .2), "一面倒", "較不明朗"), index=cell.index, name="難度"), on=BASE).dropna(subset=["難度"])
c = pd.crosstab([mm.period, mm.難度], mm.lawyer_combo)[COMBOS]
save((c.div(c.sum(axis=1), axis=0)*100).round(2).assign(n=c.sum(axis=1)).reset_index(), "S1_難度與代理分布.csv")

# ---------- 關聯規則：FP-Growth（主分析期探索，延伸期驗證） ----------
def onehot(d, cols):
    return pd.concat([pd.get_dummies(d[c], prefix=p, prefix_sep="=").astype(bool) for c, p in cols], axis=1)
def mine(d, cols, target, target_prefix, need_prefix, name, min_sup=0.001):
    tr = {p: onehot(d[d.period == p], cols + [(target, target_prefix)]) for p in ["main", "extension"]}
    X = tr["main"]
    fi = fpgrowth(X, min_support=min_sup, use_colnames=True, max_len=4 if need_prefix else 3)
    item_sup = X.mean()
    def table(X, A, B):
        a = np.logical_and.reduce([X[i].values for i in A]) if all(i in X for i in A) else np.zeros(len(X), bool)
        b = X[B].values
        n11 = int((a & b).sum()); n10 = int(a.sum()) - n11; n01 = int(b.sum()) - n11
        return n11, n10, n01, len(X) - n11 - n10 - n01
    rows = []
    for s in fi.itemsets:
        B = [i for i in s if i.startswith(target_prefix + "=")]
        A = sorted(set(s) - set(B))
        if len(B) != 1 or not A: continue
        if need_prefix and (not any(i.startswith(need_prefix) for i in A) or len(A) < 2): continue
        r = {"前件": " & ".join(A), "後件": B[0]}
        for p, tag in [("main", "主"), ("extension", "延")]:
            n11, n10, n01, n00 = table(tr[p], A, B[0]) if B[0] in tr[p] else (0, 0, 0, len(tr[p]))
            x = np.array([n11, n10, n01, n00], float) + 0.5
            lor = np.log(x[0]*x[3]/(x[1]*x[2])); se = np.sqrt((1/x).sum())
            na, nb, N = n11+n10, n11+n01, n11+n10+n01+n00
            r.update({f"{tag}_前件件數": na, f"{tag}_規則件數": n11, f"{tag}_confidence": n11/na if na else np.nan,
                      f"{tag}_lift": (n11/na)/(nb/N) if na and nb else np.nan, f"{tag}_OR": np.exp(lor),
                      f"{tag}_p": 2*norm.sf(abs(lor/se)), f"{tag}_Jaccard": n11/(na+n01) if na+n01 else np.nan})
        r["主_H_confidence"] = r["主_規則件數"]/len(X) / max(item_sup[i] for i in A + B)
        rows.append(r)
    R = pd.DataFrame(rows)
    R["主_p_Bonferroni"] = (R["主_p"]*len(R)).clip(upper=1)
    strong = lambda o: np.where(o >= 1.5, 1, np.where(o <= 1/1.5, -1, 0))
    R["通過驗證"] = (R["主_p_Bonferroni"] < 0.01) & (strong(R["主_OR"]) != 0) & (strong(R["主_OR"]) == strong(R["延_OR"])) & (R["延_前件件數"] >= 100)
    R = R.sort_values(["通過驗證", "主_OR"], ascending=False)
    save(R.round(6), name)
    print(name, "候選", len(R), "通過", int(R.通過驗證.sum()))
J["結果"] = J.res.map({"勝訴": "原告全勝", "敗訴": "被告全勝", "勝敗互見": "勝敗互見"})
mine(J, [("lawyer_combo", "代理"), ("cause_group", "案由"), ("amt", "金額")], "結果", "結果", "代理=", "S1_關聯規則.csv")
mine(M, [("cause_group", "案由"), ("amt", "金額"), ("court_type", "法院類型")], "lawyer_combo", "代理", None, "S2_關聯規則.csv")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
for f, cols in [("S1_樣本數.csv", None), ("S1_穩健性.csv", ["版本","period","比較","分層差pp","差_CI低","差_CI高","OR_MH","涵蓋率%","格子數","有律師較高格子數"]),
                ("S1_難度檢驗_延伸期.csv", ["門檻","難度","比較","分層_對照%","分層_有律師%","分層差pp","差_CI低","差_CI高","納入有律師件數","涵蓋率%"]),
                ("S1_難度與代理分布.csv", None), ("S2_代理分布_金額.csv", None), ("S2_代理分布_年度.csv", None), ("S2_代理分布_法院類型.csv", None)]:
    d = pd.read_csv(T / f); print("\n###", f); print((d[cols] if cols else d).round(1).to_string(index=False))
d = pd.read_csv(T/"S1_四組比較.csv"); print(d[["period","比較","原始差pp","分層_對照%","分層_有律師%","分層差pp","OR_MH","OR_CI低","OR_CI高"]].round(2).to_string(index=False))
d = pd.read_csv(T/"S1_各案由比較.csv"); d=d[(d.period=="main")&d.比較.isin([CONTRASTS[0][0],CONTRASTS[2][0]])]; print(d[["案由","M件數","雙方無律師%","比較","分層差pp","納入有律師件數"]].sort_values(["比較","M件數"],ascending=[True,False]).round(1).to_string(index=False))
for f in ["S1_關聯規則.csv","S2_關聯規則.csv"]:
    d=pd.read_csv(T/f); d=d[d.通過驗證]
    print("\n###",f); print(d.sort_values("主_OR",ascending=False)[["前件","後件","主_前件件數","主_confidence","主_OR","延_confidence","延_OR"]].head(12).round(2).to_string(index=False))
