"""E4 指標篩選：非等價排序比較、偏向檢查、件數／e 篩選前後、H-confidence 診斷、近似重複。"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parent.parent; X = ROOT / "experiments"; E4 = X / "E4"
def csv(df, p): df.to_csv(p, index=False, encoding="utf-8-sig"); return df
D = pd.read_parquet(X / "E3/E3_規則分類.parquet"); cand = pd.read_parquet(X / "E2/E2_候選規則.parquet")
D = D.merge(cand[["rule_id", "z_id", "target", "support", "confidence", "PS", "delta", "h_confidence", "cross_support"]], on=["z_id", "target"])
D["abs_log_lift"] = np.abs(np.log((D.o + .5) / (D.e + .5)))
D["abs_log_parent"] = np.abs(np.log(D.lift_vs_parent))
sgn = np.sign(np.log(D.lift_vs_parent)) == np.sign(np.log(D.ext_lift_vs_parent))
D["conservative"] = np.where(D.ext_enough & sgn, np.minimum(D.abs_log_parent, np.abs(np.log(D.ext_lift_vs_parent))), 0)
D["abs_delta"] = D.delta.abs(); D["abs_PS"] = D.PS.abs()
D["cause"] = D.condition.str.extract(r"案由=([^&]+)")[0].str.strip().fillna("（無案由）")
MEAS = {"Lift（|log|）": "abs_log_lift", "Confidence": "confidence", "|Δ|": "abs_delta", "|PS|": "abs_PS", "Support": "support",
        "H-confidence": "h_confidence", "相對父條件（|log|）": "abs_log_parent", "保守強度（兩期較弱者）": "conservative"}
K = 50
def bias(df, setname):
    rows = []
    for nm, c in MEAS.items():
        top = df.nlargest(K, c)
        rows.append({"集合": setname, "指標": nm, "前50中位數n(z)": int(top.n_z.median()), "n(z)<1000 %": round((top.n_z < 1000).mean() * 100),
                     "實際件數<30 %": round((top.o < 30).mean() * 100), "代理=10 %": round((top.target == "10").mean() * 100),
                     "集中方向 %": round((top.lift > 1).mean() * 100), "最多的案由": top.cause.value_counts().index[0],
                     "最多案由占 %": round(top.cause.value_counts().iloc[0] / K * 100), "條件長度平均": round(top.k.mean(), 2)})
    return rows
full = D[~D.redundant].copy(); val = D[D.value_class == "有研究價值"].copy()
b = pd.DataFrame(bias(full, "全部非冗餘") + bias(val, "有研究價值"))
base = []
for nm, df in [("全部非冗餘", full), ("有研究價值", val)]:
    base.append({"集合": nm, "指標": "（集合本身）", "前50中位數n(z)": int(df.n_z.median()), "n(z)<1000 %": round((df.n_z < 1000).mean() * 100), "實際件數<30 %": round((df.o < 30).mean() * 100),
                 "代理=10 %": round((df.target == "10").mean() * 100), "集中方向 %": round((df.lift > 1).mean() * 100), "最多的案由": df.cause.value_counts().index[0],
                 "最多案由占 %": round(df.cause.value_counts().iloc[0] / len(df) * 100), "條件長度平均": round(df.k.mean(), 2)})
b = csv(pd.concat([pd.DataFrame(base), b]), E4 / "E4_指標偏向.csv")
# 排序等價性：每個代理內的 Spearman；以及兩代理合併時
rows = []
for scope, df in [("01 內", full[full.target == "01"]), ("10 內", full[full.target == "10"]), ("兩代理合併", full)]:
    r = df[list(MEAS.values())].rank(); cm = spearmanr(r).correlation
    for i, a in enumerate(MEAS):
        for j, c in enumerate(MEAS):
            if j > i: rows.append({"範圍": scope, "指標A": a, "指標B": c, "Spearman": round(cm[i, j], 3)})
eq = csv(pd.DataFrame(rows), E4 / "E4_排序相關.csv")
# 前 50 重疊
rows = []
for a, ca in MEAS.items():
    for c, cc in MEAS.items():
        ta, tc = set(full.nlargest(K, ca).rule_id), set(full.nlargest(K, cc).rule_id)
        rows.append({"指標A": a, "指標B": c, "前50重疊": len(ta & tc)})
ov = pd.DataFrame(rows).pivot(index="指標A", columns="指標B", values="前50重疊").reindex(index=list(MEAS), columns=list(MEAS))
ov.reset_index().to_csv(E4 / "E4_前50重疊.csv", index=False, encoding="utf-8-sig")
# 件數與 e 篩選前後（以相對父條件排序，在全部非冗餘中）
rows = []
for fname, m in [("不篩選", full.n_z > 0), ("實際件數 ≥ 30", full.o >= 30), ("父條件預期件數 ≥ 10", full.e_parent >= 10), ("兩者皆是", (full.o >= 30) & (full.e_parent >= 10))]:
    for nm in ["相對父條件（|log|）", "保守強度（兩期較弱者）"]:
        top = full[m].nlargest(K, MEAS[nm]); ref = set(full.nlargest(K, MEAS[nm]).rule_id)
        rows.append({"篩選": fname, "排序指標": nm, "剩餘規則": int(m.sum()), "前50中位數n(z)": int(top.n_z.median()), "前50實際件數<30 %": round((top.o < 30).mean() * 100),
                     "前50延伸期反轉 %": round((top.ext_replicated == "方向相反").mean() * 100), "前50延伸期不足 %": round((top.ext_replicated == "延伸期件數不足").mean() * 100),
                     "與不篩選前50重疊": len(ref & set(top.rule_id))})
fe = csv(pd.DataFrame(rows), E4 / "E4_件數與e篩選.csv")
# H-confidence 診斷
hc = full.assign(cs_bin=pd.cut(full.cross_support, [0, .01, .05, .2, 1], labels=["<0.01", "0.01–0.05", "0.05–0.2", "≥0.2"]))
hcd = hc.groupby(["target", "cs_bin"], observed=True).agg(規則數=("rule_id", "size"), H_confidence中位數=("h_confidence", "median"), H_confidence最大=("h_confidence", "max"),
                                                       明顯集中=("strength", lambda s: (s == "明顯集中").sum())).reset_index()
csv(hcd.round(4), E4 / "E4_H-confidence診斷.csv")

# ---------- 近似重複（有研究價值集合，同代理、同方向） ----------
allc = pd.read_parquet(X / "conditions_main.parquet", columns=["condition", "n_z"]); NZ = dict(zip(allc.condition, allc.n_z))
ORDER = ["案由", "金額", "程序", "專業", "法院類型", "法院"]
def jac(a, b_, na, nb):
    ia = dict(x.split("=", 1) for x in a.split(" & ")); ib = dict(x.split("=", 1) for x in b_.split(" & "))
    if any(k in ib and ib[k] != v for k, v in ia.items()): return 0.0
    u = {**ia, **ib}; key = " & ".join(f"{k}={u[k]}" for k in ORDER if k in u)
    inter = NZ.get(key, 0); return inter / (na + nb - inter)
def dedup(V, thr):
    V = V.sort_values(["k", "n_z"], ascending=[True, False]).reset_index(drop=True)
    rep = [-1] * len(V)
    for i in range(len(V)):
        if rep[i] != -1: continue
        rep[i] = i
        for j in range(i + 1, len(V)):
            if rep[j] != -1 or V.target[j] != V.target[i] or (V.lift_vs_parent[j] > 1) != (V.lift_vs_parent[i] > 1): continue
            if jac(V.condition[i], V.condition[j], V.n_z[i], V.n_z[j]) >= thr: rep[j] = i
    V["cluster_rep"] = [V.rule_id[r] for r in rep]; V["is_rep"] = [r == i for i, r in enumerate(rep)]
    return V
sens = []
for thr in [.8, .9, .95]:
    v = dedup(val.copy(), thr)
    sens.append({"Jaccard門檻": thr, "原規則數": len(v), "代表規則數": int(v.is_rep.sum()), "01": int((v.is_rep & (v.target == "01")).sum()), "10": int((v.is_rep & (v.target == "10")).sum())})
val_info = val[val.e_parent >= 10].copy()   # 資訊量：以父條件比例算的預期件數 ≥ 10
sens.append({"Jaccard門檻": "0.90（並要求父條件預期 ≥ 10）", "原規則數": len(val_info), "代表規則數": None, "01": None, "10": None})
V = dedup(val_info, .9)
V["cluster_size"] = V.groupby("cluster_rep").rule_id.transform("size")
R = V[V.is_rep].copy()
sens[-1].update({"代表規則數": len(R), "01": int((R.target == "01").sum()), "10": int((R.target == "10").sum())})
csv(pd.DataFrame(sens), E4 / "E4_近似重複敏感度.csv")
R["類型"] = np.where(R.value_type.str.startswith("反差"), "反差型", np.where(R.lift_vs_parent > 1, "強化型・集中", "強化型・缺乏"))
R = R.sort_values(["target", "類型", "conservative"], ascending=[True, True, False])
R["排名"] = R.groupby(["target", "類型"]).cumcount() + 1
keep = ["排名", "target", "類型", "rule_id", "condition", "k", "n_z", "o", "e", "lift", "best_parent", "p_parent", "lift_vs_parent",
        "ext_n_z", "ext_o", "ext_lift_vs_parent", "conservative", "frequency", "in_traditional", "cluster_size", "cause"]
csv(R[keep].round(4), E4 / "E4_精選規則.csv"); V.to_parquet(E4 / "E4_近似重複分群.parquet", index=False)
cov = R.groupby(["target", "類型"]).size().unstack(fill_value=0); 
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 55)
print(b.to_string(index=False)); print(eq[eq.範圍 != "兩代理合併"].query("Spearman>0.97").to_string(index=False))
print(eq[eq.範圍 == "兩代理合併"].query("指標A=='Lift（|log|）'").to_string(index=False))
print(ov.to_string()); print(fe.to_string(index=False)); print(hcd.round(4).to_string(index=False)); print(pd.DataFrame(sens).to_string(index=False)); print(cov)
for (q, t), g in R.groupby(["target", "類型"]):
    print(f"\n== {q} {t}"); print(g.head(8)[["condition", "n_z", "o", "lift", "best_parent", "lift_vs_parent", "ext_lift_vs_parent", "conservative", "cluster_size"]].round(3).to_string(index=False))
