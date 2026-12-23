"""E5 配對品質：精選規則回 M 逐案重算；涵蓋聯集、方向性、法律情境、逐年分布、可比較象限；正式四象限配對主表。"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent; X = ROOT / "experiments"; E5 = X / "E5"; RES = ROOT / "results"
def csv(df, p): df.to_csv(p, index=False, encoding="utf-8-sig"); return df
Q = ["00", "01", "10", "11"]; TARGET = ["01", "10"]; MINCMP = 30
COL = {"案由": "cause_group", "金額": "amount_bin", "程序": "procedure", "專業": "specialty", "法院類型": "court_type", "法院": "court"}
M = pd.read_parquet(ROOT / "data/cases_M.parquet")
R = pd.read_csv(X / "E4/E4_精選規則.csv", dtype={"target": str})
E2P = pd.read_parquet(X / "E2/E2_四象限配對主紀錄.parquet").set_index("condition")
main, ext = M.period.eq("2017–2022"), M.period.eq("2023–2025")
N = {"main": int(main.sum()), "ext": int(ext.sum())}
b = {p: {q: (M[m].quadrant == q).mean() for q in Q} for p, m in [("main", main), ("ext", ext)]}
def mask(cond):
    m = np.ones(len(M), bool)
    for it in cond.split(" & "):
        k, v = it.split("=", 1); m &= (M[COL[k]].astype(str) == v).to_numpy()
    return m

Z = R.groupby("condition").agg(rules=("rule_id", lambda s: "、".join(s)), targets=("target", lambda s: "、".join(sorted(s))),
                               types=("類型", lambda s: "、".join(sorted(set(s))))).reset_index()
Z["z_id"] = Z.condition.map(lambda c: E2P.loc[c, "z_id"])
rows, years, cmp_rows, masks = [], [], [], {}
for z in Z.itertuples():
    m = mask(z.condition); masks[z.condition] = m; d = M[m]
    r = {"z_id": z.z_id, "condition": z.condition, "k": z.condition.count("&") + 1, "rules": z.rules, "targets": z.targets, "types": z.types}
    for p, pm in [("main", main), ("ext", ext)]:
        dd = M[m & pm.to_numpy()]; cnt = dd.quadrant.value_counts().reindex(Q, fill_value=0); nz = int(cnt.sum())
        r[f"{p}_n_z"] = nz
        for q in Q:
            r[f"{p}_n{q}"] = int(cnt[q]); pq = cnt[q] / nz if nz else np.nan
            r[f"{p}_p{q}"] = pq; r[f"{p}_lift{q}"] = pq / b[p][q]; r[f"{p}_delta{q}"] = pq - b[p][q]
        n00, n01, n10, n11 = (cnt[q] for q in Q)
        r[f"{p}_D"] = (n01 - n10) / nz if nz else np.nan
        r[f"{p}_Ds"] = (n01 - n10) / (n01 + n10) if n01 + n10 else np.nan
        num, den = n11 * n00, n10 * n01
        r[f"{p}_OR"] = num / den if den else (np.inf if num else np.nan)
        r[f"{p}_OR_status"] = "正常" if den else ("分母為零(∞)" if num else "未定義")
        mg = [n10 + n11, n00 + n01, n01 + n11, n00 + n10]
        r[f"{p}_phi"] = (n11 * n00 - n10 * n01) / np.sqrt(np.prod(np.array(mg, float))) if min(mg) > 0 else np.nan
        r[f"{p}_phi_status"] = "正常" if min(mg) > 0 else "邊際為零，未定義"
    rows.append(r)
    # 逐年
    for y, g in d.groupby("end_year"):
        c = g.quadrant.value_counts().reindex(Q, fill_value=0)
        years.append({"z_id": z.z_id, "condition": z.condition, "end_year": int(y), "n_z": len(g), **{f"n{q}": int(c[q]) for q in Q}})
    # 可比較象限（Mj，結果計數）
    for p, pm in [("main", main), ("ext", ext)]:
        dj = M[m & pm.to_numpy() & M.in_Mj.to_numpy()]
        for q in Q:
            g = dj[dj.quadrant == q]; rc = g.result.value_counts()
            cmp_rows.append({"z_id": z.z_id, "condition": z.condition, "period": p, "quadrant": q, "n_Mj": len(g),
                             "原告勝訴": int(rc.get("原告勝訴", 0)), "勝敗互見": int(rc.get("勝敗互見", 0)), "原告敗訴": int(rc.get("原告敗訴", 0))})
T = pd.DataFrame(rows); Y = pd.DataFrame(years); C = pd.DataFrame(cmp_rows)

# 1. 與 E2 計數核對（不同程式路徑）
chk = all(T.set_index("condition").loc[c, f"main_n{q}"] == E2P.loc[c, f"n{q}"] and T.set_index("condition").loc[c, f"ext_n{q}"] == E2P.loc[c, f"ext_n{q}"] for c in T.condition for q in Q)
assert chk, "E5 重算與 E2 不一致"
assert (T[[f"main_n{q}" for q in Q]].sum(axis=1) == T.main_n_z).all()

# 2. 法律情境：條件由哪些特徵組成
def ctx(c):
    f = [it.split("=")[0] for it in c.split(" & ")]
    if "案由" in f and "法院" in f: return "案由＋地區"
    if "案由" in f: return "案由為主"
    if "專業" in f and "法院" in f: return "專業＋地區"
    if "專業" in f: return "專業為主"
    if "法院" in f: return "地區為主"
    return "金額或程序"
T["context"] = T.condition.map(ctx); T["has_court"] = T.condition.str.contains("法院=")
# 3. 方向性
Ds_all = {p: (b[p]["01"] - b[p]["10"]) / (b[p]["01"] + b[p]["10"]) for p in ["main", "ext"]}
T["Ds_all_main"] = Ds_all["main"]
T["asymmetry"] = np.select([T.main_Ds.isna(), T.main_Ds > Ds_all["main"] + .1, T.main_Ds < Ds_all["main"] - .1], ["無單方代理", "比整體更偏原告", "比整體更偏被告"], "與整體相近")
# 4. 逐年穩定：每條規則逐年「相對父條件」的方向是否與主分析期相同（與 E3 研究價值的判準一致）
yrs = sorted(M.end_year.unique()); EY = M.end_year.to_numpy(); QQ = M.quadrant.to_numpy()
ys = []
for r in R.itertuples():
    mz = masks[r.condition]; mp = np.ones(len(M), bool) if r.best_parent == "全部案件" else (masks.get(r.best_parent) if r.best_parent in masks else mask(r.best_parent))
    want = r.lift_vs_parent > 1; ok = tot = 0; lo, hi = np.inf, -np.inf
    for y in yrs:
        zy = mz & (EY == y); py = mp & (EY == y); nz, npar = zy.sum(), py.sum()
        if nz < 100 or npar == 0: continue
        pp = (QQ[py] == r.target).mean(); e = nz * pp
        if e + (QQ[zy] == r.target).sum() == 0: continue
        ratio = ((QQ[zy] == r.target).sum() + .5) / (e + .5)
        tot += 1; ok += (ratio > 1) == want; lo, hi = min(lo, ratio), max(hi, ratio)
    ys.append({"rule_id": r.rule_id, "有效年數": tot, "同方向年數": ok, "逐年相對父條件最小": lo if tot else np.nan, "逐年相對父條件最大": hi if tot else np.nan})
ys = pd.DataFrame(ys)
# 5. 可比較象限
Cm = C[C.period == "main"].pivot(index="condition", columns="quadrant", values="n_Mj")
for nm, a, c in [("q01−q00（固定被告無律師）", "01", "00"), ("q11−q10（固定被告有律師）", "11", "10"), ("q10−q00（固定原告無律師）", "10", "00"), ("q11−q01（固定原告有律師）", "11", "01")]:
    T[f"可比較_{nm}"] = T.condition.map((Cm[a] >= MINCMP) & (Cm[c] >= MINCMP))
T["可比較組數"] = T.filter(like="可比較_").sum(axis=1)

# ===== 規則評估表（229 條） =====
RE = R.merge(ys, on="rule_id").merge(T[["condition", "z_id", "context", "has_court", "asymmetry", "可比較組數"]], on="condition")
RE["逐年穩定"] = np.where(RE.有效年數 == 0, "件數不足", np.where(RE.同方向年數 == RE.有效年數, "每年同方向", np.where(RE.同方向年數 >= RE.有效年數 - 1, "僅一年例外", "多年不一致")))
# 涵蓋聯集
cov = []
for (q, t), g in RE.groupby(["target", "類型"]):
    u = np.zeros(len(M), bool)
    for c in g.condition: u |= masks[c]
    um = u & main.to_numpy()
    cov.append({"代理": q, "類型": t, "規則數": len(g), "唯一條件": g.condition.nunique(), "涵蓋案件（主分析期）": int(um.sum()), "涵蓋%": round(um.sum() / N["main"] * 100, 1),
                f"涵蓋的{q}案件": int((um & (M.quadrant == q).to_numpy()).sum()), f"占全部{q}%": round((um & (M.quadrant == q).to_numpy()).sum() / (main & (M.quadrant == q)).sum() * 100, 1)})
u = np.zeros(len(M), bool)
for c in RE.condition: u |= masks[c]
cov.append({"代理": "全部", "類型": "全部", "規則數": len(RE), "唯一條件": RE.condition.nunique(), "涵蓋案件（主分析期）": int((u & main.to_numpy()).sum()), "涵蓋%": round((u & main.to_numpy()).sum() / N["main"] * 100, 1)})
cov = pd.DataFrame(cov)

# ===== 輸出 =====
T.to_parquet(RES / "四象限配對主表.parquet", index=False); csv(T.round(5), RES / "四象限配對主表.csv")
csv(RE.round(5), RES / "規則評估表.csv")
csv(C, RES / "可比較象限_Mj結果計數.csv"); csv(Y, RES / "逐年四象限計數.csv")
csv(cov, E5 / "E5_涵蓋聯集.csv")
csv(RE.groupby(["target", "類型", "逐年穩定"]).size().unstack(fill_value=0).reset_index(), E5 / "E5_逐年穩定.csv")
csv(T.groupby(["context"]).size().rename("條件數").reset_index(), E5 / "E5_法律情境.csv")
csv(RE.groupby(["target", "類型", "context"]).size().unstack(fill_value=0).reset_index(), E5 / "E5_法律情境x類型.csv")
csv(T.groupby("asymmetry").size().rename("條件數").reset_index(), E5 / "E5_方向性.csv")
csv(T.可比較組數.value_counts().sort_index().rename_axis("可比較組數").rename("條件數").reset_index(), E5 / "E5_可比較象限.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("核對通過；唯一條件", len(T), "規則", len(RE))
for f in ["E5_涵蓋聯集", "E5_逐年穩定", "E5_法律情境x類型", "E5_方向性", "E5_可比較象限"]: print("\n##", f); print(pd.read_csv(E5 / f"{f}.csv").to_string(index=False))
print(T.filter(like="可比較_").mean().round(3))
print(RE[RE.逐年穩定 == "多年不一致"][["condition", "target", "類型", "有效年數", "同方向年數", "逐年相對父條件最小", "逐年相對父條件最大"]].round(2).to_string(index=False))
print(T.OR_status if False else T.main_OR_status.value_counts(), T.main_phi_status.value_counts())
