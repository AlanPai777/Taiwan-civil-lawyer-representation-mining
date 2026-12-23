"""E3 低頻配對：分類、傳統 FIM 遺漏、相對父條件的新資訊、零共現、跨期重現。"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent; E2 = ROOT / "experiments/E2"; E3 = ROOT / "experiments/E3"
def csv(df, p): df.to_csv(p, index=False, encoding="utf-8-sig"); return df
Q = ["00", "01", "10", "11"]; TARGET = ["01", "10"]; STRONG = 1.5; LS = np.log(STRONG)
P = pd.read_parquet(E2 / "E2_四象限配對主紀錄.parquet"); cand = pd.read_parquet(E2 / "E2_候選規則.parquet")
A714 = pd.read_parquet(E2 / "runs/A_714.parquet"); trad = set(zip(A714.condition, A714.target))
N = int(P[P.k == 1].groupby("features").n_z.sum().iloc[0]); Ne = int(P[P.k == 1].groupby("features").ext_n_z.sum().iloc[0])
b = {q: P[P.features == "案由"][f"n{q}"].sum() / N for q in Q}; be = {q: P[P.features == "案由"][f"ext_n{q}"].sum() / Ne for q in Q}
key = dict(zip(P.condition, P.index))

rows = []
for i, r in P.iterrows():
    it = r.condition.split(" & ")
    parents = [key[" & ".join(it[:j] + it[j + 1:])] for j in range(len(it))] if len(it) > 1 else [None]
    for q in TARGET:
        o, nz, oe, nze = r[f"n{q}"], r.n_z, r[f"ext_n{q}"], r.ext_n_z
        best = None
        for p in parents:
            pp = b[q] if p is None else P.at[p, f"p{q}"]
            ppe = be[q] if p is None else (P.at[p, f"ext_n{q}"] / P.at[p, "ext_n_z"] if P.at[p, "ext_n_z"] else np.nan)
            e_par = nz * pp; ratio = (o + .5) / (e_par + .5)
            if best is None or abs(np.log(ratio)) < abs(np.log(best[1])):
                best = ("全部案件" if p is None else P.at[p, "condition"], ratio, e_par, pp, ppe)
        par, ratio, e_par, pp, ppe = best
        e_par_ext = nze * ppe if nze else np.nan
        ratio_ext = (oe + .5) / (e_par_ext + .5) if nze else np.nan
        rows.append({"z_id": r.z_id, "condition": r.condition, "k": r.k, "target": q, "n_z": nz, "o": o,
                     "e": nz * b[q], "lift": r[f"lift{q}"], "redundant": r.redundant,
                     "best_parent": par, "p_parent": pp, "e_parent": e_par, "lift_vs_parent": ratio,
                     "ext_n_z": nze, "ext_o": oe, "ext_lift": r[f"ext_lift{q}"], "ext_lift_vs_parent": ratio_ext})
D = pd.DataFrame(rows)
D["frequency"] = np.where(D.o >= 0.001 * N, "高頻", "低頻")
D["strength"] = np.where(D.lift >= STRONG, "明顯集中", np.where(D.lift <= 1 / STRONG, "明顯缺乏", "近獨立"))
D["zero"] = D.o == 0
D["zero_meaningful_global"] = D.zero & (D.e >= 5)
D["zero_meaningful_parent"] = D.zero & (D.e_parent >= 5)
D["in_traditional"] = [(c, t) in trad for c, t in zip(D.condition, D.target)]
D["novel_vs_parent"] = np.abs(np.log(D.lift_vs_parent)) >= LS
D["ext_enough"] = D.ext_n_z >= 300
same_dir = np.sign(np.log(D.lift_vs_parent)) == np.sign(np.log(D.ext_lift_vs_parent))
D["ext_replicated"] = np.where(~D.ext_enough, "延伸期件數不足", np.where(same_dir, "同方向", "方向相反"))
D["value_class"] = np.select(
    [D.redundant, D.strength == "近獨立", ~D.novel_vs_parent, D.ext_replicated == "延伸期件數不足", D.ext_replicated == "同方向"],
    ["冗餘", "近獨立", "由父條件解釋", "明顯且有新資訊（延伸期件數不足）", "有研究價值"], "明顯且有新資訊（延伸期反轉）")
D["parent_direction"] = np.where(D.lift_vs_parent > 1, "比父條件集中", "比父條件缺乏")
D["value_type"] = np.where(D.value_class != "有研究價值", "", np.where((D.lift > 1) == (D.lift_vs_parent > 1), "強化型（與全體同方向）", "反差型（與全體方向相反）"))
D.to_parquet(E3 / "E3_規則分類.parquet", index=False); csv(D.round(5), E3 / "E3_規則分類.csv")

# 表 1：頻率 × 強度
t1 = D.groupby(["target", "frequency", "strength"]).size().unstack("strength", fill_value=0)[["明顯集中", "近獨立", "明顯缺乏"]]
t1["零共現"] = D.groupby(["target", "frequency"]).zero.sum(); t1["合計"] = t1[["明顯集中", "近獨立", "明顯缺乏"]].sum(axis=1)
csv(t1.reset_index(), E3 / "E3_頻率x強度.csv")
# 表 2：傳統 FIM 漏掉的
D["來源"] = np.where(D.in_traditional, "傳統門檻也找得到", "只有方案 C 找得到")
t2 = D.groupby(["target", "來源", "strength"]).size().unstack("strength", fill_value=0)[["明顯集中", "近獨立", "明顯缺乏"]]
t2["合計"] = t2.sum(axis=1); csv(t2.reset_index(), E3 / "E3_傳統遺漏.csv")
# 表 3：研究價值分類
order = ["冗餘", "近獨立", "由父條件解釋", "明顯且有新資訊（延伸期件數不足）", "明顯且有新資訊（延伸期反轉）", "有研究價值"]
t3 = D.groupby(["target", "來源", "value_class"]).size().unstack("value_class", fill_value=0).reindex(columns=order, fill_value=0)
t3["合計"] = t3.sum(axis=1); csv(t3.reset_index(), E3 / "E3_研究價值.csv")
# 表 4：零共現
t4 = D[D.zero].groupby("target").agg(零共現=("zero", "size"), 以全部案件預期e不少於5=("zero_meaningful_global", "sum"), 以父條件預期不少於5=("zero_meaningful_parent", "sum")).reset_index()
csv(t4, E3 / "E3_零共現.csv")
zp = D[D.zero_meaningful_parent].sort_values("e_parent", ascending=False)
csv(zp.round(3), E3 / "E3_零共現_父條件也無法解釋.csv")
# 有研究價值且傳統漏掉的清單
V = D[(D.value_class == "有研究價值")].sort_values("lift_vs_parent", key=lambda s: -np.abs(np.log(s)))
csv(V.round(4), E3 / "E3_有研究價值.csv")
print(V.groupby(["target","value_type","parent_direction"]).size().to_string())

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)
print(t1.to_string()); print(t2.to_string()); print(t3.to_string()); print(t4.to_string(index=False))
print("\n零共現 父條件也無法解釋"); print(zp[["condition", "target", "n_z", "e", "best_parent", "e_parent", "ext_n_z", "ext_o"]].round(1).to_string(index=False))
cols = ["condition", "target", "n_z", "o", "lift", "best_parent", "p_parent", "lift_vs_parent", "ext_lift_vs_parent", "frequency"]
for q in TARGET:
    for nm, s in [("傳統漏掉、有價值、集中", V[(V.target == q) & ~V.in_traditional & (V.lift_vs_parent > 1)]), ("傳統漏掉、有價值、缺乏", V[(V.target == q) & ~V.in_traditional & (V.lift_vs_parent < 1)])]:
        print(f"\n== {q} {nm} ({len(s)})"); print(s.head(12)[cols].round(3).to_string(index=False))
