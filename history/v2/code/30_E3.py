"""E3：四象限配對主紀錄、相對父條件、研究價值分類。v1 的「延伸期重現」改成「挑規律段重現」。只用 2017–2022。

輸入：../experiments/conditions/{plan}_find|select.parquet（10 產生）、../experiments/E0_E1/E1_decision.csv（mmin、kmax）
      核對用：v1 ../../experiments/conditions_main.parquet、E2/E2_四象限配對主紀錄.parquet、E3/E3_規則分類.parquet
輸出：../experiments/plan_{B,A}/E3_master.parquet   每個條件一列（找規律段計數＋挑規律段計數 sel_*）
      ../experiments/plan_{B,A}/E3_rules.parquet    每個條件×代理一列（研究價值分類）
      ../experiments/E3_value_summary.csv           兩方案的研究價值分類件數（含 v1 對照）
執行：python3 30_E3.py

核對 v1 時會讀 v1 已公開的 E2 主紀錄（其中含 v1 延伸期計數），只在記憶體中比對程式結果是否相同，
不輸出任何延伸期數字，也不參與 v2 的任何選擇。
"""
import numpy as np, pandas as pd
from common import ROOT, V1, Checks, write_csv, read_csv
from rules import Q, base_of, build_master, classify_E3, VALUE_ORDER
CD = ROOT / "experiments" / "conditions"; X = ROOT / "experiments"
dec = read_csv(X / "E0_E1/E1_decision.csv").set_index("plan")
SEG = "挑規律段"
out = []
for plan in "BA":
    O = X / f"plan_{plan}"; O.mkdir(exist_ok=True)
    mmin, kmax = int(dec.loc[plan, "mmin"]), int(dec.loc[plan, "kmax"])
    fc, sc = pd.read_parquet(CD / f"{plan}_find.parquet"), pd.read_parquet(CD / f"{plan}_select.parquet")
    (N, nq), (N2, nq2) = base_of(fc), base_of(sc)
    b, b2 = {q: nq[q] / N for q in Q}, {q: nq2[q] / N2 for q in Q}
    P = build_master(fc, sc, b, b2, sec="sel_", mmin=mmin, kmax=kmax)
    D = classify_E3(P, N, b, b2, sec="sel_", seg=SEG, trad_min=round(.001 * N), mmin=mmin)
    P.to_parquet(O / "E3_master.parquet", index=False); D.to_parquet(O / "E3_rules.parquet", index=False)
    D["source"] = np.where(D.in_traditional, "傳統門檻也找得到", "只有方案 C 找得到")
    t = D.groupby(["target", "source", "value_class"]).size().unstack("value_class", fill_value=0).reindex(columns=VALUE_ORDER(SEG), fill_value=0)
    t.columns = ["冗餘", "近獨立", "由父條件解釋", "第二段件數不足", "第二段反轉", "有研究價值"]
    out.append(t.reset_index().assign(plan=plan, n_conditions=len(P)))
    print(f"方案 {plan}：條件 {len(P):,}（冗餘 {int(P.redundant.sum())}），規則 {len(D):,}，有研究價值 {(D.value_class == '有研究價值').sum()}")

v1t = read_csv(V1 / "experiments/E3/E3_研究價值.csv", dtype={"target": str})
v1t.columns = ["target", "source", "冗餘", "近獨立", "由父條件解釋", "第二段件數不足", "第二段反轉", "有研究價值", "合計"]
summ = pd.concat(out + [v1t.drop(columns="合計").assign(plan="v1", n_conditions=3443)], ignore_index=True)
write_csv(summ, X / "E3_value_summary.csv")
print(summ.to_string(index=False))


# ---------- 核對：同一套函式用 v1 的輸入，結果須和 v1 相同 ----------
def check_v1():
    v1P = pd.read_parquet(V1 / "experiments/E2/E2_四象限配對主紀錄.parquet")
    mc = pd.read_parquet(CD / "main.parquet"); N, nq = base_of(mc); b = {q: nq[q] / N for q in Q}
    P = build_master(mc, None, b, None)
    cols = ["z_id", "condition", "k", "n_z"] + [f"n{q}" for q in Q] + ["redundant"]
    r1 = P[cols].equals(v1P[cols]) and np.allclose(P[["lift01", "lift10", "min_increment01", "min_increment10"]].fillna(-1),
                                                   v1P[["lift01", "lift10", "min_increment01", "min_increment10"]].fillna(-1))
    Ne = int(v1P[v1P.k == 1].groupby("features").ext_n_z.sum().iloc[0])
    be = {q: v1P[v1P.features == "案由"][f"ext_n{q}"].sum() / Ne for q in Q}
    D = classify_E3(v1P, N, b, be, sec="ext_", seg="延伸期", trad_min=round(.001 * N))
    v1D = pd.read_parquet(V1 / "experiments/E3/E3_規則分類.parquet")
    r2 = all((D[c] == v1D[c]).all() for c in ["z_id", "target", "best_parent", "value_class", "value_type", "in_traditional", "ext_replicated"]) \
        and np.allclose(D.lift_vs_parent, v1D.lift_vs_parent) and np.allclose(D.ext_lift_vs_parent.fillna(-1), v1D.ext_lift_vs_parent.fillna(-1))
    return r1, r2


ck = Checks()
r1, r2 = check_v1()
ck.ok("主紀錄：v1 主分析期重建＝v1 E2 主紀錄（3,443 個條件，計數、冗餘、增量）", r1)
ck.ok("E3：同一函式用 v1 輸入＝v1 E3 規則分類（6,886 條，最佳父條件、研究價值、傳統門檻）", r2)
for plan in "BA":
    P = pd.read_parquet(X / f"plan_{plan}/E3_master.parquet"); D = pd.read_parquet(X / f"plan_{plan}/E3_rules.parquet")
    ck.ok(f"方案 {plan}：主紀錄四象限加總＝n(z)、挑規律段加總＝sel_n_z", (P[[f"n{q}" for q in Q]].sum(axis=1) == P.n_z).all()
          and (P[[f"sel_n{q}" for q in Q]].sum(axis=1) == P.sel_n_z).all())
    ck.ok(f"方案 {plan}：每個條件恰兩條規則", len(D) == 2 * len(P))
ck.report()
