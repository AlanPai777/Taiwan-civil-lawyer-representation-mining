"""v3 E4：照 v2 程式重跑（不改邏輯），輸入改為 v3 的 E3／E4 結果（只多了 Fisher＋Holm 這道關卡）。

以下為 v2 原說明。E4：保守強度（找規律段與挑規律段的較弱者）排序、近似重複合併（Jaccard 0.9、父條件預期 ≥ 10），產出精選規則。只用 2017–2022。

v1 E4 的指標比較（偏向、排序相關、H-confidence）是方法選擇，結論不受資料切法影響，不重跑；這裡只重跑選規則的部分。
輸入：../experiments/plan_{B,A}/E3_rules.parquet（30 產生）、../experiments/conditions/{plan}_find.parquet（Jaccard 用的條件件數）
      核對用：v1 ../history/v1/experiments/E3/E3_規則分類.parquet、conditions_main.parquet、E4/E4_精選規則.csv
輸出：../experiments/plan_{B,A}/E4_selected_rules.csv、E4_dedup_clusters.parquet
      ../experiments/E4_dedup_sensitivity.csv（兩方案＋v1）
執行：python3 40_E4.py
"""
import numpy as np, pandas as pd
from common import ROOT, V1, Checks, write_csv, read_csv
from rules import select_E4
X = ROOT / "experiments"; CD = X / "conditions"
KEEP = ["排名", "target", "類型", "rule_id", "z_id", "condition", "k", "n_z", "o", "e", "lift", "best_parent", "p_parent", "e_parent",
        "lift_vs_parent", "sel_n_z", "sel_o", "sel_lift_vs_parent", "conservative", "frequency", "in_traditional", "cluster_size", "cause"]
sens = []
for plan in "BA":
    D = pd.read_parquet(X / f"plan_{plan}/E3_rules.parquet")
    fc = pd.read_parquet(CD / f"{plan}_find.parquet", columns=["condition", "n_z"]); NZ = dict(zip(fc.condition, fc.n_z))
    R, V, s = select_E4(D, NZ, sec="sel_")
    write_csv(R[KEEP].round(5), X / f"plan_{plan}/E4_selected_rules.csv"); V.to_parquet(X / f"plan_{plan}/E4_dedup_clusters.parquet", index=False)
    sens.append(s.assign(plan=plan))
    print(f"方案 {plan}：精選規則 {len(R)}（01 {int((R.target == '01').sum())}、10 {int((R.target == '10').sum())}），唯一條件 {R.condition.nunique()}")
    print(R.groupby(["target", "類型"]).size().to_string())


def check_v1():
    v1D = pd.read_parquet(V1 / "experiments/E3/E3_規則分類.parquet")
    mc = pd.read_parquet(V1 / "experiments/conditions_main.parquet", columns=["condition", "n_z"]); NZ = dict(zip(mc.condition, mc.n_z))
    R, V, s = select_E4(v1D, NZ, sec="ext_")
    v1R = read_csv(V1 / "experiments/E4/E4_精選規則.csv", dtype={"target": str})
    a = R.set_index("rule_id"); b = v1R.set_index("rule_id")
    same = set(a.index) == set(b.index) and (a.loc[b.index, "類型"] == b.類型).all() and (a.loc[b.index, "排名"] == b.排名).all() \
        and np.allclose(a.loc[b.index, "conservative"], b.conservative, atol=1e-4) and (a.loc[b.index, "cluster_size"] == b.cluster_size).all()
    return same, len(R), R.condition.nunique(), s


ck = Checks()
same, nr, nc, s1 = check_v1()
sens.append(s1.assign(plan="v1"))
write_csv(pd.concat(sens, ignore_index=True), X / "E4_dedup_sensitivity.csv")
ck.ok(f"E4：同一函式用 v1 輸入＝v1 精選規則（{nr} 條、{nc} 個條件；類型、排名、保守強度、群大小）", same and nr == 229 and nc == 185)
for plan in "BA":
    R = read_csv(X / f"plan_{plan}/E4_selected_rules.csv", dtype={"target": str})
    ck.ok(f"方案 {plan}：精選規則都是「有研究價值」且父條件預期 ≥ 10、保守強度 > 0", (R.e_parent >= 10).all() and (R.conservative > 0).all())
    ck.ok(f"方案 {plan}：rule_id 唯一", R.rule_id.is_unique)
ck.report()
