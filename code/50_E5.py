"""v3 E5：照 v2 程式重跑（不改邏輯），輸入改為 v3 的 E3／E4 結果（只多了 Fisher＋Holm 這道關卡）。

以下為 v2 原說明。E5：精選規則逐年穩定（只用 2017–2022 六年）、涵蓋、和 v1 規則集合比較。

逐年穩定：每條規則逐年「相對父條件」的方向是否與找規律段相同（該年條件件數 ≥ 100 才算有效年）。
「每年同方向」或「僅一年例外」＝逐年穩健；逐年穩健的規則是 WP5 凍結的候選。
v1 的逐年檢查用了 2017–2025 九年；v2 只用 2017–2022 六年，2023–2025 留給最終測試。

輸入：../experiments/plan_{B,A}/E4_selected_rules.csv（40 產生）、../data/cases_M.parquet（經 common.load_cases）、
      ../experiments/conditions/main.parquet（比較用的條件件數）、v1 ../history/v1/results/規則評估表.csv（比較用）
輸出：../experiments/plan_{B,A}/E5_rule_eval.csv    精選規則＋逐年穩定
      ../experiments/E5_yearly_summary.csv            方案 × 代理 × 類型 × 逐年穩定
      ../experiments/E5_compare_sets.csv              v1、方案 A、方案 B 的規則集合重疊（完全相同／近似相同）
      ../experiments/E5_v1_rules_yearly_2017_2022.csv v1 的 229 條規則只用 2017–2022 重做逐年檢查
      ../experiments/E5_v1_rules_missing_reason.csv   v1 的規則沒有進入方案 A、B 的原因
執行：python3 50_E5.py
"""
import numpy as np, pandas as pd
from common import ROOT, V1, MAIN, load_cases, Checks, write_csv, read_csv
from rules import FEAT, Q, yearly_E5, mask_of, jaccard
X = ROOT / "experiments"
M = load_cases(["end_year", "quadrant"] + [c for _, c in FEAT])
for _, c in FEAT: M[c] = M[c].astype(str)
mc = pd.read_parquet(X / "conditions/main.parquet", columns=["condition", "n_z"]); NZ = dict(zip(mc.condition, mc.n_z))

SETS, ys_all = {}, []
for plan in "BA":
    R = read_csv(X / f"plan_{plan}/E4_selected_rules.csv", dtype={"target": str})
    ys = yearly_E5(R, M); RE = R.merge(ys, on="rule_id")
    write_csv(RE.round(5), X / f"plan_{plan}/E5_rule_eval.csv")
    SETS[plan] = RE; ys_all.append(RE.assign(plan=plan))
    print(f"方案 {plan}：{len(RE)} 條，逐年穩健 {int(RE.robust.sum())} 條（{RE[RE.robust].condition.nunique()} 個條件）")

v1E = read_csv(V1 / "results/規則評估表.csv", dtype={"target": str})
v1y = yearly_E5(v1E, M)
v1R = v1E[["rule_id", "condition", "target", "類型", "lift_vs_parent", "n_z", "逐年穩定"]].merge(v1y, on="rule_id")
v1R["robust_v1_9yrs"] = v1R.逐年穩定.isin(["每年同方向", "僅一年例外"])
write_csv(v1R.round(5), X / "E5_v1_rules_yearly_2017_2022.csv")
SETS["v1"] = v1R.rename(columns={"robust_v1_9yrs": "robust_9"}).assign(robust=lambda d: d.robust_9)
print(f"v1：229 條，九年逐年穩健 {int(v1R.robust_v1_9yrs.sum())}；只用 2017–2022 重做則 {int(v1R.robust.sum())}")

yall = pd.concat(ys_all, ignore_index=True)
ysum = yall.groupby(["plan", "target", "類型", "yearly"]).size().unstack("yearly", fill_value=0).reset_index()
write_csv(ysum, X / "E5_yearly_summary.csv")


# ---------- 規則集合比較：完全相同（條件＋代理）與近似相同（同代理、同方向、Jaccard ≥ 0.9） ----------
def match(A, B):
    """A 的每條規則在 B 中有沒有完全相同或近似相同的規則。"""
    exact = set(zip(B.condition, B.target)); out = []
    for r in A.itertuples():
        if (r.condition, r.target) in exact:
            out.append("完全相同"); continue
        cand = B[(B.target == r.target) & ((B.lift_vs_parent > 1) == (r.lift_vs_parent > 1))]
        ok = any(jaccard(r.condition, c, NZ[r.condition], NZ[c], NZ) >= .9 for c in cand.condition)   # 件數用 2017–2022 全部
        out.append("近似相同" if ok else "沒有")
    return pd.Series(out, index=A.index)


rows = []
for a, b in [("B", "v1"), ("A", "v1"), ("B", "A"), ("A", "B"), ("v1", "B")]:
    for scope in ["精選", "逐年穩健"]:
        A = SETS[a] if scope == "精選" else SETS[a][SETS[a].robust]; B = SETS[b] if scope == "精選" else SETS[b][SETS[b].robust]
        m = match(A, B).value_counts()
        rows.append({"set": a, "compared_to": b, "scope": scope, "n": len(A), "exact": int(m.get("完全相同", 0)), "similar": int(m.get("近似相同", 0)),
                     "none": int(m.get("沒有", 0)), "matched_pct": round((m.get("完全相同", 0) + m.get("近似相同", 0)) / len(A) * 100, 1)})
cmp = write_csv(pd.DataFrame(rows), X / "E5_compare_sets.csv")

# v1 的規則為什麼沒有出現在方案 B、A 的精選規則（完全相同的條件＋代理）
why = []
for plan in "BA":
    D = pd.read_parquet(X / f"plan_{plan}/E3_rules.parquet").set_index(["condition", "target"]); sel = set(zip(SETS[plan].condition, SETS[plan].target))
    for r in SETS["v1"].itertuples():
        if (r.condition, r.target) in sel: reason = "入選"
        elif (r.condition, r.target) not in D.index: reason = "找規律段 n(z) < 300"
        else:
            d = D.loc[(r.condition, r.target)]
            reason = ("有研究價值，但合併時由近似規則代表或父條件預期 < 10" if d.value_class == "有研究價值" else
                      "相對父條件不足 1.5 倍（由父條件解釋）" if d.value_class == "由父條件解釋" else
                      "整體不明顯（近獨立）" if d.value_class == "近獨立" else f"其他：{d.value_class}")
        why.append({"plan": plan, "rule_id_v1": r.rule_id, "condition": r.condition, "target": r.target, "類型": r.類型, "reason": reason})
why = pd.DataFrame(why); write_csv(why, X / "E5_v1_rules_missing_reason.csv")
print(why.groupby(["plan", "reason"]).size().to_string())
pd.set_option("display.width", 220)
print(ysum.to_string(index=False)); print(cmp.to_string(index=False))

# ---------- 一致性檢查 ----------
ck = Checks()
ck.ok("只用 2017–2022（六個年度）", (M.period == MAIN).all() and sorted(M.end_year.unique()) == list(range(2017, 2023)))
for plan in "BA":
    RE = SETS[plan]; y = RE.years_valid
    ck.ok(f"方案 {plan}：有效年數 ≤ 6、同方向年數 ≤ 有效年數", y.between(0, 6).all() and (RE.years_same <= y).all())
    smp = RE.sample(5, random_state=1)
    ok = all(mask_of(M, r.condition).sum() == NZ[r.condition] for r in smp.itertuples())
    ck.ok(f"方案 {plan}：逐案遮罩件數＝列舉件數（抽 5 條）", ok)
ck.ok("v1 規則 229 條、九年逐年穩健 208 條（讀 v1 表）", len(v1R) == 229 and v1R.robust_v1_9yrs.sum() == 208)
ck.report()
