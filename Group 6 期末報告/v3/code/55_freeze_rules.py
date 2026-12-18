"""v3 規則名單：把方案 B、A 的逐年穩健規則存成最終測試要用的名單，並把規則數寫進 ../docs/preregistration_v3.md 第 8 節。只讀 2017–2022 的結果。

另照 v2 55，寫出 4A 在 2017–2022 的結果（frozen_4A.csv）與難度標籤（frozen_difficulty.csv），供 60 比較，並檢查和 v2 相同。

輸入：../experiments/plan_{B,A}/E5_rule_eval.csv（50 產生）、../stage4A/{triangulation,hard_case,multiclass,tree_depth_selection,tree_leaves}.csv（80、81 產生）
輸出：../final_test/frozen_rules_v3_B.csv、frozen_rules_v3_A.csv、frozen_4A.csv、frozen_difficulty.csv；更新 ../docs/preregistration_v3.md 第 8 節
執行：python3 55_freeze_rules.py
"""
import re
import numpy as np, pandas as pd
from common import ROOT, MAIN, MIN_STRATUM, load_cases, load_segments, outcome_flags, Checks, write_csv, read_csv, same_as_v2
X = ROOT / "experiments"; S4 = ROOT / "stage4A"; FT = ROOT / "final_test"; FT.mkdir(exist_ok=True); PRE = ROOT / "docs/preregistration_v3.md"
KEEP = ["rule_id", "condition", "target", "類型", "k", "best_parent", "n_z", "o", "e_parent", "lift", "lift_vs_parent", "sel_n_z", "sel_lift_vs_parent",
        "conservative", "years_valid", "years_same", "yearly"]

FR = {}
for plan in "BA":
    e = read_csv(X / f"plan_{plan}/E5_rule_eval.csv", dtype={"target": str})
    FR[plan] = write_csv(e[e.robust][KEEP].round(6), FT / f"frozen_rules_v3_{plan}.csv")


# ---------- 4A ----------
tri = read_csv(S4 / "triangulation.csv"); ts = read_csv(S4 / "tree_depth_selection.csv"); tl = read_csv(S4 / "tree_leaves.csv")
hc = read_csv(S4 / "hard_case.csv"); mc = read_csv(S4 / "multiclass.csv")
rows = [{"item": "4A", "contrast": r.contrast, "definition": r.definition, "strategy": r.strategy, "strategy_name": r.strategy_name,
         "adj_diff": r.adj_diff, "se": r.se, "n_strata": r.n_strata, "coverage_pct": r.coverage_pct} for r in tri.itertuples()]
rows.append({"item": "tree", "depth": int(ts[ts.chosen].depth.iloc[0]), "min_leaf": 300, "n_leaves": len(tl)})
rows += [{"item": "hard_case", "contrast": r.contrast, "difficulty": r.difficulty, "adj_diff": r.adj_diff, "se": r.se}
         for r in hc[hc.cut.str.startswith("80/20")].itertuples()]
mp = mc[mc.group.isin(["有律師組（合格層）", "對照組（加權到有律師組的組成）"])].pivot_table(index=["contrast", "outcome"], columns="group", values="pct").reset_index()
rows += [{"item": "multiclass", "contrast": r["contrast"], "outcome": r["outcome"], "pct_a": r["有律師組（合格層）"],
          "pct_c_std": r["對照組（加權到有律師組的組成）"]} for _, r in mp.iterrows()]
F4 = write_csv(pd.DataFrame(rows).round(6), FT / "frozen_4A.csv")

# ---------- 難度標籤（方案 B 找規律段的 00 案件，80/20；與 80 相同） ----------
M = load_cases(["case_id", "quadrant", "in_Mj", "result", "cause_group", "amount_bin"]).merge(load_segments("B"), on="case_id")
J = outcome_flags(M[M.in_Mj]); Jf = J[(J.segment == "find") & (J.quadrant == "00")]
base = Jf.groupby(["cause_group", "amount_bin"]).plaintiff_win.agg(["mean", "count"]).reset_index(); base = base[base["count"] >= MIN_STRATUM]
base["difficulty"] = np.where((base["mean"] >= .8) | (base["mean"] <= .2), "一面倒", "較不明朗")
DIF = write_csv(base.rename(columns={"mean": "p00_plaintiff_win", "count": "n00"}).round(6), FT / "frozen_difficulty.csv")

fb, fa = FR["B"], FR["A"]
table = (f"規則名單：`final_test/frozen_rules_v3_B.csv`（方案 B，主要）{len(fb)} 條（{fb.condition.nunique()} 個條件；"
         f"01 {int((fb.target == '01').sum())} 條、10 {int((fb.target == '10').sum())} 條），`final_test/frozen_rules_v3_A.csv`（方案 A，敏感度）{len(fa)} 條。"
         f"4A 在 2017–2022 的結果與難度標籤：`final_test/frozen_4A.csv`、`final_test/frozen_difficulty.csv`（和 v2 相同）。\n")
txt = PRE.read_text(encoding="utf-8")
pat = re.compile(r"(## 8\. [^\n]*\n\n)(.*?)(\n## 9\.)", re.S)
assert pat.search(txt), "找不到第 8 節"
new = pat.sub(lambda m: "## 8. 規則名單\n\n" + table + m.group(3), txt, count=1)
PRE.write_text(new, encoding="utf-8")
print(table)

ck = Checks()
ck.ok("規則名單＝v3 方案 B、A 逐年穩健規則，rule_id 唯一", len(fb) > 0 and len(fa) > 0 and fb.rule_id.is_unique and fa.rule_id.is_unique)
ck.ok("第 8 節已寫入規則數，且不再有【待 v3】", str(len(fb)) in new and "【待 v3】" not in new)
ck.ok("第 1–7 節沒有被改動", txt.split("## 8.")[0] == new.split("## 8.")[0])
ck.ok("4A：6 種分層 × 2 種勝負定義 × 4 組比較＝48 格，加上預後樹設定", (F4.item == "4A").sum() == 48 and (F4.item == "tree").sum() == 1)
ck.ok("難度標籤兩類都有，只用 2017–2022 找規律段", set(DIF.difficulty) == {"一面倒", "較不明朗"} and (M.period == MAIN).all())
same_as_v2("final_test", ck, only={"frozen_4A.csv", "frozen_difficulty.csv"})
ck.report()
