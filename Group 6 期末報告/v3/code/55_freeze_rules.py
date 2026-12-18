"""v3 規則名單：把方案 B、A 的逐年穩健規則存成最終測試要用的名單，並把規則數寫進 ../docs/preregistration_v3.md 第 8 節。只讀 2017–2022 的結果。

輸入：../experiments/plan_{B,A}/E5_rule_eval.csv（50 產生）
輸出：../final_test/frozen_rules_v3_B.csv、frozen_rules_v3_A.csv；更新 ../docs/preregistration_v3.md 第 8 節
執行：python3 55_freeze_rules.py
"""
import re
import pandas as pd
from common import ROOT, Checks, write_csv, read_csv
X = ROOT / "experiments"; FT = ROOT / "final_test"; FT.mkdir(exist_ok=True); PRE = ROOT / "docs/preregistration_v3.md"
KEEP = ["rule_id", "condition", "target", "類型", "k", "best_parent", "n_z", "o", "e_parent", "lift", "lift_vs_parent", "sel_n_z", "sel_lift_vs_parent",
        "conservative", "years_valid", "years_same", "yearly"]

FR = {}
for plan in "BA":
    e = read_csv(X / f"plan_{plan}/E5_rule_eval.csv", dtype={"target": str})
    FR[plan] = write_csv(e[e.robust][KEEP].round(6), FT / f"frozen_rules_v3_{plan}.csv")

fb, fa = FR["B"], FR["A"]
table = (f"規則名單：`final_test/frozen_rules_v3_B.csv`（方案 B，主要）{len(fb)} 條（{fb.condition.nunique()} 個條件；"
         f"01 {int((fb.target == '01').sum())} 條、10 {int((fb.target == '10').sum())} 條），`final_test/frozen_rules_v3_A.csv`（方案 A，敏感度）{len(fa)} 條。\n")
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
ck.report()
