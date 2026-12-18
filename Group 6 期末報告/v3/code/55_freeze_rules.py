"""v3 第二次凍結：產出 v3 凍結規則清單，計算檔案雜湊，補進 ../docs/preregistration_v3.md 第 8 節。只讀 2017–2022 的結果。

使用者把本程式的輸出「單獨」提交進 git 之後，才可以執行 60_final_test.py。
第 8 節的表格在第一次凍結時已預留（【待 v3】），本程式只填入雜湊，不改其他段落。

輸入：../experiments/plan_{B,A}/E5_rule_eval.csv（50 產生）、../code/60_final_test.py、common.py、rules.py（只算雜湊）
輸出：../final_test/frozen_rules_v3_B.csv、frozen_rules_v3_A.csv；更新 ../docs/preregistration_v3.md 第 8 節
執行：python3 55_freeze_rules.py
"""
import hashlib, re
import pandas as pd
from common import ROOT, Checks, write_csv, read_csv
X = ROOT / "experiments"; FT = ROOT / "final_test"; FT.mkdir(exist_ok=True); PRE = ROOT / "docs/preregistration_v3.md"
KEEP = ["rule_id", "condition", "target", "類型", "k", "best_parent", "n_z", "o", "e_parent", "lift", "lift_vs_parent", "sel_n_z", "sel_lift_vs_parent",
        "conservative", "years_valid", "years_same", "yearly"]

FR = {}
for plan in "BA":
    e = read_csv(X / f"plan_{plan}/E5_rule_eval.csv", dtype={"target": str})
    FR[plan] = write_csv(e[e.robust][KEEP].round(6), FT / f"frozen_rules_v3_{plan}.csv")

FILES = ["final_test/frozen_rules_v3_B.csv", "final_test/frozen_rules_v3_A.csv", "code/60_final_test.py", "code/common.py", "code/rules.py"]
H = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}
fb, fa = FR["B"], FR["A"]
table = ("| 檔案 | SHA-256 |\n|---|---|\n" + "".join(f"| `{f}` | `{h}` |\n" for f, h in H.items()) +
         f"\n凍結規則：方案 B（主要）{len(fb)} 條（{fb.condition.nunique()} 個條件；01 {int((fb.target == '01').sum())} 條、10 {int((fb.target == '10').sum())} 條），"
         f"方案 A（敏感度）{len(fa)} 條。`60_final_test.py` 執行時會重新計算上列雜湊，任何一個不符就停止。\n")
txt = PRE.read_text(encoding="utf-8")
pat = re.compile(r"(## 8\. 凍結檔案與雜湊[^\n]*\n\n)(.*?)(\n## 9\.)", re.S)
assert pat.search(txt), "找不到第 8 節"
new = pat.sub(lambda m: m.group(1) + table + m.group(3), txt, count=1)
PRE.write_text(new, encoding="utf-8")
print(table)

ck = Checks()
ck.ok("凍結規則＝v3 方案 B、A 逐年穩健規則，rule_id 唯一", len(fb) > 0 and len(fa) > 0 and fb.rule_id.is_unique and fa.rule_id.is_unique)
ck.ok("事前登記文件第 8 節含全部雜湊，且不再有【待 v3】", all(h in new for h in H.values()) and "【待 v3】" not in new)
ck.ok("第 1–7 節沒有被改動", txt.split("## 8.")[0] == new.split("## 8.")[0])
ck.report()
