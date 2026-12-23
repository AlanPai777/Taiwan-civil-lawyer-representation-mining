"""依《研究母體設計》由 cases_master.parquet 產生分析表。只讀原始主表。"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
D, T = ROOT / "data", ROOT / "tables"
cm = pd.read_parquet(ROOT.parent / "data_preprocessing/deliverables/cases_master.parquet")
assert cm.case_key.is_unique
m0_rules = {"非第一審": cm.first_instance_class.eq("非一審"), "審級待確認": cm.first_instance_class.eq("待確認"),
            "期間外": ~cm.period.isin(["main", "extension"]), "重複且內容實質衝突": cm.exclusion_reasons.str.contains("DUP_CONFLICT")}
m_rules = {"除權判決": cm.special_procedure.eq("除權判決"), "選舉訴訟": cm.special_procedure.eq("選舉訴訟"),
           "國家賠償": cm.official_case_group.eq("國賠－訴訟"), "純改分審理庭": cm.outcome_set.eq("改分審理庭")}
left = pd.Series(True, index=cm.index)
reason = pd.Series("", index=cm.index)
rows = [("主表全部案件", 0, len(cm))]
for rules, label in [(m0_rules, "M0 基礎母體"), (m_rules, "M 主要分析母體")]:
    for name, mask in rules.items():
        drop = left & mask.fillna(False)
        reason[drop] = name
        left &= ~drop
        rows.append(("排除：" + name, int(drop.sum()), int(left.sum())))
    rows.append((label, 0, int(left.sum())))
pd.DataFrame(rows, columns=["步驟", "排除件數", "剩餘件數"]).to_csv(T / "S0_母體對帳.csv", index=False, encoding="utf-8-sig")
d = cm[left]
amount_bin = pd.cut(d.amount_num, [0, 1e4, 1e5, 5e5, 1.5e6, 5e6, 1e7, np.inf],
                    labels=["(0,1萬]", "(1萬,10萬]", "(10萬,50萬]", "(50萬,150萬]", "(150萬,500萬]", "(500萬,1000萬]", "(1000萬,∞)"])
out = pd.DataFrame({
    "case_id": d.case_key, "court": d.case_key.str.split("|").str[0], "court_type": d.court_type,
    "case_word": d.case_key.str.split("|").str[2], "end_year": d.end_year, "period": d.period,
    "lawyer_combo": d.lawyer_combo, "outcome_sequence": d.outcome_seq, "cause_raw": d.raw_cause,
    "cause_group": d.cause_group_draft, "amount": d.amount_num, "amount_bin_legal": amount_bin.astype("string"),
    "has_counterclaim": d.counterclaim, "is_pure_transfer": d.outcome_set.eq("移送管轄"), "is_remand": d.remand_round.ne(0),
    "is_continued_trial": d.base_word.isin(["續", "續小", "續簡", "重續", "勞續"]),
    "is_mediation_arbitration": d.base_word.isin(["調訴", "調簡", "調小", "他調訴", "他調簡", "他調小", "仲訴", "仲簡"]),
}).reset_index(drop=True)
out.to_parquet(D / "cases_M.parquet", index=False)
pd.DataFrame({"case_id": cm.case_key[~left], "排除原因": reason[~left]}).to_csv(D / "excluded.csv", index=False, encoding="utf-8-sig")
out.sample(200, random_state=1).sort_values("case_id").to_csv(D / "sample_preview.csv", index=False, encoding="utf-8-sig")
assert len(out) + (~left).sum() == len(cm)
print(pd.DataFrame(rows).to_string(index=False))
