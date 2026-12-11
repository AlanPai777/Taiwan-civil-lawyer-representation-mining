"""B6 不適用欄位：只適用於特定案件的欄位（官方欄 35–42）。

原告身分、被告身分（欄 40–41）只適用於公職人員選舉罷免案件，不能拿來當一般民事案件的
「自然人／法人」標籤。不從這些欄位產生任何新欄位，只保留原始值，並報告每個特殊欄位有幾件有值。

由 tools/B_合併輸出/ 的程式呼叫。
"""

import pandas as pd

from common import save_csv

SPECIAL = {"raw_sc_agency_type": "國賠", "raw_sc_comp_type": "國賠", "raw_sc_court_duty": "國賠",
           "raw_election_office": "選罷", "raw_election_type": "選罷",
           "raw_plaintiff_identity": "選罷", "raw_defendant_identity": "選罷",
           "raw_appellant_type": "上訴或抗告"}


def add_columns(cases):
    cols = [c for c, applies in SPECIAL.items() if applies != "上訴或抗告"]
    cases["special_fields_nonempty"] = cases[cols].fillna("").ne("").any(axis=1)
    return cases


def write_summary(cm, ready):
    rows = []
    for col, applies in SPECIAL.items():
        v = cm[col].fillna("").ne("")
        filled = ready[ready[col].fillna("").ne("")]
        rows.append({"field": col, "applies_to": applies, "nonempty_all_cases": int(v.sum()),
                     "nonempty_analysis_ready": len(filled),
                     "nonempty_ready_by_base_word": "; ".join(
                         f"{k}={n}" for k, n in filled.base_word.value_counts().head(8).items()),
                     "decision": "不得作為一般案件標籤（原告/被告身分僅選罷事件適用）" if "identity" in col else "僅保留原始值"})
    save_csv(pd.DataFrame(rows), "summaries/B6_special_fields_report.csv")
