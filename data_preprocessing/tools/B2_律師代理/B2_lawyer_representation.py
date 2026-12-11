"""B2 律師代理：原告、被告是否有律師（官方欄 14、15）。

保留兩個原始 0／1 欄，另外新增可以有缺值的整數欄（空白或其他值 → 缺值 <NA>，絕不當成 0），
以及四種組合：雙方無／僅原告／僅被告／雙方有（任一方是缺值時記「缺失」）。

由 tools/B_合併輸出/ 的程式呼叫。
"""

import pandas as pd

from common import by_period, save_csv

COMBO = {(0, 0): "雙方無", (1, 0): "僅原告", (0, 1): "僅被告", (1, 1): "雙方有"}


def add_columns(cases):
    def code(s):
        return s.map({"1": 1, "0": 0}).astype("Int8")  # blank / other -> <NA>, never 0
    cases["plaintiff_lawyer"] = code(cases.raw_plaintiff_lawyer.fillna(""))
    cases["defendant_lawyer"] = code(cases.raw_defendant_lawyer.fillna(""))
    cases["lawyer_code_invalid"] = (~cases.raw_plaintiff_lawyer.fillna("").isin(["0", "1"])
                                    | ~cases.raw_defendant_lawyer.fillna("").isin(["0", "1"]))
    cases["lawyer_combo"] = [COMBO.get((p, d), "缺失") if pd.notna(p) and pd.notna(d) else "缺失"
                             for p, d in zip(cases.plaintiff_lawyer, cases.defendant_lawyer)]
    return cases


def write_summary(cm, ready):
    save_csv(by_period(ready, "lawyer_combo"), "summaries/B2_lawyer_combo_summary.csv")
