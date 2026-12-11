"""B3 終結情形：全案終結情形 1–4（官方欄 19–22）。

四個原始欄全部保留。另外新增：統一寫法後的標籤集合／順序、標籤數、是否有重複或不明的標籤，
以及兩個要小組決定的註記：transfer_shell（只有「移送管轄」）、reassigned（有「改分審理庭」）。
這裡不決定多個標籤要怎麼合併成一個結果。

由 tools/B_合併輸出/ 的程式呼叫。
"""

import pandas as pd

import B3_outcome_label_rules as L
from common import PERIODS, by_period, save_csv

OC = ["raw_outcome1", "raw_outcome2", "raw_outcome3", "raw_outcome4"]


def add_columns(cases):
    norm = cases[OC].fillna("").apply(lambda s: s.map(L.norm_label))
    filled = norm.ne("")
    cases["n_outcome_labels"] = filled.sum(axis=1).astype("int8")
    cases["outcome_set"] = norm.apply(lambda r: "+".join(sorted({x for x in r if x})), axis=1)
    cases["outcome_seq"] = norm.apply(lambda r: ">".join(x for x in r if x), axis=1)
    cases["outcome_has_repeat"] = norm.apply(lambda r: len([x for x in r if x]) > len({x for x in r if x}), axis=1)
    cases["outcome_label_unknown"] = norm.apply(lambda r: any(x and x not in L.APPENDIX1 for x in r), axis=1)
    labs = norm.apply(lambda r: {x for x in r if x}, axis=1)
    cases["transfer_shell"] = labs.map(lambda s: s == {"移送管轄"})
    cases["reassigned"] = labs.map(lambda s: "改分審理庭" in s)
    cases["counterclaim"] = cases.raw_counterclaim.map({"1": 1, "0": 0}).astype("Int8")
    return cases


def write_summary(cm, ready):
    long = ready.melt(id_vars=["case_key", "period"], value_vars=OC, var_name="column", value_name="raw_label")
    long = long[long.raw_label.fillna("") != ""]
    long["norm_label"] = long.raw_label.map(L.norm_label)
    om = long.groupby(["raw_label", "norm_label", "period"]).size().unstack(fill_value=0)
    om = om.reindex(columns=PERIODS, fill_value=0).reset_index()
    om["appendix1_sections"] = om.norm_label.map(lambda x: ";".join(sorted(L.APPENDIX1.get(x, {"（不在附表1）"}))))
    om["first_instance_only"] = om.norm_label.isin(L.FIRST_ONLY)
    om["status"] = "待確認（不定合併優先序）"
    save_csv(om.sort_values("main", ascending=False), "mappings/outcome_mapping.csv")
    save_csv(by_period(ready, "outcome_seq"), "summaries/B3_outcome_combinations.csv")
    rows = []
    for p, g in ready.groupby("period"):
        rows.append({"period": p, "n_cases": len(g),
                     "multi_label_cases": int((g.n_outcome_labels > 1).sum()),
                     "multi_label_pct": round(100 * (g.n_outcome_labels > 1).mean(), 3),
                     "repeat_label_cases": int(g.outcome_has_repeat.sum()),
                     "unknown_label_cases": int(g.outcome_label_unknown.sum()),
                     "transfer_shell_cases": int(g.transfer_shell.sum()),
                     "reassigned_cases": int(g.reassigned.sum()),
                     **{f"{c}_nonempty": int(g[c].fillna("").ne("").sum()) for c in OC}})
    save_csv(pd.DataFrame(rows), "summaries/B3_outcome_summary.csv")
