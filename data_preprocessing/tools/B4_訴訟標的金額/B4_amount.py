"""B4 訴訟標的金額：訴訟標的類別、訴訟標的金額（官方欄 29、30）。

兩個原始值都保留；新增 amount_num（數字）和 amount_status（ok／missing／non_numeric／zero／negative）。
輸出金額分布摘要，以及兩套候選級距草案（法律門檻版、清大平台版；兩個期間用同一組邊界）。
級距還沒定案，由小組選一套。

由 tools/B_合併輸出/ 的程式呼叫。
"""

import pandas as pd

from common import PERIODS, save_csv

# Two DRAFT schemes, both listed for the team to choose from (same boundaries for both periods).
# 法律門檻版: legal anchors 小額程序 ≤10萬 (民訴§436-8), 簡易程序 ≤50萬 (§427), 上訴第三審利益額 >150萬
#   (§466); 1萬 / 500萬 / 1000萬 added for spread. Bins include their upper edge: (a, b].
# 清大平台版: the NTHU platform tiers 未滿10萬 / 10–50萬 / 50–100萬 / 100–500萬 / 500萬–1000萬 /
#   1000萬以上. Bins include their lower edge: [a, b) ("未滿10萬" = below 100,000).
SCHEMES = {
    "法律門檻版": {"edges": [0, 10_000, 100_000, 500_000, 1_500_000, 5_000_000, 10_000_000], "right": True,
               "notes": ["上限 1 萬", "上限＝小額程序 10 萬", "上限＝簡易程序 50 萬", "上限＝上訴第三審利益額 150 萬",
                         "上限 500 萬", "上限 1,000 萬", "1,000 萬以上"]},
    "清大平台版": {"edges": [0, 100_000, 500_000, 1_000_000, 5_000_000, 10_000_000], "right": False,
               "notes": ["未滿 10 萬", "10 萬以上、未滿 50 萬", "50 萬以上、未滿 100 萬", "100 萬以上、未滿 500 萬",
                         "500 萬以上、未滿 1,000 萬", "1,000 萬以上"]},
}


def add_columns(cases):
    a = cases.raw_subject_amount.fillna("")
    cases["amount_num"] = pd.to_numeric(a.replace("", None), errors="coerce")
    cases["amount_status"] = "ok"
    cases.loc[a == "", "amount_status"] = "missing"
    cases.loc[(a != "") & cases.amount_num.isna(), "amount_status"] = "non_numeric"
    cases.loc[cases.amount_num == 0, "amount_status"] = "zero"
    cases.loc[cases.amount_num < 0, "amount_status"] = "negative"
    return cases


def write_summary(cm, ready):
    qs = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999]
    rows = []
    for p, g in ready.groupby("period"):
        a = g.amount_num.dropna()
        rows.append({"period": p, "n_cases": len(g),
                     **{f"status_{k}": int(v) for k, v in g.amount_status.value_counts().items()},
                     "subject_type_counts": "; ".join(f"{k or '(blank)'}={v}" for k, v in
                                                      g.raw_subject_type.fillna("").value_counts().items()),
                     "n_ge_1e8": int((a >= 1e8).sum()), "max": a.max(),
                     **{f"q{q}": a.quantile(q) for q in qs}})
    save_csv(pd.DataFrame(rows), "summaries/B4_amount_summary.csv")

    rows = []
    for (grp, p), g in ready.groupby(["cause_group_draft", "period"]):
        a = g.amount_num.dropna()
        rows.append({"cause_group_draft": grp, "period": p, "n_cases": len(g), "n_with_amount": len(a),
                     "missing_pct": round(100 * (1 - len(a) / len(g)), 2),
                     **{f"q{q}": a.quantile(q) if len(a) else None for q in [0.1, 0.25, 0.5, 0.75, 0.9]}})
    save_csv(pd.DataFrame(rows), "summaries/B4_amount_by_cause_group.csv")

    tables = []
    for name, s in SCHEMES.items():
        edges = s["edges"] + [float("inf")]
        if s["right"]:
            labels = [f"({edges[i]:,.0f}, {edges[i+1]:,.0f}]" for i in range(len(edges) - 1)]
            bins = [-1] + edges[1:]
        else:
            labels = [f"[{edges[i]:,.0f}, {edges[i+1]:,.0f})" for i in range(len(edges) - 1)]
            bins = edges
        cut = pd.cut(ready.amount_num, bins=bins, labels=labels, right=s["right"])
        tb = (pd.crosstab(cut, ready.period).reindex(index=labels, columns=PERIODS, fill_value=0)
              .rename_axis("candidate_bin").reset_index())
        tb["candidate_bin"] = tb.candidate_bin.astype(str)
        tb["note"] = s["notes"]
        tb.loc[len(tb)] = {"candidate_bin": "missing (不以財產價值計算等)",
                           "main": int(ready[ready.period == "main"].amount_num.isna().sum()),
                           "extension": int(ready[ready.period == "extension"].amount_num.isna().sum()), "note": ""}
        assert tb[PERIODS].sum().tolist() == [int((ready.period == p).sum()) for p in PERIODS], name
        tb.insert(0, "scheme", name)
        tables.append(tb)
    out = pd.concat(tables, ignore_index=True)
    out["status"] = "草案（兩套候選，兩期間同一邊界，由小組擇一）"
    save_csv(out, "mappings/amount_bins.csv")
