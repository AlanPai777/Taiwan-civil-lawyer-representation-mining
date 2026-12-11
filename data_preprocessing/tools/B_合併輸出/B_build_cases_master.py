"""B 合併輸出：組出最後的主表。

對去重後的案件依序執行 B1–B6，決定期間，列出排除原因，輸出主表、排除清單和筆數對帳。
原始欄位從不覆寫，所有衍生欄位都是新開的欄。終結情形合併、金額級距、案由分類都還沒定案，
這裡只產生草案欄位和註記。

讀取：data/interim/a3_cases.parquet、data/interim/a2_file_log.csv、data/raw/raw_manifest.csv
輸出：
  deliverables/cases_master.parquet                       主表，一件案件一列
  deliverables/mappings/excluded_cases.csv                沒有進入分析的案件：案件鍵、原因代碼（固定順序）
  deliverables/summaries/reconciliation_case_counts.csv   從原始資料到分析期間，每一步剩下多少件

執行方式（在 final_project/ 底下）：uv run --with pandas --with pyarrow python tools/B_合併輸出/B_build_cases_master.py
"""

import sys
from pathlib import Path

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir()]  # tools/*/

import pandas as pd  # noqa: E402

import B1_classify_first_instance as B1  # noqa: E402
import B2_lawyer_representation as B2  # noqa: E402
import B3_outcome_labels as B3  # noqa: E402
import B4_amount as B4  # noqa: E402
import B5_cause_groups as B5  # noqa: E402
import B6_special_fields as B6  # noqa: E402
from common import INTERIM, MASTER, RAW, save_csv  # noqa: E402

REASONS = [  # fixed order, used for excluded_cases and reconciliation
    ("PARSE_ERROR", lambda c: ~c.field_count_ok),
    ("DUP_CONFLICT", lambda c: c.conflict_kind == "substantive"),
    ("NOT_FIRST_INSTANCE", lambda c: c.first_instance_class == "非一審"),
    ("PENDING_FIRST_INSTANCE", lambda c: c.first_instance_class == "待確認"),
    ("SPECIAL_PROCEDURE", lambda c: c.special_procedure != ""),
    ("DATE_INVALID", lambda c: c.end_date.isna()),
    ("OUT_OF_PERIOD", lambda c: c.period == "out_of_scope"),
]


def add_period(cases):
    y = pd.to_numeric(cases.raw_end_y, errors="coerce") + 1911
    m = pd.to_numeric(cases.raw_end_m, errors="coerce")
    d = pd.to_numeric(cases.raw_end_d, errors="coerce")
    cases["end_date"] = pd.to_datetime(pd.DataFrame({"year": y, "month": m, "day": d}), errors="coerce")
    cases["end_year"] = cases.end_date.dt.year.astype("Int16")
    cases["period"] = "out_of_scope"
    cases.loc[cases.end_year.between(2017, 2022), "period"] = "main"
    cases.loc[cases.end_year.between(2023, 2025), "period"] = "extension"
    return cases


def add_source_archive(cases):
    """source 7z archive of the representative record (package period -> manifest path)"""
    man = pd.read_csv(RAW / "raw_manifest.csv", dtype=str)
    man = man[man.kind == "case_data"]
    period_key = man.roc_year + man.month.fillna("").map(lambda m: f"{int(m):02d}" if m else "")
    cases["source_archive"] = cases.package_period.map(dict(zip(period_key, man.local_path)))
    assert cases.source_archive.notna().all(), "every record must map to a source archive"
    return cases


def main():
    cases = pd.read_parquet(INTERIM / "a3_cases.parquet")
    n0 = len(cases)
    for step in (B1, B2, B3, B4, B5, B6):
        cases = step.add_columns(cases)
    cases = add_period(cases)
    cases = add_source_archive(cases)
    assert len(cases) == n0 and cases.case_key.is_unique

    masks = {code: f(cases) for code, f in REASONS}
    cases["exclusion_reasons"] = [";".join(c for c, _ in REASONS if masks[c].iat[i]) for i in range(len(cases))]
    cases["analysis_ready"] = cases.exclusion_reasons == ""
    cases["dup_provisional_rep"] = cases.conflict_kind.isin(["jid_only", "format_only"])

    front = ["case_key", "court_type", "file_court_code", "period", "end_date", "end_year",
             "first_instance_class", "analysis_ready", "exclusion_reasons", "lawyer_combo",
             "plaintiff_lawyer", "defendant_lawyer", "outcome_set", "outcome_seq", "n_outcome_labels",
             "amount_num", "amount_status", "cause_norm", "cause_group_draft", "cause_group_source", "base_word", "remand_round",
             "transfer_shell", "reassigned", "dup_status", "conflict_kind", "dup_provisional_rep",
             "source_archive", "rep_record_id"]
    cases = cases[front + [c for c in cases.columns if c not in front]]
    MASTER.parent.mkdir(parents=True, exist_ok=True)
    cases.to_parquet(MASTER, index=False)

    ex = cases.loc[~cases.analysis_ready, ["case_key", "rep_record_id", "exclusion_reasons"]]
    save_csv(ex, "mappings/excluded_cases.csv")

    # reconciliation, stage by stage in the fixed order
    flog = pd.read_csv(INTERIM / "a2_file_log.csv")
    rows = [("原始檔中控制碼 0 的行數（地院＋簡易庭民事訴訟檔）", int(flog.n_ctrl0_lines.sum())),
            ("解析出的紀錄數", int(flog.n_events.sum())),
            ("去重後的案件數（一案一列）", n0)]
    names = {"PARSE_ERROR": "解析錯誤", "DUP_CONFLICT": "重複且內容真的不同",
             "NOT_FIRST_INSTANCE": "非一審", "PENDING_FIRST_INSTANCE": "一審待確認",
             "SPECIAL_PROCEDURE": "特殊程序（除權判決、選舉訴訟），待小組決定",
             "DATE_INVALID": "終結日期無效", "OUT_OF_PERIOD": "終結年不在 2017–2025"}
    alive = pd.Series(True, index=cases.index)
    for code, _ in REASONS:
        alive &= ~masks[code]
        rows.append((f"再排除「{names[code]}」（{code}）後", int(alive.sum())))
    rows.append(("可分析：主分析期 2017–2022", int((cases.analysis_ready & (cases.period == "main")).sum())))
    rows.append(("可分析：延伸期 2023–2025", int((cases.analysis_ready & (cases.period == "extension")).sum())))
    flags = {"終結情形只有「移送管轄」": cases.transfer_shell, "終結情形有「改分審理庭」": cases.reassigned,
             "字別有更審字尾（例：訴更一）": cases.remand_round != 0,
             "重複但只差裁判書ID或金額格式，暫用最新一筆": cases.dup_provisional_rep}
    for name, m in flags.items():
        rows.append((f"〔仍在可分析案件內，只加註記〕{name}", int((cases.analysis_ready & m).sum())))
    rec = pd.DataFrame(rows, columns=["stage", "n_cases"])
    save_csv(rec, "summaries/reconciliation_case_counts.csv")
    print(rec.to_string(index=False))
    print(cases.first_instance_class.value_counts().to_string())


if __name__ == "__main__":
    main()
