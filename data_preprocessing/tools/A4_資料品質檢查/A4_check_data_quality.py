"""A4 資料品質檢查：依「全案終結年度（西元）」和「上傳月份」報告各種檢查結果。

檢查項目：日期是否合法、終結日期是否晚於上傳月份、律師代碼、終結情形、金額、重複情況、
半個字的案由、每個法院每個月有沒有資料。

讀取：data/interim/a2_records.parquet、a2_file_log.csv、a3_cases.parquet
輸出：
  deliverables/mappings/quality_report.csv                 長表格：檢查項目、範圍、件數、分母、百分比、備註
  deliverables/review/A4_records_per_court_per_month.csv   每個法院代碼 × 上傳月份的紀錄數（找缺檔用）

執行方式（在 final_project/ 底下）：uv run --with pandas --with pyarrow python tools/A4_資料品質檢查/A4_check_data_quality.py
"""

import pandas as pd

import sys
from pathlib import Path

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir()]  # tools/*/

from common import INTERIM, save_csv

rows = []


def add(check, scope_type, scope, n, den, note=""):
    rows.append({"check": check, "scope_type": scope_type, "scope": str(scope), "n": int(n),
                 "denominator": int(den), "pct": round(100 * n / den, 4) if den else None, "note": note})


def per_year(check, mask, cases, note=""):
    add(check, "all", "all", mask.sum(), len(cases), note)
    for y, grp in cases.groupby("end_year_ad", dropna=False):
        add(check, "end_year", "NA" if pd.isna(y) else int(y), mask[grp.index].sum(), len(grp), note)


def to_int(s):
    return pd.to_numeric(s.where(s.str.fullmatch(r"\d+")), errors="coerce")


def main():
    rec = pd.read_parquet(INTERIM / "a2_records.parquet",
                          columns=["record_id", "upload_ym", "file_court_code", "line_has_replacement"])
    flog = pd.read_csv(INTERIM / "a2_file_log.csv", dtype=str)
    cases = pd.read_parquet(INTERIM / "a3_cases.parquet")

    # ---- dates
    y, m, d = to_int(cases.raw_end_y), to_int(cases.raw_end_m), to_int(cases.raw_end_d)
    date = pd.to_datetime(pd.DataFrame({"year": y + 1911, "month": m, "day": d}), errors="coerce")
    cases["end_year_ad"] = date.dt.year
    per_year("end_date_invalid_or_missing", date.isna(), cases, "民國年月日無法組成合法日期")
    # compare with the upload month of the representative record itself (its own version)
    upl = pd.to_datetime((to_int(cases.upload_ym.str[:3]) + 1911).astype("Int64").astype(str)
                         + cases.upload_ym.str[3:5] + "01", format="%Y%m%d", errors="coerce")
    after = date > (upl + pd.offsets.MonthEnd(0))
    per_year("end_date_after_upload_month", after.fillna(False), cases)
    per_year("end_year_before_2017", (cases.end_year_ad < 2017).fillna(False), cases)
    per_year("end_year_after_2025", (cases.end_year_ad > 2025).fillna(False), cases,
             "115 年上傳檔只用來補 2025 年以前終結的案件")

    # ---- lawyer codes
    for col in ["raw_plaintiff_lawyer", "raw_defendant_lawyer"]:
        v = cases[col].fillna("")
        per_year(f"{col}=1", v == "1", cases)
        per_year(f"{col}=0", v == "0", cases)
        per_year(f"{col}=blank", v == "", cases, "缺失，不可當成 0")
        per_year(f"{col}=other", ~v.isin(["0", "1", ""]), cases)

    # ---- outcomes
    oc = ["raw_outcome1", "raw_outcome2", "raw_outcome3", "raw_outcome4"]
    nonempty = cases[oc].fillna("").ne("")
    for c in oc:
        per_year(f"{c}_nonempty", nonempty[c], cases)
    per_year("all_outcomes_blank", ~nonempty.any(axis=1), cases)
    per_year("outcome_gap(later column filled, earlier blank)",
             (nonempty.astype(int).diff(axis=1) > 0).any(axis=1), cases)
    per_year("multiple_outcome_labels", nonempty.sum(axis=1) > 1, cases)

    # ---- amount
    a = cases.raw_subject_amount.fillna("")
    num = pd.to_numeric(a, errors="coerce")
    per_year("amount_blank", a == "", cases)
    per_year("amount_non_numeric", (a != "") & num.isna(), cases)
    per_year("amount_zero", num == 0, cases)
    per_year("amount_negative", num < 0, cases)
    per_year("amount_ge_1e9", num >= 1e9, cases, "十億以上，需人工確認")
    per_year("amount_has_fraction", num.notna() & (num % 1 != 0), cases)
    st = cases.raw_subject_type.fillna("")
    for val, n in st.value_counts().items():
        add(f"subject_type={val or '(blank)'}", "all", "all", n, len(cases))

    # ---- other structure
    per_year("dup_exact", cases.dup_status == "exact_dup", cases)
    per_year("dup_conflict", cases.dup_status == "conflict", cases)
    per_year("same_file_dup", cases.same_file_dup, cases)
    per_year("rep_line_has_replacement_char", cases.line_has_replacement, cases, "案由 40 byte 截斷留下半字")
    per_year("has_state_comp_attachment", cases.n_attachment_rows > 0, cases)
    add("records_total", "all", "all", len(rec), len(rec))
    add("records_line_has_replacement_char", "all", "all", rec.line_has_replacement.sum(), len(rec))
    for c in ["n_empty_events", "n_unterminated_events", "n_field_count_errors", "n_stray_lines",
              "n_continuation_lines"]:
        add(f"a2_{c}", "all", "all", flog[c].astype(int).sum(), len(rec))

    # ---- coverage per court x upload month (missing-file / sudden-drop detection)
    cov = rec.groupby(["file_court_code", "upload_ym"]).size().unstack(fill_value=0)
    all_months = sorted(rec.upload_ym.unique())
    cov = cov.reindex(columns=all_months, fill_value=0)
    save_csv(cov, "review/A4_records_per_court_per_month.csv", index=True)
    med = cov.median(axis=1)
    for court in cov.index:
        zero = [mth for mth in all_months if cov.at[court, mth] == 0]
        low = [mth for mth in all_months if 0 < cov.at[court, mth] < 0.3 * med[court]]
        if zero:
            add("court_month_zero_records", "court", court, len(zero), len(all_months), " ".join(zero))
        if low:
            add("court_month_below_30pct_median", "court", court, len(low), len(all_months), " ".join(low))
    for mth in all_months:
        add("records_per_upload_month", "upload_ym", mth, (rec.upload_ym == mth).sum(), len(rec))

    out = pd.DataFrame(rows)
    save_csv(out, "mappings/quality_report.csv")
    print(f"{len(out)} quality rows")
    show = out[out.scope_type == "all"][["check", "n", "pct"]]
    print(show.to_string(index=False))
    print(out[out.check.str.startswith("court_month")].to_string(index=False))


if __name__ == "__main__":
    main()
