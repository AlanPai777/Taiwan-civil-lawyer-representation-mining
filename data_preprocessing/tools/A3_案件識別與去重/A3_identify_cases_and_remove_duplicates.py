"""A3 案件識別與去重：把同一件案件的多筆紀錄合併成一列。

案件鍵 case_key ＝ 法院別|案號年|字別|號（官方欄 2–5）。簡易庭紀錄的法院別是所屬地院名稱，
但字別不同（例如 壢簡、桃簡），所以不會和地院本院撞號，案件鍵不需要加檔名的法院代碼。

每個案件鍵分成：
  unique     只出現一次
  exact_dup  出現多次，43 個欄位和國賠附加資料都完全相同
  conflict   出現多次，內容不同 → 列出來給小組看，不自己選一筆
  conflict 再細分 conflict_kind：jid_only（只差裁判書 ID）、format_only（只差金額寫法）、
  substantive（其他欄位真的不同）。

代表列：最晚上傳的那一筆；同一個上傳月份內取行號較大（檔案裡較後面）的那一筆。
conflict 的代表列只是暫時填值，要等小組決定。

輸出：
  data/interim/a3_cases.parquet                           一個案件鍵一列
  data/interim/a3_duplicates.parquet                      出現多次的案件鍵的所有紀錄
  deliverables/review/A3_duplicate_conflicts.csv          內容不同的案件，每件一列，列出各版本的值
  deliverables/review/A3_duplicate_conflict_patterns.csv  上面的案件依「哪些欄位不同」分組

執行方式（在 final_project/ 底下）：uv run --with pandas --with pyarrow python tools/A3_案件識別與去重/A3_identify_cases_and_remove_duplicates.py
"""

import hashlib

import pandas as pd

import sys
from pathlib import Path

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir()]  # tools/*/

from common import INTERIM, RAW_COLS, save_csv



def main():
    df = pd.read_parquet(INTERIM / "a2_records.parquet")
    assert df.field_count_ok.all(), "A3 assumes every record parsed (A2 found 0 field errors)"

    key_cols = ["raw_court_name", "raw_case_year", "raw_case_word", "raw_case_no"]
    for c in key_cols:
        assert (df[c] == df[c].str.strip()).all(), f"unexpected whitespace in {c}"
    df["case_key"] = df[key_cols].agg("|".join, axis=1)

    # JID (field 43) = court code, year, word, number, judgment date, sequence
    jid = df["raw_jid"].str.split(",", expand=True)
    df["jid_court_code"] = jid[0]
    df["jid_date"] = jid[4]
    df["jid_seq"] = jid[5]
    # case year is zero-padded in field 3 (093) but not in the JID (93)
    df["jid_mismatch"] = ~((jid[1].str.lstrip("0") == df.raw_case_year.str.lstrip("0"))
                           & (jid[2] == df.raw_case_word)
                           & (jid[3] == df.raw_case_no))
    df["jid_court_differs_from_file"] = df.jid_court_code != df.file_court_code

    sig_src = df[RAW_COLS].fillna("").agg("!".join, axis=1) + "\x1e" + df.attachment_raw
    df["content_sig"] = [hashlib.md5(s.encode("utf-8")).hexdigest() for s in sig_src]

    df = df.sort_values(["case_key", "upload_ym", "line_no"], kind="stable")
    g = df.groupby("case_key", sort=False)
    df["n_versions"] = g["record_id"].transform("size")
    df["n_distinct_content"] = g["content_sig"].transform("nunique")
    df["version_rank"] = g.cumcount() + 1  # 1 = earliest upload

    stats = g.agg(n_versions=("record_id", "size"),
                  n_distinct_content=("content_sig", "nunique"),
                  uploads=("upload_ym", lambda s: ";".join(s)),
                  n_member_files=("member_path", "nunique"),
                  first_upload=("upload_ym", "first"))
    stats["same_file_dup"] = stats.n_member_files < stats.n_versions
    stats["dup_status"] = "unique"
    stats.loc[(stats.n_versions > 1) & (stats.n_distinct_content == 1), "dup_status"] = "exact_dup"
    stats.loc[stats.n_distinct_content > 1, "dup_status"] = "conflict"

    # which fields differ, for conflict keys only
    dup = df[df.n_versions > 1].copy()
    conf = dup[dup.n_distinct_content > 1]
    cmp_cols = RAW_COLS + ["attachment_raw"]
    nun = conf.groupby("case_key")[cmp_cols].nunique(dropna=False)
    conflict_fields = nun.apply(lambda r: ";".join(c for c in cmp_cols if r[c] > 1), axis=1)
    stats["conflict_fields"] = conflict_fields.reindex(stats.index).fillna("")

    # amount differs only in number format (250000 vs 250000.0)? -> not a real content difference
    amt = pd.to_numeric(conf.raw_subject_amount.replace("", None), errors="coerce")
    # equal only if every version's amount is numeric (or blank) and the numbers agree
    bad = conf.raw_subject_amount.fillna("").ne("") & amt.isna()
    tmp = conf.assign(_a=amt, _bad=bad).groupby("case_key")
    same_amt = (tmp["_a"].nunique(dropna=False) <= 1) & ~tmp["_bad"].any()
    stats["amount_format_only"] = (stats.conflict_fields.str.contains("raw_subject_amount")
                                   & same_amt.reindex(stats.index).fillna(False).astype(bool))
    # conflict_kind: jid_only = several judgments of one case; format_only = number format only;
    # substantive = any other field differs (needs team decision)
    def kind(row):
        if row.dup_status != "conflict":
            return ""
        f = set(row.conflict_fields.split(";"))
        if row.amount_format_only:
            f.discard("raw_subject_amount")
        if not f:
            return "format_only"
        if f == {"raw_jid"}:
            return "jid_only"
        return "substantive"
    stats["conflict_kind"] = stats.apply(kind, axis=1)

    rep = g.tail(1).set_index("case_key")  # latest upload, then larger line_no
    rep = rep.drop(columns=["n_versions", "n_distinct_content", "version_rank"])
    cases = rep.join(stats)
    cases["dup_conflict"] = cases.dup_status == "conflict"
    cases = cases.reset_index().rename(columns={"record_id": "rep_record_id"})
    cases.to_parquet(INTERIM / "a3_cases.parquet", index=False)
    dup.to_parquet(INTERIM / "a3_duplicates.parquet", index=False)

    # review files
    rows = []
    for key, grp in conf.groupby("case_key", sort=False):
        fields = stats.at[key, "conflict_fields"].split(";")
        rows.append({
            "case_key": key, "n_versions": len(grp), "n_distinct_content": grp.content_sig.nunique(),
            "same_file_dup": bool(stats.at[key, "same_file_dup"]),
            "conflict_fields": ";".join(fields),
            "conflict_kind": stats.at[key, "conflict_kind"],
            "uploads": ";".join(grp.upload_ym),
            "record_ids": ";".join(grp.record_id),
            **{f"values_{c}": " || ".join(grp[c].fillna("").astype(str)) for c in fields
               if c != "attachment_raw"},
        })
    review = pd.DataFrame(rows)
    save_csv(review, "review/A3_duplicate_conflicts.csv")
    pat = (stats[stats.dup_status == "conflict"].groupby("conflict_fields")
           .agg(n_keys=("n_versions", "size"), n_same_file=("same_file_dup", "sum"))
           .sort_values("n_keys", ascending=False).reset_index())
    pat["example_key"] = [stats[stats.conflict_fields == f].index[0] for f in pat.conflict_fields]
    save_csv(pat, "review/A3_duplicate_conflict_patterns.csv")

    # reconciliation
    assert stats.n_versions.sum() == len(df)
    assert len(cases) == df.case_key.nunique()
    vc = stats.dup_status.value_counts()
    print(f"records={len(df)} case_keys={len(cases)} unique={vc.get('unique', 0)} "
          f"exact_dup={vc.get('exact_dup', 0)} conflict={vc.get('conflict', 0)} "
          f"same_file_dup_keys={int(stats.same_file_dup.sum())} "
          f"jid_mismatch={int(df.jid_mismatch.sum())} jid_court_vs_file={int(df.jid_court_differs_from_file.sum())}")
    print(stats.conflict_kind.value_counts().to_string())
    print(pat.head(15).to_string())


if __name__ == "__main__":
    main()
