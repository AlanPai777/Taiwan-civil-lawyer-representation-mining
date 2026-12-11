"""A5 抽樣：分層抽出要給獨立驗證者核對的紀錄（驗證者只看原始文字檔，不看解析程式）。

分層：每一個上傳年份（Big5 的 106–112 年、UTF-8 的 113–115 年）、國賠附加資料、被斷行的附加資料、
內容不同的重複、完全相同的重複、同一個檔裡的重複、有半個字的案由、114 年 7 月三重簡易庭那個
有連續兩筆紀錄的檔。亂數種子固定，所以每次抽出來的樣本都一樣。

輸出：deliverables/validation/A5_sample_to_check.csv（紀錄 ID、原始檔路徑、行號、解析出來的各欄位值）

執行方式（在 final_project/ 底下）：uv run --with pandas --with pyarrow python tools/A5_抽樣驗證/A5_draw_verification_sample.py
"""

import pandas as pd

import sys
from pathlib import Path

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir()]  # tools/*/

from common import CIVIL_TXT, INTERIM, RAW_COLS, save_csv

SEED = 20261130


def main():
    rec = pd.read_parquet(INTERIM / "a2_records.parquet")
    dup = pd.read_parquet(INTERIM / "a3_duplicates.parquet", columns=["record_id", "case_key", "n_distinct_content"])
    cases = pd.read_parquet(INTERIM / "a3_cases.parquet", columns=["rep_record_id", "case_key", "same_file_dup"])
    conflict_ids = set(dup[dup.n_distinct_content > 1].record_id)
    exact_ids = set(dup[dup.n_distinct_content == 1].record_id)
    same_file_keys = set(cases[cases.same_file_dup].case_key)
    same_file_ids = set(dup[dup.case_key.isin(same_file_keys)].record_id)

    rec["upload_year"] = rec.upload_ym.str[:3]
    picks = []

    def take(name, frame, n):
        n = min(n, len(frame))
        s = frame.sample(n=n, random_state=SEED) if n else frame
        picks.append(s.assign(stratum=name))

    for yr, grp in rec.groupby("upload_year"):
        take(f"upload_year_{yr}", grp, 10)
    take("state_comp_attachment", rec[rec.n_attachment_rows > 0], 15)
    take("attachment_continuation", rec[rec.attachment_continuation], 5)
    take("dup_conflict", rec[rec.record_id.isin(conflict_ids)], 25)
    take("dup_exact", rec[rec.record_id.isin(exact_ids)], 10)
    take("same_file_dup", rec[rec.record_id.isin(same_file_ids)], 10)
    take("replacement_char", rec[rec.line_has_replacement], 5)
    in_file = rec.member_path.str.contains("11407.SJEV", regex=False)
    take("back_to_back_versions_11407_SJEV", rec[in_file & rec.record_id.isin(same_file_ids)], 5)

    s = pd.concat(picks).drop_duplicates("record_id")
    s["raw_file"] = [str(CIVIL_TXT / p) for p in s.member_path]
    cols = ["stratum", "record_id", "raw_file", "line_no", "encoding", "n_attachment_rows",
            "attachment_raw"] + RAW_COLS
    save_csv(s[cols], "validation/A5_sample_to_check.csv")
    print(f"{len(s)} sampled records -> deliverables/validation/A5_sample_to_check.csv")
    print(s.stratum.value_counts().to_string())


if __name__ == "__main__":
    main()
