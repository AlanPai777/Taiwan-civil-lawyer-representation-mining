"""B 合併輸出：產生 B1–B6 的統計摘要和草案對照表，並把獨立驗證者的 A5 核對紀錄複製到交付資料夾。

範圍：可分析的案件，分成主分析期（2017–2022）和延伸期（2023–2025），檔案另有說明的除外。
這裡的對照表都還沒定案，狀態欄會寫「待確認」或「草案」。

輸出：deliverables/mappings/、summaries/、review/、validation/ 底下的各個檔（excel/ 有 Excel 版）
執行方式（在 final_project/ 底下）：uv run --with pandas --with pyarrow python tools/B_合併輸出/B_write_summaries.py
"""

import shutil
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
from common import DELIV, INTERIM, MASTER  # noqa: E402

# A5 check records are written by the independent checker, not by code; they are kept in
# data/interim/validation and copied here under a clearer name.
A5_FILES = {"a5_sample_check.csv": "A5_sample_check_result.csv", "a5_summary.md": "A5_check_summary.md"}


def main():
    cm = pd.read_parquet(MASTER)
    ready = cm[cm.analysis_ready].copy()
    for step in (B1, B2, B3, B4, B5, B6):
        step.write_summary(cm, ready)
    for src_name, dst_name in A5_FILES.items():
        src = INTERIM / "validation" / src_name
        if src.exists():
            (DELIV / "validation").mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, DELIV / "validation" / dst_name)
            if dst_name.endswith(".csv"):  # Excel copy (UTF-8-SIG) like every other CSV
                (DELIV / "excel" / "validation").mkdir(parents=True, exist_ok=True)
                pd.read_csv(src, dtype=str, keep_default_na=False).to_csv(
                    DELIV / "excel" / "validation" / dst_name, index=False, encoding="utf-8-sig")
    print("summaries written to", DELIV)


if __name__ == "__main__":
    main()
