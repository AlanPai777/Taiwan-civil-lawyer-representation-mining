#!/usr/bin/env bash
# Rebuild every A/B deliverable from the raw 7z archives, step by step. Run from the project root:
#   bash tools/run_all.sh             (data/raw already downloaded)
#   bash tools/run_all.sh --download  (download / resume the raw archives first)
set -euo pipefail
cd "$(dirname "$0")/.."            # project root
export PYTHONDONTWRITEBYTECODE=1    # 不要產生 __pycache__ 資料夾
PY="uv run --with pandas --with pyarrow --with py7zr python"

if [[ "${1:-}" == "--download" ]]; then
  uv run python "tools/A1_檔案盤點/A1_download_raw_archives.py"     # A1 download + raw_manifest.csv (standard library only)
fi
$PY "tools/A1_檔案盤點/A1_list_files_in_archives.py"                # A1 list every file in the archives
$PY "tools/A2_資料解析/A2_extract_civil_litigation_txt.py"          # A2 unpack district/simple-court civil files
$PY "tools/A2_資料解析/A2_parse_records.py"                         # A2 parse into one row per record
$PY "tools/A3_案件識別與去重/A3_identify_cases_and_remove_duplicates.py"  # A3 one row per case
$PY "tools/A4_資料品質檢查/A4_check_data_quality.py"                # A4 quality report
$PY "tools/A5_抽樣驗證/A5_draw_verification_sample.py"              # A5 sample for the independent check
$PY "tools/B_合併輸出/B_build_cases_master.py"                      # B1–B6 columns -> cases_master.parquet
$PY "tools/B_合併輸出/B_write_summaries.py"                         # B1–B6 summaries and draft mappings
$PY "tools/B_合併輸出/B_write_column_dictionary.py"                 # column dictionary
uv run --with pytest pytest -q -p no:cacheprovider tools/tests/                         # B1 word-rule tests
