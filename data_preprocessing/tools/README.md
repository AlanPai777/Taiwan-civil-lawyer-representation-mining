# tools/：產生成果的程式

每個工作步驟一個資料夾，資料夾名稱就是工作說明裡的步驟編號（A1–A5、B1–B6）。檔名開頭也是步驟編號，後面的英文寫出這支程式做什麼。
每一支程式開頭都有中文說明：讀什麼、寫什麼、怎麼執行。

**一般組員不需要執行這些程式**，成果已經在 `deliverables/`。要從頭重建時，在 `final_project/` 執行：

```bash
bash tools/run_all.sh              # 已經下載過原始資料（約 8–9 分鐘）
bash tools/run_all.sh --download   # 第一次：先下載原始資料
```

需要安裝 `uv`（<https://docs.astral.sh/uv/getting-started/installation/>），套件會自動安裝，詳見 `final_project/README.md` 第 9 節。

## 樹狀圖

```
tools/
|-- README.md                          這份說明
|-- run_all.sh                         一個指令依序執行下面所有步驟（★ 代表沒有放進這個指令的程式）
|
|-- shared/                            各步驟共用的設定
|   `-- common.py                        路徑、43 個官方欄位清單、讀檔解碼、同時寫出 UTF-8 和 Excel 版 CSV
|
|-- A1_檔案盤點/
|   |-- A1_download_raw_archives.py      從司法院資料開放平台下載原始壓縮檔，寫下載紀錄（加 --download 才執行）
|   `-- A1_list_files_in_archives.py     列出壓縮檔裡的每一個檔案 → deliverables/inventory/
|
|-- A2_資料解析/
|   |-- A2_extract_civil_litigation_txt.py   只解壓縮地方法院和簡易庭的民事訴訟檔 → data/interim/civil_txt/
|   `-- A2_parse_records.py                  把文字檔解析成一筆一列 → data/interim/a2_*.parquet
|
|-- A3_案件識別與去重/
|   `-- A3_identify_cases_and_remove_duplicates.py   合併重複，變成一件案件一列 → data/interim/a3_*.parquet、deliverables/review/A3_*
|
|-- A4_資料品質檢查/
|   `-- A4_check_data_quality.py         品質檢查 → deliverables/mappings/quality_report.csv、deliverables/review/A4_*
|
|-- A5_抽樣驗證/
|   `-- A5_draw_verification_sample.py   抽出給另一個新的對話核對的 168 筆 → deliverables/validation/A5_sample_to_check.csv
|
|-- B1_一審篩選/
|   |-- B1_case_word_rules.py            字別拆解規則和一審判斷規則（被其他程式呼叫）
|   |-- B1_classify_first_instance.py    把規則套到每一件案件（被 B_build_cases_master.py 呼叫）
|   `-- B1_build_official_case_word_table.py   ★ 把官方字別表 PDF 整理成 CSV（只需要執行一次，需要 pdftotext）
|
|-- B2_律師代理/
|   `-- B2_lawyer_representation.py      原告、被告律師欄 → 四種律師組合
|
|-- B3_終結情形/
|   |-- B3_outcome_label_rules.py        依官方附表 1 統一終結情形的寫法、判斷標籤屬於哪一段
|   `-- B3_outcome_labels.py             四個終結情形欄 → 標籤集合、順序、移送管轄等註記
|
|-- B4_訴訟標的金額/
|   `-- B4_amount.py                     金額轉成數字、兩套候選級距
|
|-- B5_案由/
|   |-- B5_cause_groups.py               案由統一寫法、分到清大 27 類
|   `-- B5_fetch_nthu_cause_categories.py    ★ 從清大平台取得案由分類對照（只需要執行一次）
|
|-- B6_不適用欄位/
|   `-- B6_special_fields.py             國賠、選舉等特殊欄位的使用情況
|
|-- B_合併輸出/                        把 B1–B6 合在一起
|   |-- B_build_cases_master.py          執行 B1–B6、決定期間和排除原因 → deliverables/cases_master.parquet 等
|   |-- B_write_summaries.py             產生 B1–B6 的摘要和草案對照表 → deliverables/summaries/ 等
|   `-- B_write_column_dictionary.py     產生主表的欄位字典 → deliverables/cases_master_columns.csv
|
`-- tests/
    `-- test_B1_case_word_rules.py       B1 字別規則的 10 個自動測試（例如 訴更一 是一審、簡上更一 是二審）
```

## 執行順序（`run_all.sh`）

| 順序 | 程式 | 讀 | 寫 |
|---|---|---|---|
| 1 | `A1_download_raw_archives.py`（加 `--download` 才執行） | 司法院資料開放平台 | `data/raw/` |
| 2 | `A1_list_files_in_archives.py` | `data/raw/` | `data/interim/a1_*`、`deliverables/inventory/` |
| 3 | `A2_extract_civil_litigation_txt.py` | `data/raw/cases/` | `data/interim/civil_txt/` |
| 4 | `A2_parse_records.py` | `data/interim/civil_txt/` | `data/interim/a2_*` |
| 5 | `A3_identify_cases_and_remove_duplicates.py` | `data/interim/a2_records.parquet` | `data/interim/a3_*`、`deliverables/review/A3_*` |
| 6 | `A4_check_data_quality.py` | `data/interim/a2_*`、`a3_cases.parquet` | `deliverables/mappings/quality_report.csv`、`deliverables/review/A4_*` |
| 7 | `A5_draw_verification_sample.py` | `data/interim/a2_*`、`a3_*` | `deliverables/validation/A5_sample_to_check.csv` |
| 8 | `B_build_cases_master.py`（呼叫 B1–B6） | `data/interim/a3_cases.parquet`、`data/reference/` | `deliverables/cases_master.parquet`、`mappings/excluded_cases.csv`、`summaries/reconciliation_case_counts.csv`、`data/interim/b1_word_table.parquet` |
| 9 | `B_write_summaries.py`（呼叫 B1–B6） | 主表 | `deliverables/mappings/`、`summaries/`、`review/`、`validation/` |
| 10 | `B_write_column_dictionary.py` | 主表 | `deliverables/cases_master_columns.csv` |
| 11 | `tests/` | | |

## 標 ★ 的程式（不在 `run_all.sh` 裡）

這兩支程式從網路或 PDF 產生參考資料，結果已經存在 `data/reference/`。重建時直接讀存好的檔案，所以就算網站改版，重建出來的結果也不會變。要更新參考資料時才需要執行，執行完再跑一次 `run_all.sh`。

| 程式 | 產生 | 來源 |
|---|---|---|
| `B1_一審篩選/B1_build_official_case_word_table.py` | `data/reference/case_word_tables/official_civil_case_words.csv` | <https://cpor.judicial.gov.tw/cqry/download/DV.pdf>、<http://www.rootlaw.com.tw/Attach/L-Doc/A060020001015900-1011011-5000-001.pdf> |
| `B5_案由/B5_fetch_nthu_cause_categories.py` | `data/reference/nthu_platform/` | <https://hssai-verdictstudy.phys.nthu.edu.tw/> |
