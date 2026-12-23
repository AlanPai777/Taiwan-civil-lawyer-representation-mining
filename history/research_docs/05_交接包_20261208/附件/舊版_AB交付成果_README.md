# deliverables/：A／B 組交付的成果

這個資料夾**只放結果**，沒有程式，也沒有中間檔。產生這些檔案的程式在 `tools/`，原始資料在 `data/`。
處理方法和每一步的例子，請看 `final_project/README.md`。

**先看哪個？**
- 要做分析：只需要 `cases_master.parquet`（主表），欄位意思查 `cases_master_columns.csv`。
- 要幫忙做決定（終結情形怎麼合併、金額級距、案由分類、特殊案件要不要納入）：看 `mappings/`、`summaries/`、`review/`。
- 用 Excel 開 CSV 看到亂碼：改開 `excel/` 裡同名的檔。

## 樹狀圖

```
deliverables/
|-- README.md                          這份說明
|-- cases_master.parquet               【主表】一件案件一列，共 1,316,341 列、120 欄。正式分析用這個
|-- cases_master_columns.csv           主表 120 欄的欄位字典：每一欄的意思、型別、來源、缺值代表什麼
|
|-- inventory/                         【原始檔清單】下載了哪些原始檔、裡面有什麼（工作說明 A1 要求）
|   |-- A1_raw_archive_list.csv          從司法院下載的每一個壓縮檔一列（144 列）
|   |-- A1_files_per_period.csv          每一期的壓縮檔裡有幾個檔案、幾個法院（73 列）
|   `-- A1_files_inside_archives.csv     壓縮檔裡的每一個檔案一列（38,629 列）
|
|-- mappings/                          【對照與檢查檔】工作說明要求交付的 5 個檔
|   |-- excluded_cases.csv               沒有進入分析的每一件案件，以及原因（238,180 列）
|   |-- outcome_mapping.csv              每一種終結情形標籤的次數、屬於附表 1 哪一段（待確認）
|   |-- amount_bins.csv                  金額級距的兩套候選草案，以及各級的件數
|   |-- case_type_mapping.csv            每一種案由被分到哪一類（草案，14,050 列）
|   `-- quality_report.csv               資料品質檢查結果，逐年、逐月（1,012 列）
|
|-- summaries/                         【統計摘要】給小組做決定用；檔名開頭是產生它的步驟
|   |-- reconciliation_case_counts.csv   從原始資料到可分析案件，每一步剩下多少件
|   |-- B1_first_instance_class_summary.csv   每一種基本字別在各期間的件數、被判成哪一類
|   |-- B2_lawyer_combo_summary.csv           四種律師組合的件數
|   |-- B3_outcome_combinations.csv           每一種終結情形組合（依欄位順序）的件數
|   |-- B3_outcome_summary.csv                各期間：多個終結情形、移送管轄、改分審理庭的件數
|   |-- B4_amount_summary.csv                 各期間金額的缺值數、分位數
|   |-- B4_amount_by_cause_group.csv          各案由類別的金額分布
|   |-- B5_cause_group_distribution.csv       案由 27 類在各期間的件數，以及分類來源
|   |-- B5_cause_group_rules.csv              案由補充分類的關鍵字規則（有先後順序）
|   |-- B5_own_draft_vs_nthu_category.csv     我們先前的 18 類 vs 清大 27 類的對照
|   `-- B6_special_fields_report.csv          國賠、選舉等特殊欄位在幾件案件有值
|
|-- review/                            【要小組看過的清單】
|   |-- A3_duplicate_conflicts.csv       同一件案件出現多次、內容不完全一樣的 1,373 件
|   |-- A3_duplicate_conflict_patterns.csv    上面 1,373 件依「哪些欄位不同」分組
|   |-- A4_records_per_court_per_month.csv    每個法院、每個上傳月份有幾筆紀錄（找缺檔用）
|   |-- B1_case_word_mapping.csv         每一種案號字別被判成一審還是非一審、依據是什麼（3,078 列）
|   `-- B5_cause_unclassified.csv        被分到案由「其他」的案由（8,470 種）
|
|-- validation/                        【A5 抽樣驗證紀錄】由另一個新的對話核對，工作說明 A5 要求
|   |-- A5_sample_to_check.csv           抽出來給另一個新的對話核對的 168 筆紀錄
|   |-- A5_sample_check_result.csv       另一個新的對話逐筆核對的結果
|   `-- A5_check_summary.md              驗證總結（全部 0 錯誤、全量重新計數一致）
|
`-- excel/                             上面每一個 CSV 的副本，編碼改成 UTF-8-SIG
    |                                  （副檔名還是 .csv，但用 Excel 直接開不會亂碼；內容完全一樣）
    |-- cases_master_columns.csv
    |-- inventory/   mappings/   summaries/   review/   validation/   （和上面同名、同結構）
```

`.parquet` 和 `.md` 檔沒有 Excel 版。`cases_master.parquet` 太大，Excel 打不開，請用 Python（`pandas.read_parquet`）讀。

---

## 主表：`cases_master.parquet`

| 項目 | 說明 |
|---|---|
| 一列代表 | 一件案件（去重後），用「法院\|案號年\|字別\|號」辨識，欄位 `case_key`，例如 `南投地方法院\|109\|訴\|347` |
| 列數 | 1,316,341（全部案件，包含非一審和不在研究期間的）。真正要分析的是 `analysis_ready` 為 True 的列 |
| 欄數 | 120，分成三種：官方原始欄位（`raw_` 開頭，原封不動）、清理後的欄位、篩選註記 |
| 欄位意思 | 每一欄都寫在 `cases_master_columns.csv` |

**最常用的寫法**：

```python
import pandas as pd
cm = pd.read_parquet("deliverables/cases_master.parquet")
main = cm[cm.analysis_ready & (cm.period == "main")]        # 主分析期 2017–2022：717,139 件
ext  = cm[cm.analysis_ready & (cm.period == "extension")]   # 延伸期 2023–2025：361,022 件
```

## `cases_master_columns.csv`：欄位字典

一列代表主表的一個欄位。欄位：`column`（欄名）、`dtype`（型別）、`group`（屬於哪一類，例如「原始欄位」「B2 律師」）、`source`（來源：官方欄號或產生它的步驟）、`description`（意思）、`missing`（缺值代表什麼）。

例子：`plaintiff_lawyer` → 原告是否有律師（官方欄 14），1 或 0；`<NA>` 代表空白或不是 0/1，**不能當成 0**。

---

## `inventory/`：原始檔清單

| 檔案 | 一列代表 | 重要欄位 | 什麼時候用 |
|---|---|---|---|
| `A1_raw_archive_list.csv` | 從司法院下載的一個壓縮檔（73 個案件資料＋71 個欄位說明＝144 列） | `roc_year`、`month`（期別）、`kind`（`case_data` 案件資料／`field_doc` 欄位說明）、`size_bytes`、`sha256`（檔案指紋，可確認檔案沒被改過）、`source_url`（下載網址） | 想知道資料從哪裡下載、確認檔案完整 |
| `A1_files_per_period.csv` | 一個期別（106–109 年是一年一包，110 年起一月一包） | `files`（檔案數）、`court_codes`（法院數）、`civil_litigation_files`（民事訴訟檔數） | 想確認有沒有缺月 |
| `A1_files_inside_archives.csv` | 壓縮檔裡的一個文字檔 | `court_code`（法院代碼，例如 `TPDV` 臺北地院）、`file_kind`（案件類型，例如 民事訴訟）、`size_bytes` | 想找某個法院、某個月的原始檔 |

## `mappings/`：工作說明要求的 5 個對照與檢查檔

| 檔案 | 一列代表 | 重要欄位 | 狀態 |
|---|---|---|---|
| `excluded_cases.csv` | 一件**沒有**進入分析的案件 | `case_key`、`rep_record_id`（原始檔與行號，可以回頭查）、`exclusion_reasons`（原因代碼，可能有好幾個，用 `;` 隔開） | 定案 |
| `outcome_mapping.csv` | 資料中出現的一種終結情形標籤，例如「勝訴」 | `raw_label`（原始寫法）、`norm_label`（統一寫法）、`main`／`extension`（兩個期間的次數）、`appendix1_sections`（屬於官方附表 1 的哪一段）、`first_instance_only`（是不是只有一審才會出現） | **待確認**：多個標籤怎麼合併，等小組決定 |
| `amount_bins.csv` | 一個候選金額級距 | `scheme`（`法律門檻版` 或 `清大平台版`）、`candidate_bin`（範圍）、`main`／`extension`（件數）、`note`（為什麼切在這裡） | **草案**：小組二選一 |
| `case_type_mapping.csv` | 一種案由（統一寫法後），例如「清償借款」 | `n`（件數）、`candidate_group`（分到清大 27 類的哪一類）、`group_source`（`清大對照` 或 `關鍵字補充`）、`matched_fallback_rule`（關鍵字補充時符合哪條規則）、`own_draft_group`（我們先前的 18 類）、`raw_variants`（原始寫法） | **草案** |
| `quality_report.csv` | 一項檢查在一個範圍的結果 | `check`（檢查項目，例如 `amount_blank` 金額空白）、`scope_type`／`scope`（範圍：全部、某個終結年、某個法院、某個上傳月份）、`n`、`denominator`、`pct` | 定案 |

`exclusion_reasons` 的代碼：`PARSE_ERROR` 解析錯誤、`DUP_CONFLICT` 重複而且內容真的不同、`NOT_FIRST_INSTANCE` 非一審、`PENDING_FIRST_INSTANCE` 一審待確認、`SPECIAL_PROCEDURE` 特殊程序（除權判決、選舉訴訟）待小組決定、`DATE_INVALID` 終結日期無效、`OUT_OF_PERIOD` 終結年不在 2017–2025。

## `summaries/`：統計摘要

都是**可分析的案件**，分成 `main`（主分析期 2017–2022）和 `extension`（延伸期 2023–2025）兩欄，除非下面另外寫明。

| 檔案 | 一列代表 | 看什麼 |
|---|---|---|
| `reconciliation_case_counts.csv` | 處理的一個步驟 | 從原始 1,337,083 行到可分析的 717,139＋361,022 件，每一步扣掉多少；最後幾列是「仍在可分析案件內、只加註記」的件數 |
| `B1_first_instance_class_summary.csv` | 一種「一審判斷結果 × 基本字別」 | 例如「可確認一審、簡」在兩個期間各有幾件（範圍是 2017–2025 的全部案件，不只可分析的） |
| `B2_lawyer_combo_summary.csv` | 一種律師組合（雙方無／僅原告／僅被告／雙方有） | 兩個期間的件數 |
| `B3_outcome_combinations.csv` | 一種終結情形組合，依欄位順序用 `>` 連接，例如 `勝訴>撤回` | 件數，由多到少 |
| `B3_outcome_summary.csv` | 一個期間 | 多個終結情形的件數和比例、只有「移送管轄」的件數、「改分審理庭」的件數、四個終結情形欄各有幾件有值 |
| `B4_amount_summary.csv` | 一個期間 | 金額的缺值數、各種訴訟標的類別的件數、分位數（`q0.5` 是中位數） |
| `B4_amount_by_cause_group.csv` | 一個「案由類別 × 期間」 | 每一類的金額分位數，例如借貸案件的金額中位數 |
| `B5_cause_group_distribution.csv` | 一個「案由類別 × 分類來源」 | 27 類各有幾件，以及有多少是清大對照、多少是關鍵字補充 |
| `B5_cause_group_rules.csv` | 一條關鍵字規則 | `rule_set`（哪一組規則）、`order`（順序，前面的先比對）、`group`（分到哪一類）、`regex`（關鍵字） |
| `B5_own_draft_vs_nthu_category.csv` | 我們先前 18 類的一類 | 每一欄是清大的一類；數字是件數。例如我們的「租賃」有多少件被清大分到「所有權及占有」 |
| `B6_special_fields_report.csv` | 一個特殊欄位（例如 原告身分） | 在全部案件、可分析案件中各有幾件有值，以及處理決定 |

## `review/`：要小組看過的清單

| 檔案 | 一列代表 | 要小組做什麼 |
|---|---|---|
| `A3_duplicate_conflicts.csv` | 一件「出現多次而且內容不完全一樣」的案件（1,373 件） | 用 Excel 篩選 `conflict_kind` 欄：`substantive`（11 件）要決定用哪個版本；`jid_only`（只差裁判書 ID）和 `format_only`（只差金額寫法）目前暫用最新一筆，確認可不可以。`values_` 開頭的欄位列出各版本的值，用 `||` 隔開 |
| `A3_duplicate_conflict_patterns.csv` | 一種「哪些欄位不同」的組合 | 看大部分衝突是哪一種，`example_key` 是一個例子 |
| `A4_records_per_court_per_month.csv` | 一個法院代碼；每一欄是一個上傳月份（民國年月，例如 `11006`） | 看有沒有某個法院某個月突然變少，例如 2021 年 6 月（`11006`）幾乎所有法院都大跌 |
| `B1_case_word_mapping.csv` | 一個「法院代碼 × 原始字別」 | 確認一審判斷。重要欄位：`base_word`（去掉地名等前綴後的字別）、`official_case_group`（官方表的案件種類）、`first_instance_class`（可確認一審／非一審／待確認）、`first_instance_basis`（依據）、`special_procedure`（特殊程序） |
| `B5_cause_unclassified.csv` | 一種被分到「其他」的案由 | 看有沒有應該分進某一類的案由；欄位和 `mappings/case_type_mapping.csv` 一樣 |

## `validation/`：A5 抽樣驗證紀錄

| 檔案 | 內容 |
|---|---|
| `A5_sample_to_check.csv` | 抽出的 168 筆紀錄：原始檔路徑、行號，以及我們解析出來的 43 個欄位值。`stratum` 是抽樣的類別，例如 `upload_year_106`、`dup_conflict` |
| `A5_sample_check_result.csv` | 另一個新的對話（只看原始檔，不看我們的程式）逐筆核對的結果：`check_result`（`OK` 或 `MISMATCH`）、`mismatched_fields`、`note` |
| `A5_check_summary.md` | 驗證總結：168 筆 0 錯誤；全部原始檔重新計數（案件資料行數、`#` 行數、國賠附加資料行數、案件數）都和我們一致 |
