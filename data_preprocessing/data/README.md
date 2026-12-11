# data/：原始資料、中間檔與參考資料

**一般組員不需要打開這個資料夾**，分析用的成果在 `deliverables/`。只有要回頭查某一筆原始紀錄、核對參考資料，或修改程式的人才需要。
這裡的檔案都由 `tools/` 的程式產生或下載；`interim/` 每次執行 `tools/run_all.sh` 都會重新產生。

## 樹狀圖

```
data/
|-- README.md                          這份說明
|
|-- raw/                               【原始資料】從司法院下載，原封不動，不要修改
|   |-- cases/                           73 個案件資料壓縮檔，檔名＝<檔案 ID>_<民國年>[<月>].7z
|   |   |-- 15005_106.7z                   例：民國 106 年整年（106–109 年是一年一包）
|   |   |-- ...
|   |   `-- 73038_11509.7z                 例：民國 115 年 9 月（110 年起是一月一包）
|   |-- docs/                            71 個「司法統計系統資料欄位說明」壓縮檔，檔名＝<檔案 ID>_欄位說明_<期別>.7z
|   |-- raw_manifest.csv                 每個下載檔一列（144 列）：期別、檔案 ID、大小、SHA-256、下載網址、時間
|   `-- download_failures.csv            下載失敗的 2 個欄位說明檔（114 年 2、3 月；伺服器回 HTTP 500）
|
|-- interim/                           【中間檔】處理過程產生的檔，每次重建都會覆蓋
|   |-- civil_txt/                       從壓縮檔解出來的地方法院、簡易庭民事訴訟文字檔（6,766 個，約 225 MB）
|   |   |-- 106/ 107/ 108/ 109/            年度包：期別/<壓縮檔內原本的資料夾>/<法院資料夾>/<上傳年月>.<法院代碼>.民事訴訟.txt
|   |   `-- 11001/ ... 11509/              月包，結構相同（共 73 個期別資料夾）
|   |-- a1_archive_members.csv           壓縮檔裡的每一個檔案（deliverables/inventory/ 有副本）
|   |-- a1_summary_by_period.csv         每一期的檔案數（deliverables/inventory/ 有副本）
|   |-- a2_records.parquet               解析結果：一筆紀錄一列（1,337,083 列）
|   |-- a2_attachments.parquet           國賠附加資料：每一組（人數、金額、回復原狀人數）一列
|   |-- a2_file_log.csv                  每個文字檔一列：編碼、行數、異常數
|   |-- a2_anomalies.csv                 每一行不符合結構規則的內容（例如連續兩筆紀錄、接續行）
|   |-- a3_cases.parquet                 去重後：一件案件一列（1,316,341 列），是主表的基礎
|   |-- a3_duplicates.parquet            出現多次的案件的所有版本
|   |-- b1_word_table.parquet            每個「法院代碼 × 字別」的一審判斷（deliverables/review/B1_case_word_mapping.csv 是它的副本）
|   `-- validation/                      另一個新的對話寫的 A5 核對紀錄原檔（deliverables/validation/ 有副本）
|       |-- a5_sample_check.csv
|       `-- a5_summary.md
|
`-- reference/                         【參考資料】官方文件，以及從網路取得、整理過的對照表
    |-- 統計系統資料欄位表-上傳版_無姓名版11308更.docx   司法院官方欄位說明（從資料開放平台的「欄位說明」壓縮檔解出）
    |-- field_guide_11308_text.txt       上面那份的純文字版（方便搜尋）
    |-- appendix1_district_civil_outcomes.csv   欄位說明裡的附表 1「地方法院民事訴訟事件終結情形表」（77 列）
    |-- case_word_tables/                官方的案號字別表（B1 判斷一審用）
    |   |-- 司法院_地方法院民事事件開放查詢字別表_2023-09-22.pdf    司法院官方，257 個字別（主要依據）
    |   |-- 案號字別及案件種類對照表_101年版_植根法律網轉載.pdf     101 年完整對照表（補充「除」和抗告類字別）
    |   `-- official_civil_case_words.csv     上面兩份整理成的表（395 個字別）：字別、案件種類、說明、來源
    `-- nthu_platform/                   清大裁判書實證研究平台的案由分類（B5 用）
        |-- 2026-12-01/                    取得日期；裡面是平台回應的原檔（28 個 .json）
        |   |-- options_d-civ-lit.json       「地院民事訴訟」的篩選選項，包括 27 個案由類別和每年件數
        |   `-- data_<類別>.json             每一類在各法院最常見的原始案由（27 個檔）
        `-- nthu_cause_category_samples.csv    整理後的 520 組「原始案由 → 清大類別」對照
```

## 資料來源

| 資料 | 網址 |
|---|---|
| `raw/` 的所有壓縮檔 | 司法院資料開放平台 <https://opendata.judicial.gov.tw/>；單一檔案的下載網址格式是 `https://opendata.judicial.gov.tw/api/FilesetLists/<檔案 ID>/file`，每個檔的實際網址記在 `raw/raw_manifest.csv` 的 `source_url` 欄 |
| `reference/` 的欄位說明 docx | 同上，從任一期的「司法統計系統資料欄位說明」壓縮檔解出，例如 <https://opendata.judicial.gov.tw/api/FilesetLists/73039/file> |
| 司法院開放查詢字別表 | <https://cpor.judicial.gov.tw/cqry/download/DV.pdf> |
| 101 年案號字別對照表 | <http://www.rootlaw.com.tw/Attach/L-Doc/A060020001015900-1011011-5000-001.pdf> |
| 清大平台 | <https://hssai-verdictstudy.phys.nthu.edu.tw/>；使用的 API：<https://hssai-verdictstudy.phys.nthu.edu.tw/api/stats34/api/d-civ-lit/options>、`https://hssai-verdictstudy.phys.nthu.edu.tw/api/stats34/api/d-civ-lit/data?suit_type=<類別>&page=1&page_size=1` |
