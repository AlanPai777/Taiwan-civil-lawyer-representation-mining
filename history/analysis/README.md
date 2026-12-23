# final_results（草稿版）

## 先看
1. `研究報告_草稿.pdf`
2. `思路架構_修訂版.pdf`
3. `結果說明.pdf`（白話版）

## 資料夾
- `figures/`：圖 1–6
- `tables/`：S0 母體、S1 代理與結果、S2 代理分布（CSV，Excel 可開）
- `data/`：`cases_M.parquet`（分析表）、`excluded.csv`、`sample_preview.csv`
- `code/`：依序執行 `build_data.py` → `analysis.py` → `figures.py` → `report.py`

需要的套件：pandas pyarrow scipy mlxtend matplotlib python-docx。
輸入是 `../data_preprocessing/deliverables/cases_master.parquet`（只讀）。圖表字型使用 macOS 的 Arial Unicode。
報告內文是依本版數字手寫的；定義或資料改變後，內文要人工更新。

## 注意
勝敗分類、案由、金額級距、難度門檻都是候選設定；數字尚未經獨立驗證；文獻回顧未寫。
`data/` 含逐案資料，分享整包前先確認小組是否需要。
