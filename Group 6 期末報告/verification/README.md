# 第一階段獨立驗證

以 group6-final-report 的 a00b7ceaf9f68129123d3a4ffa87cb90ad6fa1e8 為已發布基準。輸入是新版 data/cases_M.parquet；上游 data_preprocessing/deliverables/cases_master.parquet 只檢查可讀性、筆數與型態。程式以腳本所在目錄解析路徑，只寫入 verification/results/。

## 執行

使用具備 pandas 和 PyArrow 的 Python 3.12。從本目錄執行以下命令。

    python -B validate_analysis.py --self-test-only
    python -B validate_analysis.py

全量執行也會先做人工測試。涵蓋四象限計數與缺失、結果標籤、年度規則判定、分層門檻、件數加權、零差與組別缺少。未呼叫原有 E5 或 4A。重跑只覆寫本驗證目錄中的同名成果。

## 方法與基準

- 由新版分析表的終結年、兩造律師旗標及既有正規化終結序列重建期間、象限與實體結果。母體件數用 data/reconciliation.csv，代理用 mappings/quadrant_counts.csv，勝敗用 mappings/outcome_mapping.csv 核對。缺失與空字串分開列在 dataset_schema.csv。
- 對六個案件特徵、年度和象限建立聯合計數，再累計已發布的 185 個條件及規則的父條件。採 E4 固定的目標象限、父條件與主期方向，按正式年度有效性規則、加 0.5 的觀察／預期比，重算 229 條穩定性。以規則 ID、條件 ID、條件文字、目標象限及父條件比對完整穩健集合。原表沒有逐規則逐年明細，獨立明細另列在 rule_yearly_validation.csv。逐年條件的四格件數另與已發布逐年計數比對。
- 4A 先建立 Mj 的分層勝敗交叉表，再計算同一對比內兩組全勝率。合格層兩組各至少 30 件，使用有律師組件數作共同權重。以有理數區分正、負與零差，並保留兩組涵蓋率與逐層診斷。
- 件數精確比較。比例與效果量使用完整精度計算，與實驗五位、4A 四位等已發布精度比對。沒有原始基準的診斷另列；差異表同時保留通過與不一致的比較列。

## 範圍

這是分析表層級與既定規則的驗證。沒有驗證母體從全部上游案件的納入與排除，也沒有重建 E2–E4 的候選搜尋及選擇流程。4A 驗證限主設定的全勝四組兩期，未執行辛普森條件搜尋或 IPW。輸入版本及 SHA-256 見 dataset_inventory.csv。