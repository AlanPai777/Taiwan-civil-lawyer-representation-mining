# Phase 5 司法結果敏感度與效果量補充分析

基準為 group6-final-report 的 a00b7ceaf9f68129123d3a4ffa87cb90ad6fa1e8。輸入為新版 M 分析表，及上游主表的案件鍵與四個原始終結欄。Phase 1 與 Phase 2 結果只用來對帳。Phase 4 驗證了此版本的母體與欄位。

在已安裝 pandas、NumPy、PyArrow、matplotlib 的 Python 執行：

    python -B evaluate_outcome_sensitivity.py --self-test-only
    python -B evaluate_outcome_sensitivity.py

只寫入 results/。全量執行先跑人工測試，再對帳 Phase 1／2。輸出原始率與 RD、RR、OR、標準化 RR、MH-OR；RD 單位為百分點。全體原始 RR／OR 使用各對比的兩組完整樣本。合格層要求兩組各至少 30 件，分層為案由、金額、程序。標準化 RR 的兩個率共用有律師組權重，MH-OR 合併 a*d/n 與 b*c/n，不用連續性校正。零分母、無限及未定義另設狀態。至少部分勝訴將勝敗互見計入該方。加進替代樣本的駁回只設原告結果旗標為零。原 Mj 不改動。

正式互斥終結方式依 v1 優先序。含駁回標籤的案件可因撤回、和解／調解或實體結果列入其他互斥類別。audit 表保存標籤組合與彼此重疊。組員提供的百分比只以一位小數核對；沒有原始查詢可確定差異來源。較寬鬆的 C 只提供件數診斷。共同層診斷在兩樣本交集內固定用 Mj 有律師組權重；與主估計的差額可描述合格層及權重的聯合變動。

revised_table4.csv 可整合至報告表 4。原報告不變。結果限於觀察性敏感度；未搜尋辛普森反轉、執行 IPW 或估計因果。