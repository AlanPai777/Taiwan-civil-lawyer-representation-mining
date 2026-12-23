# Phase 2 整體辛普森反轉識別

基準提交為 group6-final-report 的 a00b7ceaf9f68129123d3a4ffa87cb90ad6fa1e8。使用新版 data/cases_M.parquet 的 Mj 逐案資料，對帳前次 verification/results/stage4A_validation.csv 與 stage4A_strata.csv。程式從分析表重新彙整，且先通過人工測試和前次全勝對帳才寫出結果。

## 執行

使用已具備 pandas、PyArrow、matplotlib 的 Python。從本資料夾執行：

    python -B evaluate_reversals.py --self-test-only
    python -B evaluate_reversals.py

所有寫入位於 simpson/results/。繪圖於 Windows 優先使用已安裝的微軟正黑體。

## 判定與輸出

兩個期間、四個代理對比、全勝及至少部分勝訴各一次。兩種結果定義共用 Mj 及案由、金額級距、程序分層。每一合格層兩組各至少 30 件。A 是比較組全體未調整差，B 是合格層未調整差，C 是合格層以有律師組件數共同加權的差，皆以百分點輸出。精確分數欄位以比例表示。兩值非零且異號才算方向反轉。嚴格反轉要求至少兩層、B 非零、所有層差非零同向且與 B 相反。含零與正負混合另設旗標，可同時存在。縮小或擴大限同方向的絕對差變動。1 個百分點的附加旗標要求嚴格反轉且 B、C 絕對值均達門檻。

- global_simpson_summary.csv：16 個對比的分母、事件數、差距、反轉及涵蓋率。
- global_simpson_strata.csv：逐層兩組勝率、精確差距、符號、共同權重與原對照權重。
- composition_diagnostics.csv：B−A、C−B、C−A 與逐層中心化權重分項。同一對比的整體變動欄重複列示，不可逐列相加；只有逐層分項可跨層加總。
- outcome_sensitivity.csv：全勝及至少部分勝訴的對照。
- period_overlap.csv：每個分層的兩期成員資格。各比較的交集件數欄按層重複列示。
- simpson_report.md 及三張 PNG：方法、結果、圖表及限制。

兩期各自判定合格層並計算權重。沒有固定共同層、跨期固定權重、局部條件搜尋或 IPW。差距分解不識別因果效應。