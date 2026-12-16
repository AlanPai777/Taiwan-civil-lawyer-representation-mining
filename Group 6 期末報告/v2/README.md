# Group 6 期末報告 v2

v1（上一層 `Group 6 期末報告/`）完成後，再補三件事：

1. **替分層找證據**。4A 用「案由×金額×程序」分層，v2 用資料證明這樣分的理由，並用資料驅動的分層（分群、propensity score、決策樹）做三角驗證。
2. **留一份沒看過的考卷**。v1 挑規則時用過延伸期（2023–2025），所以延伸期的結果不能算獨立驗證。v2 只用 2017–2022 找規則和定案，2023–2025 留到最後，只測試一次。
3. **檢查穩健性**。換門檻、隨機打亂資料，看主要結論會不會變。

最後產出 v2 完整報告，內容是 v1 內容、`final_handover/` 的 Phase 1–6 修正和 v2 新結果。

> 所有結果都是關聯，不代表因果。

## 和 v1 的關係

- **v1 的程式與結果一律不動。** 決策紀錄 v1 規定「若日後修改，須升版並記錄差異」，v2 就是升版。
- v2 唯讀使用 v1 的 `data/cases_M.parquet`，母體與分類定義不變：M＝1,073,085 件，Mj＝935,285 件。
- E2（搜尋方法比較）和 E6（是否抽樣）的結論不受資料切法影響，所以不重跑，直接引用 v1。

## 資料切法

| 方案 | 找規律 | 挑規律 | 最終測試 | 用途 |
|---|---|---|---|---|
| B | 2017–2022 隨機一半（固定亂數種子） | 2017–2022 另一半 | 2023–2025 | 主要結果 |
| A | 2017–2020 | 2021–2022 | 2023–2025 | 敏感度：看規律是否隨年代漂移 |

**凍結規則**：`docs/preregistration.md` 提交進 git 之前，v2 的任何程式都不讀 2023–2025 的資料。`code/common.py` 的 `load_cases()` 預設只回傳 2017–2022，只有 `60_final_test.py` 可以指定 `include_test=True`。

## 先看這個

| 檔案 | 內容 |
|---|---|
| `docs/decisions_v2.pdf` | 決策紀錄 v2：和 v1 的差異、三段切分、分層變數的資料證據、事先設定的門檻網格與判準 |
| `experiments/E1_E5_v2_report.pdf` | E1–E5 v2：找規律與挑規律分開後重跑，和 v1 比較 |
| `stage4A/stage4A_v2_report.pdf` | 4A v2：三角驗證、把所有結局一起看、logistic regression 與 MH-OR |

## 目前發現（WP1–WP3，只用 2017–2022）

以下是手寫摘要，數字取自各報告；重跑程式後要人工更新。所有結果都是關聯，不代表因果。

1. **分層有證據了**：案由和「有沒有律師」「判決結果」的關聯都最強（Cramér's V 0.30／0.48），是最主要的干擾因素。只分案由，原告端（01 vs 00）的差距就從 −26.6 縮到 −8.4 個百分點；再加程序或金額縮到約 −4。之後再加其他特徵，變動都不到 1 個百分點。金額和程序高度重疊（V＝0.91），可以互換。分層後，法院、法院類型也都平衡了，只剩醫療案件仍不平衡。（`docs/decisions_v2.pdf` V5）
2. **程式沒有改壞，門檻不用改**：同一套程式用 v1 的輸入，能完全重現 v1 的 229 條精選規則。只用 2017–2022 重驗，條件件數門檻仍是 300、最多 3 項。（`experiments/E1_E5_v2_report.pdf`）
3. **規則大約八成和 v1 相同**：方案 B 選出 229 條精選規則，其中 220 條逐年穩健，是最終測試的候選；79.5% 在 v1 中有完全相同或近似相同的規則。依時間切（方案 A）時，挑規律段反轉的規則較多（39 條；方案 B 只有 25 條），表示有些規律會隨年代改變。
4. **被告端結論最穩**：六種分層方式中，五種都得到被告有律師時被告全勝多約 24–29 個百分點（10 vs 00）；logistic regression 與 MH-OR 方向相同，小額程序的關聯最強（OR 約 10.5）。（`stage4A/stage4A_v2_report.pdf`）
5. **原告端要把所有結局一起看**：只看實體判決時，原告有律師的全勝率略低（約 −4 個百分點）。把裁定駁回等全部結局算進來，原告有律師的勝訴比例反而較高（45.9% 對 37.5%），因為同組成的對照組有 23% 在判決前被裁定駁回（有律師組只有 2%）。裁定駁回多為程序原因，WP6 判決試讀會檢查。
6. **資料驅動分群太粗**：依結局比例分群，兩半資料能一致分出的只有 3 群，控制不了案由，差距偏離其他方法；只作為對照。
7. **難案假設只得到部分支持**：原告端在較不明朗的案件差距較小（−3.6 對一面倒 −7.8）；被告端兩類相近。

## 資料夾

| 資料夾 | 內容 |
|---|---|
| `code/` | 程式。檔名數字就是執行順序，編號盡量對應 v1 |
| `data/` | 資料段（`segments.parquet`）等中間檔 |
| `docs/` | 決策紀錄 v2、事前登記文件 |
| `experiments/` | E0–E5 v2 的表格、圖、報告 |
| `final_test/` | 2023–2025 最終測試 |
| `stage4A/` | 4A v2：資料驅動分層、多類別結果、logistic regression |
| `robustness/` | 門檻敏感度、置換檢定 |
| `stage4B/` | 4B v2：配置類型分群、判決試讀 |
| `report/` | v2 完整報告（Word＋PDF） |

## 程式與進度

| 編號 | 程式 | 內容 | 狀態 |
|---|---|---|---|
| — | `common.py` | 路徑、資料讀取、字型自動搜尋、繪圖與 PDF 版面、CSV、一致性檢查 | 完成 |
| 01–03 | `01_build_segments.py`、`02_strata_evidence.py`、`03_decisions_v2_pdf.py` | 資料段、分層變數證據、決策紀錄 v2（`docs/decisions_v2.pdf`） | 完成 |
| — | `rules.py` | E0–E5 規則探勘邏輯（v1 程式改寫成函式，v1 與 v2 共用；以 v1 輸入重跑結果和 v1 完全相同） | 完成 |
| 10–11 | `10_enumerate_conditions.py`、`11_E0_E1.py` | 依資料段計數條件、E0、E1 | 完成 |
| 30–51 | `30_E3.py`、`40_E4.py`、`50_E5.py`、`51_E1_E5_report.py` | E3–E5 重跑與報告（`experiments/E1_E5_v2_report.pdf`） | 完成 |
| 55–61 | `55_freeze_rules.py`、`60_final_test.py`、`61_final_test_report.py` | 凍結、最終測試 | |
| 80–82 | `80_4A_stratification.py`、`81_4A_outcome_models.py`、`82_4A_report.py` | 4A v2：資料驅動分層與三角驗證、完整結局、logistic／MH-OR、難案假設（`stage4A/stage4A_v2_report.pdf`） | 完成 |
| 84–86 | `84_threshold_sensitivity.py`、`85_permutation_test.py`、`86_robustness_report.py` | 穩健性 | |
| 90–92 | `90_4B_typology.py`、`91_judgment_pilot.py`、`92_4B_report.py` | 4B v2 | |
| 93–95 | `93_plain_summary.py`、`94_crop_figures.py`、`95_full_report.py` | 白話總結、完整報告 | |

## 程式規範

照 v1 `code/` 的寫法：

- 中文三引號檔頭寫輸入、輸出、執行方式。
- `ROOT = Path(__file__).resolve().parent.parent` 指向 `v2/`，從任何目錄執行都可以。
- 計算程式和報告程式成對，每個實驗產一份 PDF。
- 計算程式結尾做一致性檢查，全部通過才印 `ALL PASS`。
- 程式、CSV、圖檔用英文檔名；PDF 標題與內文用中文。
- CSV 用 `utf-8-sig`，Excel 可以直接打開。

### 字型

`common.py` 會自動搜尋常見字型資料夾，不寫死路徑：

- Windows，含 WSL 的 `/mnt/c/Windows/Fonts`
- macOS
- Linux

它取第一個含中文的 TrueType 字型。中文字型常缺 `≥ ≤ − ⇒ ≈ ℓ`，這些字會自動改用 matplotlib 內附的 DejaVu Sans。

找不到中文字型時，程式會報錯並提示安裝方式。也可以用環境變數 `G6_FONT` 指定字型檔。

自我測試會產出一頁中文 PDF 和一張測試圖：

```bash
python3 "Group 6 期末報告/v2/code/common.py" [輸出資料夾]
```

## 環境

Python 3.12。v2 用到的套件：

```bash
uv pip install pandas pyarrow numpy scipy mlxtend matplotlib pillow reportlab python-docx scikit-learn statsmodels
```
