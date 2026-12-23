# 法律面前人人平等嗎？以百萬件民事裁判探勘律師代理與判決結果的關聯

資料採掘期末專題（Group 6）。使用司法院公開的 2017–2025 年地方法院民事第一審案件（含簡易庭），約 107 萬件，研究**哪些案件比較常只有一方有律師**，以及**有律師的一方判決結果是否不同**。

> 本研究的所有結果都只代表**關聯，不代表因果**。

## 互動 Dashboard

**[👉 線上開啟 Dashboard](https://alanpai777.github.io/Taiwan-civil-lawyer-representation-mining/)**

也可以下載 `docs/index.html` 後用瀏覽器直接打開，不需要網路。

### 誰會請律師

122 條規則，可依代理情形和狀態篩選，也可以搜尋案件類型。

![規則列表](docs/images/dashboard-rules.png)

### 單一規則的細節

例如醫療案件中「只有被告有律師」的比例，是全部案件的 6.95 倍，2023–2025 年仍有 6.70 倍。

![醫療案件規則的細節](docs/images/dashboard-rule-detail.png)

### 有律師，結果有差嗎

比較不分類與五種分類方式下的全勝比例差距。

![判決結果比較](docs/images/dashboard-results.png)

## 期末報告與簡報

- 期末報告（Google Docs，持續更新中）：[Google Docs](https://docs.google.com/document/d/16uOWE8YJgpk93XwfrxtpFdR1TtigWRL2Zn-EghevYpw/edit?usp=sharing)
- 簡報（共同編輯中，持續更新中）：[Canva](https://canva.link/pxoiqcqar6noujf)

## 研究問題

| | 問題 | 寫法 |
|---|---|---|
| 資源分配 | 哪些案件比較常只有一方有律師？ | 案件條件 ⇒ 律師組合 |
| 結果關聯 | 對造律師狀態相同、案件類型相近時，有沒有律師，判決結果是否不同？ | (案件條件, 律師組合) ⇒ 結果 |

主要困難是**辛普森悖論**：會請律師的案件本身可能比較複雜，直接比較勝訴率，結論可能不正確。

## 研究方法

1. **切分資料**：2017–2022 年隨機分成兩半，一半找候選規則，另一半挑出可靠的規則。
2. **統計檢定**：用 Fisher 精確檢定和 Holm 多重比較校正，排除碰巧的規則。
3. **最終測試**：規則名單確定後，才使用 2023–2025 年的資料測試。
4. **分層比較**：依案由、金額和程序分層，在同一層內比較判決結果，再換不同分層方式確認。

## 主要發現

- **單方有律師的情形集中在特定類型的案件。** 分割共有物、抵押權等不動產案件常只有原告有律師。醫療、保險、消費、金融等案件常只有被告有律師。
- **規則在新年份大多仍然成立。** 122 條規則中有 120 條在 2023–2025 年件數足夠，其中 97.5% 方向相同，79.2% 仍然明顯。
- **被告有律師時，被告全勝的比例明顯較高。** 在案件類型相近的條件下，高出約 20–26 個百分點。
- **原告端是辛普森悖論的實例。** 被告沒有律師時，不分層的差距是 −26.6 個百分點，分層後只剩 −4.0，而且方向會隨勝負的定義改變。

**研究限制**：資料只包含留下裁判書的案件，撤回、和解和調解的案件幾乎都不在其中。勝負只分為勝訴、敗訴和勝敗互見，沒有法院准許的金額。

## 資料夾

```
├── code/                    分析程式（檔名數字就是執行順序）
├── data/                    分析用案件資料 cases_M.parquet 與資料切分
├── experiments/             條件列舉、規則挑選與合併
├── final_test/  post_test/  新年份的最終測試與測試後分析
├── stage4A/  stage4B/       判決結果比較、律師資源配置類型
├── robustness/              穩健性分析
├── report/                  報告、原稿與圖
├── dashboard/               dashboard 產生程式
├── docs/                    事前登記、偏差紀錄、線上 dashboard 與截圖
├── data_preprocessing/      原始資料的解析、去重、篩選與欄位建立
└── history/                 舊版分析與早期研究文件（僅供查閱）
```

## 如何重跑

分析所需的 `data/cases_M.parquet` 已經在 repo 裡。

```bash
git clone https://github.com/AlanPai777/Taiwan-civil-lawyer-representation-mining.git
cd Taiwan-civil-lawyer-representation-mining
python3 -m venv .venv && source .venv/bin/activate
pip install pandas pyarrow numpy scipy scikit-learn statsmodels mlxtend matplotlib pillow reportlab pypdfium2 python-docx py7zr pytest
```

`code/` 的檔名數字就是執行順序，例如：

```bash
python3 -B code/01_build_segments.py
```

圖表和 PDF 需要中文字型，程式會自動搜尋系統常見的字型資料夾。

**完整主表**（約 165 MB）超過 GitHub 單檔上限，放在 Releases，只有重做前處理之後的步驟時才需要：

```bash
gh release download data-v1 -p cases_master.parquet -D data_preprocessing/deliverables/
```

從原始資料重建前處理：

```bash
bash data_preprocessing/tools/run_all.sh --download
```

## 資料來源

司法院公開資料。案件層級的檔案含法院、年度與字號。

## 組員與分工

| 組員 | 分工 |
|---|---|
| 待填 | 待填 |
