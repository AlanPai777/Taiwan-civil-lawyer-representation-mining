"""v3：複製 v2 91，程式邏輯不變，輸出寫到 v3/stage4B。編碼指引的標題改為 v3，內容不變。這支程式不讀規則名單，預期結果和 v2 完全相同，最後逐欄比對 v2 的 CSV。

以下為 v2 原說明。4B v2 ②：判決試讀的抽樣清單、編碼指引與編碼者一致性（Cohen's kappa）。

抽樣：沿用 v1 4B 的 8 種樣態（P1–P8 各 10 件，同一份清單），再加 2 種 v2 要查證的樣態（各 10 件，固定種子）：
  P9  雙方皆無律師、裁定駁回（2017–2022）：4A v2 發現對照組約兩成在判決前被駁回，查駁回原因（例如未繳裁判費）
  P10 僅原告有律師、勝敗互見（2023–2025）：最終測試 A3 未通過的原因是「贏一部分」變多，查勝敗互見的實際內容
早期試讀：每種樣態取前 2 件（共 20 件）；正式編碼：全部 100 件。
每件附上裁判書 ID（raw_jid）與司法院裁判書查詢網址。編碼只記類型，不記姓名。
判決書全文不放進 repo；抓取前先徵求使用者同意。

一致性：若 ../stage4B/judgment_coding_A.csv 與 judgment_coding_B.csv（兩位編碼者，欄位同 judgment_sample.csv）都存在，
計算各類別欄位的 Cohen's kappa（DM_06 p43）。最終測試已完成，本程式可讀 2023–2025（只用於 P10 抽樣）。

輸入：v1 ../../stage4B/4B_6_質性抽樣清單與編碼表.csv、cases_M（含 2023–2025）、../../../data_preprocessing/deliverables/cases_master.parquet（只讀 raw_jid）
輸出：../stage4B/judgment_sample.csv、judgment_coding_guide.md、（有兩份編碼時）judgment_kappa.csv
執行：python3 91_judgment_pilot.py
"""
from urllib.parse import quote
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
from common import ROOT, V1, MAIN, EXT, load_cases, Checks, write_csv, read_csv
O = ROOT / "stage4B"; O.mkdir(exist_ok=True)
SEED = 20261219
CODE_FIELDS = {"原告類型": ["自然人", "一般公司", "金融機構", "保險公司", "醫療機構", "政府機關", "管委會", "其他"],
               "被告類型": ["自然人", "一般公司", "金融機構", "保險公司", "醫療機構", "政府機關", "管委會", "其他"],
               "一造辯論": ["是", "否", "不適用"],
               "律師欄位與判決一致": ["一致", "不一致", "無法判斷"],
               "勝敗互見內容": ["部分金額", "部分請求項目", "部分被告", "利息或費用", "其他", "不適用"],
               "勝敗互見實質": ["實質全勝", "大部分勝訴", "約半", "大部分敗訴", "無法判斷", "不適用"],
               "裁定駁回原因": ["未繳裁判費", "起訴不合法", "其他", "不適用"],
               "提及法律扶助": ["是", "否"]}
NUM_FIELDS = ["原告人數", "被告人數"]                       # 試抓第 1 件後新增：分割共有物常有數十名被告
TEXT_FIELDS = ["律師在爭點中的角色", "請律師的可能原因", "備註"]

v1 = read_csv(V1 / "stage4B/4B_6_質性抽樣清單與編碼表.csv")
v1 = v1[["樣態", "該樣態總件數", "case_id", "法院", "年度(民國)", "字別", "號", "終結日期", "原始案由", "金額", "代理", "結果"]]
M = load_cases(["case_id", "end_date", "court", "cause_raw", "amount", "quadrant", "quadrant_name", "in_Mj", "result", "termination_mode"], include_test=True)
rng = np.random.default_rng(SEED)
NEW = [("P9 對照組被裁定駁回：雙方皆無律師、裁定駁回（2017–2022）", (M.period == MAIN) & (M.quadrant == "00") & (M.termination_mode == "裁定駁回")),
       ("P10 原告端 A3：僅原告有律師、勝敗互見（2023–2025）", (M.period == EXT) & (M.quadrant == "01") & (M.result == "勝敗互見"))]
rows = []
for nm, m in NEW:
    g = M[m]; pick = g.iloc[rng.choice(len(g), 10, replace=False)]
    for r in pick.itertuples():
        court, yr, w, no = r.case_id.split("|")
        rows.append({"樣態": nm, "該樣態總件數": len(g), "case_id": r.case_id, "法院": court, "年度(民國)": yr, "字別": w, "號": no, "終結日期": r.end_date,
                     "原始案由": r.cause_raw, "金額": r.amount, "代理": r.quadrant_name, "結果": r.result if r.in_Mj else r.termination_mode})
S = pd.concat([v1, pd.DataFrame(rows)], ignore_index=True)
jid = pd.read_parquet(ROOT.parent.parent / "data_preprocessing/deliverables/cases_master.parquet", columns=["case_key", "raw_jid"]).set_index("case_key").raw_jid
S["raw_jid"] = S.case_id.map(jid)
S["url"] = S.raw_jid.map(lambda j: "https://judgment.judicial.gov.tw/FJUD/data.aspx?ty=JD&id=" + quote(j, safe="") if isinstance(j, str) else "")
S["pattern"] = S.樣態.str.split().str[0]
S["early_pilot"] = S.groupby("pattern").cumcount() < 2
for f in list(CODE_FIELDS) + NUM_FIELDS + TEXT_FIELDS: S[f] = ""
write_csv(S, O / "judgment_sample.csv")

guide = ["# 判決試讀編碼指引（v3）", "",
         "> 由 `code/91_judgment_pilot.py` 產生。編碼只記**類型**，不記任何姓名、地址、身分證號。判決書全文不放進 repo。", "",
         "## 流程", "",
         "1. 早期試讀：`early_pilot` 為 True 的 20 件（每種樣態 2 件），檢查欄位是否好用，必要時修改本指引（修改要記錄）。",
         "   - 修改紀錄（2026-12-16，試抓第 1 件後）：新增原告人數、被告人數；註明訴訟費用按比例分擔不算勝敗互見；勝敗互見內容含先位駁回、備位勝訴。",
         "   - 修改紀錄（2026-12-16，早期試讀 20 件後）：勝敗互見內容新增「部分被告」；違約金酌減記「利息或費用」；當事人類型改為有機構者記機構；備註記訴訟費用負擔比例。",
         "   - 修改紀錄（2026-12-16，100 件編碼後）：新增「勝敗互見實質」（依訴訟費用負擔比例分級），把備註中的比例結構化。",
         "2. 正式編碼：全部 100 件。編碼者 A（Claude）與編碼者 B（組員）各自獨立編碼，分別存成 `judgment_coding_A.csv`、`judgment_coding_B.csv`（從 `judgment_sample.csv` 複製）。",
         "3. 重跑 `91_judgment_pilot.py` 計算 Cohen's kappa；不一致的件數兩人討論後另存共識版，不覆寫原始編碼。", "",
         "## 類別欄位", "", "| 欄位 | 可選值 | 說明 |", "|---|---|---|"]
NOTE = {"原告類型": "以判決書當事人欄判斷；多名當事人時，有機構者記機構，否則記第一位", "被告類型": "同上（醫療案件常先列醫師、護理師，主要被告為醫院）；醫院、診所記「醫療機構」；資產管理、資融等債權受讓公司記「金融機構」；獨資商號負責人記「自然人」",
        "一造辯論": "判決主文或理由提到「一造辯論而為判決」即為「是」；裁定駁回等未進入辯論者記「不適用」",
        "律師欄位與判決一致": "判決書記載的訴訟代理人（律師）和資料的代理象限是否一致",
        "勝敗互見內容": "只用於結果為勝敗互見的案件：原告贏了請求金額的一部分、部分請求項目（含先位之訴駁回、備位之訴勝訴）、或只差利息費用。"
                     "主文只有「訴訟費用按比例分擔」而請求全部准許者，不算勝敗互見；對部分被告勝訴、其餘被告駁回者記「部分被告」；"
                     "違約金經法院酌減者記「利息或費用」；備註欄另記訴訟費用負擔比例，判斷是否實質全勝",
        "勝敗互見實質": "只用於勝敗互見：依主文訴訟費用由被告負擔的比例，≥90% 實質全勝、60–89% 大部分勝訴、40–59% 約半、<40% 大部分敗訴；未載明比例記無法判斷",
        "裁定駁回原因": "只用於裁定駁回的案件（支付命令異議逾期之駁回記「其他」）", "提及法律扶助": "判決書是否提到法律扶助基金會"}
guide += [f"| {f} | {'／'.join(v)} | {NOTE[f]} |" for f, v in CODE_FIELDS.items()]
guide += ["", "## 數字欄位", "", "- **原告人數、被告人數**：判決書當事人欄列出的人數（承受訴訟人計入；法定代理人、訴訟代理人不計）。",
          "", "## 文字欄位", "", "- **律師在爭點中的角色**：一兩句話，例如「提出時效抗辯」「聲請鑑定」。", "- **請律師的可能原因**：從判決內容推測，標明是推測。",
          "- **備註**：其他值得注意的事，例如資料欄位和判決內容不符。", "", "## 樣態", "", "| 樣態 | 件數 | 抽樣母體件數 |", "|---|---|---|"]
guide += [f"| {k} | {len(g)} | {int(g.該樣態總件數.iloc[0]):,} |" for k, g in S.groupby("樣態", sort=False)]
(O / "judgment_coding_guide.md").write_text("\n".join(guide) + "\n", encoding="utf-8")

# 一致性
fa, fb = O / "judgment_coding_A.csv", O / "judgment_coding_B.csv"
if fa.exists() and fb.exists():
    A, B = read_csv(fa).set_index("case_id"), read_csv(fb).set_index("case_id"); idx = A.index.intersection(B.index)
    rows = []
    for f in CODE_FIELDS:
        a, b = A.loc[idx, f].fillna("").astype(str), B.loc[idx, f].fillna("").astype(str); ok = (a != "") & (b != "")
        rows.append({"field": f, "n": int(ok.sum()), "agreement_pct": (a[ok] == b[ok]).mean() * 100 if ok.any() else np.nan,
                     "kappa": cohen_kappa_score(a[ok], b[ok]) if ok.sum() > 1 and len(set(a[ok]) | set(b[ok])) > 1 else np.nan})
    write_csv(pd.DataFrame(rows).round(3), O / "judgment_kappa.csv"); print(pd.DataFrame(rows).round(3).to_string(index=False))
else:
    print("尚無兩位編碼者的編碼檔，略過 kappa。")

print(S.groupby("樣態", sort=False).agg(件數=("case_id", "size"), 早期試讀=("early_pilot", "sum"), 有裁判書ID=("raw_jid", lambda s: s.notna().sum())).to_string())
ck = Checks()
ck.ok("100 件：v1 的 80 件＋v2 新增 20 件", len(S) == 100 and S.case_id.is_unique)
ck.ok("每件都有裁判書 ID 與網址", S.raw_jid.notna().all() and (S.url != "").all())
ck.ok("早期試讀 20 件（每種樣態 2 件）", S.early_pilot.sum() == 20)
ck.ok("清單不含姓名欄位", not any(k in "".join(S.columns) for k in ["姓名", "名稱", "地址"]))
from common import same_as_v2
same_as_v2("stage4B", ck)
ck.report()
