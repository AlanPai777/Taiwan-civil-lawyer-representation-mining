"""WP5 凍結：產出凍結清單與事前登記文件（preregistration.md），記錄所有凍結檔案與測試程式的 SHA-256。只讀 2017–2022 的結果。

使用者把本程式的輸出「單獨」提交進 git 之後，才可以執行 60_final_test.py。

輸入：../experiments/plan_{B,A}/E5_rule_eval.csv、../stage4A/{triangulation,hard_case,multiclass,tree_depth_selection,tree_leaves,cluster_cells}.csv、
      ../code/60_final_test.py（只算雜湊）、cases_M（經 load_cases，只用 2017–2022 重算難度標籤）
輸出：../final_test/frozen_rules_B.csv、frozen_rules_A.csv、frozen_4A.csv、frozen_difficulty.csv；../docs/preregistration.md
執行：python3 55_freeze_rules.py
"""
import hashlib, datetime
import numpy as np, pandas as pd
from pathlib import Path
from common import ROOT, MAIN, EXT, MIN_STRATUM, load_cases, load_segments, outcome_flags, Checks, write_csv, read_csv, n
X = ROOT / "experiments"; S4 = ROOT / "stage4A"; FT = ROOT / "final_test"; FT.mkdir(exist_ok=True); PRE = ROOT / "docs/preregistration.md"
KEEP = ["rule_id", "condition", "target", "類型", "k", "best_parent", "n_z", "o", "e_parent", "lift", "lift_vs_parent", "sel_n_z", "sel_lift_vs_parent",
        "conservative", "years_valid", "years_same", "yearly"]

# ---------- 規則 ----------
FR = {}
for plan in "BA":
    e = read_csv(X / f"plan_{plan}/E5_rule_eval.csv", dtype={"target": str})
    FR[plan] = write_csv(e[e.robust][KEEP].round(6), FT / f"frozen_rules_{plan}.csv")

# ---------- 4A ----------
tri = read_csv(S4 / "triangulation.csv"); ts = read_csv(S4 / "tree_depth_selection.csv"); tl = read_csv(S4 / "tree_leaves.csv")
hc = read_csv(S4 / "hard_case.csv"); mc = read_csv(S4 / "multiclass.csv")
rows = [{"item": "4A", "contrast": r.contrast, "definition": r.definition, "strategy": r.strategy, "strategy_name": r.strategy_name,
         "adj_diff": r.adj_diff, "se": r.se, "n_strata": r.n_strata, "coverage_pct": r.coverage_pct} for r in tri.itertuples()]
rows.append({"item": "tree", "depth": int(ts[ts.chosen].depth.iloc[0]), "min_leaf": 300, "n_leaves": len(tl)})
rows += [{"item": "hard_case", "contrast": r.contrast, "difficulty": r.difficulty, "adj_diff": r.adj_diff, "se": r.se}
         for r in hc[hc.cut.str.startswith("80/20")].itertuples()]
mp = mc[mc.group.isin(["有律師組（合格層）", "對照組（加權到有律師組的組成）"])].pivot_table(index=["contrast", "outcome"], columns="group", values="pct").reset_index()
rows += [{"item": "multiclass", "contrast": r["contrast"], "outcome": r["outcome"], "pct_a": r["有律師組（合格層）"],
          "pct_c_std": r["對照組（加權到有律師組的組成）"]} for _, r in mp.iterrows()]
F4 = write_csv(pd.DataFrame(rows).round(6), FT / "frozen_4A.csv")

# ---------- 難度標籤（方案 B 找規律段的 00 案件，80/20；與 80 相同） ----------
M = load_cases(["case_id", "quadrant", "in_Mj", "result", "cause_group", "amount_bin"]).merge(load_segments("B"), on="case_id")
J = outcome_flags(M[M.in_Mj]); Jf = J[(J.segment == "find") & (J.quadrant == "00")]
base = Jf.groupby(["cause_group", "amount_bin"]).plaintiff_win.agg(["mean", "count"]).reset_index(); base = base[base["count"] >= MIN_STRATUM]
base["difficulty"] = np.where((base["mean"] >= .8) | (base["mean"] <= .2), "一面倒", "較不明朗")
DIF = write_csv(base.rename(columns={"mean": "p00_plaintiff_win", "count": "n00"}).round(6), FT / "frozen_difficulty.csv")

# ---------- 雜湊 ----------
FILES = ["final_test/frozen_rules_B.csv", "final_test/frozen_rules_A.csv", "final_test/frozen_4A.csv", "final_test/frozen_difficulty.csv",
         "stage4A/cluster_cells.csv", "data/segments.parquet", "code/60_final_test.py", "code/common.py", "code/rules.py"]
H = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}
seg = read_csv(ROOT / "data/segments_summary.csv"); n_test = int(seg[(seg.plan == "B") & (seg.segment == "test")].n.iloc[0])
s1 = tri[(tri.strategy == "S1")].set_index(["contrast", "definition"]).adj_diff
fb, fa = FR["B"], FR["A"]
pp = lambda v: f"{v * 100:+.1f}"

md = f"""# 事前登記文件（Preregistration）：v2 最終測試

> 產生時間：{datetime.date.today().isoformat()}（由 `code/55_freeze_rules.py` 產生）。
> 本文件與下列凍結檔案由使用者**單獨提交**進 git 之後，才執行 `code/60_final_test.py`。git 的提交時間就是凍結時間的證明。
> 提交後不得修改本文件與凍結檔案；若必須偏離，另寫「偏離紀錄」並說明原因，不覆寫原內容。

## 1. 目的

v1 用延伸期（2023–2025）挑選規則，所以延伸期的結果不是獨立驗證。v2 只用 2017–2022 找規則、做 4A 分析、做穩健性檢查，
2023–2025 保留到現在。本文件寫定要測試什麼、怎麼算、怎樣算通過；測試只做一次，結果不論好壞都完整報告。

## 2. 測試資料

- 2023–2025 年終結的 M 母體案件，共 {n(n_test)} 件（`data/segments.parquet` 的 test 段）。實體判決子樣本 Mj 用於 4A。
- 在本文件提交前，v2 的程式沒有讀過這段資料的代理象限與結果欄位（`common.load_cases()` 預設只回傳 2017–2022）。
- 母體、標籤、特徵定義同決策紀錄 v1（D1–D9）。

## 3. 凍結內容

| 檔案 | 內容 |
|---|---|
| `final_test/frozen_rules_B.csv` | **主要**：方案 B 的逐年穩健規則 {len(fb)} 條（{fb.condition.nunique()} 個條件；01 {int((fb.target == '01').sum())} 條、10 {int((fb.target == '10').sum())} 條） |
| `final_test/frozen_rules_A.csv` | 敏感度：方案 A 的逐年穩健規則 {len(fa)} 條 |
| `final_test/frozen_4A.csv` | 4A 四組比較在 2017–2022 的調整後差距（6 種分層 × 2 種勝負定義）、預後樹設定、難案與完整結局的 2017–2022 數字 |
| `final_test/frozen_difficulty.csv` | 難案的難度標籤（方案 B 找規律段的 00 案件原告全勝率，案由×金額，80/20） |
| `stage4A/cluster_cells.csv` | 結果分布分群的格子歸屬（S3） |
| `data/segments.parquet` | 三段切分 |
| `code/60_final_test.py`、`code/common.py`、`code/rules.py` | 測試程式（已用方案 B 挑規律段演練，未讀 2023–2025） |

## 4. 計算方式

**規則**（每條凍結規則）：
- 在 2023–2025 計算條件件數 n(z)、共現件數 o，以及凍結的最佳父條件在 2023–2025 的象限比例 p_parent（父條件為「全部案件」時用 2023–2025 的整體比例）。
- 相對父條件＝(o＋0.5)／(n(z)×p_parent＋0.5)（同 E3）。
- **同方向**：相對父條件與 2017–2022 同在 1 的同一側。**仍明顯**：同方向且倍數 ≥ 1.5（或 ≤ 1/1.5）。
- 2023–2025 的 n(z) < 300 者列為「件數不足」，不計入比例的分母，另外報告條數。

**4A**（Mj，2023–2025）：
- 四組比較：01 vs 00、11 vs 10（原告全勝）；10 vs 00、11 vs 01（被告全勝）。另報告「至少部分勝訴」。
- 主分層 S1＝案由×金額×程序；每層兩組各 ≥ 30 件，以有律師組件數加權（同 v1）。
- 對照分層：S2 案由×程序×專業；S3 凍結的分群歸屬；S4 在 2023–2025 內重新配適 propensity score 後切五分位（不用結果）；
  S5 以凍結設定（深度 {int(F4[F4.item == 'tree'].depth.iloc[0])}、葉節點 ≥ 300 件）在方案 B 找規律段重新配適預後樹，套到 2023–2025。

**只描述的項目**：完整結局（M 層級六類，主分層加權）、難案（凍結的難度標籤）、方案 A 規則、仍明顯的比例、
v1 的 229 條規則（v1 用延伸期挑選，**非獨立**，只作對照）。

## 5. 通過標準

| 代號 | 項目 | 通過標準 | 2017–2022 的值 |
|---|---|---|---|
| R1 | 方案 B 規則 | 件數 ≥ 300 的凍結規則中，**同方向 ≥ 80%** | （定義上 100%） |
| A1 | 4A 被告端 10 vs 00 | 主分層、被告全勝：與 2017–2022 同方向，且 **≥ +10 個百分點** | {pp(s1[('q10−q00', '全勝')])} |
| A2 | 4A 被告端 11 vs 01 | 同上 | {pp(s1[('q11−q01', '全勝')])} |
| A3 | 4A 原告端 01 vs 00 | 主分層、原告全勝：**\\|調整後差距\\| ≤ 5 個百分點**（原告端接近 0，方向容易因雜訊翻轉，所以判斷「仍然很小」而不是方向） | {pp(s1[('q01−q00', '全勝')])} |
| A4 | 4A 原告端 11 vs 10 | 同上 | {pp(s1[('q11−q10', '全勝')])} |

- 標準由使用者於凍結前確認（2026-12-16：R1 選 80%，其餘照建議）。
- 隨機猜方向的期望是 50%；80% 和 E1 選門檻的判準一致。
- 各項分別判定，不合併成單一結論；未通過的項目照實報告並討論可能原因（例如年代變化），不回頭修改規則或標準。

## 6. 已知資訊聲明

- 研究者已看過 v1 的延伸期結果。例如 v1 有 14 條規則在 2023–2025 出現逐年例外；v1 的 4A 延伸期差距見 v1 與 Phase 5 報告。
- v2 的規則選擇、分層方式、門檻全部由程式與事先寫定的判準決定（決策紀錄 v2 V5、V10–V13），沒有依延伸期的資訊調整。
- 核對 v1 時（`30_E3.py`、`40_E4.py`），程式讀過 v1 已公開的結果檔（含 v1 延伸期的條件計數），只在記憶體中比對程式結果是否和 v1 相同，不輸出延伸期數字，也不參與 v2 的選擇。
- 方案 B 的規則約八成與 v1 相同或近似，所以這些規則在延伸期的大致表現，研究者可能已有印象；但規則清單在測試前凍結，無法依此調整。

## 7. 檔案雜湊（SHA-256）

`60_final_test.py` 執行時會重新計算下列雜湊，任何一個和本表不符就停止。

| 檔案 | SHA-256 |
|---|---|
""" + "".join(f"| `{f}` | `{h}` |\n" for f, h in H.items()) + """
## 8. 程序

1. 使用者單獨提交本文件與凍結檔案（提交點 6）。
2. 執行 `python3 code/60_final_test.py`：核對雜湊與提交狀態後，讀取 2023–2025，計算並輸出 `final_test/` 下的結果與 `verdict.csv`。
3. 執行 `python3 code/61_final_test_report.py` 產出最終測試報告；使用者提交（提交點 7）。
"""
PRE.write_text(md, encoding="utf-8")
print(md[:1500])

ck = Checks()
ck.ok("凍結規則＝方案 B 逐年穩健 220 條、方案 A 203 條", len(fb) == 220 and len(fa) == 203 and fb.rule_id.is_unique)
ck.ok("4A 凍結 48 格＋預後樹設定", (F4.item == "4A").sum() == 48 and (F4.item == "tree").sum() == 1)
h80 = hc[hc.cut.str.startswith("80/20")]
ck.ok("難度標籤：一面倒／較不明朗兩類都有，且只用 2017–2022 找規律段", set(DIF.difficulty) == {"一面倒", "較不明朗"} and (M.period == MAIN).all())
ck.ok("事前登記文件含全部雜湊", all(h in PRE.read_text(encoding="utf-8") for h in H.values()))
m1 = F4[(F4.item == "multiclass") & (F4.contrast == "q01−q00") & (F4.outcome == "原告勝訴")].iloc[0]
ck.ok("完整結局：01 vs 00 有律師組原告勝訴 45.9%、對照組 37.5%（欄位沒有對調）", abs(m1.pct_a - 45.9) < .1 and abs(m1.pct_c_std - 37.5) < .1)
ck.report()
