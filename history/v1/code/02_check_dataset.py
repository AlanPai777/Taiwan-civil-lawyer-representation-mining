"""資料一致性檢查（不是獨立驗證；獨立驗證見 docs/獨立驗證規格.md）。全部通過才印出 ALL PASS。"""
from pathlib import Path
import gzip, json, collections
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent; D = ROOT / "data"
M = pd.read_parquet(D / "cases_M.parquet")
cm = pd.read_parquet(ROOT.parent / "data_preprocessing/deliverables/cases_master.parquet", columns=["case_key", "plaintiff_lawyer", "defendant_lawyer", "raw_plaintiff_lawyer", "raw_defendant_lawyer", "raw_outcome1", "raw_outcome2", "raw_outcome3", "raw_outcome4"])
ex = pd.read_csv(D / "excluded_cases.csv")
checks = []
def ok(name, cond): checks.append((name, bool(cond)))
ok("M 案件 ID 唯一", M.case_id.is_unique)
ok("M + 排除 = 主表", len(M) + len(ex) == len(cm) and not set(M.case_id) & set(ex.case_id))
ok("每案恰一個象限", M.quadrant.isin(["00", "01", "10", "11"]).all())
j = M.merge(cm, left_on="case_id", right_on="case_key")
ok("象限＝原始律師欄（第一碼被告、第二碼原告）", (j.quadrant == j.raw_defendant_lawyer.str.strip() + j.raw_plaintiff_lawyer.str.strip()).all())
raw = j[["raw_outcome1", "raw_outcome2", "raw_outcome3", "raw_outcome4"]].fillna("").apply(lambda r: [x.strip() for x in r if x.strip()], axis=1)
nsub = raw.map(lambda L: len({x for x in L} & {"勝訴", "敗訴", "勝敗互見"}))
ok("Mj＝原始終結欄恰一種實體結果", (j.in_Mj == nsub.eq(1)).all())
first = raw.map(lambda L: next((x for x in L if x in ("勝訴", "敗訴", "勝敗互見")), None))
ok("result 與原始標籤一致", (j[j.in_Mj].result == first[j.in_Mj].map({"勝訴": "原告勝訴", "敗訴": "原告敗訴", "勝敗互見": "勝敗互見"})).all())
ok("Mj 不含純移送", not M[M.in_Mj].is_pure_transfer.any())
ok("非 Mj 的 result 為空", M[~M.in_Mj].result.isna().all())
ok("期間與終結年一致", ((M.period == "2017–2022") == M.end_year.between(2017, 2022)).all() and M.end_year.between(2017, 2025).all())
ok("金額缺失 ⇔ 無金額", ((M.amount.isna()) == (M.amount_bin == "無金額")).all())
lo = {"10萬以下": (0, 1e5), "10萬–50萬": (1e5, 5e5), "50萬–150萬": (5e5, 1.5e6), "150萬–500萬": (1.5e6, 5e6), "500萬–1000萬": (5e6, 1e7), "1000萬以上": (1e7, float("inf"))}
a = M[M.amount.notna()]
ok("金額級距邊界（左開右閉）", all(((a.amount > lo[b][0]) & (a.amount <= lo[b][1])).all() for b, g in a.groupby("amount_bin") for a in [g]))
ok("排除原因無空白", ex.reason.notna().all() and (ex.reason != "").all())
n, cnt, qc = 0, collections.Counter(), collections.Counter()
with gzip.open(D / "transactions.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in f:
        t = json.loads(line); n += 1
        cnt[len(t["items"])] += 1
        qc[[i for i in t["items"] if i.startswith("代理=")][0]] += 1
ok("transactions 行數＝M", n == len(M))
ok("每筆 transaction 7 個 items", set(cnt) == {7})
ok("transactions 象限件數＝M", all(qc[f"代理={q}"] == (M.quadrant == q).sum() for q in ["00", "01", "10", "11"]))
for name, r in checks: print("PASS" if r else "FAIL", name)
print("ALL PASS" if all(r for _, r in checks) else "SOME FAILED")
