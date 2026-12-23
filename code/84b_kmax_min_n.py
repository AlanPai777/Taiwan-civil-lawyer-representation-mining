"""修正 5：決定「條件最多幾項」（kmax）時，只看件數 ≥ 最少件數（300 件）的條件，並重做相關的換值檢查。

原本（v1、v2、v3 修正前）只看 ≥ 100 件的條件，報告沒有寫出這個設定，流程上也和「先選最少件數 300 件」不一致。
改成 300 件後，主要結果仍是最多 3 項，後面的規則名單不受影響（11_E0_E1.py 檢查）。100 件的舊結果保留在 *_n100.csv。

輸入：../experiments/conditions/B_find.parquet、../experiments/E0_E1/E1_length.csv（11 產生，已是 300 件）
輸出：../robustness/ 下
      threshold_kmax.csv            新資訊增量 0.5 到 5 個百分點，各自選出的 kmax
      threshold_kmax_detail.csv     各增量 × 條件長度 × 代理的新資訊比例
      threshold_kmax_relative.csv   新資訊標準改用「比每個上一層差 1.5 倍」時的 kmax
      threshold_kmax_pct_range.csv  各長度的新資訊比例（01、10 取大者），看 5% 的標準落在哪個範圍都選出 3 項
      threshold_kmax_min_n.csv      判斷項數時的最少件數改成 30、100、300 件，各自選出的 kmax
執行：python3 84b_kmax_min_n.py
"""
import numpy as np, pandas as pd
from common import ROOT, Checks, write_csv, read_csv
from rules import metrics, redundancy, length_table, choose_kmax, base_of, strong, MMIN
O = ROOT / "robustness"; fc = pd.read_parquet(ROOT / "experiments/conditions/B_find.parquet")
C = redundancy(metrics(fc, *base_of(fc)))

# 新資訊增量（主設定 2 個百分點）
rows, det = [], []
for inc in [.005, .01, .015, .02, .025, .03, .04, .05]:
    lt = length_table(C, inc_pp=inc, min_n=MMIN); det.append(lt.assign(increment_pp=inc * 100))
    rows.append({"increment_pp": inc * 100, "in_V7_grid": inc in (.01, .02, .03), "kmax": choose_kmax(lt), **{f"k{k}_max_pct": lt.query("k == @k").pct.max() for k in range(2, 7)}})
kk = write_csv(pd.DataFrame(rows).round(2), O / "threshold_kmax.csv"); write_csv(pd.concat(det, ignore_index=True), O / "threshold_kmax_detail.csv")

# 新資訊標準改用 1.5 倍
idx = {s_: i for i, s_ in enumerate(C.condition)}; rows = []
for q in ["01", "10"]:
    pq = C[f"p{q}"].to_numpy()
    for k in range(2, 7):
        sub = C[(C.k == k) & (C.n_z >= MMIN) & ~C.redundant & (strong(C[f"lift{q}"]) != "其他")]; ok = 0
        for i, s_ in zip(sub.index, sub.condition):
            it = s_.split(" & "); par = [idx[" & ".join(it[:j] + it[j + 1:])] for j in range(len(it))]
            ok += all(((pq[i] + 1e-9) / (pq[j] + 1e-9) >= 1.5) or ((pq[i] + 1e-9) / (pq[j] + 1e-9) <= 1 / 1.5) for j in par)
        rows.append({"target": q, "k": k, "n_strong_nonredundant": len(sub), "n_ratio_1_5": int(ok), "pct": round(ok / len(sub) * 100, 1) if len(sub) else np.nan})
kr = pd.DataFrame(rows); kr_k = int(kr.groupby("k").pct.max().pipe(lambda g: g[g >= 5].index.max())); kr["kmax_by_5pct"] = kr_k
write_csv(kr, O / "threshold_kmax_relative.csv")

# 5% 標準的範圍（讀 11 的主結果）
lt_b = read_csv(ROOT / "experiments/E0_E1/E1_length.csv", dtype={"target": str}); mx = lt_b[lt_b.plan == "B"].groupby("k").pct.max()
write_csv(pd.DataFrame({"k": mx.index.astype(int), "max_pct_01_10": mx.values}), O / "threshold_kmax_pct_range.csv"); k3, k4 = float(mx.loc[3]), float(mx.loc[4])

# 判斷項數時的最少件數
rows = [{"min_n": m, "kmax": choose_kmax(length_table(C, min_n=m)), **{f"k{k}_pct_01": length_table(C, min_n=m).query("k == @k and target == '01'").pct.iloc[0] for k in range(2, 6)}} for m in (30, 100, 300)]
mn = write_csv(pd.DataFrame(rows), O / "threshold_kmax_min_n.csv")

print(kk.to_string(index=False)); print(kr.to_string(index=False)); print(f"新資訊比例：3 項 {k3}%、4 項 {k4}%"); print(mn.to_string(index=False))
ck = Checks()
ck.ok("主設定（2 個百分點、300 件）kmax＝3", int(kk[kk.increment_pp == 2].kmax.iloc[0]) == 3)
ck.ok("5% 落在 4 項與 3 項的比例之間", k4 < 5 <= k3)
ck.ok("最少件數 100 和 300 都選出 3 項", set(mn[mn.min_n.isin([100, 300])].kmax) == {3})
ck.ok("和 11 的主結果一致", np.isclose(k3, max(kk[kk.increment_pp == 2].k3_max_pct.iloc[0], 0)))
ck.report()
