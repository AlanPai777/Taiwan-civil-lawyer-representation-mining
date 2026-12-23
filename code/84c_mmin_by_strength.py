"""「明顯」的門檻（1.5 倍）對最少件數的影響：把門檻換成 1.2 到 2.5 倍，重算 E1 的穩定性與選出的最少件數 mmin。

原本的 1.2 到 2.5 倍換值（84 的 threshold_lift_grid.csv）只看規則名單，固定最少件數 300 件。
這裡補看步驟 1：判斷「特別」與「還在」時用的倍數換掉後，判準（80%、7%）選出的最少件數會不會改變。
2026-12-21 看過結果之後才加做（記錄於 deviation_v3.md 修正 5 之後的補充）。

輸入：../experiments/conditions/B_find|B_find_a|B_find_b.parquet（10）
輸出：../robustness/threshold_mmin_by_strength.csv   每個門檻選出的 mmin，以及 300–999 件那一級兩種代理情形「同向且明顯」的比例
執行：python3 84c_mmin_by_strength.py
"""
import pandas as pd
import rules
from rules import metrics, redundancy, base_of, stability, choose_mmin
from common import ROOT, Checks, write_csv, read_csv
L = lambda t: (lambda c: metrics(c, *base_of(c)))(pd.read_parquet(ROOT / f"experiments/conditions/B_{t}.parquet"))
C = redundancy(L("find")); Ca, Cb = L("find_a"), L("find_b"); MAIN = rules.STRONG
rows = []
for s in [1.2, 1.25, 1.3, 1.4, 1.5, 1.75, 2.0, 2.5]:
    rules.STRONG = s; st = stability(C, Ca, Cb); g = st[st.n_bin == "300–999"].set_index("target")
    rows.append({"strength": s, "mmin": choose_mmin(st), "same_strong_pct_01_300": round(g.same_strong_pct["01"], 1), "same_strong_pct_10_300": round(g.same_strong_pct["10"], 1)})
rules.STRONG = MAIN
o = write_csv(pd.DataFrame(rows), ROOT / "robustness/threshold_mmin_by_strength.csv"); print(o.to_string(index=False))
ck = Checks(); m = o.set_index("strength").mmin
st0 = read_csv(ROOT / "experiments/E0_E1/E1_stability.csv", dtype={"target": str}); st0 = st0[(st0.plan == "B") & (st0.n_bin == "300–999")].set_index("target").same_strong_pct
ck.ok("1.5 倍＝主結果（300 件，300–999 件的比例和 E1 相同）", m[1.5] == 300 and abs(o.set_index("strength").same_strong_pct_10_300[1.5] - round(st0["10"], 1)) < 1e-9)
ck.ok("1.2 到 1.75 倍都選出 300 件，2 倍 1,000 件，2.5 倍 3,000 件", set(m.loc[1.2:1.75]) == {300} and m[2.0] == 1000 and m[2.5] == 3000)
ck.report()
