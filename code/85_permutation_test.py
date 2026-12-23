"""v3 置換檢定：照 v2 85，每一次打亂後的流程都經過 v3 的檢定（rules.pipeline 預設 test=True）。

以下為 v2 原說明。WP4 置換檢定：律師象限和案件條件無關時，同一套流程（E3＋E4）會找到多少規則？只用 2017–2022、方案 B。

兩種虛無假設（固定亂數種子，各重複 N 次）：
  全體打亂：在找規律段、挑規律段內各自打亂律師象限（保留象限比例與案件條件的分布，切斷兩者的關聯）。
  案由內打亂：在每個「段 × 案由」內打亂。保留「案由 ⇔ 律師」的關聯，只切斷其他特徵的關聯；
              用來看規則是不是只是案由效果的翻版（比全體打亂嚴格）。
在 6 個特徵組成的格子內打亂沒有意義：每個條件的四象限計數都不會變。
經驗 p 值＝(1＋虛無下 ≥ 實際值的次數)／(N＋1)（DM_07 參考分布的做法）。

輸入：cases_M（經 load_cases）、../data/segments.parquet、../experiments/conditions/B_find.parquet（Jaccard 用的條件件數，不受打亂影響）
輸出：../robustness/permutation_null.csv、permutation_summary.csv
執行：python3 85_permutation_test.py [N]　（預設 N＝100）
"""
import sys, time
import numpy as np, pandas as pd
from common import ROOT, MAIN, load_cases, load_segments, Checks, write_csv, read_csv
from rules import FEAT, enumerate_conditions, pipeline
O = ROOT / "robustness"; O.mkdir(exist_ok=True)
N_REP = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SEED = 20261218
M = load_cases(["case_id", "quadrant"] + [c for _, c in FEAT]).merge(load_segments("B"), on="case_id", how="left")
for _, c in FEAT: M[c] = M[c].astype("category")
fc_all = pd.read_parquet(ROOT / "experiments/conditions/B_find.parquet", columns=["condition", "n_z"]); NZ = dict(zip(fc_all.condition, fc_all.n_z))
F, S = M[M.segment == "find"].reset_index(drop=True), M[M.segment == "select"].reset_index(drop=True)


def run(f, s):
    P, D, R = pipeline(enumerate_conditions(f, kmax=3), enumerate_conditions(s, kmax=3), NZ)
    v = D[D.value_class == "有研究價值"]
    return {"n_strong_nonredundant": int(((D.strength != "近獨立") & ~D.redundant).sum()), "n_novel": int((D.novel_vs_parent & ~D.redundant & (D.strength != "近獨立")).sum()),
            "n_value": len(v), "n_value_01": int((v.target == "01").sum()), "n_value_10": int((v.target == "10").sum()),
            "n_selected": len(R), "n_selected_k1": int((R.k == 1).sum()), "n_selected_k23": int((R.k >= 2).sum())}


def shuffle(d, rng, within=None):
    d = d.copy(); q = d.quadrant.to_numpy().copy()
    if within is None:
        d["quadrant"] = rng.permutation(q)
    else:
        for _, idx in d.groupby(within, observed=True).indices.items():
            q[idx] = rng.permutation(q[idx])
        d["quadrant"] = q
    return d


t0 = time.time(); actual = run(F, S); print("實際：", actual, f"{time.time() - t0:.1f}s")
rng = np.random.default_rng(SEED); rows = []
for null, within in [("全體打亂", None), ("案由內打亂", "cause_group")]:
    for i in range(N_REP):
        r = run(shuffle(F, rng, within), shuffle(S, rng, within))
        rows.append({"null": null, "rep": i + 1, **r})
        if (i + 1) % 10 == 0: print(f"{null} {i + 1}/{N_REP}  {time.time() - t0:.0f}s", flush=True)
nl = write_csv(pd.DataFrame(rows), O / "permutation_null.csv")
summ = []
for null, g in nl.groupby("null", sort=False):
    for k, v in actual.items():
        summ.append({"null": null, "metric": k, "actual": v, "null_mean": g[k].mean(), "null_p95": g[k].quantile(.95), "null_max": g[k].max(),
                     "p_value": (1 + (g[k] >= v).sum()) / (len(g) + 1), "n_rep": len(g)})
sm = write_csv(pd.DataFrame(summ).round(4), O / "permutation_summary.csv")
pd.set_option("display.width", 200); print(sm.to_string(index=False))

ck = Checks()
ck.ok("只用 2017–2022", (M.period == MAIN).all())
e3 = pd.read_parquet(ROOT / "experiments/plan_B/E3_rules.parquet"); e4 = read_csv(ROOT / "experiments/plan_B/E4_selected_rules.csv")
ck.ok("未打亂時＝WP2 方案 B（有研究價值、精選規則數相同）", actual["n_value"] == (e3.value_class == "有研究價值").sum() and actual["n_selected"] == len(e4))
ck.ok(f"兩種虛無假設各 {N_REP} 次", (nl.groupby("null").size() == N_REP).all())
chk = shuffle(F, np.random.default_rng(1), "cause_group")
ck.ok("案由內打亂：每個案由的象限件數不變", (pd.crosstab(chk.cause_group, chk.quadrant) == pd.crosstab(F.cause_group, F.quadrant)).all().all())
ck.report()
