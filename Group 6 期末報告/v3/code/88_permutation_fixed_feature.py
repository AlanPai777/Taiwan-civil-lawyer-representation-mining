"""v3 固定特徵置換：照 v2 88，每一次打亂後的流程都經過 v3 的檢定（rules.pipeline 預設 test=True）。Cramér's V 讀 v3 02 重算的結果（和 v2 相同）。

以下為 v2 原說明。數字依據補充（2026-12-18）：置換檢定改為輪流固定不同特徵，看規則是不是只靠某一個特徵造成。只用 2017–2022、方案 B。

85 只做「全體打亂」與「案由內打亂」。但和「有沒有律師」的關聯，法院類型、程序、金額都不比案由弱（見決策紀錄 v2 V5 的 Cramér's V），
所以經討論後，六個特徵各固定一次，另加「案由×金額×程序」（4A 主分層）同時固定。事後加做，完成後不再加其他設定。

做法：在「段 × 固定特徵的每一類」內打亂律師象限（固定特徵和律師的關聯保留，其他關聯切斷），用同一套流程（E3＋E4）找規則，各重複 N 次。
判讀（執行前寫定）：某設定的 N 次中，精選規則數沒有一次 ≥ 實際值（經驗 p＝1／(N＋1)），才說「只靠該特徵無法產生這麼多規則」；
  任一設定不符合就照實寫出，並修改「規律不是單一特徵造成」的說法。
另算「實際 229 條中，平均有幾條在打亂後仍被選出（同條件、同代理）」，因為條數相近不代表是同一批規則。

輸入：cases_M（經 load_cases）、../data/segments.parquet、../experiments/conditions/B_find.parquet（Jaccard 用的條件件數）、
      ../experiments/plan_B/E4_selected_rules.csv、../robustness/permutation_summary.csv（核對用）
輸出：../robustness/permutation_fixed_null.csv、permutation_fixed_summary.csv
執行：python3 88_permutation_fixed_feature.py [N] [平行數]　（預設 100、5）
"""
import sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from common import ROOT, V2, MAIN, load_cases, load_segments, Checks, write_csv, read_csv
from rules import FEAT, enumerate_conditions, pipeline

O = ROOT / "robustness"; SEED = 20261218
FIX = {n: [c] for n, c in FEAT}; FIX["案由×金額×程序"] = ["cause_group", "amount_bin", "procedure"]
M = load_cases(["case_id", "quadrant"] + [c for _, c in FEAT]).merge(load_segments("B"), on="case_id", how="left")
for _, c in FEAT: M[c] = M[c].astype("category")
fc_all = pd.read_parquet(ROOT / "experiments/conditions/B_find.parquet", columns=["condition", "n_z"]); NZ = dict(zip(fc_all.condition, fc_all.n_z))
F, S = M[M.segment == "find"].reset_index(drop=True), M[M.segment == "select"].reset_index(drop=True)
REAL = read_csv(ROOT / "experiments/plan_B/E4_selected_rules.csv", dtype={"target": str}); RK = set(zip(REAL.condition, REAL.target))


def run(f, s):
    R = pipeline(enumerate_conditions(f, kmax=3), enumerate_conditions(s, kmax=3), NZ)[2]
    return {"n_selected": len(R), "n_selected_k1": int((R.k == 1).sum()), "n_selected_k23": int((R.k >= 2).sum()),
            "n_real_kept": len(RK & set(zip(R.condition, R.target)))}


def shuffle(d, cols, rng):
    d = d.copy(); q = d.quadrant.to_numpy().copy()
    for idx in d.groupby(cols, observed=True).indices.values(): q[idx] = rng.permutation(q[idx])
    d["quadrant"] = q; return d


def job(a):
    name, i = a; rng = np.random.default_rng([SEED, list(FIX).index(name), i])
    return {"fixed": name, "rep": i + 1, **run(shuffle(F, FIX[name], rng), shuffle(S, FIX[name], rng))}


if __name__ == "__main__":
    N_REP = int(sys.argv[1]) if len(sys.argv) > 1 else 100; NP = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    t0 = time.time(); actual = run(F, S); print("實際：", actual, flush=True)
    with Pool(NP) as p: rows = p.map(job, [(n_, i) for n_ in FIX for i in range(N_REP)], chunksize=4)
    nl = write_csv(pd.DataFrame(rows), O / "permutation_fixed_null.csv")
    V = read_csv(ROOT / "experiments/strata/cramers_v.csv"); V = V[V["sample"] == "main"].set_index("feature_name").V_L
    summ = []
    for name, g in nl.groupby("fixed", sort=False):
        summ.append({"fixed": name, "cramers_v_lawyer": V.get(name, np.nan), "actual": actual["n_selected"], "null_mean": g.n_selected.mean(), "null_max": g.n_selected.max(),
                     "p_value": (1 + (g.n_selected >= actual["n_selected"]).sum()) / (len(g) + 1), "actual_k1": actual["n_selected_k1"], "null_mean_k1": g.n_selected_k1.mean(),
                     "actual_k23": actual["n_selected_k23"], "null_mean_k23": g.n_selected_k23.mean(), "real_kept_mean": g.n_real_kept.mean(), "real_kept_max": g.n_real_kept.max(), "n_rep": len(g)})
    sm = write_csv(pd.DataFrame(summ).round(4), O / "permutation_fixed_summary.csv")
    pd.set_option("display.width", 250); print(sm.to_string(index=False)); print(f"{time.time() - t0:.0f}s")
    ck = Checks()
    ck.ok("只用 2017–2022", (M.period == MAIN).all())
    ck.ok(f"未打亂時＝v3 方案 B 精選規則（{len(REAL)} 條，規則完全相同）", actual["n_selected"] == len(REAL) == actual["n_real_kept"])
    ck.ok(f"每種設定各 {N_REP} 次", (nl.groupby("fixed").size() == N_REP).all() and nl.fixed.nunique() == len(FIX))
    old = read_csv(O / "permutation_summary.csv"); om = old[(old["null"] == "案由內打亂") & (old.metric == "n_selected")].null_mean.iloc[0]
    ck.ok("固定案由的平均＝85 的案由內打亂（不同種子，相差 < 3 條）", abs(sm[sm.fixed == "案由"].null_mean.iloc[0] - om) < 3)
    ok = []
    for n_, cols in FIX.items():
        d = shuffle(F, cols, np.random.default_rng(1)); k = F[cols].astype(str).agg("|".join, axis=1)
        ok.append((pd.crosstab(k, d.quadrant) == pd.crosstab(k, F.quadrant)).all().all())
    ck.ok("打亂後，固定特徵每一類的象限件數都不變", all(ok))
    ck.report()
