"""v3 五種切法：照 v2 87（種子 20261216、1、2、3、4），每種切法的流程都經過 v3 的檢定（rules.pipeline 預設 test=True）。主分析規則改為 v3 的逐年穩健規則。

以下為 v2 原說明。數字依據補充（2026-12-17）：換亂數種子重切方案 B，從 E1 到 E5 整條流程重跑，看結果是否只是這一次切法的巧合。只用 2017–2022。

做法（每個種子）：
  1. 依 01 的做法，2017–2022 每年內以新種子隨機分成「找規律／挑規律」兩半；找規律段再依 10 的做法分半（種子 20261217，同主分析）。
  2. 列舉條件並計數四象限（同 10）；E1 用事先寫定的判準（V10：80%／7%、5%）重新選 mmin 與 kmax。
  3. E3–E4（同 30、40，rules.pipeline）、E5 逐年穩健（同 50，用 2017–2022 全部）。
  4. 和主分析（種子 20261216）的 220 條逐年穩健規則比較：完全相同＝同條件、同代理；近似相同＝同代理、同方向、案件 Jaccard ≥ 0.9（同 E5）。
  原種子 20261216 也照同樣流程跑一次，必須完全重現 229／220 條（一致性檢查）。

通過標準（執行前寫定）：
  ① 每個新種子選出的 mmin＝300、kmax＝3；
  ② 主分析的 220 條規則中，≥ 80% 在新種子的逐年穩健規則中有完全或近似相同的規則
     （換種子等於重新抽一次「找規律／挑規律」，性質是重現檢驗，所以用 E1 與最終測試 R1 的 80%，不用 V7 換門檻時的 90%）；
  ③ 前 50 名規則（依保守強度）與主分析的 Jaccard ≥ 0.7（同 V7）。

核心規則（執行第 5 次切法前寫定，2026-12-17）：主分析 220 條中，5 種切法（原種子與 1、2、3、4）**都**找到的規則（同條件、同代理）。
  種子 1–3 於 2026-12-17 先跑，種子 4 經討論後加跑；不論結果如何都採用，不再加切或更換種子。種子 1–4 都在最終測試之後才跑，但只用 2017–2022，沒有使用測試成績。

輸入：cases_M（經 common.load_cases，只讀 2017–2022）、../experiments/plan_B/E5_rule_eval.csv、../experiments/conditions/main.parquet
輸出：../robustness/seed/seed_summary.csv、seed_rules.parquet（各種子的逐年穩健規則）、core_rules.csv（主分析 220 條、入選次數、是否核心）
執行：python3 87_seed_sensitivity.py
"""
import time
import numpy as np, pandas as pd
from common import ROOT, MAIN, load_cases, load_segments, Checks, write_csv, read_csv
from rules import FEAT, enumerate_conditions, metrics, base_of, redundancy, stability, length_table, choose_mmin, choose_kmax, pipeline, yearly_E5, jaccard

O = ROOT / "robustness" / "seed"; O.mkdir(parents=True, exist_ok=True)
SEED_MAIN, SEED_HALF = 20261216, 20261217
SEEDS = [SEED_MAIN, 1, 2, 3, 4]
M = load_cases(["case_id", "end_year", "quadrant"] + [c for _, c in FEAT])
for _, c in FEAT: M[c] = M[c].astype("category")
segB = load_segments("B"); M = M.merge(segB, on="case_id", how="left")
MS = M.copy()
for _, c in FEAT: MS[c] = MS[c].astype(str)                       # 逐年檢查用（mask_of 以字串比對）
mc = pd.read_parquet(ROOT / "experiments/conditions/main.parquet", columns=["condition", "n_z"]); NZ = dict(zip(mc.condition, mc.n_z))
FORMAL = read_csv(ROOT / "experiments/plan_B/E5_rule_eval.csv", dtype={"target": str})
ALL0 = FORMAL; FORMAL = FORMAL[FORMAL.robust]


def split_half(d, seed, labels):
    """每年內依 case_id 排序後以種子洗牌、對半切（同 01 的 split_B 與 10 的 halves_B）。"""
    rng = np.random.default_rng(seed); out = pd.Series(labels[1], index=d.index, dtype=object)
    for y in sorted(d.end_year.unique()):
        idx = d.index[d.end_year == y].to_numpy(); idx = idx[np.argsort(d.loc[idx, "case_id"].to_numpy(), kind="stable")]
        idx = rng.permutation(idx); out.loc[idx[: len(idx) // 2]] = labels[0]
    return out


def prep(c):
    N, nq = base_of(c); return metrics(c, N, nq)


def matched(A, B):
    ex = set(zip(B.condition, B.target)); out = []
    for r in A.itertuples():
        if (r.condition, r.target) in ex: out.append(2); continue
        cand = B[(B.target == r.target) & ((B.lift_vs_parent > 1) == (r.lift_vs_parent > 1))]
        out.append(1 if any(jaccard(r.condition, c, NZ[r.condition], NZ[c], NZ) >= .9 for c in cand.condition) else 0)
    return np.array(out)


key = lambda d: set(zip(d.condition, d.target))
top0 = key(ALL0.nlargest(50, "conservative"))
rows, keep, seg_check = [], [], None
for seed in SEEDS:
    t0 = time.time()
    seg = split_half(M, seed, ("find", "select"))
    if seed == SEED_MAIN: seg_check = bool((seg.astype(str) == M.segment.astype(str)).all())
    fd = M[seg == "find"]; sd = M[seg == "select"]; h = split_half(fd, SEED_HALF, ("a", "b"))
    fc, sc = enumerate_conditions(fd), enumerate_conditions(sd)
    C = redundancy(prep(fc)); Ca, Cb = prep(enumerate_conditions(fd[h == "a"])), prep(enumerate_conditions(fd[h == "b"]))
    mmin = choose_mmin(stability(C, Ca, Cb)); kmax = choose_kmax(length_table(C, min_n=mmin))   # 修正 5：只看最少件數以上的條件
    NZf = dict(zip(fc.condition, fc.n_z))
    P, D, R = pipeline(fc, sc, NZf, mmin=mmin or 300, kmax=kmax or 3)
    R = R.merge(yearly_E5(R, MS), on="rule_id"); rob = R[R.robust]
    m_f = matched(FORMAL, rob); m_r = matched(rob, FORMAL); top = key(R.nlargest(50, "conservative"))
    rows.append({"seed": seed, "is_main": seed == SEED_MAIN, "mmin": mmin, "kmax": kmax, "n_conditions": len(P),
                 "n_valuable": int((D.value_class == "有研究價值").sum()), "n_selected": len(R), "n_robust": len(rob),
                 "formal_exact_pct": (m_f == 2).mean() * 100, "formal_exact_or_similar_pct": (m_f >= 1).mean() * 100,
                 "new_matched_in_formal_pct": (m_r >= 1).mean() * 100, "top50_jaccard": len(top & top0) / len(top | top0)})
    keep.append(rob[["condition", "target", "類型", "lift_vs_parent", "conservative"]].assign(seed=seed))
    print(f"種子 {seed}：mmin {mmin}、kmax {kmax}、條件 {len(P):,}、有研究價值 {rows[-1]['n_valuable']}、精選 {len(R)}、逐年穩健 {len(rob)}、"
          f"主分析 {len(FORMAL)} 條重現 {rows[-1]['formal_exact_or_similar_pct']:.1f}%、前 50 Jaccard {rows[-1]['top50_jaccard']:.2f}（{time.time() - t0:.0f}s）")

S = pd.DataFrame(rows)
new = S[~S.is_main]
S["pass_mmin_kmax"] = (S.mmin == 300) & (S.kmax == 3)
S["pass_formal_80"] = S.formal_exact_or_similar_pct >= 80
S["pass_top50"] = S.top50_jaccard >= .7
S = write_csv(S.round(4), O / "seed_summary.csv")
pd.concat(keep, ignore_index=True).to_parquet(O / "seed_rules.parquet", index=False)
# 各種子都入選的規則（穩定核心）
cnt = pd.concat(keep).groupby(["condition", "target"]).seed.nunique()
core = int((cnt == len(SEEDS)).sum())
cr = FORMAL.merge(cnt.rename("n_seeds").reset_index(), on=["condition", "target"], how="left")
cr["core"] = cr.n_seeds == len(SEEDS)
write_csv(cr[["rule_id", "condition", "target", "類型", "best_parent", "n_z", "o", "sel_n_z", "sel_o", "lift", "lift_vs_parent", "sel_lift_vs_parent", "n_seeds", "core"]]
          .sort_values(["core", "target", "lift_vs_parent"], ascending=[False, True, False]), O / "core_rules.csv")
print(S.to_string(index=False)); print(f"{len(SEEDS)} 種切法都入選的逐年穩健規則：{core} 條；入選次數分布：{cnt.value_counts().sort_index(ascending=False).to_dict()}")

ck = Checks()
ck.ok("只用 2017–2022", (M.period == MAIN).all())
ck.ok("原種子重切＝data/segments.parquet 的方案 B", seg_check)
r0 = S[S.is_main].iloc[0]
ck.ok(f"原種子重跑：mmin 300、kmax 3、精選 {len(ALL0)}、逐年穩健 {len(FORMAL)}、主分析規則 100% 完全相同",
      r0.mmin == 300 and r0.kmax == 3 and r0.n_selected == len(ALL0) and r0.n_robust == len(FORMAL) and r0.formal_exact_pct == 100)
ck.ok("每個種子都有結果", len(S) == len(SEEDS))
ck.ok(f"核心規則都在主分析 {len(FORMAL)} 條內，且條數一致", len(cr) == len(FORMAL) and int(cr.core.sum()) == core)
ck.report()
