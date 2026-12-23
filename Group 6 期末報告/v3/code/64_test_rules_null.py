"""最終測試的補充分析（測試之後才加）：不用自訂的 80%，改用兩種方法判斷規則在 2023–2025 年是否仍然成立。

① 打亂比較：把 2023–2025 年的代理情形隨機打亂 1,000 次，每次計算規則名單中有多少比例「碰巧」同方向，
   再和實際的比例比較。規則涵蓋的案件會重疊，打亂整份資料可以保留這種重疊。
② 統計檢定：在 2023–2025 年對每條規則重做挑規律段的檢定（每一個父條件的單尾 Fisher，取最大 p 值，再做 Holm 校正）。
   方向依找規律段決定。
只讀規則名單和測試資料，不修改名單、判準與 60 的判定。

輸入：../final_test/test_rules.csv、../../data/cases_M.parquet
輸出：../post_test/rules_test_fisher.csv、rules_test_null.csv
執行：python3 64_test_rules_null.py
"""
import numpy as np, pandas as pd
from common import ROOT, V1, Checks, read_csv, write_csv
from rules import fisher_one_sided, holm

B, SEED, ALPHA = 1000, 20261220, .05
COL = {"案由": "cause_group", "金額": "amount_bin", "程序": "procedure", "專業": "specialty", "法院類型": "court_type", "法院": "court"}
T = read_csv(ROOT / "final_test/test_rules.csv", dtype={"target": str}); T = T[(T.set == "v3 B（主要）") & T.enough].reset_index(drop=True); T["target"] = T.target.str.zfill(2)
M = pd.read_parquet(V1 / "data/cases_M.parquet", columns=["end_year", "quadrant"] + list(COL.values())); M = M[M.end_year >= 2023].reset_index(drop=True); q = M.quadrant.to_numpy()
val = {k: M[c].astype(str).to_numpy() for k, c in COL.items()}; memo = {"全部案件": np.ones(len(M), bool)}


def mask(c):
    if c not in memo:
        m = np.ones(len(M), bool)
        for x in c.split(" & "): k, v = x.split("=", 1); m &= val[k] == v
        memo[c] = m
    return memo[c]


def parents(c):
    it = c.split(" & "); return ["全部案件"] if len(it) == 1 else [" & ".join(it[:j] + it[j + 1:]) for j in range(len(it))]


# ---------- ② Fisher ----------
up = (T.frozen_lift_vs_parent > 1).to_numpy(); p = []
for i, r in T.iterrows():
    z, y = mask(r.condition), q == r.target
    p.append(max(fisher_one_sided(int((z & y).sum()), int(z.sum()), int((mask(c) & y).sum()), int(mask(c).sum()), bool(up[i])) for c in parents(r.condition)))
T["p"] = p; T["p_holm"] = holm(np.array(p)); T["holm_pass"] = T.p_holm <= ALPHA
write_csv(T[["rule_id", "condition", "target", "frozen_lift_vs_parent", "test_lift_vs_parent", "test_n_z", "same_direction", "p", "p_holm", "holm_pass"]], ROOT / "post_test/rules_test_fisher.csv")

# ---------- ① 打亂 ----------
conds = sorted(set(T.condition) | set(T.best_parent)); ix = {c: j for j, c in enumerate(conds)}; A = np.column_stack([mask(c) for c in conds]).astype(np.float32); n = A.sum(0, dtype=np.float64)
zi, pi, t10 = T.condition.map(ix).to_numpy(), T.best_parent.map(ix).to_numpy(), (T.target == "10").to_numpy(); k01, k10 = int((q == "01").sum()), int((q == "10").sum()); rng = np.random.default_rng(SEED)


def same_pct(pos01, pos10):
    c = np.column_stack([A[pos01].sum(0, dtype=np.float64), A[pos10].sum(0, dtype=np.float64)]); s = t10.astype(int)
    ratio = (c[zi, s] + .5) / (n[zi] * c[pi, s] / n[pi] + .5); return ((ratio > 1) == up).mean() * 100


act = same_pct(np.flatnonzero(q == "01"), np.flatnonzero(q == "10")); null = []
for b in range(B):
    r = rng.choice(len(M), k01 + k10, replace=False); null.append(same_pct(r[:k01], r[k01:]))
N = pd.DataFrame({"rep": range(1, B + 1), "same_direction_pct": null}); write_csv(N.round(4), ROOT / "post_test/rules_test_null.csv"); v = N.same_direction_pct
print(f"實際 {act:.1f}%；打亂 {B} 次：平均 {v.mean():.1f}、2.5–97.5 百分位 {v.quantile(.025):.1f}–{v.quantile(.975):.1f}、最大 {v.max():.1f}；Holm 通過 {T.holm_pass.sum()}／{len(T)}")
ck = Checks(); ck.ok("重算的同方向比例＝60 的結果", abs(act - T.same_direction.mean() * 100) < 1e-9); ck.ok("條件件數＝60 的結果", (n[zi] == T.test_n_z).all()); ck.ok("實際值大於每一次打亂", act > v.max()); ck.report()
