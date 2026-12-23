"""v3：照 v2 11 重跑（不改邏輯），並檢查輸出與 v2 完全相同（重現性）。

以下為 v2 原說明。E0 各資料段的基準分布；E1 在「找規律」段重驗條件件數門檻 mmin 與條件長度 kmax。只用 2017–2022。

輸入：../experiments/conditions/*.parquet（10 產生）；v1 的 ../history/v1/experiments/conditions_main*.parquet 與 E1 表（只用來核對）
輸出：../experiments/E0_E1/
      E0_quadrant_by_segment.csv   方案 A、B 各段的四象限件數與比例
      E0_single_lift.csv           單一條件在找規律、挑規律兩段的 Lift（看兩段是否相似）
      E1_stability.csv             找規律段的兩半：前半明顯的條件在後半是否同向且明顯（依 n(z) 級距）
      E1_length.csv                各條件長度中，相對每個父條件都有 ≥ 2 個百分點增量的比例（只看 ≥ 最少件數 300 件的條件，v3 修正 5）
      E1_length_n100.csv           同上，但用 v1、v2 的 100 件（對照用，並和 v2 核對重現性）
      E1_decision.csv              依事先寫定的判準選出的 mmin、kmax（方案 A、B，以及用 v1 資料驗證判準）
執行：python3 11_E0_E1.py
"""
import numpy as np, pandas as pd
from common import ROOT, V1, V2, Checks, write_csv, read_csv
from rules import Q, TARGET, metrics, redundancy, stability, length_table, choose_mmin, choose_kmax, base_of
CD = ROOT / "experiments" / "conditions"; O = ROOT / "experiments" / "E0_E1"; O.mkdir(parents=True, exist_ok=True)
load = lambda tag: pd.read_parquet(CD / f"{tag}.parquet")


def prep(c):
    N, nq = base_of(c); return metrics(c, N, nq), N, nq


# ---------- E0 ----------
rows, lifts = [], []
for plan in "BA":
    single = {}
    for seg in ["find", "select"]:
        C, N, nq = prep(load(f"{plan}_{seg}"))
        rows.append({"plan": plan, "segment": seg, "N": N, **{f"n{q}": nq[q] for q in Q}, **{f"pct{q}": round(nq[q] / N * 100, 2) for q in Q}})
        single[seg] = C[C.k == 1].set_index("condition")
    j = single["find"][["n_z", "lift01", "lift10"]].reset_index().merge(single["select"][["n_z", "lift01", "lift10"]].reset_index(),
                                                                         on="condition", suffixes=("_find", "_select"))
    lifts.append(j.assign(plan=plan))
e0 = write_csv(pd.DataFrame(rows), O / "E0_quadrant_by_segment.csv")
sl = pd.concat(lifts, ignore_index=True); write_csv(sl.round(4), O / "E0_single_lift.csv")

# ---------- E1 ----------
st_all, lt_all, dec, lt_old = [], [], [], []
for plan in "BA":
    C, _, _ = prep(load(f"{plan}_find")); C = redundancy(C)
    Ca, _, _ = prep(load(f"{plan}_find_a")); Cb, _, _ = prep(load(f"{plan}_find_b"))
    st = stability(C, Ca, Cb).assign(plan=plan); mm = choose_mmin(st)
    lt = length_table(C, min_n=mm).assign(plan=plan); lt_old.append(length_table(C, min_n=100).assign(plan=plan))   # 修正 5：先選最少件數，再只看這麼多件以上的條件決定最多項數
    st_all.append(st); lt_all.append(lt)
    dec.append({"plan": plan, "mmin": mm, "kmax": choose_kmax(lt), "kmax_n100": choose_kmax(lt_old[-1]), "n_conditions_find": len(C),
                "candidates_k3_mmin": int(((C.k <= 3) & (C.n_z >= (choose_mmin(st) or 0))).sum())})
# 判準用 v1 的資料驗證：v1 主分析期與前後兩半（2017–2019／2020–2022），應選出 300、3
v1c = pd.read_parquet(V1 / "experiments/conditions_main.parquet"); C1, _, _ = prep(v1c); C1 = redundancy(C1)
C1a, _, _ = prep(pd.read_parquet(V1 / "experiments/conditions_main_a.parquet")); C1b, _, _ = prep(pd.read_parquet(V1 / "experiments/conditions_main_b.parquet"))
st1 = stability(C1, C1a, C1b); lt1 = length_table(C1, min_n=100)   # v1 資料照 v1 的做法（100 件）核對
dec.append({"plan": "v1（核對）", "mmin": choose_mmin(st1), "kmax": choose_kmax(lt1), "n_conditions_find": len(C1),
            "candidates_k3_mmin": int(((C1.k <= 3) & (C1.n_z >= 300)).sum())})
st_all = write_csv(pd.concat(st_all + [st1.assign(plan="v1")], ignore_index=True), O / "E1_stability.csv")
lt_all = write_csv(pd.concat(lt_all, ignore_index=True), O / "E1_length.csv")
lt_n100 = write_csv(pd.concat(lt_old + [lt1.assign(plan="v1")], ignore_index=True), O / "E1_length_n100.csv")
dec = write_csv(pd.DataFrame(dec), O / "E1_decision.csv")

pd.set_option("display.width", 220)
print(e0.to_string(index=False))
print(sl.groupby("plan").apply(lambda g: pd.Series({q: np.corrcoef(np.log(g[f"lift{q}_find"]), np.log(g[f"lift{q}_select"]))[0, 1] for q in TARGET})).round(4))
print(st_all.to_string(index=False)); print(lt_all[lt_all.k <= 4].to_string(index=False)); print(dec.to_string(index=False))

# ---------- 一致性檢查 ----------
ck = Checks()
v1s = read_csv(V1 / "experiments/E1/E1_穩定性_依條件件數.csv", dtype={"代理": str})
ck.ok("E1 穩定性：v1 資料重算＝v1 表", np.allclose(st1[["same_strong_pct", "reversed_pct"]].to_numpy(), v1s[["後半同向且明顯%", "後半方向相反%"]].to_numpy())
      and (st1.n_conditions.to_numpy() == v1s.條件數.to_numpy()).all())
v1l = read_csv(V1 / "experiments/E1/E1_條件長度.csv", dtype={"代理": str})
ck.ok("E1 條件長度：v1 資料重算＝v1 表", (lt1.increment_2pp.to_numpy() == v1l["相對每個父條件都≥2個百分點"].to_numpy()).all())
d = dec.set_index("plan")
ck.ok("判準用在 v1 資料上選出 v1 的設定（mmin 300、kmax 3）", d.loc["v1（核對）", "mmin"] == 300 and d.loc["v1（核對）", "kmax"] == 3)
ck.ok("方案 A、B 都選得出 mmin 與 kmax", d.loc[["A", "B"], "mmin"].notna().all() and d.loc[["A", "B"], "kmax"].notna().all())
ck.ok("各段四象限加總＝N", (e0[[f"n{q}" for q in Q]].sum(axis=1) == e0.N).all())
for f in ["E0_quadrant_by_segment.csv", "E1_stability.csv"]:
    a, b2 = read_csv(O / f), read_csv(V2 / "experiments/E0_E1" / f)
    ck.ok(f"v3 {f} 與 v2 完全相同（重現性）", a.shape == b2.shape and a.astype(str).equals(b2.astype(str)))
a, b2 = read_csv(O / "E1_length_n100.csv").drop(columns="min_n").rename(columns={"n_conditions_min_n": "n_conditions_100"}), read_csv(V2 / "experiments/E0_E1/E1_length.csv")
ck.ok("用 100 件時，E1_length 與 v2 完全相同（重現性，修正 5 之前的做法）", a.shape == b2.shape and a.astype(str).equals(b2.astype(str)))
ck.ok("修正 5：方案 B 用 300 件和用 100 件，最多項數都是 3", d.loc["B", "kmax"] == 3 and d.loc["B", "kmax_n100"] == 3)
ck.report()
