"""WP4 門檻敏感度：依決策紀錄 v2 V7 事先寫定的網格，換門檻後主要結論是否改變。只用 2017–2022、方案 B。

網格（粗體為主設定）：
  規則：條件件數 n(z) 100／200／**300**／500／1,000；明顯 Lift 1.25／**1.5**／2.0（同時用於相對父條件倍數）；拿掉法院特徵
        相對父條件增量 1／**2**／3 個百分點（決定條件長度 kmax 的判準，見 V10）
        ＊增量網格於 2026-12-16 WP4 完成後、經討論擴充為 0.5／1／1.5／2／2.5／3／4／5 個百分點（不在 V7 原網格，事後加做，照實標示）
        ＊Lift 網格同日經討論擴充為 1.2／1.25／1.3／1.4／1.5／1.75／2.0／2.5（另存 threshold_lift_grid.csv，不改動 threshold_rules.csv）
        ＊同日另做：新資訊標準改用「比每個上一層差 1.5 倍」（E3 的標準）時，kmax 是否仍為 3（另存 threshold_kmax_relative.csv）
  4A：每層最少件數 **30**／50／100；難度門檻 75/25／**80/20**／85/15
另報告「仍符合新門檻的正式規則」中仍入選的比例（說明用，不改變 V7 的判準）。
「結論不變」（V7）：
  ① 4A 四組比較的調整後差距方向不變（兩種勝負定義）；
  ② 前 50 名規則（依保守強度）與主設定的 Jaccard ≥ 0.7；
  ③ 正式規則（V11：主設定的逐年穩健規則）有 ≥ 90% 仍入選。V7 沒有區分「完全相同」與「近似相同」，兩種都報告：
     完全相同＝同條件、同代理；近似相同＝同代理、同方向、案件重疊 Jaccard ≥ 0.9（同 E5 的比較）。
另輸出主分層下沒有進入 4A 的格子（每組 < 30 件），說明 4A 結論涵蓋不到哪些案件。

輸入：../experiments/conditions/B_find|B_select|main.parquet（10）、../experiments/plan_B/E5_rule_eval.csv（50）、cases_M（經 load_cases）
輸出：../robustness/ 下 threshold_rules.csv、threshold_kmax.csv（各增量的 kmax）、threshold_kmax_detail.csv（各增量 × 條件長度 × 代理的新資訊比例）、
      threshold_lift_grid.csv（Lift 擴充網格，事後加做）、threshold_kmax_relative.csv（以 1.5 倍為新資訊標準，事後加做）、
      threshold_4A.csv、threshold_hard_case.csv、excluded_cells.csv、
      excluded_by_cause.csv、threshold_rule_sets.parquet（每個設定的規則清單）
執行：python3 84_threshold_sensitivity.py
"""
import numpy as np, pandas as pd
from common import ROOT, MAIN, STRATA, CONTRASTS, load_cases, load_segments, outcome_flags, strat_est, Checks, write_csv, read_csv
from rules import FEAT, metrics, redundancy, length_table, choose_kmax, base_of, pipeline, drop_feature, yearly_E5, jaccard, strong
X = ROOT / "experiments"; CD = X / "conditions"; O = ROOT / "robustness"; O.mkdir(exist_ok=True)
fc0, sc0 = pd.read_parquet(CD / "B_find.parquet"), pd.read_parquet(CD / "B_select.parquet")
NZf = dict(zip(fc0.condition, fc0.n_z))
mc = pd.read_parquet(CD / "main.parquet", columns=["condition", "n_z"]); NZ = dict(zip(mc.condition, mc.n_z))
M = load_cases(["case_id", "end_year", "quadrant", "in_Mj", "result"] + [c for _, c in FEAT])
for _, c in FEAT: M[c] = M[c].astype(str)
M = M.merge(load_segments("B"), on="case_id", how="left")
MAINSET = read_csv(X / "plan_B/E5_rule_eval.csv", dtype={"target": str})

# ---------- 規則：n(z)、Lift、拿掉法院 ----------
SETTINGS = [("主設定", 300, 1.5, False), ("n(z) 100", 100, 1.5, False), ("n(z) 200", 200, 1.5, False), ("n(z) 500", 500, 1.5, False),
            ("n(z) 1,000", 1000, 1.5, False), ("Lift 1.25", 300, 1.25, False), ("Lift 2.0", 300, 2.0, False), ("拿掉法院特徵", 300, 1.5, True)]
sets = {}
for name, mmin, lift, nocourt in SETTINGS:
    fc, sc = (drop_feature(fc0, "法院"), drop_feature(sc0, "法院")) if nocourt else (fc0, sc0)
    P, D, R = pipeline(fc, sc, NZf, mmin=mmin, strong_thr=lift)
    R = R.merge(yearly_E5(R, M), on="rule_id")
    sets[name] = R.assign(setting=name)
    print(f"{name:10s} 條件 {len(P):>5,}  有研究價值 {(D.value_class == '有研究價值').sum():>4}  精選 {len(R):>4}  逐年穩健 {int(R.robust.sum()):>4}")
pd.concat(sets.values(), ignore_index=True)[["setting", "rule_id", "condition", "target", "類型", "n_z", "lift_vs_parent", "conservative", "robust"]] \
    .to_parquet(O / "threshold_rule_sets.parquet", index=False)


def matched(A, B):
    """A 的每條規則在 B 中有沒有完全相同／近似相同的規則。"""
    ex = set(zip(B.condition, B.target)); out = []
    for r in A.itertuples():
        if (r.condition, r.target) in ex: out.append(2); continue
        cand = B[(B.target == r.target) & ((B.lift_vs_parent > 1) == (r.lift_vs_parent > 1))]
        out.append(1 if any(jaccard(r.condition, c, NZ[r.condition], NZ[c], NZ) >= .9 for c in cand.condition) else 0)
    return np.array(out)


key = lambda d: set(zip(d.condition, d.target))
main = sets["主設定"]; formal = main[main.robust]; top0 = key(main.nlargest(50, "conservative"))
rows = []
for name, mmin, lift, nocourt in SETTINGS:
    S = sets[name]; rob = S[S.robust]; m = matched(formal, rob); top = key(S.nlargest(50, "conservative"))
    # 「仍符合新門檻」的正式規則：兩段件數 ≥ 新 n(z)；整體 Lift 與找規律段的相對父條件倍數達新 Lift（挑規律段只要求同方向，同 E3）；
    # 拿掉法院時條件不含法院
    elig = (formal.n_z.ge(mmin) & formal.sel_n_z.ge(mmin)).to_numpy() \
        & ((formal.lift >= lift) | (formal.lift <= 1 / lift)).to_numpy() & (np.abs(np.log(formal.lift_vs_parent)) >= np.log(lift) - 1e-12).to_numpy() \
        & (~formal.condition.str.contains(r"(?:^| )法院=", regex=True).to_numpy() if nocourt else True)
    rows.append({"setting": name, "mmin": mmin, "lift": lift, "drop_court": nocourt, "n_selected": len(S), "n_robust": len(rob),
                 "top50_jaccard": len(top & top0) / len(top | top0),
                 "formal_exact_pct": (m == 2).mean() * 100, "formal_exact_or_similar_pct": (m >= 1).mean() * 100,
                 "formal_eligible": int(elig.sum()), "formal_eligible_exact_or_similar_pct": (m[elig] >= 1).mean() * 100 if elig.any() else np.nan})
tr = pd.DataFrame(rows)
tr["pass_top50"] = tr.top50_jaccard >= .7
tr["pass_formal_exact"] = tr.formal_exact_pct >= 90; tr["pass_formal_similar"] = tr.formal_exact_or_similar_pct >= 90
write_csv(tr.round(4), O / "threshold_rules.csv")

# ---------- Lift 擴充網格（2026-12-16 經討論事後加做；不在 V7 原網格） ----------
LIFTS = [1.2, 1.25, 1.3, 1.4, 1.5, 1.75, 2.0, 2.5]
HAVE = {1.25: "Lift 1.25", 1.5: "主設定", 2.0: "Lift 2.0"}
rows = []
for lv in LIFTS:
    if lv in HAVE:
        S = sets[HAVE[lv]]
    else:
        P, D, R = pipeline(fc0, sc0, NZf, mmin=300, strong_thr=lv); S = R.merge(yearly_E5(R, M), on="rule_id")
    rob = S[S.robust]; m = matched(formal, rob); top = key(S.nlargest(50, "conservative"))
    elig = ((formal.lift >= lv) | (formal.lift <= 1 / lv)).to_numpy() & (np.abs(np.log(formal.lift_vs_parent)) >= np.log(lv) - 1e-12).to_numpy()
    rows.append({"lift": lv, "in_V7_grid": lv in HAVE, "n_selected": len(S), "n_robust": len(rob), "top50_jaccard": len(top & top0) / len(top | top0),
                 "formal_exact_or_similar_pct": (m >= 1).mean() * 100, "formal_eligible": int(elig.sum()),
                 "formal_eligible_exact_or_similar_pct": (m[elig] >= 1).mean() * 100 if elig.any() else np.nan})
    print(f"Lift {lv}: 精選 {len(S)}、逐年穩健 {len(rob)}、前 50 Jaccard {rows[-1]['top50_jaccard']:.2f}")
lg = write_csv(pd.DataFrame(rows).round(4), O / "threshold_lift_grid.csv")

# ---------- 增量門檻 → kmax ----------
C, _, _ = (lambda c: (metrics(c, *base_of(c)), 0, 0))(fc0); C = redundancy(C)
INC_V7 = [.01, .02, .03]                                        # V7 事先寫定的網格
INC_ALL = [.005, .01, .015, .02, .025, .03, .04, .05]            # 2026-12-16 經討論擴充（事後加做）
rows, det = [], []
for inc in INC_ALL:
    lt = length_table(C, inc_pp=inc)
    det.append(lt.assign(increment_pp=inc * 100))
    rows.append({"increment_pp": inc * 100, "in_V7_grid": inc in INC_V7, "kmax": choose_kmax(lt),
                 **{f"k{k}_max_pct": lt.query("k == @k").pct.max() for k in range(2, 7)}})
kk = write_csv(pd.DataFrame(rows).round(2), O / "threshold_kmax.csv")
write_csv(pd.concat(det, ignore_index=True), O / "threshold_kmax_detail.csv")

# 新資訊標準改用相對倍數（E3 的 1.5 倍）：比每個上一層的比例都差 1.5 倍以上（或 1/1.5 以下）才算有新資訊（事後加做）
idx = {s_: i for i, s_ in enumerate(C.condition)}
rows = []
for q in ["01", "10"]:
    pq = C[f"p{q}"].to_numpy()
    for k in range(2, 7):
        sub = C[(C.k == k) & (C.n_z >= 100) & ~C.redundant & (strong(C[f"lift{q}"]) != "其他")]
        ok = 0
        for i, s_ in zip(sub.index, sub.condition):
            it = s_.split(" & "); par = [idx[" & ".join(it[:j] + it[j + 1:])] for j in range(len(it))]
            ok += all(((pq[i] + 1e-9) / (pq[j] + 1e-9) >= 1.5) or ((pq[i] + 1e-9) / (pq[j] + 1e-9) <= 1 / 1.5) for j in par)
        rows.append({"target": q, "k": k, "n_strong_nonredundant": len(sub), "n_ratio_1_5": int(ok), "pct": round(ok / len(sub) * 100, 1) if len(sub) else np.nan})
kr = pd.DataFrame(rows); kr_k = int(kr.groupby("k").pct.max().pipe(lambda g: g[g >= 5].index.max()))
kr["kmax_by_5pct"] = kr_k
write_csv(kr, O / "threshold_kmax_relative.csv")

# ---------- 4A：每層最少件數 ----------
J = outcome_flags(M[M.in_Mj]).reset_index(drop=True); J["cell"] = J[STRATA].agg("|".join, axis=1)
rows = []
for mn in [30, 50, 100]:
    for nm, fix, a, c, y1, y2 in CONTRASTS:
        for y, d in [(y1, "全勝"), (y2, "至少部分勝訴")]:
            rows.append({"min_per_stratum": mn, "contrast": nm, "definition": d, **strat_est(J, a, c, y, "cell", mn=mn)})
t4 = pd.DataFrame(rows)
base4 = t4[t4.min_per_stratum == 30].set_index(["contrast", "definition"]).adj_diff
t4["same_sign_as_main"] = [np.sign(r.adj_diff) == np.sign(base4[(r.contrast, r.definition)]) for r in t4.itertuples()]
write_csv(t4.round(6), O / "threshold_4A.csv")

# ---------- 難案：難度門檻（找規律段定義、挑規律段比較，同 80） ----------
cell2 = ["cause_group", "amount_bin"]; Jf, Js = J[J.segment == "find"], J[J.segment == "select"]
base = Jf[Jf.quadrant == "00"].groupby(cell2).plaintiff_win.agg(["mean", "count"]); base = base[base["count"] >= 30]
rows = []
for hi, lo in [(.75, .25), (.8, .2), (.85, .15)]:
    lab = base["mean"].map(lambda v: "一面倒" if (v >= hi or v <= lo) else "較不明朗").rename("difficulty").reset_index()
    ds = Js.merge(lab, on=cell2); ds["cell2"] = ds[cell2].agg("|".join, axis=1)
    for k, g in ds.groupby("difficulty"):
        for nm, fix, a, c, y, _ in [CONTRASTS[0], CONTRASTS[2]]:
            rows.append({"cut": f"{int(hi * 100)}/{int(lo * 100)}", "difficulty": k, "contrast": nm, **strat_est(g, a, c, y, "cell2")})
hc = write_csv(pd.DataFrame(rows).round(6), O / "threshold_hard_case.csv")

# ---------- 主分層下沒有進入 4A 的格子 ----------
rows = []
for nm, fix, a, c, *_ in CONTRASTS:
    cnt = J[J.quadrant.isin([a, c])].groupby(["cell", "quadrant"]).size().unstack(fill_value=0).reindex(columns=[a, c], fill_value=0)
    bad = cnt[(cnt[a] < 30) | (cnt[c] < 30)]
    for cell, r in bad.iterrows():
        rows.append({"contrast": nm, "cell": cell, "cause_group": cell.split("|")[0], "n_a": int(r[a]), "n_c": int(r[c]),
                     "reason": "有律師組 < 30" if r[a] < 30 and r[c] >= 30 else ("對照組 < 30" if r[a] >= 30 else "兩組都 < 30")})
ex = pd.DataFrame(rows); write_csv(ex, O / "excluded_cells.csv")
exs = ex.groupby(["contrast", "cause_group"]).agg(n_cells=("cell", "size"), n_a_excluded=("n_a", "sum")).reset_index()
exs["share_of_a_pct"] = [r.n_a_excluded / (J.quadrant == CONTRASTS[[x[0] for x in CONTRASTS].index(r.contrast)][2]).sum() * 100 for r in exs.itertuples()]
write_csv(exs.sort_values(["contrast", "n_a_excluded"], ascending=[True, False]).round(3), O / "excluded_by_cause.csv")

pd.set_option("display.width", 230)
print(tr.round(3).to_string(index=False)); print(kk.to_string(index=False))
print(t4.pivot_table(index=["contrast", "definition"], columns="min_per_stratum", values="adj_diff").mul(100).round(2).to_string())
print(hc.pivot_table(index=["contrast", "difficulty"], columns="cut", values="adj_diff").mul(100).round(2).to_string())
print(exs.groupby("contrast").head(4).round(2).to_string(index=False))

# ---------- 一致性檢查 ----------
ck = Checks()
ck.ok("只用 2017–2022", (M.period == MAIN).all())
ck.ok("主設定＝WP2 方案 B（229 條精選、220 條逐年穩健，rule_id 相同）",
      set(main.rule_id) == set(MAINSET.rule_id) and set(main[main.robust].rule_id) == set(MAINSET[MAINSET.robust].rule_id))
ck.ok("主設定的比較指標＝100%／1.0、正式規則全部「仍符合門檻」", tr.iloc[0].top50_jaccard == 1 and tr.iloc[0].formal_exact_pct == 100
      and tr.iloc[0].formal_eligible == len(formal))
t80 = read_csv(ROOT / "stage4A/triangulation.csv"); t80 = t80[t80.strategy == "S1"].set_index(["contrast", "definition"]).adj_diff
ck.ok("4A 最少 30 件＝WP3 主分層結果", all(abs(base4[k] - t80[k]) < 1e-6 for k in t80.index))
h80 = read_csv(ROOT / "stage4A/hard_case.csv"); h80 = h80[h80.cut.str.startswith("80/20")].set_index(["difficulty", "contrast"]).adj_diff
hh = hc[hc.cut == "80/20"].set_index(["difficulty", "contrast"]).adj_diff
ck.ok("難案 80/20＝WP3 結果", all(abs(hh[k] - h80[k]) < 1e-6 for k in h80.index))
ck.ok("增量 2 個百分點時 kmax＝3（同 WP2）", int(kk[kk.increment_pp == 2].kmax.iloc[0]) == 3)
ck.ok("擴充網格包含 V7 原網格（1、2、3 個百分點）", set(kk[kk.in_V7_grid].increment_pp) == {1.0, 2.0, 3.0})
ck.ok("新資訊標準改用 1.5 倍時，最多仍為 3 個條件", kr_k == 3)
ck.ok("Lift 擴充網格：1.5 的結果＝主設定（220 條、Jaccard 1）", int(lg[lg.lift == 1.5].n_robust.iloc[0]) == 220 and lg[lg.lift == 1.5].top50_jaccard.iloc[0] == 1)
ck.report()
