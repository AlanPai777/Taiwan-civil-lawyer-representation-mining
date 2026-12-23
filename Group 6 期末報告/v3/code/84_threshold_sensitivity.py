"""【修正 5，2026-12-21】決定最多項數（kmax）的部分改由 84b_kmax_min_n.py 用 300 件重算，輸出原本的檔名。
本程式的 kmax 部分保留 v1、v2 的 100 件做法，輸出改成 *_n100.csv 當作對照，不再覆蓋 84b 的結果。

v3：複製 v2 84 的完整版本。規則相關的設定都經過 v3 的檢定（rules.pipeline 預設 test=True），結果和 v2 不同。
和規則無關的部分（增量與 kmax、E1 判準、4A 每層件數、難案門檻、排除格子、分群 K）預期和 v2 完全相同，最後逐欄比對。

以下為 v2 原說明。WP4 門檻敏感度：依決策紀錄 v2 V7 事先寫定的網格，換門檻後主要結論是否改變。只用 2017–2022、方案 B。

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

【數字依據補充，2026-12-17】替「研究者自己選的數字」補敏感度依據（標準在執行前寫定，沿用 V7）：
  ④ 4A 每層最少件數掃描 1／5／10／20／30／50／75／100／150／200／300 → threshold_4A_minscan.csv
       標準：10–100 之間四組比較方向不變、與 30 的差距 < 1 個百分點。
     另檢查比例的常用條件「贏、輸件數各 ≥ 10」→ threshold_4A_win_loss_10.csv（描述，不設通過標準；2026-12-17 經討論加做）
  ⑤ E4 父條件預期件數 5／**10**／20；E5 每年最少件數 50／**100**／200；E5 容許例外年數 0／**1**／2 → threshold_E4E5.csv
       標準同 V7 ②③：前 50 名 Jaccard ≥ 0.7；仍符合新門檻的正式規則 ≥ 90% 仍入選（完全或近似相同）。
  ⑥ E1 選 mmin 的判準：同向且明顯 70／**80**／90%、方向相反 5／**7**／10% → threshold_E1_criteria.csv；標準：mmin 仍為 300。
     E1 選 kmax 的「新資訊比例 ≥ 5%」：列出能得到相同 kmax 的比例範圍（不重算，讀 E1_length.csv）→ threshold_kmax_pct_range.csv
  ⑦ 分群 K 的判準 ARI ≥ 0.7／**0.8**／0.9（4A 結果分布分群、4B 配置類型）→ threshold_cluster_K.csv；標準：K 不變。
  有公認出處的慣例（95% 信賴區間、預期 ≥ 5、加 0.5、傾向分數切 5 組）直接採用，不做敏感度。

輸入：../experiments/conditions/B_find|B_select|main.parquet（10）、../experiments/plan_B/E5_rule_eval.csv（50）、cases_M（經 load_cases）
輸出：../robustness/ 下 threshold_rules.csv、threshold_kmax.csv（各增量的 kmax）、threshold_kmax_detail.csv（各增量 × 條件長度 × 代理的新資訊比例）、
      threshold_lift_grid.csv（Lift 擴充網格，事後加做）、threshold_kmax_relative.csv（以 1.5 倍為新資訊標準，事後加做）、
      threshold_4A.csv、threshold_hard_case.csv、excluded_cells.csv、
      excluded_by_cause.csv、threshold_rule_sets.parquet（每個設定的規則清單）、
      threshold_4A_minscan.csv、threshold_4A_win_loss_10.csv、threshold_E4E5.csv、threshold_E1_criteria.csv、threshold_kmax_pct_range.csv、threshold_cluster_K.csv（數字依據補充）
執行：python3 84_threshold_sensitivity.py
"""
import numpy as np, pandas as pd
from common import ROOT, MAIN, STRATA, CONTRASTS, load_cases, load_segments, outcome_flags, strat_est, Checks, write_csv, read_csv, same_as_v2
from rules import FEAT, metrics, redundancy, length_table, choose_kmax, choose_mmin, base_of, pipeline, drop_feature, yearly_E5, jaccard, strong, select_E4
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
    lt = length_table(C, inc_pp=inc, min_n=100)
    det.append(lt.assign(increment_pp=inc * 100))
    rows.append({"increment_pp": inc * 100, "in_V7_grid": inc in INC_V7, "kmax": choose_kmax(lt),
                 **{f"k{k}_max_pct": lt.query("k == @k").pct.max() for k in range(2, 7)}})
kk = write_csv(pd.DataFrame(rows).round(2), O / "threshold_kmax_n100.csv")
write_csv(pd.concat(det, ignore_index=True), O / "threshold_kmax_detail_n100.csv")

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
write_csv(kr, O / "threshold_kmax_relative_n100.csv")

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


# ==================== 數字依據補充（2026-12-17；標準見檔頭 ④–⑦） ====================
# ④ 4A 每層最少件數掃描
rows = []
for mn in [1, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300]:
    for nm, fix, a, c, y1, y2 in CONTRASTS:
        for y, d in [(y1, "全勝"), (y2, "至少部分勝訴")]:
            rows.append({"min_per_stratum": mn, "contrast": nm, "definition": d, **strat_est(J, a, c, y, "cell", mn=mn)})
ms = pd.DataFrame(rows)
ms["diff_vs_30_pp"] = [(r.adj_diff - base4[(r.contrast, r.definition)]) * 100 for r in ms.itertuples()]
ms["same_sign_as_30"] = [np.sign(r.adj_diff) == np.sign(base4[(r.contrast, r.definition)]) for r in ms.itertuples()]
ms = write_csv(ms.round(6), O / "threshold_4A_minscan.csv")
flat = ms[ms.min_per_stratum.between(10, 100)]
minscan_pass = bool(flat.same_sign_as_30.all() and (flat.diff_vs_30_pp.abs() < 1).all())

# ④b 比例的常用條件：贏、輸件數各 ≥ 10（np ≥ 10 且 n(1−p) ≥ 10）
#     (1) 主設定（每組 ≥ 30 件）的合格層中，兩組都符合此條件的層占多少（層數與有律師組權重）；
#     (2) 改用「兩組贏、輸各 ≥ 10」篩選層（不設件數門檻）時的調整後差距，與主設定比較。
rows = []
for nm, fix, a, c, y1, y2 in CONTRASTS:
    for y, d in [(y1, "全勝"), (y2, "至少部分勝訴")]:
        g = J[J.quadrant.isin([a, c])].groupby(["cell", "quadrant"])[y].agg(["sum", "count"]).unstack("quadrant")
        na, nc = g[("count", a)].fillna(0), g[("count", c)].fillna(0); sa, sc = g[("sum", a)].fillna(0), g[("sum", c)].fillna(0)
        ok30 = (na >= 30) & (nc >= 30)
        okp = (sa >= 10) & (na - sa >= 10) & (sc >= 10) & (nc - sc >= 10)
        both = ok30 & okp
        pa, pc = sa / na.replace(0, np.nan), sc / nc.replace(0, np.nan)
        est = lambda m: float(((pa - pc)[m] * na[m]).sum() / na[m].sum())
        rows.append({"contrast": nm, "definition": d, "n_strata_30": int(ok30.sum()), "n_strata_30_and_10": int(both.sum()),
                     "strata_pct": both.sum() / ok30.sum() * 100, "weight_pct": na[both].sum() / na[ok30].sum() * 100,
                     "adj_diff_30": est(ok30), "adj_diff_win_loss_10": est(okp), "n_strata_win_loss_10": int(okp.sum()),
                     "coverage_win_loss_10": na[okp].sum() / (J.quadrant == a).sum() * 100})
wl = pd.DataFrame(rows); wl["diff_pp"] = (wl.adj_diff_win_loss_10 - wl.adj_diff_30) * 100
wl["same_sign"] = np.sign(wl.adj_diff_win_loss_10) == np.sign(wl.adj_diff_30)
wl = write_csv(wl.round(6), O / "threshold_4A_win_loss_10.csv")

# ⑤ E4 父條件預期、E5 每年最少件數與容許例外年數
P0, D0, _ = pipeline(fc0, sc0, NZf)


def compare(S, name, param, value, elig):
    rob = S[S.robust]; m = matched(formal, rob); top = key(S.nlargest(50, "conservative"))
    return {"setting": name, "param": param, "value": value, "n_selected": len(S), "n_robust": len(rob),
            "top50_jaccard": len(top & top0) / len(top | top0), "formal_exact_or_similar_pct": (m >= 1).mean() * 100,
            "formal_eligible": int(elig.sum()), "formal_eligible_exact_or_similar_pct": (m[elig] >= 1).mean() * 100 if elig.any() else np.nan}


rows = []
for ep in [5, 10, 20]:
    R, _, _ = select_E4(D0, NZf, sec="sel_", e_parent_min=ep); S = R.merge(yearly_E5(R, M), on="rule_id")
    rows.append(compare(S, f"父條件預期 ≥ {ep}", "e_parent_min", ep, (formal.e_parent >= ep).to_numpy()))
mainR = main.drop(columns=[c for c in ["years_valid", "years_same", "yearly_ratio_min", "yearly_ratio_max", "yearly", "robust", "setting"] if c in main])
for mn in [50, 100, 200]:
    S = mainR.merge(yearly_E5(mainR, M, min_year_n=mn), on="rule_id")
    rows.append(compare(S, f"每年最少 {mn} 件", "min_year_n", mn, np.ones(len(formal), bool)))
ys0 = main[["rule_id", "years_valid", "years_same"]]
for ex in [0, 1, 2]:
    S = main.copy(); S["robust"] = (S.years_valid > 0) & (S.years_same >= S.years_valid - ex)
    el = (formal.years_same >= formal.years_valid - ex).to_numpy()
    rows.append(compare(S, f"容許 {ex} 年例外", "exceptions", ex, el))
e45 = pd.DataFrame(rows)
e45["pass_top50"] = e45.top50_jaccard >= .7; e45["pass_formal"] = e45.formal_eligible_exact_or_similar_pct >= 90
e45 = write_csv(e45.round(4), O / "threshold_E4E5.csv")

# ⑥ E1 判準：mmin 用的 80%／7%；kmax 用的 5%
st_b = read_csv(X / "E0_E1/E1_stability.csv", dtype={"target": str}); st_b = st_b[st_b.plan == "B"]
st_b["n_bin"] = pd.Categorical(st_b.n_bin, categories=["30–99", "100–299", "300–999", "1000–2999", "≥3000"], ordered=True)
rows = [{"same_pct": sp, "reversed_pct": rp, "mmin": choose_mmin(st_b, same=sp, rev=rp)} for sp in [70, 80, 90] for rp in [5, 7, 10]]
e1c = write_csv(pd.DataFrame(rows), O / "threshold_E1_criteria.csv")
lt_b = read_csv(X / "E0_E1/E1_length_n100.csv", dtype={"target": str}); lt_b = lt_b[lt_b.plan == "B"]
mx = lt_b.groupby("k").pct.max()
kpr = write_csv(pd.DataFrame({"k": mx.index.astype(int), "max_pct_01_10": mx.values}), O / "threshold_kmax_pct_range_n100.csv")
k3, k4 = float(mx.loc[3]), float(mx.loc[4])          # 新資訊比例門檻落在 (k4, k3] 之間時，kmax 都是 3

# ⑦ 分群 K 的 ARI 門檻
rows = []
for src, f, col in [("4A 結果分布分群", ROOT / "stage4A/cluster_k_selection.csv", "ARI"), ("4B 配置類型", ROOT / "stage4B/typology_k_selection.csv", "ARI_B_halves")]:
    ks = read_csv(f)
    for thr in [.7, .8, .9]:
        ok = ks[ks[col] >= thr]
        rows.append({"source": src, "ari_threshold": thr, "K": int(ok.K.max()) if len(ok) else int(ks.loc[ks[col].idxmax(), "K"]),
                     "fallback_max_ari": not len(ok), "K_main": int(ks[ks.chosen].K.iloc[0])})
ck_K = pd.DataFrame(rows); ck_K["same_as_main"] = ck_K.K == ck_K.K_main
ck_K = write_csv(ck_K, O / "threshold_cluster_K.csv")

print(wl.round(3).to_string(index=False))
print("④ 10–100 之間方向不變且與 30 差 < 1 個百分點：", minscan_pass, "；最大差", round(flat.diff_vs_30_pp.abs().max(), 2))
print(ms[ms.definition == "全勝"].pivot_table(index="min_per_stratum", columns="contrast", values="adj_diff").mul(100).round(1).to_string())
print(e45.to_string(index=False)); print(e1c.to_string(index=False)); print(f"kmax 新資訊比例：k3 {k3}%、k4 {k4}%"); print(ck_K.to_string(index=False))

# ---------- 一致性檢查 ----------
ck = Checks()
ck.ok("只用 2017–2022", (M.period == MAIN).all())
NR = int(MAINSET.robust.sum())
ck.ok(f"主設定＝v3 方案 B（{len(MAINSET)} 條精選、{NR} 條逐年穩健，rule_id 相同）",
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
ck.ok(f"Lift 擴充網格：1.5 的結果＝主設定（{NR} 條、Jaccard 1）", int(lg[lg.lift == 1.5].n_robust.iloc[0]) == NR and lg[lg.lift == 1.5].top50_jaccard.iloc[0] == 1)
ck.ok("④ 每層最少 30 件的掃描結果＝threshold_4A.csv 的 30", np.allclose(ms[ms.min_per_stratum == 30].adj_diff.to_numpy(), t4[t4.min_per_stratum == 30].adj_diff.to_numpy(), atol=1e-6))
ck.ok("④b 每組 ≥ 30 的合格層數＝threshold_4A.csv 的層數", all(int(wl[(wl.contrast == r.contrast) & (wl.definition == r.definition)].n_strata_30.iloc[0]) == r.n_strata for r in t4[t4.min_per_stratum == 30].itertuples()))
ck.ok(f"⑤ 主設定（預期 ≥ 10、每年 ≥ 100、容許 1 年）＝{NR} 條逐年穩健", all(int(e45[(e45.param == p_) & (e45.value == v_)].n_robust.iloc[0]) == NR
                                                     for p_, v_ in [("e_parent_min", 10), ("min_year_n", 100), ("exceptions", 1)]))
ck.ok("⑥ 判準 80%／7% 選出 mmin＝300（同 WP2）", int(e1c[(e1c.same_pct == 80) & (e1c.reversed_pct == 7)].mmin.iloc[0]) == 300)
ck.ok("⑥ 新資訊比例 5% 落在 k4 與 k3 之間（kmax＝3）", k4 < 5 <= k3)
ck.ok("⑦ ARI 0.8 選出的 K＝各報告採用的 K", ck_K[ck_K.ari_threshold == .8].same_as_main.all())
same_as_v2("robustness", ck, only={"threshold_4A.csv",
                                    "threshold_hard_case.csv", "excluded_cells.csv", "excluded_by_cause.csv", "threshold_4A_minscan.csv",
                                    "threshold_4A_win_loss_10.csv", "threshold_E1_criteria.csv", "threshold_cluster_K.csv"})
ck.report()
