"""v1、v2、v3 比較（報告附錄 D）：各階段規則數、v2 與 v3 名單重疊、v2 規則沒有進入 v3 的原因、最終測試與置換檢定並列。

三版的數字並列供參考，但驗證設計不同，不比較好壞。v1 形成規則時已使用 2023–2025，所以 v1 沒有最終測試數字。

輸入：v3 與 v2 的 experiments/plan_B/E3_rules.parquet、E4_selected_rules.csv、E5_rule_eval.csv、robustness/seed/core_rules.csv、
      robustness/permutation_summary.csv、v3 final_test/test_rules.csv、test_rules_summary.csv、v2 final_test/test_rules.csv
輸出：../robustness/compare_stages.csv      各階段規則數（v1、v2、v3 並列）
      ../robustness/compare_overlap.csv     v2 與 v3 逐年穩健規則的重疊
      ../robustness/compare_v2_dropped.csv  v2 逐年穩健規則沒有進入 v3 的原因（逐條）
      ../robustness/compare_dropped_reason.csv  上表的原因統計與件數分布
執行：python3 89_v2_v3_compare.py（需先跑完 60、85、87）
"""
import numpy as np, pandas as pd
from common import ROOT, V1, V2, Checks, write_csv, read_csv
O = ROOT / "robustness"; O.mkdir(exist_ok=True)
SEG = "挑規律段"
rd = lambda base, f, **kw: (pd.read_parquet(base / f) if f.endswith(".parquet") else read_csv(base / f, dtype={"target": str}, **kw))
E3 = {v: rd(b, "experiments/plan_B/E3_rules.parquet") for v, b in [("v2", V2), ("v3", ROOT)]}
E4 = {v: rd(b, "experiments/plan_B/E4_selected_rules.csv") for v, b in [("v2", V2), ("v3", ROOT)]}
E5 = {v: rd(b, "experiments/plan_B/E5_rule_eval.csv") for v, b in [("v2", V2), ("v3", ROOT)]}
CORE = {v: rd(b, "robustness/seed/core_rules.csv") for v, b in [("v2", V2), ("v3", ROOT)]}
PERM = {v: rd(b, "robustness/permutation_summary.csv") for v, b in [("v2", V2), ("v3", ROOT)]}
TS = read_csv(ROOT / "final_test/test_rules_summary.csv"); TS = TS[TS.group == "全部"].set_index("set")
key = lambda d: set(zip(d.condition, d.target))


# ---------- 1. 各階段規則數 ----------
def family(D):
    return ~D.redundant & (D.strength != "近獨立") & D.novel_vs_parent & D.sel_enough


def perm_mean(p):
    r = p[(p["null"] == "全體打亂") & (p.metric == "n_selected")].iloc[0]
    return r.null_mean, r.actual


rows = []
for v in ["v2", "v3"]:
    D = E3[v]; fam = family(D); rob = E5[v][E5[v].robust]; pm, act = perm_mean(PERM[v])
    t = TS.loc["v2 B（並列）" if v == "v2" else "v3 B（主要）"]
    rows.append({"version": v, "candidates": len(D), "checked_in_select": int(fam.sum()),
                 "passed_select": int((D.value_class == "有研究價值").sum()), "e4_selected": len(E4[v]), "e5_robust": len(rob),
                 "e5_conditions": rob.condition.nunique(), "core_5_seeds": int(CORE[v].core.sum()),
                 "test_n_enough": int(t.n_enough), "test_same_direction_pct": t.same_direction_pct, "test_still_strong_pct": t.still_strong_pct,
                 "test_median_strength": t.median_ratio_strength, "perm_actual_selected": act, "perm_null_mean_selected": pm,
                 "perm_false_share_pct": pm / act * 100})
v1rob = read_csv(V1 / "results/規則評估表.csv", dtype={"target": str})
rows.insert(0, {"version": "v1", "candidates": np.nan, "checked_in_select": np.nan, "passed_select": np.nan, "e4_selected": len(v1rob),
                "e5_robust": int(v1rob.逐年穩定.isin(["每年同方向", "僅一年例外"]).sum()), "e5_conditions": v1rob.condition.nunique()})
ST = write_csv(pd.DataFrame(rows).round(3), O / "compare_stages.csv")

# ---------- 2. v2 與 v3 逐年穩健規則的重疊 ----------
r2, r3 = E5["v2"][E5["v2"].robust], E5["v3"][E5["v3"].robust]
k2, k3 = key(r2), key(r3)
OV = write_csv(pd.DataFrame([{"both": len(k2 & k3), "only_v2": len(k2 - k3), "only_v3": len(k3 - k2), "v2_total": len(k2), "v3_total": len(k3)}]),
               O / "compare_overlap.csv")

# ---------- 3. v2 規則沒有進入 v3 的原因 ----------
D3 = E3["v3"].assign(rid=lambda d: d.z_id + "⇒" + d.target).set_index(["condition", "target"])
in4, in5 = key(E4["v3"]), k3
out = []
for r in r2.itertuples():
    k_ = (r.condition, r.target)
    if k_ in in5: continue
    d = D3.loc[k_]
    if d.value_class == f"明顯且有新資訊（{SEG}未通過檢定）": reason = "挑規律段未通過 Fisher＋Holm"
    elif k_ not in in4: reason = "通過檢定，但 E4 合併時由其他規則代表"
    else: reason = "進入 E4，但 E5 逐年不穩健"
    out.append({"rule_id_v2": r.rule_id, "condition": r.condition, "target": r.target, "類型": r.類型, "k": r.k, "n_z": r.n_z, "sel_n_z": r.sel_n_z,
                "lift_vs_parent": r.lift_vs_parent, "sel_lift_vs_parent": r.sel_lift_vs_parent, "sel_p": d.sel_p, "sel_p_holm": d.sel_p_holm,
                "sel_bh_pass": bool(d.sel_bh_pass), "reason": reason})
DR = write_csv(pd.DataFrame(out).round(6), O / "compare_v2_dropped.csv")
bins = [300, 500, 1000, 3000, np.inf]; labs = ["300–499", "500–999", "1000–2999", "≥3000"]
kept = r2[r2.apply(lambda r: (r.condition, r.target) in in5, axis=1)]
rs = []
for lab, lo, hi in zip(labs, bins[:-1], bins[1:]):
    a = DR[(DR.sel_n_z >= lo) & (DR.sel_n_z < hi)]; b = kept[(kept.sel_n_z >= lo) & (kept.sel_n_z < hi)]
    rs.append({"select_n_z": lab, "v2_rules": len(a) + len(b), "kept_in_v3": len(b), "dropped": len(a),
               "dropped_by_test": int((a.reason == "挑規律段未通過 Fisher＋Holm").sum())})
REA = write_csv(pd.concat([DR.reason.value_counts().rename_axis("reason").reset_index(name="n").assign(table="原因"),
                           pd.DataFrame(rs).assign(table="挑規律段件數")], ignore_index=True), O / "compare_dropped_reason.csv")

pd.set_option("display.width", 250)
print(ST.T.to_string()); print(OV.to_string(index=False)); print(DR.reason.value_counts().to_string()); print(pd.DataFrame(rs).to_string(index=False))

# ---------- 4. 一致性檢查 ----------
ck = Checks()
ck.ok("v3 逐年穩健規則＝60 測試的 v3 名單", len(r3) == int(TS.loc["v3 B（主要）"].n_frozen))
ck.ok("v2 逐年穩健規則 220 條＝60 測試的 v2 並列名單", len(r2) == 220 == int(TS.loc["v2 B（並列）"].n_frozen))
ck.ok("v2 規則 = 兩版都有 + 只在 v2", OV.both.iloc[0] + OV.only_v2.iloc[0] == len(r2) == len(DR) + OV.both.iloc[0])
x = read_csv(ROOT / "final_test/test_rules.csv", dtype={"target": str}); x = x[x.set == "v2 B（並列）"].sort_values("rule_id").reset_index(drop=True)
y = read_csv(V2 / "final_test/test_rules.csv", dtype={"target": str}); y = y[y.set == "B（主要）"].sort_values("rule_id").reset_index(drop=True)
ck.ok("v2 規則在同一份測試資料的結果＝v2 最終測試（雙方存檔值逐欄相同）",
      (x.rule_id == y.rule_id).all() and all((x[c] == y[c]).all() for c in ["test_n_z", "test_o", "test_lift_vs_parent", "enough", "same_direction", "still_strong"]))
ck.report()
