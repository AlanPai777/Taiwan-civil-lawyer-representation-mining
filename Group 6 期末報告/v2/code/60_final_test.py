"""WP5 最終測試：在 2023–2025 檢驗凍結的規則與 4A 結論。只能在凍結文件提交進 git 之後執行一次。

本程式在凍結前寫好，SHA-256 記在 ../docs/preregistration.md；執行時先核對所有凍結檔案的雜湊，任何一個不符就停止。
計算方式與通過標準見 preregistration.md（決策紀錄 v2 V8 的定案版）：
  R1（主要）：方案 B 凍結規則中，2023–2025 件數 ≥ 300 者，相對父條件與 2017–2022 同方向的比例 ≥ 80%
  4A-被告端：10 vs 00、11 vs 01（主分層、全勝）調整後差距與 2017–2022 同方向，且 ≥ 10 個百分點
  4A-原告端：01 vs 00、11 vs 10（主分層、全勝）調整後差距的絕對值 ≤ 5 個百分點
  其餘（方案 A、仍達 1.5 倍的比例、其他分層、至少部分勝訴、完整結局、難案、v1 規則）只描述，不判定通過與否。

輸入：../final_test/frozen_*.csv、../stage4A/cluster_cells.csv、../data/segments.parquet、cases_M（含 2023–2025，include_test=True）
輸出：../final_test/ 下 test_rules.csv、test_rules_summary.csv、test_4A.csv、test_multiclass.csv、test_hard_case.csv、verdict.csv、run_info.json
執行：python3 60_final_test.py                     正式測試（需先提交凍結文件）
      python3 60_final_test.py --dry-run <資料夾>   演練：以方案 B 挑規律段（2017–2022）代替 2023–2025，結果寫到指定資料夾，不讀 2023–2025
"""
import sys, json, hashlib, subprocess, datetime
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from common import ROOT, V1, MAIN, EXT, STRATA, CONTRASTS, MIN_STRATUM, load_cases, load_segments, outcome_flags, strat_est, Checks, write_csv, read_csv
from rules import FEAT, Q, mask_of
CODE = ROOT / "code"; FT = ROOT / "final_test"; PRE = ROOT / "docs" / "preregistration.md"
DRY = len(sys.argv) > 1 and sys.argv[1] == "--dry-run"
OUT = Path(sys.argv[2]) if DRY else FT; OUT.mkdir(parents=True, exist_ok=True)
FEAT6 = [c for _, c in FEAT]; STRONG, RULE_MIN_N, PASS_SAME = 1.5, 300, 80.0
FROZEN = ["final_test/frozen_rules_B.csv", "final_test/frozen_rules_A.csv", "final_test/frozen_4A.csv", "final_test/frozen_difficulty.csv",
          "stage4A/cluster_cells.csv", "data/segments.parquet", "code/60_final_test.py", "code/common.py", "code/rules.py"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------- 0. 核對：凍結文件已提交、雜湊相符 ----------
def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


pre = PRE.read_text(encoding="utf-8") if PRE.exists() else ""
hash_ok = {f: (sha(ROOT / f) in pre) for f in FROZEN}
info = {"mode": "dry-run" if DRY else "final", "time": datetime.datetime.now().isoformat(timespec="seconds"), "hash_ok": hash_ok}
if not DRY:
    tracked = git("ls-files", "--", "docs/preregistration.md") != ""
    clean = git("status", "--porcelain", "--", "docs/preregistration.md", *FROZEN) == ""
    info.update({"preregistration_commit": git("log", "-1", "--format=%H %cI", "--", "docs/preregistration.md"), "tracked": tracked, "clean": clean})
    if not (tracked and clean and all(hash_ok.values())):
        print(json.dumps(info, ensure_ascii=False, indent=1)); sys.exit("停止：凍結文件尚未提交、有未提交的修改，或雜湊不符。")
print(json.dumps(info, ensure_ascii=False, indent=1))

# ---------- 1. 資料 ----------
COLS = ["case_id", "end_year", "quadrant", "in_Mj", "result", "termination_mode"] + FEAT6
if DRY:
    allm = load_cases(COLS).merge(load_segments("B"), on="case_id")
    T, MAINJ = allm[allm.segment == "select"].copy(), allm          # 演練：挑規律段當考卷
else:
    allm = load_cases(COLS, include_test=True).merge(load_segments("B"), on="case_id")
    T, MAINJ = allm[allm.period == EXT].copy(), allm[allm.period == MAIN].copy()
for c in FEAT6: T[c] = T[c].astype(str); MAINJ[c] = MAINJ[c].astype(str)
T["cell"] = T[STRATA].agg("|".join, axis=1)
TJ = outcome_flags(T[T.in_Mj]).reset_index(drop=True)
base_t = T.quadrant.value_counts(normalize=True)

# ---------- 2. 規則 ----------
def test_rules(R, label):
    cache = {}
    get = lambda c: cache.setdefault(c, mask_of(T, c))
    QQ = T.quadrant.to_numpy(); rows = []
    for r in R.itertuples():
        mz = get(r.condition); nz = int(mz.sum()); o = int((QQ[mz] == r.target).sum())
        if r.best_parent == "全部案件": pp_ = base_t.get(r.target, 0)
        else:
            mp = get(r.best_parent); pp_ = (QQ[mp] == r.target).mean() if mp.sum() else np.nan
        e_par = nz * pp_; ratio = (o + .5) / (e_par + .5) if nz else np.nan
        rows.append({"set": label, "rule_id": r.rule_id, "condition": r.condition, "target": r.target, "類型": r.類型, "best_parent": r.best_parent,
                     "frozen_lift_vs_parent": r.lift_vs_parent, "test_n_z": nz, "test_o": o, "test_e_parent": e_par, "test_lift_vs_parent": ratio,
                     "test_lift": o / (nz * base_t.get(r.target, np.nan)) if nz else np.nan, "enough": nz >= RULE_MIN_N,
                     "same_direction": bool((ratio > 1) == (r.lift_vs_parent > 1)) if nz else False,
                     "still_strong": bool(abs(np.log(ratio)) >= np.log(STRONG) and (ratio > 1) == (r.lift_vs_parent > 1)) if nz else False})
    return pd.DataFrame(rows)


FB, FA = read_csv(FT / "frozen_rules_B.csv", dtype={"target": str}), read_csv(FT / "frozen_rules_A.csv", dtype={"target": str})
v1 = read_csv(V1 / "results/規則評估表.csv", dtype={"target": str})
tr = pd.concat([test_rules(FB, "B（主要）"), test_rules(FA, "A（敏感度）"), test_rules(v1, "v1（非獨立，對照）")], ignore_index=True)
write_csv(tr.round(5), OUT / "test_rules.csv")
rows = []
for (s, grp), g in [((s, "全部"), g) for s, g in tr.groupby("set", sort=False)] + [((s, f"{t}｜{k}"), g) for (s, t, k), g in tr.groupby(["set", "target", "類型"], sort=False)]:
    e = g[g.enough]
    rows.append({"set": s, "group": grp, "n_frozen": len(g), "n_enough": len(e), "n_insufficient": int((~g.enough).sum()),
                 "same_direction_pct": e.same_direction.mean() * 100 if len(e) else np.nan, "still_strong_pct": e.still_strong.mean() * 100 if len(e) else np.nan,
                 "median_abs_log_ratio": np.median(np.abs(np.log(e.test_lift_vs_parent))) if len(e) else np.nan})
rs = write_csv(pd.DataFrame(rows).round(3), OUT / "test_rules_summary.csv")

# ---------- 3. 4A ----------
F4 = read_csv(FT / "frozen_4A.csv")
cells = read_csv(ROOT / "stage4A/cluster_cells.csv"); TJ["cell"] = TJ[STRATA].agg("|".join, axis=1)
TJ["S0"] = "all"; TJ["S1"] = TJ.cell; TJ["S2"] = TJ[["cause_group", "procedure", "specialty"]].agg("|".join, axis=1)
TJ["S3"] = TJ.cell.map(dict(zip(cells.cell, cells.cluster)))
# S5：用凍結的設定，在方案 B 找規律段的 00 案件重新配適預後樹（與 80 相同的資料與參數），再套到考卷
MJ = outcome_flags(MAINJ[MAINJ.in_Mj]).reset_index(drop=True)
XM = pd.get_dummies(MJ[FEAT6], prefix_sep="=").astype(np.uint8); f00 = ((MJ.quadrant == "00") & (MJ.segment == "find")).to_numpy()
fz = F4[F4.item == "tree"].iloc[0]
tree = DecisionTreeClassifier(max_depth=int(fz.depth), min_samples_leaf=int(fz.min_leaf), random_state=0).fit(XM[f00], MJ.result.to_numpy()[f00])
TJ["S5"] = tree.apply(pd.get_dummies(TJ[FEAT6], prefix_sep="=").astype(np.uint8).reindex(columns=XM.columns, fill_value=0))
# S4：在考卷內重新配適 propensity score（不用結果）
XP = pd.get_dummies(TJ[FEAT6 + ["end_year"]].astype(str), prefix_sep="=", drop_first=True).astype(np.float32)
for nm, fix, a, c, *_ in CONTRASTS:
    idx = TJ.index[TJ.quadrant.isin([a, c])]
    ps = LogisticRegression(alpha=1e-4, max_iter=3000).fit(XP.loc[idx], (TJ.loc[idx, "quadrant"] == a).astype(int)).predict_proba(XP.loc[idx])[:, 1]
    TJ.loc[idx, f"S4_{nm}"] = pd.qcut(pd.Series(ps, index=idx), 5, labels=False, duplicates="drop") + 1
rows = []
for nm, fix, a, c, y1, y2 in CONTRASTS:
    for y, d in [(y1, "全勝"), (y2, "至少部分勝訴")]:
        for s in ["S0", "S1", "S2", "S3", "S4", "S5"]:
            r = strat_est(TJ, a, c, y, f"S4_{nm}" if s == "S4" else s)
            fr = F4[(F4.item == "4A") & (F4.contrast == nm) & (F4.definition == d) & (F4.strategy == s)]
            rows.append({"contrast": nm, "definition": d, "strategy": s, **r, "frozen_adj_diff": fr.adj_diff.iloc[0] if len(fr) else np.nan})
t4 = pd.DataFrame(rows); t4["same_sign"] = np.sign(t4.adj_diff) == np.sign(t4.frozen_adj_diff)
write_csv(t4.round(6), OUT / "test_4A.csv")

# ---------- 4. 完整結局（M 層級，主分層加權；描述） ----------
T["outcome6"] = pd.Series(np.where(T.in_Mj, T.result, T.termination_mode), index=T.index).replace(
    {"實體判決": "撤回、和解、其他", "撤回": "撤回、和解、其他", "和解或調解": "撤回、和解、其他", "其他": "撤回、和解、其他"})
rows = []
for nm, fix, a, c, *_ in CONTRASTS:
    d = T[T.quadrant.isin([a, c])]; cnt = d.groupby(["cell", "quadrant"]).size().unstack(fill_value=0)
    ok = cnt.index[(cnt[a] >= MIN_STRATUM) & (cnt[c] >= MIN_STRATUM)]
    ea, ec = d[(d.quadrant == a) & d.cell.isin(ok)], d[(d.quadrant == c) & d.cell.isin(ok)]; w = ec.cell.map(cnt[a] / cnt[c])
    sa, sc_ = ea.outcome6.value_counts(normalize=True), w.groupby(ec.outcome6).sum() / w.sum()
    for o in ["原告勝訴", "勝敗互見", "原告敗訴", "裁定駁回", "移送管轄", "撤回、和解、其他"]:
        rows.append({"contrast": nm, "outcome": o, "pct_a": sa.get(o, 0) * 100, "pct_c_std": sc_.get(o, 0) * 100})
write_csv(pd.DataFrame(rows).round(4), OUT / "test_multiclass.csv")

# ---------- 5. 難案（凍結的難度標籤；描述） ----------
dif = read_csv(FT / "frozen_difficulty.csv")
dj = TJ.merge(dif[["cause_group", "amount_bin", "difficulty"]], on=["cause_group", "amount_bin"], how="inner"); dj["cell2"] = dj.cause_group + "|" + dj.amount_bin
rows = [{"difficulty": k, "contrast": nm, **strat_est(g, a, c, y, "cell2")} for k, g in dj.groupby("difficulty") for nm, fix, a, c, y, _ in [CONTRASTS[0], CONTRASTS[2]]]
write_csv(pd.DataFrame(rows).round(6), OUT / "test_hard_case.csv")

# ---------- 6. 判定（只對事先寫定的三項） ----------
s1 = t4[(t4.strategy == "S1") & (t4.definition == "全勝")].set_index("contrast")
b_all = rs[(rs.set == "B（主要）") & (rs.group == "全部")].iloc[0]
V = [{"criterion": "R1 規則同方向", "rule": f"方案 B 件數 ≥ {RULE_MIN_N} 的凍結規則中，同方向 ≥ {PASS_SAME:.0f}%",
      "value": f"{b_all.same_direction_pct:.1f}%（{int(b_all.n_enough)} 條；件數不足 {int(b_all.n_insufficient)} 條）", "pass": bool(b_all.same_direction_pct >= PASS_SAME)}]
for nm in ["q10−q00", "q11−q01"]:
    r = s1.loc[nm]
    V.append({"criterion": f"4A 被告端 {nm}", "rule": "主分層、全勝：與 2017–2022 同方向且 ≥ +10 個百分點",
              "value": f"{r.adj_diff * 100:+.1f}（2017–2022 {r.frozen_adj_diff * 100:+.1f}）", "pass": bool(r.same_sign and r.adj_diff >= .10)})
for nm in ["q01−q00", "q11−q10"]:
    r = s1.loc[nm]
    V.append({"criterion": f"4A 原告端 {nm}", "rule": "主分層、全勝：|調整後差距| ≤ 5 個百分點",
              "value": f"{r.adj_diff * 100:+.1f}（2017–2022 {r.frozen_adj_diff * 100:+.1f}）", "pass": bool(abs(r.adj_diff) <= .05)})
verdict = write_csv(pd.DataFrame(V), OUT / "verdict.csv")
info.update({"n_test_M": len(T), "n_test_Mj": len(TJ), "years": sorted(int(y) for y in T.end_year.unique())})
(OUT / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")

pd.set_option("display.width", 220)
print(rs.to_string(index=False)); print(t4[t4.strategy.isin(["S1"])].round(4).to_string(index=False)); print(verdict.to_string(index=False))

ck = Checks()
ck.ok("凍結檔案雜湊全部相符" + ("（演練：凍結文件尚未產生時略過）" if DRY and not pre else ""), all(hash_ok.values()) or (DRY and not pre))
ck.ok("考卷年份正確", (T.end_year.between(2023, 2025).all() if not DRY else (T.segment == "select").all() and T.end_year.max() <= 2022))
ck.ok("預後樹重新配適＝80 的樹（葉節點數）", tree.get_n_leaves() == int(fz.n_leaves))
ck.ok("規則：每條凍結規則都有結果", len(tr) == len(FB) + len(FA) + len(v1))
ck.report()
