"""v3 最終測試：在 2023–2025 檢驗 v3 凍結的規則。只能在 v3 第二次凍結（preregistration_v3.md 第 8 節雜湊）提交進 git 之後執行。

計算方式照 v2 60_final_test.py 的「規則」部分（v2 preregistration.md 第 4、5 節的 R1），v3 不重跑 4A（直接引用 v2）。
  R1（主要）：方案 B 凍結規則中，2023–2025 件數 ≥ 300 者，相對父條件與 2017–2022 同方向的比例 ≥ 80%
  另外描述：仍達 1.5 倍的比例、強度中位數、方案 A、v2 凍結規則（同一份測試資料，供附錄 D 並列）

輸入：../final_test/frozen_rules_v3_B.csv、frozen_rules_v3_A.csv、../../v2/final_test/frozen_rules_B.csv（並列用）、cases_M（含 2023–2025）
輸出：../final_test/ 下 test_rules.csv、test_rules_summary.csv、verdict.csv、run_info.json
執行：python3 60_final_test.py                     正式測試（需先提交第二次凍結）
      python3 60_final_test.py --dry-run <資料夾>   演練：以方案 B 挑規律段（2017–2022）代替 2023–2025，不讀 2023–2025
"""
import sys, json, hashlib, subprocess, datetime
import numpy as np, pandas as pd
from pathlib import Path
from common import ROOT, V2, MAIN, EXT, load_cases, load_segments, Checks, write_csv, read_csv
from rules import FEAT, mask_of
FT = ROOT / "final_test"; PRE = ROOT / "docs" / "preregistration_v3.md"
DRY = len(sys.argv) > 1 and sys.argv[1] == "--dry-run"
OUT = Path(sys.argv[2]) if DRY else FT; OUT.mkdir(parents=True, exist_ok=True)
FEAT6 = [c for _, c in FEAT]; STRONG, RULE_MIN_N, PASS_SAME = 1.5, 300, 80.0
FROZEN = ["final_test/frozen_rules_v3_B.csv", "final_test/frozen_rules_v3_A.csv", "code/60_final_test.py", "code/common.py", "code/rules.py"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------- 0. 核對：第二次凍結已提交、雜湊相符 ----------
def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


pre = PRE.read_text(encoding="utf-8") if PRE.exists() else ""
hash_ok = {f: ((ROOT / f).exists() and sha(ROOT / f) in pre) for f in FROZEN}
info = {"mode": "dry-run" if DRY else "final", "time": datetime.datetime.now().isoformat(timespec="seconds"), "hash_ok": hash_ok}
if not DRY:
    tracked = git("ls-files", "--", "docs/preregistration_v3.md") != ""
    clean = git("status", "--porcelain", "--", "docs/preregistration_v3.md", *FROZEN) == ""
    info.update({"preregistration_commit": git("log", "-1", "--format=%H %cI", "--", "docs/preregistration_v3.md"), "tracked": tracked, "clean": clean})
    if not (tracked and clean and all(hash_ok.values())):
        print(json.dumps(info, ensure_ascii=False, indent=1)); sys.exit("停止：第二次凍結尚未提交、有未提交的修改，或雜湊不符。")
print(json.dumps(info, ensure_ascii=False, indent=1))

# ---------- 1. 資料 ----------
COLS = ["case_id", "end_year", "quadrant"] + FEAT6
if DRY:
    allm = load_cases(COLS).merge(load_segments("B"), on="case_id")
    T = allm[allm.segment == "select"].copy()                       # 演練：挑規律段當考卷
else:
    allm = load_cases(COLS, include_test=True)
    T = allm[allm.period == EXT].copy()
for c in FEAT6: T[c] = T[c].astype(str)
base_t = T.quadrant.value_counts(normalize=True)


# ---------- 2. 規則（照 v2） ----------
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


FB = read_csv(FT / "frozen_rules_v3_B.csv", dtype={"target": str}); FA = read_csv(FT / "frozen_rules_v3_A.csv", dtype={"target": str})
F2 = read_csv(V2 / "final_test/frozen_rules_B.csv", dtype={"target": str})
tr = pd.concat([test_rules(FB, "v3 B（主要）"), test_rules(FA, "v3 A（敏感度）"), test_rules(F2, "v2 B（並列）")], ignore_index=True)
write_csv(tr.round(5), OUT / "test_rules.csv")
rows = []
for (s, grp), g in [((s, "全部"), g) for s, g in tr.groupby("set", sort=False)] + [((s, f"{t}｜{k}"), g) for (s, t, k), g in tr.groupby(["set", "target", "類型"], sort=False)]:
    e = g[g.enough]
    rows.append({"set": s, "group": grp, "n_frozen": len(g), "n_enough": len(e), "n_insufficient": int((~g.enough).sum()),
                 "same_direction_pct": e.same_direction.mean() * 100 if len(e) else np.nan, "still_strong_pct": e.still_strong.mean() * 100 if len(e) else np.nan,
                 "median_abs_log_ratio": np.median(np.abs(np.log(e.test_lift_vs_parent))) if len(e) else np.nan,
                 "median_ratio_strength": float(np.exp(np.median(np.abs(np.log(e.test_lift_vs_parent))))) if len(e) else np.nan})
rs = write_csv(pd.DataFrame(rows).round(3), OUT / "test_rules_summary.csv")

b_all = rs[(rs.set == "v3 B（主要）") & (rs.group == "全部")].iloc[0]
V = [{"criterion": "R1 規則同方向", "rule": f"v3 方案 B 件數 ≥ {RULE_MIN_N} 的凍結規則中，同方向 ≥ {PASS_SAME:.0f}%",
      "value": f"{b_all.same_direction_pct:.1f}%（{int(b_all.n_enough)} 條；件數不足 {int(b_all.n_insufficient)} 條）", "pass": bool(b_all.same_direction_pct >= PASS_SAME)}]
verdict = write_csv(pd.DataFrame(V), OUT / "verdict.csv")
info.update({"n_test_M": len(T), "years": sorted(int(y) for y in T.end_year.unique())})
(OUT / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")

pd.set_option("display.width", 220)
print(rs[rs.group == "全部"].to_string(index=False)); print(verdict.to_string(index=False))

ck = Checks()
ck.ok("凍結檔案雜湊全部相符" + ("（演練：第二次凍結尚未產生時略過）" if DRY and not all(hash_ok.values()) else ""), all(hash_ok.values()) or DRY)
ck.ok("考卷年份正確", (T.end_year.between(2023, 2025).all() if not DRY else (T.segment == "select").all() and T.end_year.max() <= 2022))
ck.ok("規則：每條凍結規則都有結果", len(tr) == len(FB) + len(FA) + len(F2))
v2rows = tr[tr.set == "v2 B（並列）"]
if not DRY:
    v2t = read_csv(V2 / "final_test/test_rules.csv", dtype={"target": str}); v2t = v2t[v2t.set == "B（主要）"]
    # v2 存檔時四捨五入到小數第 5 位，所以比對前先用同樣的方式四捨五入（2026-12-18 修正：原本直接比未四捨五入的值，誤判為不同）
    x = v2rows.sort_values("rule_id").reset_index(drop=True); y = v2t.sort_values("rule_id").reset_index(drop=True)
    ck.ok("v2 凍結規則在同一份測試資料的結果＝v2 最終測試（重現性）",
          (x.rule_id == y.rule_id).all() and np.array_equal(x.test_lift_vs_parent.round(5).to_numpy(), y.test_lift_vs_parent.to_numpy())
          and all((x[c] == y[c]).all() for c in ["test_n_z", "test_o", "enough", "same_direction", "still_strong"]))
ck.report()
