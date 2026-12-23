"""律師代理規則 dashboard：從 v3 結果檔整理資料，寫成一個離線可開的網頁。
輸入：experiments/plan_B/、experiments/conditions/B_find.parquet、final_test/test_rules.csv、post_test/、stage4A/、report/draft/09_appendix.md、v1 的 data/cases_M.parquet（只讀）
輸出：dashboard/index.html（只有統計數字，沒有個別案件）
執行：python3 -B dashboard/build_dashboard.py（從任何目錄都可以）"""
import sys, json, re
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / "code"))
import numpy as np, pandas as pd
from common import ROOT, V1, read_csv
E = read_csv(ROOT / "experiments/plan_B/E5_rule_eval.csv", dtype={"target": str}); E = E[E.robust]
T = read_csv(ROOT / "final_test/test_rules.csv", dtype={"target": str}); T = T[T.set == "v3 B（主要）"].set_index("rule_id"); F = read_csv(ROOT / "post_test/rules_test_fisher.csv").set_index("rule_id")
G = pd.read_parquet(ROOT / "experiments/conditions/B_find.parquet").set_index("condition"); P = pd.read_parquet(ROOT / "experiments/plan_B/E3_rules.parquet"); P["target"] = P.target.astype(str).str.zfill(2); P = P.set_index(["condition", "target"]).sel_p_holm
core = {(m[0], m[1]) for m in re.findall(r"^\| \d+ \| ([^|]+) \| (01|10) \|.*✓ \|$", (ROOT / "report/draft/09_appendix.md").read_text(encoding="utf-8"), re.M)}
C = {"案由": "cause_group", "金額": "amount_bin", "程序": "procedure", "專業": "specialty", "法院類型": "court_type", "法院": "court"}; M = pd.read_parquet(ROOT / "data/cases_M.parquet", columns=["end_year", "quadrant"] + list(C.values())); V = {k: M[c].astype(str).to_numpy() for k, c in C.items()}; yr = M.end_year.to_numpy() - 2017; memo = {}
def mask(c):
    if c not in memo:
        m = np.ones(len(M), bool)
        if c != "全部案件":
            for x in c.split(" & "): k, v = x.split("=", 1); m &= V[k] == v
        memo[c] = m
    return memo[c]
def name(c, s="＝"): return re.sub(r"(\d)([萬])", r"\1 \2", c.replace("=", s).replace(" & ", " ∧ "))
rows = []
for r in E.itertuples():
    t, z, p, y = T.loc[r.rule_id], mask(r.condition), mask(r.best_parent), (M.quadrant == r.target).to_numpy(); b = lambda m: np.bincount(yr[m], minlength=9); n, o = b(z), b(z & y); pp = b(p & y) / b(p)
    cn = re.sub(r"(\d)萬", r"\1 萬", r.condition.replace("=", "＝").replace(" & ", " ∧ ")); key = {re.sub(r"\s|到|–|-", "", k): k for k, _ in core}; ck = (re.sub(r"\s|到|–|-", "", cn), r.target); g = G.loc[r.condition]
    st = "件數不足" if not t.enough else "反轉" if not t.same_direction else "仍明顯" if t.still_strong else "變弱"
    rows.append(dict(id=r.rule_id.replace("⇒", "-"), c=cn, t=r.target, pa=name(r.best_parent), n=int(r.n_z), l=round(r.lift, 2), f=round(r.lift_vs_parent, 2), s=round(r.sel_lift_vs_parent, 2), e=round(float(t.test_lift_vs_parent), 2), en=int(t.test_n_z), st=st, ok=bool(F.holm_pass.get(r.rule_id, False)), h=f"{P[(r.condition, r.target)]:.1e}",
                     k=any(re.sub(r"\s|到|–|-", "", a) == ck[0] and b_ == r.target for a, b_ in core), q=[int(g[f"n{x}"]) for x in ("00", "01", "10", "11")], y=[round(float(v), 2) for v in (o + .5) / (n * pp + .5)]))
tri = read_csv(ROOT / "stage4A/triangulation.csv"); tri = tri[tri.definition == "全勝"]; bal = read_csv(ROOT / "stage4A/strata_balance.csv"); K = ["q01−q00", "q11−q10", "q10−q00", "q11−q01"]; NM = ["不分類，直接比較", "案由、金額、程序都相同", "由資料挑選特徵", "判決結局相似", "請律師的機率相近", "用決策樹分類"]
g2 = lambda d, v, s: [round(float(d[(d.contrast == k) & (d.strategy == s)][v].iloc[0]), 4) for k in K]
q2 = [dict(n=NM[i], d=[round(x * 100, 1) for x in g2(tri, "adj_diff", f"S{i}")], b=[round(x, 2) for x in g2(bal, "max_abs_smd", f"S{i}")], k=[int(x) for x in g2(tri, "n_strata", f"S{i}")]) for i in range(6)]
nu = read_csv(ROOT / "post_test/rules_test_null.csv").same_direction_pct; en = [r for r in rows if r["st"] != "件數不足"]
su = dict(rules=len(rows), tested=len(en), same=sum(r["st"] != "反轉" for r in en), strong=sum(r["st"] == "仍明顯" for r in en), passed=sum(r["ok"] for r in en), core=sum(r["k"] for r in rows), nullmax=round(float(nu.max()), 1))
assert su == dict(rules=122, tested=120, same=117, strong=95, passed=113, core=101, nullmax=69.2), su
payload = json.dumps(dict(sum=su, rules=rows, q2=q2), ensure_ascii=False, separators=(",", ":"))
(HERE / "index.html").write_text((HERE / "template.html").read_text(encoding="utf-8").replace("@@DATA@@", payload), encoding="utf-8")
print(su); print("ALL PASS")
