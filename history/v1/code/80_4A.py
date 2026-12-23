"""階段 4A：司法結果比較（Mj）。固定對造代理狀態，比較另一方有無律師的結果比例；分層調整、Simpson's Paradox 檢查、穩健性、條件層級、難案假設。"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent; O = ROOT / "stage4A"
def csv(df, p): df.to_csv(p, index=False, encoding="utf-8-sig"); return df
MIN = 30
M = pd.read_parquet(ROOT / "data/cases_M.parquet")
J = M[M.in_Mj].copy()
J["原告全勝"] = J.result.eq("原告勝訴").astype(int); J["被告全勝"] = J.result.eq("原告敗訴").astype(int); J["勝敗互見"] = J.result.eq("勝敗互見").astype(int)
J["原告至少部分勝訴"] = J.result.isin(["原告勝訴", "勝敗互見"]).astype(int); J["被告至少部分勝訴"] = J.result.isin(["原告敗訴", "勝敗互見"]).astype(int)
CONTRASTS = [("q01−q00", "被告無律師", "01", "00", "原告全勝", "原告至少部分勝訴"), ("q11−q10", "被告有律師", "11", "10", "原告全勝", "原告至少部分勝訴"),
             ("q10−q00", "原告無律師", "10", "00", "被告全勝", "被告至少部分勝訴"), ("q11−q01", "原告有律師", "11", "01", "被告全勝", "被告至少部分勝訴")]
STRATA = ["cause_group", "amount_bin", "procedure"]
PER = {"main": "2017–2022", "ext": "2023–2025"}

def contrast(d, a, c, y, strata=STRATA, mn=MIN):
    da, dc = d[d.quadrant == a], d[d.quadrant == c]
    r = {"n_有律師組": len(da), "n_對照組": len(dc), "有律師組比例": da[y].mean(), "對照組比例": dc[y].mean()}
    r["原始差距"] = r["有律師組比例"] - r["對照組比例"]
    if not strata: return r
    g = d[d.quadrant.isin([a, c])].groupby(strata + ["quadrant"], observed=True)[y].agg(["sum", "count"]).unstack("quadrant")
    if ("count", a) not in g or ("count", c) not in g: return r
    na, nc = g[("count", a)].fillna(0), g[("count", c)].fillna(0)
    ok = (na >= mn) & (nc >= mn)
    pa, pc = g[("sum", a)] / na, g[("sum", c)] / nc; diff = (pa - pc)[ok]; w = na[ok]
    r["可比較層數"] = int(ok.sum()); r["涵蓋有律師組%"] = w.sum() / len(da) * 100
    r["調整後差距"] = (diff * w).sum() / w.sum()
    r["可比較層內原始差距"] = (g[("sum", a)][ok].sum() / w.sum()) - (g[("sum", c)][ok].sum() / nc[ok].sum())
    s0 = np.sign(r["原始差距"]); r["與原始同向的層（加權）%"] = (w[np.sign(diff) == s0].sum() / w.sum()) * 100
    r["與調整後同向的層（加權）%"] = (w[np.sign(diff) == np.sign(r["調整後差距"])].sum() / w.sum()) * 100
    r["Simpson反轉"] = bool(np.sign(r["原始差距"]) != np.sign(r["調整後差距"]) and abs(r["調整後差距"]) >= .01)
    return r

# 1–3 主分析與 Simpson 檢查
rows = []
for p, pn in PER.items():
    d = J[J.period == pn]
    for nm, fix, a, c, y, _ in CONTRASTS:
        for yy in [y, "勝敗互見"]:
            rows.append({"期間": pn, "比較": nm, "固定": fix, "結果": yy, **contrast(d, a, c, yy)})
main = pd.DataFrame(rows); csv(main.round(4), O / "4A_1_主比較.csv")
# 哪個特徵造成原始→調整的變化：單一特徵分層
rows = []
d = J[J.period == "2017–2022"]
for nm, fix, a, c, y, _ in CONTRASTS:
    for lab, st in [("不分層", []), ("只分案由", ["cause_group"]), ("只分金額", ["amount_bin"]), ("只分程序", ["procedure"]), ("只分法院", ["court"]),
                    ("案由×金額×程序（主）", STRATA), ("再加法院", STRATA + ["court"])]:
        r = contrast(d, a, c, y, st) if st else contrast(d, a, c, y, None)
        rows.append({"比較": nm, "結果": y, "分層": lab, "差距": r.get("調整後差距", r["原始差距"]), "涵蓋有律師組%": r.get("涵蓋有律師組%", 100.0)})
csv(pd.DataFrame(rows).round(4), O / "4A_2_分層方式.csv")
# 4 穩健性
VAR = {"主版本": lambda x: x, "排除反訴": lambda x: x[~x.has_counterclaim], "只含單一結果標籤": lambda x: x[~x.result_with_other_labels],
       "排除含其他專業": lambda x: x[x.specialty == "一般"]}
rows = []
for p, pn in PER.items():
    for vn, f in VAR.items():
        d = f(J[J.period == pn])
        for nm, fix, a, c, y, y2 in CONTRASTS:
            for defn, yy in [("全勝", y), ("至少部分勝訴", y2)]:
                r = contrast(d, a, c, yy)
                rows.append({"期間": pn, "版本": vn, "勝負定義": defn, "比較": nm, "原始差距": r["原始差距"], "調整後差距": r.get("調整後差距"), "涵蓋有律師組%": r.get("涵蓋有律師組%")})
    d = J[J.period == pn]
    for nm, fix, a, c, y, y2 in CONTRASTS:
        r = contrast(d, a, c, y, STRATA + ["court"])
        rows.append({"期間": pn, "版本": "分層再加法院", "勝負定義": "全勝", "比較": nm, "原始差距": r["原始差距"], "調整後差距": r.get("調整後差距"), "涵蓋有律師組%": r.get("涵蓋有律師組%")})
rob = csv(pd.DataFrame(rows).round(4), O / "4A_3_穩健性.csv")

# 5 條件層級（E5 主表的條件）
T = pd.read_parquet(ROOT / "results/四象限配對主表.parquet")
COL = {"案由": "cause_group", "金額": "amount_bin", "程序": "procedure", "專業": "specialty", "法院類型": "court_type", "法院": "court"}
def mask(df, cond):
    m = np.ones(len(df), bool)
    for it in cond.split(" & "):
        k, v = it.split("=", 1); m &= (df[COL[k]].astype(str) == v).to_numpy()
    return m
Jm, Je = J[J.period == "2017–2022"], J[J.period == "2023–2025"]
rows = []
for z in T.itertuples():
    mm, me = mask(Jm, z.condition), mask(Je, z.condition)
    for nm, fix, a, c, y, _ in CONTRASTS:
        dm, de = Jm[mm], Je[me]
        nam, ncm = (dm.quadrant == a).sum(), (dm.quadrant == c).sum(); nae, nce = (de.quadrant == a).sum(), (de.quadrant == c).sum()
        if nam < MIN or ncm < MIN: continue
        rm = contrast(dm, a, c, y, None); ok_e = nae >= MIN and nce >= MIN; re_ = contrast(de, a, c, y, None) if ok_e else None
        rows.append({"z_id": z.z_id, "condition": z.condition, "context": z.context, "types": z.types, "比較": nm, "結果": y,
                     "n_有律師組": nam, "n_對照組": ncm, "有律師組比例": rm["有律師組比例"], "對照組比例": rm["對照組比例"], "差距": rm["原始差距"],
                     "延伸期差距": re_["原始差距"] if ok_e else np.nan, "延伸期可比較": ok_e,
                     "延伸期同向": (np.sign(re_["原始差距"]) == np.sign(rm["原始差距"])) if ok_e else np.nan})
CZ = csv(pd.DataFrame(rows).round(4), O / "4A_4_條件層級.csv")

# 6 難案假設（思路架構假設二）：以主分析期 00 案件的原告全勝率定義難度（案由×金額格），在延伸期比較 01 vs 00
cell = ["cause_group", "amount_bin"]
base = Jm[Jm.quadrant == "00"].groupby(cell, observed=True).原告全勝.agg(["mean", "count"]); base = base[base["count"] >= MIN]
rows = []
for cut in [(.8, .2), (.7, .3)]:
    lab = base["mean"].map(lambda v: "一面倒" if (v >= cut[0] or v <= cut[1]) else "較不明朗")
    de = Je.merge(lab.rename("難度").reset_index(), on=cell, how="inner")
    for k, g in de.groupby("難度"):
        for nm, fix, a, c, y, _ in CONTRASTS[:1] + CONTRASTS[2:3]:
            r = contrast(g, a, c, y, cell)
            rows.append({"門檻": f"{int(cut[0]*100)}/{int(cut[1]*100)}" + ("（預設）" if cut[0] == .8 else "（敏感度）"), "難度": k, "比較": nm, "結果": y,
                         "n_有律師組": r["n_有律師組"], "有律師組占該類%": r["n_有律師組"] / len(g) * 100, "調整後差距": r.get("調整後差距"), "涵蓋有律師組%": r.get("涵蓋有律師組%")})
csv(pd.DataFrame(rows).round(4), O / "4A_5_難案假設.csv")

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
print(main[["期間", "比較", "結果", "n_有律師組", "n_對照組", "有律師組比例", "對照組比例", "原始差距", "調整後差距", "涵蓋有律師組%", "與調整後同向的層（加權）%", "Simpson反轉"]].round(3).to_string(index=False))
print(pd.read_csv(O / "4A_2_分層方式.csv").pivot(index=["比較", "結果"], columns="分層", values="差距").round(3).to_string())
print(rob.pivot_table(index=["比較", "勝負定義"], columns=["期間", "版本"], values="調整後差距").round(3).to_string())
s = CZ.groupby("比較").agg(條件數=("差距", "size"), 差距為正=("差距", lambda x: (x > 0).sum()), 中位數=("差距", "median"), 最小=("差距", "min"), 最大=("差距", "max"),
                         延伸期可比較=("延伸期可比較", "sum"), 延伸期同向=("延伸期同向", lambda x: x.dropna().astype(bool).sum()))
print(s.round(3).to_string()); print(pd.read_csv(O / "4A_5_難案假設.csv").round(3).to_string(index=False))
