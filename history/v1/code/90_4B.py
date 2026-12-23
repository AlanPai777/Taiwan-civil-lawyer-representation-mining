"""階段 4B：法律資源配置。配置類型、金額梯度、兩造相依、地區（標準化）、時間變化分解、質性抽樣清單。"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parent.parent; O = ROOT / "stage4B"
def csv(df, p): df.to_csv(p, index=False, encoding="utf-8-sig"); return df
Q = ["00", "01", "10", "11"]; STRONG = 1.5
M = pd.read_parquet(ROOT / "data/cases_M.parquet"); M["any"] = M.quadrant.ne("00")
PER = {"main": "2017–2022", "ext": "2023–2025"}; Mm, Me = M[M.period == PER["main"]], M[M.period == PER["ext"]]
b = Mm.quadrant.value_counts(normalize=True).reindex(Q)
AMT = ["10萬以下", "10萬–50萬", "50萬–150萬", "150萬–500萬", "500萬–1000萬", "1000萬以上"]

# 1 配置類型（多標籤）
def profile(df, key):
    t = df.groupby(key, observed=True).quadrant.value_counts().unstack(fill_value=0).reindex(columns=Q, fill_value=0)
    n = t.sum(axis=1); p = t.div(n, axis=0); l = p / b
    out = pd.DataFrame({"n": n, **{f"p{q}": p[q] for q in Q}, **{f"lift{q}": l[q] for q in Q}})
    out["OR"] = (t["11"] * t["00"]) / (t["10"] * t["01"]).replace(0, np.nan)
    out["Ds"] = (t["01"] - t["10"]) / (t["01"] + t["10"]).replace(0, np.nan)
    tags = []
    for r in out.itertuples():
        tg = []
        if r.lift01 >= STRONG: tg.append("原告單方集中")
        if r.lift10 >= STRONG: tg.append("被告單方集中")
        if r.lift11 >= STRONG: tg.append("雙方皆有集中")
        if r.lift01 <= 1 / STRONG and r.lift10 <= 1 / STRONG and r.lift11 <= 1 / STRONG: tg.append("雙方皆少")
        tags.append("、".join(tg) if tg else "接近整體")
    out["tags"] = tags
    pany = 1 - b["00"]; Ds_all = (b["01"] - b["10"]) / (b["01"] + b["10"])
    out["有律師%"] = (1 - p["00"]) * 100
    la = (1 - p["00"]) / pany
    out["密集度"] = np.where(la >= STRONG, "高", np.where(la <= 1 / STRONG, "低", "中"))
    out["單方方向"] = np.where(out.Ds > Ds_all + .1, "偏原告", np.where(out.Ds < Ds_all - .1, "偏被告", "與整體相近"))
    out["type"] = "密集度" + out.密集度 + "・" + out.單方方向
    return out.reset_index()
pc = profile(Mm, "cause_group").sort_values("n", ascending=False)
pe = profile(Me, "cause_group").set_index("cause_group")
pc["延伸期type"] = pc.cause_group.map(pe.type); pc["兩期同型"] = pc.type == pc.延伸期type
csv(pc.round(4), O / "4B_1_案由配置類型.csv")
ps = profile(Mm, "specialty"); csv(ps.round(4), O / "4B_1b_專業配置類型.csv")
T = pd.read_parquet(ROOT / "results/四象限配對主表.parquet")
tl = []
for r in T.itertuples():
    l = {q: getattr(r, f"main_lift{q}") for q in Q}; tg = []
    if l["01"] >= STRONG: tg.append("原告單方集中")
    if l["10"] >= STRONG: tg.append("被告單方集中")
    if l["11"] >= STRONG: tg.append("雙方皆有集中")
    if max(l["01"], l["10"], l["11"]) <= 1 / STRONG: tg.append("雙方皆少")
    if r.asymmetry != "與整體相近": tg.append(r.asymmetry)
    if r.main_OR > 1 and np.isfinite(r.main_OR): tg.append("兩造正相依" if r.main_OR >= 2 else "")
    tl.append({"z_id": r.z_id, "condition": r.condition, "types": r.types, "context": r.context, "tags": "、".join(t for t in tg if t), "OR": r.main_OR, "Ds": r.main_Ds})
csv(pd.DataFrame(tl).round(4), O / "4B_1c_主表條件多標籤.csv")

# 2 金額梯度：案由內，有任一律師／各象限比例 × 金額級距
rows = []
for c, g in Mm[Mm.amount_bin.isin(AMT)].groupby("cause_group"):
    t = g.groupby("amount_bin").agg(n=("any", "size"), any=("any", "mean"), p01=("quadrant", lambda s: (s == "01").mean()), p10=("quadrant", lambda s: (s == "10").mean()), p11=("quadrant", lambda s: (s == "11").mean())).reindex(AMT)
    t = t[t.n >= 100]
    if len(t) < 3: continue
    rho = spearmanr(range(len(t)), t["any"]).correlation
    rows.append({"案由": c, "可用級距數": len(t), "最低級距有律師%": t["any"].iloc[0] * 100, "最高級距有律師%": t["any"].iloc[-1] * 100, "Spearman": rho,
                 "單調遞增": bool((np.diff(t["any"].values) >= -0.005).all()), "最低級距": t.index[0], "最高級距": t.index[-1]})
grad = csv(pd.DataFrame(rows).sort_values("Spearman").round(3), O / "4B_2_金額梯度.csv")
ov = Mm[Mm.amount_bin.isin(AMT)].groupby("amount_bin").agg(n=("any", "size"), 有任一律師=("any", "mean"), **{f"p{q}": ("quadrant", (lambda qq: lambda s: (s == qq).mean())(q)) for q in ["01", "10", "11"]}).reindex(AMT).reset_index()
csv(ov.round(4), O / "4B_2b_金額整體.csv")

# 3 兩造相依：OR（整體、各期、各案由）
def OR(df):
    t = df.quadrant.value_counts().reindex(Q, fill_value=0); return (t["11"] * t["00"]) / (t["10"] * t["01"]), t
rows = []
for nm, df in [("全部 2017–2022", Mm), ("全部 2023–2025", Me)]:
    o, t = OR(df); pd_ = t["11"] / (t["11"] + t["01"]); pnd = t["10"] / (t["10"] + t["00"])
    rows.append({"範圍": nm, "OR": o, "原告有律師時被告有律師%": pd_ * 100, "原告沒律師時被告有律師%": pnd * 100})
for c, g in Mm.groupby("cause_group"):
    o, t = OR(g); rows.append({"範圍": f"案由：{c}", "OR": o, "原告有律師時被告有律師%": t["11"] / max(1, t["11"] + t["01"]) * 100, "原告沒律師時被告有律師%": t["10"] / max(1, t["10"] + t["00"]) * 100})
dep = csv(pd.DataFrame(rows).round(3), O / "4B_3_兩造相依.csv")
# 控制案由×金額×程序的 Mantel–Haenszel OR
def mh(df):
    num = den = 0
    for _, g in df.groupby(["cause_group", "amount_bin", "procedure"], observed=True):
        t = g.quadrant.value_counts().reindex(Q, fill_value=0); n = t.sum()
        num += t["11"] * t["00"] / n; den += t["10"] * t["01"] / n
    return num / den
mhor = {"2017–2022": mh(Mm), "2023–2025": mh(Me)}

# 4 地區：法院 O/E（依案由×金額×程序的全國比例間接標準化）
cell = ["cause_group", "amount_bin", "procedure"]
rows = []
for per, df in [("2017–2022", Mm), ("2023–2025", Me)]:
    nat = df.groupby(cell, observed=True).agg(r_any=("any", "mean"), r01=("quadrant", lambda s: (s == "01").mean()), r10=("quadrant", lambda s: (s == "10").mean())).reset_index()
    d = df.merge(nat, on=cell)
    for c, g in d.groupby("court"):
        rows.append({"期間": per, "法院": c, "件數": len(g), "實際有律師%": g["any"].mean() * 100, "依案件組成預期%": g.r_any.mean() * 100,
                     "O/E_有律師": g["any"].mean() / g.r_any.mean(), "O/E_01": (g.quadrant == "01").mean() / g.r01.mean(), "O/E_10": (g.quadrant == "10").mean() / g.r10.mean()})
ct = pd.DataFrame(rows); cw = ct.pivot(index="法院", columns="期間", values="O/E_有律師")
ct["兩期O/E相關"] = spearmanr(cw["2017–2022"], cw["2023–2025"]).correlation
csv(ct.round(3), O / "4B_4_法院標準化.csv")

# 5 時間變化分解（shift-share）
rows = []
wm = Mm.groupby(cell, observed=True).size() / len(Mm); we = Me.groupby(cell, observed=True).size() / len(Me)
idx = wm.index.union(we.index); wm, we = wm.reindex(idx, fill_value=0), we.reindex(idx, fill_value=0)
for q in ["01", "10", "11", "any"]:
    f = (lambda s: s.mean()) if q == "any" else (lambda s, qq=q: (s == qq).mean())
    col = "any" if q == "any" else "quadrant"
    rm = Mm.groupby(cell, observed=True)[col].agg(f).reindex(idx); re_ = Me.groupby(cell, observed=True)[col].agg(f).reindex(idx)
    both = rm.notna() & re_.notna()
    tot = (Me[col].agg(f) - Mm[col].agg(f))
    comp = ((we - wm)[both] * rm[both]).sum(); within = (wm[both] * (re_ - rm)[both]).sum(); inter = ((we - wm)[both] * (re_ - rm)[both]).sum()
    rows.append({"指標": {"01": "僅原告有", "10": "僅被告有", "11": "雙方皆有", "any": "至少一方有"}[q], "主分析期%": Mm[col].agg(f) * 100, "延伸期%": Me[col].agg(f) * 100,
                 "總變化(百分點)": tot * 100, "案件組成改變": comp * 100, "同類案件內變化": within * 100, "交互與只出現一期的類別": (tot - comp - within) * 100})
dec = csv(pd.DataFrame(rows).round(3), O / "4B_5_時間變化分解.csv")

# 6 質性抽樣清單
rng = np.random.default_rng(20261211)
PAT = [("P1 原告單方集中：分割共有物、僅原告有律師", (Mm.cause_group == "分割共有物") & (Mm.quadrant == "01")),
       ("P2 被告單方集中：醫療、僅被告有律師", (Mm.specialty == "醫療") & (Mm.quadrant == "10")),
       ("P3 被告單方集中：保險事件、僅被告有律師", (Mm.cause_group == "保險事件") & (Mm.quadrant == "10")),
       ("P4 反差型：信用卡 50萬–150萬、僅原告有律師", (Mm.cause_group == "信用卡及消費款") & (Mm.amount_bin == "50萬–150萬") & (Mm.quadrant == "01")),
       ("P5 對照：信用卡 50萬–150萬、雙方皆無", (Mm.cause_group == "信用卡及消費款") & (Mm.amount_bin == "50萬–150萬") & (Mm.quadrant == "00")),
       ("P6 雙方皆有：僱傭及勞動", (Mm.cause_group == "僱傭及勞動") & (Mm.quadrant == "11")),
       ("P7 4A 原告端：僅原告有律師且勝敗互見（借貸）", (Mm.cause_group == "借貸") & (Mm.quadrant == "01") & (Mm.result == "勝敗互見")),
       ("P8 4A 被告端：僅被告有律師且原告敗訴（借貸）", (Mm.cause_group == "借貸") & (Mm.quadrant == "10") & (Mm.result == "原告敗訴"))]
rows = []
for nm, m in PAT:
    g = Mm[m]; pick = g.iloc[rng.choice(len(g), min(10, len(g)), replace=False)]
    for r in pick.itertuples():
        court, yr, w, no = r.case_id.split("|")
        rows.append({"樣態": nm, "該樣態總件數": len(g), "case_id": r.case_id, "法院": court, "年度(民國)": yr, "字別": w, "號": no, "終結日期": r.end_date, "原始案由": r.cause_raw,
                     "金額": r.amount, "代理": r.quadrant_name, "結果": r.result if r.in_Mj else r.termination_mode,
                     "原告類型": "", "被告類型": "", "是否提及法律扶助": "", "律師在爭點中的角色": "", "請律師的可能原因": "", "備註": ""})
csv(pd.DataFrame(rows), O / "4B_6_質性抽樣清單與編碼表.csv")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(pc[["cause_group", "n", "有律師%", "p01", "p10", "p11", "Ds", "OR", "type", "延伸期type", "tags"]].round(2).to_string(index=False))
print(ps[["specialty", "n", "有律師%", "Ds", "type"]].round(2).to_string(index=False))
print(ov.round(3).to_string(index=False)); print(grad.to_string(index=False))
print(dep.head(2).to_string(index=False), "\nMH OR", {k: round(v, 2) for k, v in mhor.items()})
print(ct[ct.期間 == "2017–2022"].sort_values("O/E_有律師")[["法院", "件數", "實際有律師%", "依案件組成預期%", "O/E_有律師", "O/E_01", "O/E_10"]].round(2).to_string(index=False), "\n兩期相關", round(ct["兩期O/E相關"].iloc[0], 3))
print(dec.to_string(index=False)); print(pd.read_csv(O / "4B_6_質性抽樣清單與編碼表.csv").groupby("樣態").size())
open(O / "4B_MH_OR.txt", "w").write(str({k: round(float(v), 3) for k, v in mhor.items()}))
