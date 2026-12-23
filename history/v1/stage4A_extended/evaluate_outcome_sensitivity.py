"""Phase 5：裁定駁回樣本敏感度及 4A 效果量。"""
from argparse import ArgumentParser
from fractions import Fraction as F
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import os

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results"
PERIODS = ("2017–2022", "2023–2025")
PAIRS = ("01−00", "11−10", "10−00", "11−01")
MODES = ("全勝", "至少部分勝訴")
QUADS = ("00", "01", "10", "11")
STRATA = ["cause_group", "amount_bin", "procedure"]
BASE = "Mj"
ALT = "Mj_dismissal"
MIN_N = 30


def classify(frame):
    normalized = frame.outcome_sequence.str.split(">").map(
        lambda tokens: "裁定駁回" in tokens if isinstance(tokens, list) else False)
    n = frame.n_substantive_labels
    tags = pd.DataFrame({"A": frame.termination_mode.eq("裁定駁回"), "B": normalized,
                         "C": n.eq(0) & normalized, "D": n.gt(0) & normalized}, index=frame.index)
    added = tags.A & n.eq(0) & ~frame.in_Mj
    assert not (added & frame.in_Mj).any()
    return tags, added


def wins(results, target, mode):
    return results.isin([target, "勝敗互見"] if mode == MODES[1] else [target])


def ratio(num, den):
    if num is None or den is None:
        return None, "樣本不可計算"
    if den == 0:
        return (math.inf, "無限") if num > 0 else (None, "0/0 未定義")
    return float(num / den), "零" if num == 0 else "有限"


def share(w, n):
    return F(w, n) if n else None


def pct(x):
    return float(100 * x) if x is not None else None


def diff(x, y):
    return x - y if x is not None and y is not None else None


def measure(total, cells):
    n1, a, n0, c = total
    p1, p0 = share(a, n1), share(c, n0)
    selected = {k: v for k, v in cells.items() if min(v[0], v[2]) >= MIN_N}
    N1, A, N0, C = (sum(v[i] for v in selected.values()) for i in range(4))
    q1, q0 = share(A, N1), share(C, N0)
    s1 = s0 = mh_num = mh_den = F()
    details = []
    for key, (x, w, y, z) in sorted(selected.items()):
        b, d, n = x - w, y - z, x + y
        weight = F(x, N1)
        r, t = F(w, x), F(z, y)
        s1 += weight * r
        s0 += weight * t
        num, den = F(w * d, n), F(b * z, n)
        mh_num += num
        mh_den += den
        details.append(dict(zip(STRATA, key), a=w, b=b, c=z, d=d, n=n, n_a=x, n_c=y,
                            rate_a_pct=pct(r), rate_c_pct=pct(t), rd_pp=pct(r-t), sign=(r>t)-(r<t),
                            weight=float(weight), mh_numerator=float(num), mh_denominator=float(den),
                            mh_numerator_exact=str(num), mh_denominator_exact=str(den)))
    raw_rr, rr_status = ratio(p1, p0)
    raw_or, or_status = ratio(a * (n0-c), (n1-a) * c) if n1 and n0 else (None, "樣本不可計算")
    std_rr, std_status = ratio(s1, s0) if selected else (None, "無合格層")
    mh_or, mh_status = ratio(mh_num, mh_den) if selected else (None, "無合格層")
    return dict(n_a=n1, wins_a=a, n_c=n0, wins_c=c, all_rate_a_pct=pct(p1), all_rate_c_pct=pct(p0),
                eligible_n_a=N1, eligible_wins_a=A, eligible_n_c=N0, eligible_wins_c=C,
                eligible_rate_a_pct=pct(q1), eligible_rate_c_pct=pct(q0),
                standardized_rate_a_pct=pct(s1) if selected else None,
                standardized_rate_c_pct=pct(s0) if selected else None,
                A_raw_rd_pp=pct(diff(p1,p0)), B_eligible_raw_rd_pp=pct(diff(q1,q0)),
                C_adjusted_rd_pp=pct(s1-s0) if selected else None,
                coverage_a_pct=pct(share(N1,n1)), coverage_c_pct=pct(share(N0,n0)),
                strata=len(selected), positive_strata=sum(x["sign"]>0 for x in details),
                negative_strata=sum(x["sign"]<0 for x in details), zero_strata=sum(x["sign"]==0 for x in details),
                raw_RR=raw_rr, raw_RR_status=rr_status, raw_OR=raw_or, raw_OR_status=or_status,
                standardized_RR=std_rr, standardized_RR_status=std_status, MH_OR=mh_or, MH_OR_status=mh_status,
                MH_total_numerator=float(mh_num) if selected else None, MH_total_denominator=float(mh_den) if selected else None), details


def fixed_weights(original, alternative, totals0, totals1):
    matching = {k for k in original.keys() & alternative.keys()
                if min(original[k][0], original[k][2], alternative[k][0], alternative[k][2]) >= MIN_N}
    n = sum(original[k][0] for k in matching)
    rows, sums = [], []
    for label, cells, total in ((BASE, original, totals0), (ALT, alternative, totals1)):
        p1 = p0 = F()
        N1 = N0 = 0
        for k in sorted(matching):
            a, w1, c, w0 = cells[k]
            w = F(original[k][0], n)
            p1 += w * F(w1, a)
            p0 += w * F(w0, c)
            N1 += a
            N0 += c
            rows.append(dict(zip(STRATA,k), sample=label, fixed_weight=float(w),
                             fixed_weight_exact=str(w), n_a=a, wins_a=w1, n_c=c, wins_c=w0))
        sums.append(dict(sample=label, common_strata=len(matching), n_a=N1, n_c=N0,
                         coverage_a_pct=pct(share(N1,total[0])), coverage_c_pct=pct(share(N0,total[2])),
                         fixed_rate_a_pct=pct(p1) if n else None, fixed_rate_c_pct=pct(p0) if n else None,
                         fixed_RD_pp=pct(p1-p0) if n else None))
    for row in sums:
        row.update(added_common_a=sums[1]["n_a"]-sums[0]["n_a"], added_common_c=sums[1]["n_c"]-sums[0]["n_c"],
                   fixed_delta_pp=diff(sums[1]["fixed_RD_pp"],sums[0]["fixed_RD_pp"]))
    return sums, rows


def tests():
    mock = pd.DataFrame(dict(outcome_sequence=["裁定駁回","勝訴>裁定駁回","撤回","裁定駁回>撤回","勝訴>敗訴>裁定駁回","勝敗互見"],
        termination_mode=["裁定駁回","實體判決","撤回","撤回","實體判決","實體判決"],
        n_substantive_labels=[0,1,0,0,2,1],in_Mj=[False,True,False,False,False,True]))
    kinds, added = classify(mock)
    assert added.tolist()==[True,False,False,False,False,False]
    assert kinds.C.tolist()==[True,False,False,True,False,False]
    values = pd.Series([None,"原告勝訴","勝敗互見","原告敗訴"])
    assert wins(values,"原告勝訴",MODES[0]).tolist()==[False,True,False,False]
    assert wins(values,"原告勝訴",MODES[1]).tolist()==[False,True,True,False]
    cell = {("甲","一","普"):(30,20,30,10),("乙","一","普"):(60,20,60,30)}
    r, detail = measure((90,40,90,40),cell)
    assert r["raw_RR"]==r["raw_OR"]==r["standardized_RR"]==1
    assert math.isclose(r["MH_OR"], (20*20/60+20*30/120)/(10*10/60+40*30/120))
    assert r["C_adjusted_rd_pp"]==0 and len(detail)==2
    r,_=measure((30,1,30,0),{("甲","一","普"):(30,1,30,0)})
    assert math.isinf(r["MH_OR"]) and math.isinf(r["standardized_RR"])
    assert ratio(0,0)==(None,"0/0 未定義") and ratio(0,1)==(0,"零")
    assert measure((30,0,30,1),{("甲","一","普"):(30,0,30,1)})[0]["MH_OR"]==0
    assert measure((29,1,30,2),{("甲","一","普"):(29,1,30,2)})[0]["MH_OR_status"]=="無合格層"
    alt={**cell,("丙","一","普"):(30,0,30,0)}
    summary, detail=fixed_weights(cell,alt,(90,40,90,40),(120,40,120,40))
    assert all(x["common_strata"]==2 and x["fixed_RD_pp"]==0 for x in summary)
    assert {(x["sample"], x["cause_group"], x["fixed_weight_exact"]) for x in detail} == {
        (mode, name, weight) for mode in (BASE, ALT) for name, weight in (("甲", "1/3"), ("乙", "2/3"))
    }
    print("人工測試通過：樣本互斥、混合標籤、勝敗、RR／OR／MH-OR、零格、合格層及固定權重。")


def read(rel):
    return pd.read_csv(ROOT / rel)


def audit(frame, tags, added):
    work = frame[["period","quadrant","in_Mj","outcome_sequence","termination_mode","n_substantive_labels"]].join(tags)
    work["added"] = added
    work["other_not_Mj"] = ~(work.in_Mj | added)
    work["raw_B"] = frame["raw_dismissal"]
    work["raw_norm_disagree"] = work.raw_B.ne(work.B)
    dist = work.groupby(["period","quadrant"]).agg(
        M=("A","size"),Mj=("in_Mj","sum"),A=("A","sum"),B=("B","sum"),C=("C","sum"),D=("D","sum"),
        raw_B=("raw_B","sum"),added=("added","sum"),other_not_Mj=("other_not_Mj","sum")).reset_index()
    for column in ["A","B","C","D","raw_B","added","other_not_Mj"]:
        dist[column+"_pct_of_M"] = 100*dist[column]/dist.M
    dist["provided_pct"] = [dict(zip(QUADS,[8.3,2.4,4.2,.7]))[q] if p==PERIODS[0] else None
                            for p,q in zip(dist.period,dist.quadrant)]
    dist["A_minus_provided_pp"] = dist.A_pct_of_M-dist.provided_pct
    dist["matches_provided_1dp"] = dist.A_pct_of_M.round(1).eq(dist.provided_pct).where(dist.provided_pct.notna())
    config = ["A","B","C","D","raw_B","raw_norm_disagree","in_Mj","added","termination_mode","outcome_sequence","n_substantive_labels"]
    audit_rows = (work.loc[work.A | work.B | work.raw_B].groupby(["period",*config],dropna=False)
                  .size().rename("cases").reset_index())
    return dist, audit_rows


def aggregate(frame, added):
    pieces = []
    for label, mask in ((BASE,frame.in_Mj),(ALT,frame.in_Mj|added)):
        x = frame.loc[mask,["period","quadrant","result",*STRATA]].copy()
        x["result"] = x.result.fillna("裁定駁回程序終結")
        g = x.groupby(["period","quadrant","result",*STRATA],dropna=False).size().rename("n").reset_index()
        pieces.append((label,g))
    return dict(pieces)


def cells_for(cube, period, pair, mode):
    a,c=pair.split("−")
    subset=cube.loc[cube.period.eq(period)&cube.quadrant.isin([a,c])].copy()
    target="原告勝訴" if pair in PAIRS[:2] else "原告敗訴"
    subset["wins"]=subset.n.where(wins(subset.result,target,mode),0)
    g=subset.groupby([*STRATA,"quadrant"],dropna=False)[["n","wins"]].sum()
    all_counts=tuple(map(int,g.groupby(level="quadrant").sum().reindex([a,c],fill_value=0).to_numpy().ravel()))
    wide=g.unstack(fill_value=0).reindex(columns=[(f,q) for q in (a,c) for f in ("n","wins")],fill_value=0)
    return all_counts,{key:tuple(map(int,v)) for key,v in zip(wide.index,wide.to_numpy())}


def analyze(cubes):
    rows, layers, fixed, fixed_layers = [],[],[],[]
    for p in PERIODS:
        for pair in PAIRS:
            for mode in MODES:
                key=dict(period=p,comparison=pair,outcome=mode)
                totals0,cells0=cells_for(cubes[BASE],p,pair,mode)
                totals1,cells1=(cells_for(cubes[ALT],p,pair,mode) if pair in PAIRS[:2] else (None,None))
                for ver,total,cells in [(BASE,totals0,cells0),(ALT,totals1,cells1)]:
                    if total is None:
                        continue
                    r,detail=measure(total,cells)
                    added=[total[0]-totals0[0],total[2]-totals0[2]]
                    assert (total[1],total[3])==(totals0[1],totals0[3])
                    rows.append({**key,"sample":ver,**r,"added_a":added[0],"added_c":added[1],
                                 "added_pct_a":pct(share(added[0],total[0])),"added_pct_c":pct(share(added[1],total[2]))})
                    layers.extend({**key,"sample":ver,**row} for row in detail)
                if totals1:
                    s,l=fixed_weights(cells0,cells1,totals0,totals1)
                    fixed.extend({**key,**r} for r in s)
                    fixed_layers.extend({**key,**r} for r in l)
    return tuple(pd.DataFrame(x) for x in (rows,layers,fixed,fixed_layers))


def validate(effects,layers):
    prior=read("simpson/results/global_simpson_summary.csv").set_index(["period","comparison","outcome"])
    stage=read("verification/results/stage4A_validation.csv").set_index(["期間","比較"])
    prev_layers=read("simpson/results/global_simpson_strata.csv").set_index(["period","comparison","outcome",*STRATA])
    checks=[]
    base=effects.loc[effects["sample"].eq(BASE)]
    for r in base.itertuples(index=False):
        key=(r.period,r.comparison,r.outcome)
        for name, old in zip(("A_raw_rd_pp","B_eligible_raw_rd_pp","C_adjusted_rd_pp"),("A_pp","B_pp","C_pp")):
            assert math.isclose(getattr(r,name),prior.at[key,old],abs_tol=1e-11)
            checks.append(dict(source="Phase 2",key="｜".join(key),field=name,value=getattr(r,name),expected=prior.at[key,old]))
        if r.outcome==MODES[0]:
            k=r.period,"q"+r.comparison.replace("−","−q")
            for name, old in zip(("A_raw_rd_pp","B_eligible_raw_rd_pp","C_adjusted_rd_pp"),("原始差距","可比較層內原始差距","調整後差距")):
                expected=100*stage.at[k,old]
                assert math.isclose(getattr(r,name),expected,abs_tol=1e-11)
                checks.append(dict(source="Phase 1",key="｜".join(key),field=name,value=getattr(r,name),expected=expected))
    b=layers.loc[layers["sample"].eq(BASE)].set_index(["period","comparison","outcome",*STRATA])
    assert b.index.is_unique and set(b.index)==set(prev_layers.index)
    p=prev_layers.loc[b.index]
    for x,y in [("a","wins_a"),("c","wins_c"),("n_a","n_a"),("n_c","n_c")]:
        np.testing.assert_array_equal(b[x],p[y])
    np.testing.assert_allclose(b.weight,p.weight,rtol=0,atol=1e-12)
    return pd.DataFrame(checks),len(b)


def write(name,data):
    data.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")


def plots(distribution, plaintiff, table4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font=Path("C:/Windows/Fonts/msjh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"]=[font_manager.FontProperties(fname=font).get_name(),"DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"]=False

    def finish(fig,name):
        fig.savefig(OUT/(name+".png"),dpi=170,bbox_inches="tight")
        plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,4.2),layout="constrained")
    x=np.arange(4)
    for i,p in enumerate(PERIODS):
        s=distribution[distribution.period.eq(p)].set_index("quadrant").loc[list(QUADS)]
        bars=ax.bar(x+(i-.5)*.34,s.A_pct_of_M,.34,label=p)
        ax.bar_label(bars,fmt="%.2f%%",padding=3)
    ax.set(xticks=x,xticklabels=["00 雙方無","01 僅原告","10 僅被告","11 雙方有"],
           ylabel="各象限 M 案件中裁定駁回（%）",title="裁定駁回比例｜正式互斥終結方式 A")
    ax.set_ylim(0, max(distribution.A_pct_of_M)*1.23)
    ax.legend()
    finish(fig,"dismissal_by_quadrant")

    fig,axs=plt.subplots(2,2,figsize=(11,6.5),sharex=True,layout="constrained")
    for ax,(period,mode) in zip(axs.flat,((p,m) for m in MODES for p in PERIODS)):
        q=plaintiff[plaintiff.period.eq(period)&plaintiff.outcome.eq(mode)].set_index("comparison").loc[list(PAIRS[:2])]
        for k,(_,r) in enumerate(q.iterrows()):
            for shift,metric,color in ((-.13,"A_raw_rd_pp","#536477"),(.13,"C_adjusted_rd_pp","#a14734")):
                old,new=r["Mj_"+metric],r["Mj_dismissal_"+metric]
                ax.plot([old,new],[k+shift,k+shift],color=color)
                ax.scatter([old],[k+shift],marker="o",facecolors="white",edgecolors=color,zorder=3)
                ax.scatter([new],[k+shift],marker="s",color=color,zorder=3)
        ax.axvline(0,color="#777777",lw=.8)
        ax.set(yticks=[0,1],yticklabels=["01-00","11-10"],title=f"{period}｜{mode}",xlabel="原告勝率差（百分點）")
    fig.suptitle("原告端敏感度｜圓形為 Mj，方形為 Mj 加裁定駁回\n灰藍為全體原始差，棕紅為共同權重調整差")
    finish(fig,"plaintiff_rd_sensitivity")

    fig,axs=plt.subplots(1,3,figsize=(12,4.8),sharey=True,layout="constrained")
    for ax,field,label,neutral in zip(axs,("C_adjusted_rd_pp","standardized_RR","MH_OR"),
                                   ("調整 RD（百分點）","標準化 RR（勝率比）","MH-OR（勝算比）"),(0,1,1)):
        for i,p in enumerate(PERIODS):
            d=table4[table4.period.eq(p)].set_index("comparison").loc[list(PAIRS)]
            ax.scatter(d[field],np.arange(4)+(i-.5)*.24,label=p)
        ax.axvline(neutral,color="#777777",lw=.8)
        ax.set(xlabel=label,yticks=np.arange(4),yticklabels=[q.replace("−","-") for q in PAIRS])
        ax.grid(axis="x",alpha=.2)
    axs[-1].legend()
    fig.suptitle("Mj 全勝｜各對比的有律師組相對對照組；每層兩組均至少 30 件")
    finish(fig,"effect_sizes_separate_scales")


def group_comparison(effects,fixed):
    rows=[]
    metrics=["A_raw_rd_pp","B_eligible_raw_rd_pp","C_adjusted_rd_pp","raw_RR","standardized_RR","MH_OR",
             "n_a","n_c","wins_a","wins_c","strata","coverage_a_pct","coverage_c_pct","added_a","added_c"]
    for keys,g in effects[effects.comparison.isin(PAIRS[:2])].groupby(["period","comparison","outcome"],sort=False):
        pair=g.set_index("sample")
        row=dict(zip(("period","comparison","outcome"),keys))
        for sample in (BASE,ALT):
            row.update({sample+"_"+k:pair.at[sample,k] for k in metrics})
        for k in metrics[:3]:
            a,b=pair.at[BASE,k],pair.at[ALT,k]
            row["delta_"+k]=b-a
            row["direction_flip_"+k]=a*b<0
            row["negative_gap_shrank_"+k]=a<0 and b>a and b<=0
        common=fixed.loc[(fixed.period==keys[0])&(fixed.comparison==keys[1])&(fixed.outcome==keys[2])].set_index("sample")
        fixed_delta=common.at[ALT,"fixed_delta_pp"]
        row["fixed_RD_baseline_pp"]=common.at[BASE,"fixed_RD_pp"]
        row["fixed_RD_alternative_pp"]=common.at[ALT,"fixed_RD_pp"]
        row["fixed_RD_delta_pp"]=fixed_delta
        row["remaining_C_change_vs_fixed_pp"]=row["delta_C_adjusted_rd_pp"]-fixed_delta
        rows.append(row)
    return pd.DataFrame(rows)


def report(dist,audit_rows,pop,pl,effects,table4,check,layers_n):
    def fmt(x,d=2):
        return "無法定義" if pd.isna(x) else f"{x:.{d}f}"
    def table(cols,rows):
        return ["","| "+" | ".join(cols)+" |","|"+"|".join(["---"]*len(cols))+"|",
                *["| "+" | ".join(map(str,r))+" |" for r in rows]]
    plaintiff=pl[pl.outcome.eq(MODES[0])]
    defendant=table4[table4.comparison.isin(PAIRS[2:])]
    changed=pl.loc[pl.direction_flip_C_adjusted_rd_pp]
    rawchanged=pl.loc[pl.direction_flip_A_raw_rd_pp]
    line=["# Phase 5 司法結果敏感度與效果量補充分析","",
          "依決策 v1 的正式優先序，有實體勝敗先列實體判決，其次是和解或調解、撤回、裁定駁回、移送、其他。"
          "A 是互斥終結方式為駁回，B 是含駁回標籤，C 是無實體結果且含駁回，D 是含實體標籤也含駁回。"
          "C、D 互斥並合為 B；正式敏感度的加入條件是 A 且無實體結果、且在 Mj 外。",
          f"全表 A={dist.A.sum():,}，B={dist.B.sum():,}，C={dist.C.sum():,}，D={dist.D.sum():,}。"
          f"含駁回的非實體案件有 {dist.C.sum()-dist.added.sum():,} 件未獲主要規則納入，"
          "由互斥優先序分配給其他終結方式。原始四欄與發布正規化序列的駁回標籤有無已逐案比對。",
          "", "## 裁定駁回比例與樣本"]
    line+=table(["期間","象限","M","Mj","A 駁回件數","A 占 M","B 占 M","其他 Mj 外","組員比率"],
       [(r.period,r.quadrant,f"{r.M:,}",f"{r.Mj:,}",f"{r.A:,}",fmt(r.A_pct_of_M)+"%",
         fmt(r.B_pct_of_M)+"%",f"{r.other_not_Mj:,}",fmt(r.provided_pct,1)+"%" if pd.notna(r.provided_pct) else "—")
        for r in dist.itertuples(index=False)])
    line+=["",f"四個組員比例與正式 A 按一位小數相符 {int(dist.matches_provided_1dp.eq(True).sum())} 個。"
           "未能重現的數字保留原值。不同終結標籤定義與差距見稽核表；組員原分母及取數方式未提供。",
           *table(["期間","Mj","新增 A","Mj_dismissal"],[(r.period,r.Mj,r.added,r.Mj_dismissal) for r in pop.itertuples()]),
           "", "## 問題一：排除駁回與原告端差距",
           "新增駁回只記為原告沒有取得實體全勝或部分勝訴，沒有編為被告實體全勝。"
           "A/B/C 分別是全體原始差、合格層原始差與合格層共同權重調整差，表內均為百分點。",
           *table(["期間","比較","勝敗","原始 A 前／後","合格 B 前／後","調整 C 前／後","固定共同層 C 前／後"],
             [(r.period,r.comparison,r.outcome,*[fmt(getattr(r,"Mj_"+k))+"／"+fmt(getattr(r,"Mj_dismissal_"+k))
                 for k in ("A_raw_rd_pp","B_eligible_raw_rd_pp","C_adjusted_rd_pp")],
               fmt(r.fixed_RD_baseline_pp)+"／"+fmt(r.fixed_RD_alternative_pp)) for r in pl.itertuples(index=False)]),
           "",f"調整差因更改樣本而異號 {len(changed)} 個，原始差因更改樣本而異號 {len(rawchanged)} 個。"
           "固定共同層使用 Mj 有律師組權重重新正規化，與替代樣本共用。這是統計診斷，未識別排除或代理的因果作用。",
           "", "### 原始與替代樣本效果量"]
    line+=table(["期間","比較","勝敗","原始 RR 前／後","標準化 RR 前／後","MH-OR 前／後"],
         [(r.period,r.comparison,r.outcome,*[fmt(getattr(r,"Mj_"+k),3)+"／"+fmt(getattr(r,"Mj_dismissal_"+k),3)
            for k in ("raw_RR","standardized_RR","MH_OR")]) for r in pl.itertuples(index=False)])
    line+=["","## 問題二：效果量尺度與修訂表 4","",
           f"被告端全勝兩組、兩期共 {len(defendant)} 個對比，調整 RD 為 "
           f"{fmt(defendant.C_adjusted_rd_pp.min())}–{fmt(defendant.C_adjusted_rd_pp.max())} 個百分點，"
           f"標準化 RR 為 {fmt(defendant.standardized_RR.min())}–{fmt(defendant.standardized_RR.max())}，"
           f"MH-OR 為 {fmt(defendant.MH_OR.min())}–{fmt(defendant.MH_OR.max())}。"
           "RD、RR 和 OR 分屬風險差、風險比、勝算比。MH-OR 依分層四格合併，標準化 RR 則是兩個共同加權率相除。"
           "各尺度由不同基準勝率及合併方式決定，不能直接比較數字大小。",
           *table(["期間","比較","原始 RD","調整 RD","標準化 RR","MH-OR"],
                 [(r.period,r.comparison,fmt(r.A_raw_rd_pp),fmt(r.C_adjusted_rd_pp),fmt(r.standardized_RR,3),fmt(r.MH_OR,3))
                  for r in table4.itertuples(index=False)]),
           "",f"Phase 1／2 共 {len(check)} 個 RD 數值與 {layers_n} 個 Phase 2 分層列一致。"
           "未觀測混雜、公開資料的選擇機制，以及程序駁回與實體敗訴的法律區別仍限制推論。"]
    key_rows = pl.loc[(pl.comparison==PAIRS[0]) & (pl.outcome==MODES[0])]
    evidence = []
    for r in key_rows.itertuples(index=False):
        evidence.append(f"{r.period} 的 01−00 全勝調整 RD 由 {r.Mj_C_adjusted_rd_pp:+.2f} 變成 "
                        f"{r.Mj_dismissal_C_adjusted_rd_pp:+.2f} 個百分點。固定共同層與權重仍由 "
                        f"{r.fixed_RD_baseline_pp:+.2f} 變成 {r.fixed_RD_alternative_pp:+.2f}。"
                        f"替代樣本的標準化 RR 為 {r.Mj_dismissal_standardized_RR:.3f}，"
                        f"MH-OR 為 {r.Mj_dismissal_MH_OR:.3f}。")
    part = effects.loc[effects["sample"].eq(BASE) & effects.comparison.isin(PAIRS[2:])]
    positive = (part.C_adjusted_rd_pp.gt(0) & part.standardized_RR.gt(1) & part.MH_OR.gt(1)).sum()
    line.extend(["", "## 提供組員的結論", "", *evidence,
                 "排除裁定駁回時，原告端比較可呈現較負的數值。此資料的 01−00 原始差兩期仍為負；"
                 "調整 RD 與標準化 RR 在增加駁回後兩期變為正向，但延伸期 MH-OR 仍略低於 1。"
                 "這個差異應列為樣本定義與效果量尺度的敏感度。",
                 f"原 Mj 被告端的 {len(part)} 個期間、對比、勝敗定義中，"
                 f"有 {positive} 個同時呈現正的調整 RD、標準化 RR 大於 1、MH-OR 大於 1。"
                 "這些關聯限於原 Mj，沒有對被告另定包含駁回的勝敗結果。",
                 f"原始終結欄與發布終結序列的駁回標籤有無不一致 "
                 f"{int(audit_rows.loc[audit_rows.raw_norm_disagree, 'cases'].sum())} 件。"])
    (OUT/"extended_stage4A_report.md").write_text("\n".join(line)+"\n",encoding="utf-8")


def main():
    args=ArgumentParser()
    args.add_argument("--self-test-only",action="store_true")
    options=args.parse_args()
    tests()
    if options.self_test_only:
        return
    data=pd.read_parquet(ROOT/"data/cases_M.parquet",columns=["case_id","period","quadrant","in_Mj","result",
                         "outcome_sequence","n_substantive_labels","termination_mode",*STRATA])
    assert data.case_id.is_unique and not data[STRATA].isna().any(axis=None)
    raw_cols=[f"raw_outcome{i}" for i in range(1,5)]
    master=pd.read_parquet(ROOT.parent/"data_preprocessing/deliverables/cases_master.parquet",columns=["case_key",*raw_cols])
    assert master.case_key.is_unique and data.case_id.isin(master.case_key).all()
    flag=master[raw_cols].apply(lambda s:s.str.strip().eq("裁定駁回")).any(axis=1)
    data["raw_dismissal"]=data.case_id.map(pd.Series(flag.to_numpy(),index=master.case_key))
    tags,added=classify(data)
    distribution,audit_rows=audit(data,tags,added)
    pop=distribution.groupby("period")[["M","Mj","added","other_not_Mj"]].sum().reset_index()
    pop["Mj_dismissal"]=pop.Mj+pop.added
    effects,layers,fixed,fixed_layers=analyze(aggregate(data,added))
    check,n_layers=validate(effects,layers)
    plaintiff=group_comparison(effects,fixed)
    table4=effects.loc[effects["sample"].eq(BASE)&effects.outcome.eq(MODES[0]),
                      ["period","comparison","outcome","n_a","n_c","A_raw_rd_pp","C_adjusted_rd_pp",
                       "standardized_RR","MH_OR"]]
    OUT.mkdir(exist_ok=True)
    for name,df in (("dismissal_definition_audit",audit_rows),("dismissal_distribution",distribution),
                    ("population_sensitivity",pop),("plaintiff_outcome_sensitivity",plaintiff),
                    ("common_strata_diagnostics",fixed),("common_strata_detail",fixed_layers),
                    ("effect_size_comparison",effects),("effect_size_strata",layers),
                    ("revised_table4",table4),("baseline_validation",check)):
        write(name,df)
    with TemporaryDirectory(prefix="group6-phase5-mpl-") as p:
        os.environ["MPLCONFIGDIR"]=p
        plots(distribution,plaintiff,table4)
    report(distribution,audit_rows,pop,plaintiff,effects,table4,check,n_layers)
    print("基準通過",len(check),"個 RD",n_layers,"個合格分層。")
    print(distribution[["period","quadrant","A","B","C","D","A_pct_of_M","provided_pct","other_not_Mj"]].to_string(index=False))
    print(pop.to_string(index=False))
    print(plaintiff[["period","comparison","outcome","Mj_A_raw_rd_pp","Mj_dismissal_A_raw_rd_pp","Mj_C_adjusted_rd_pp",
                     "Mj_dismissal_C_adjusted_rd_pp","fixed_RD_delta_pp"]].to_string(index=False))
    print(table4.to_string(index=False))


if __name__=="__main__":
    main()
