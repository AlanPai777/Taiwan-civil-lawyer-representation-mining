"""正式報告的數據圖（有橫軸和縱軸的圖）。每張圖的數字都讀自結果檔，不手抄。示意圖（資料切分、流程圖）由 94 產生。

圖上方有一句話結論，採用的值用黑底白字標出。圖號和圖說寫在草稿的圖片語法裡，編號改變時不用重畫。
顏色：01 藍、10 橘（同 common.QCOLOR）。參考線和標準用灰色虛線。

輸入：../data/cases_M.parquet，../experiments、../final_test、../stage4A、../stage4B、../robustness、../post_test 的結果檔
輸出：../report/figures/data_*.png（26 張）
執行：python3 97_report_data_figures.py
"""
import numpy as np, pandas as pd
from common import ROOT, V1, Checks, setup_plot, read_csv, C1, C2, C3, C4, GREY, QCOLOR

O = ROOT / "report/figures"; plt = setup_plot(); ck = Checks()
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "legend.fontsize": 8, "legend.frameon": False})
rd = lambda f, **k: read_csv(ROOT / f, **k)
INK = "#333333"; Q4 = ["00", "01", "10", "11"]
QN = {"00": "雙方都沒有律師", "01": "只有原告有律師", "10": "只有被告有律師", "11": "雙方都有律師"}
CON = {"q01−q00": "原告端：被告沒有律師\n（01 vs 00）", "q11−q10": "原告端：被告有律師\n（11 vs 10）",
       "q10−q00": "被告端：原告沒有律師\n（10 vs 00）", "q11−q01": "被告端：原告有律師\n（11 vs 01）"}


def save(fig, name, head):
    """head：圖上方的一句話結論，讓讀者只看圖也能知道重點。"""
    fig.suptitle(head, fontsize=11, color="black"); fig.tight_layout(); fig.savefig(O / f"data_{name}.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def chosen(ax, x, text, y=.97, ha="left", dx=4):
    """標出報告採用的值。"""
    ax.annotate(text, (x, y), xycoords=("data", "axes fraction"), xytext=(dx, 0), textcoords="offset points", ha=ha, va="top", fontsize=8, color="white", bbox=dict(boxstyle="round,pad=.25", fc=INK, ec="none"), zorder=6)


def graph(ax, tag=None, title=None):
    """折線圖的共同樣式：四邊外框、刻度向內、淡格線，多格圖標上 (a)、(b)。"""
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_color("#555555"); sp.set_linewidth(.8)
    ax.tick_params(direction="in", top=True, right=True, length=3, color="#555555"); ax.grid(True, color="#e3e3e3", lw=.6)
    if tag or title: ax.set_title(" ".join(x for x in [tag, title] if x), fontsize=9)


def sign(v, d=1): return f"{v:+.{d}f}".replace("-", "−")


def ratio_axis(ax, which, ticks):
    """倍數用對數刻度，2 倍和 0.5 倍離 1 一樣遠。"""
    getattr(ax, f"set_{which}scale")("log"); a = getattr(ax, f"{which}axis")
    a.set_major_locator(plt.FixedLocator(ticks)); a.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}")); a.set_minor_locator(plt.NullLocator())


def stacked(ax, rows, labels):
    """橫向 100% 堆疊長條，依 00、01、10、11 排列。窄的區塊不標數字。"""
    for i, r in enumerate(rows):
        left = 0
        for q, v in zip(Q4, r):
            ax.barh(i, v, left=left, color=QCOLOR[q], height=.6, edgecolor="white", lw=1.2)
            if v >= 5: ax.text(left + v / 2, i, f"{v:.1f}%", ha="center", va="center", fontsize=8, color="black")
            left += v
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(labels); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.grid(axis="y", visible=False)
    for q in Q4: ax.barh(0, 0, color=QCOLOR[q], label=f"{q} {QN[q]}")
    ax.set_xlabel("占該類案件的比例（%）"); ax.legend(loc="lower center", bbox_to_anchor=(.45, 1), ncol=4, fontsize=7.5, columnspacing=1.2, handlelength=1.2)


M = pd.read_parquet(ROOT / "data/cases_M.parquet", columns=["end_year", "quadrant", "procedure", "in_Mj", "result"]); M = M[M.end_year <= 2022]
J = M[M.in_Mj.astype(bool) & M.quadrant.isin(["00", "01"])]
# ---------- 第一章：辛普森悖論的例子 ----------
win = J.groupby("quadrant").result.apply(lambda s: (s == "原告勝訴").mean() * 100); gen = J.groupby("quadrant").procedure.apply(lambda s: (s == "通常").mean() * 100)
tri = rd("stage4A/triangulation.csv"); full = tri[tri.definition == "全勝"]
s01 = full[full.contrast == "q01−q00"].set_index("strategy").adj_diff * 100
fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.7))
for a, v, t in [(ax[0], win, "原告全部勝訴的比例"), (ax[1], gen, "通常程序所占的比例")]:
    a.bar([0, 1], [v["00"], v["01"]], color=[QCOLOR["00"], C1], width=.55); a.set_ylim(0, 100); a.set_ylabel("比例（%）"); a.set_title(t)
    for i, q in enumerate(["00", "01"]): a.text(i, v[q] + 2, f"{v[q]:.1f}%", ha="center")
    a.set_xticks([0, 1]); a.set_xticklabels(["原告沒有律師", "原告有律師"])
ax[2].bar([0, 1], [s01.S0, s01.S1], color=C1, width=.55); ax[2].axhline(0, color=GREY, lw=1); ax[2].set_ylim(-32, 4)
for i, k in enumerate(["S0", "S1"]): ax[2].text(i, s01[k] - 1, sign(s01[k]), ha="center", va="top")
ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(["直接比較", "同類案件比較"]); ax[2].set_ylabel("差距（百分點）"); ax[2].set_title("全部勝訴比例的差距")
for a in ax: a.grid(axis="x", visible=False)
save(fig, "simpson", f"直接比較差 {-s01.S0:.1f} 個百分點，同類案件比較只差 {-s01.S1:.1f}")
ck.ok("辛普森例子：兩組勝訴率的差＝S0", abs(win["01"] - win["00"] - s01.S0) < .01)

# ---------- 第四章：各程序的代理情形 ----------
pc = pd.crosstab(M.procedure, M.quadrant, normalize="index") * 100; al = M.quadrant.value_counts(normalize=True) * 100
fig, ax = plt.subplots(figsize=(7.4, 2.6))
stacked(ax, [al[Q4]] + [pc.loc[p, Q4] for p in ["小額", "簡易", "通常"]], ["全部案件", "小額程序", "簡易程序", "通常程序"]); save(fig, "procedure", f"小額案件幾乎都沒有律師，通常程序有 {100 - pc.loc['通常', '00']:.0f}% 至少一方有律師")

# ---------- 第五章：最少件數 ----------
ST = rd("experiments/E0_E1/E1_stability.csv", dtype={"target": str}); ST = ST[ST.plan == "B"]
bins = ["30–99", "100–299", "300–999", "1000–2999", "≥3000"]; xl = ["30 到 99", "100 到 299", "300 到 999", "1,000 到\n2,999", "3,000\n以上"]
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.0))
for a, col, std, yl in [(ax[0], "same_strong_pct", 80, "仍然同方向而且明顯的比例（%）"), (ax[1], "reversed_pct", 7, "方向相反的比例（%）")]:
    a.axvspan(1.5, 4.4, color="#eef5fd", zorder=0)
    for q, mk in [("01", "o"), ("10", "s")]:
        v = ST[ST.target == q].set_index("n_bin")[col].reindex(bins); a.plot(range(5), v, color=QCOLOR[q], marker=mk, lw=2, ms=6, label=f"{q} {QN[q]}", ls="-" if q == "01" else "--")
        up = (q == "01") == (col == "same_strong_pct")
        for i, y in enumerate(v): 
            if i > 2: continue
            dx, dy = (0, 7 if up else -13)
            if col == "same_strong_pct" and q == "01" and i == 0: dy = -13   # 避開 80% 標準線
            if col == "reversed_pct" and q == "10" and i == 1: dx = 14       # 避開折線
            if col == "same_strong_pct" and q == "10" and i == 2: dx, dy = 14, -11
            a.annotate(f"{y:.1f}", (i, y), xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
    a.axhline(std, color=GREY, ls="--", lw=1); a.text(4.4, std + (1 if std == 80 else .6), f"標準 {std}%", ha="right", va="bottom", fontsize=7.5, color=INK)
    a.set_xticks(range(5)); a.set_xticklabels(xl, fontsize=7.5); a.set_xlabel("條件的件數"); a.set_ylabel(yl); a.set_xlim(-.4, 4.4)
ax[0].set_ylim(50, 110); ax[1].set_ylim(-4, 34); [chosen(a, 1.5, "採用 300 件以上") for a in ax]; ax[0].legend(loc="lower right"); graph(ax[0], "(a)", "仍然成立"); graph(ax[1], "(b)", "方向相反"); save(fig, "min_count", "件數達到 300 件後，兩種代理情形都符合標準")
s3 = ST[ST.n_bin == "300–999"]; s1 = ST[ST.n_bin == "100–299"]
ck.ok("300 件這一級通過兩個標準，100 件這一級沒有通過", (s3.same_strong_pct >= 80).all() and (s3.reversed_pct < 7).all() and not ((s1.same_strong_pct >= 80).all() and (s1.reversed_pct < 7).all()))

# ---------- 第五章：件數切得更細 ----------
FB = rd("robustness/threshold_E1_fine_bins.csv", dtype={"target": str}); fr = sorted(FB.n_from.unique()); i300 = fr.index(300)
fig, ax = plt.subplots(figsize=(7.4, 3.2)); ax.axvspan(i300 - .5, len(fr) - .6, color="#eef5fd", zorder=0)
for q, mk in [("01", "o"), ("10", "s")]:
    v = FB[FB.target == q].set_index("n_from").same_strong_pct.reindex(fr); ax.plot(range(len(fr)), v, color=QCOLOR[q], marker=mk, lw=2, ms=6, label=f"{q} {QN[q]}", ls="-" if q == "01" else "--")
    if q == "10":
        for k, dy in [(250, -13), (300, 8), (400, -13)]: ax.annotate(f"{v[k]:.1f}", (fr.index(k), v[k]), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=8, color=INK)
ax.axhline(80, color=GREY, ls="--", lw=1); ax.text(-.4, 80.6, "標準 80%", va="bottom", fontsize=7.5, color=INK)
ax.set_xticks(range(len(fr))); ax.set_xticklabels([f"{a:,}" for a in fr], fontsize=7.5); ax.set_xlim(-.5, len(fr) - .6); ax.set_ylim(50, 110); chosen(ax, i300 - .5, "採用 300 件以上")
ax.set_xlabel("條件的件數（每一級的起點）"); ax.set_ylabel("仍然同方向而且明顯的比例（%）"); ax.legend(loc="lower right"); graph(ax); save(fig, "min_count_fine", "只有被告有律師的條件，到 300 件時明顯變穩定")

# ---------- 第五章：最多項數 ----------
LN = rd("experiments/E0_E1/E1_length.csv", dtype={"target": str}); LN = LN[(LN.plan == "B") & LN.k.between(2, 6)]
fig, ax = plt.subplots(figsize=(5.4, 2.9)); ax.axvspan(1.7, 3.5, color="#eef5fd", zorder=0)
for q, mk in [("01", "o"), ("10", "s")]:
    v = LN[LN.target == q].set_index("k").pct; ax.plot(v.index, v, color=QCOLOR[q], marker=mk, lw=2, ms=6, label=f"{q} {QN[q]}", ls="-" if q == "01" else "--")
    for k in [2, 3]: ax.annotate(f"{v[k]:.1f}", (k, v[k]), xytext=(9, 3), textcoords="offset points", fontsize=8, color=INK)
v4 = LN[LN.k == 4].set_index("target").pct; ax.annotate(f"4 項：{v4['01']:.1f}、{v4['10']:.1f}", (4, 6), xytext=(8, 4), textcoords="offset points", ha="left", fontsize=8, color=INK)
ax.axhline(5, color=GREY, ls="--", lw=1); ax.text(6.25, 5.6, "標準 5%", ha="right", va="bottom", fontsize=7.5, color=INK)
ax.set_xticks(range(2, 7)); ax.set_xlim(1.7, 6.3); ax.set_ylim(-2, 54); chosen(ax, 3.5, "採用最多 3 項", ha="right", dx=-4); ax.set_xlabel("條件的項數"); ax.set_ylabel("提供新資訊的條件比例（%）"); ax.legend(loc="upper right"); graph(ax); save(fig, "max_items", "第 4 項特徵幾乎沒有帶來新資訊")
ck.ok("3 項至少一種代理情形達 5%，4 項都不到", LN[LN.k == 3].pct.max() >= 5 and LN[LN.k == 4].pct.max() < 5)

# ---------- 第五章：Fisher 檢定的例子 ----------
from scipy.stats import hypergeom
CS = pd.read_parquet(ROOT / "experiments/conditions/B_select.parquet").set_index("condition"); pr, zc = CS.loc["專業=保險"], CS.loc["專業=保險 & 法院=臺北地方法院"]; xs_ = np.arange(0, 96); pm = hypergeom.pmf(xs_, pr.n_z, pr.n10, zc.n_z) * 100; ex = zc.n_z * pr.n10 / pr.n_z
fig, ax = plt.subplots(figsize=(6.6, 2.9)); ax.bar(xs_, pm, width=.9, color="#9aa5b1"); ax.set_ylim(0, pm.max() * 1.3); ax.annotate(f"如果和其他法院沒有差別\n大約 {ex:.0f} 件", (ex, pm.max()), xytext=(26, 2), textcoords="offset points", va="center", fontsize=8.5, color=INK)
ax.axvline(zc.n10, color=C2, lw=2.2); ax.text(zc.n10 - 1.2, pm.max() * .75, f"實際 {zc.n10} 件", ha="right", va="center", color=INK); ax.set_xlim(-1, 95); ax.set_xlabel(f"臺北 {zc.n_z} 件保險案件中，只有被告有律師的件數"); ax.set_ylabel("碰巧出現的機率（%）"); ax.grid(axis="x", visible=False); save(fig, "fisher_example", "實際件數遠超過碰巧會出現的範圍")
ck.ok("Fisher 例子：18 與 86", round(ex) == 18 and zc.n10 == 86)

# ---------- 第六章：每一步留下幾條規則 ----------
EA = pd.read_parquet(ROOT / "experiments/plan_B/E3_rules.parquet"); vc = EA.value_class.value_counts(); ER = rd("experiments/plan_B/E5_rule_eval.csv"); n_ = len(EA); ST_ = [("候選規則", n_)]
for lab, key in [("不是冗餘", "冗餘"), ("夠明顯（1.5 倍）", "近獨立"), ("有新資訊", "由父條件解釋"), ("挑規律段件數足夠", "明顯且有新資訊（挑規律段件數不足）"), ("挑規律段同方向", "明顯且有新資訊（挑規律段反轉）"), ("通過統計檢定", "明顯且有新資訊（挑規律段未通過檢定）")]: n_ -= int(vc[key]); ST_.append((lab, n_))
ST_ += [("合併相似的規則", len(ER)), ("逐年檢查", int(ER.robust.sum()))]; fig, ax = plt.subplots(figsize=(6.8, 3.9)); col = [GREY] + [C1] * 3 + [C2] * 3 + ["#7a5cc4"] * 2
for i, ((lab, v), c) in enumerate(zip(ST_, col)): ax.barh(i, v, left=-v / 2, color=c, height=.72); ax.text(v / 2 + 60, i, f"{v:,}", va="center", fontsize=8.5, color=INK)
ax.set_yticks(range(len(ST_))); ax.set_yticklabels([a_ for a_, _ in ST_]); ax.invert_yaxis(); ax.set_xlim(-2600, 3150); ax.set_xticks([]); ax.grid(False); ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
for c, lab in [(C1, "用找規律段"), (C2, "用挑規律段"), ("#7a5cc4", "用 2017 到 2022 年全部")]: ax.barh(0, 0, color=c, label=lab)
ax.set_xlabel("條的長度代表留下的規則數"); ax.legend(loc="lower right", fontsize=7.8); save(fig, "funnel", f"{ST_[0][1]:,} 條候選規則，最後留下 {ST_[-1][1]} 條")
ck.ok("漏斗：5,048、424、399、152、123、122", [v for _, v in ST_][0] == 5048 and [v for _, v in ST_][4:] == [424, 399, 152, 123, 122])

# ---------- 第六章：檢定通過與沒通過的規則 ----------
E3 = pd.read_parquet(ROOT / "experiments/plan_B/E3_rules.parquet"); F = E3[E3.sel_in_family & ~E3.value_class.str.contains("反轉")]
fig, ax = plt.subplots(figsize=(6.2, 3.5))
for ok, c, mk, lab in [(False, C2, "x", "沒有通過"), (True, C1, "o", "通過")]:
    g = F[F.sel_holm_pass == ok]
    ax.scatter(g.sel_o + 1, g.sel_lift_vs_parent, s=22, color=c, marker=mk, lw=1 if mk == "x" else .6, alpha=.85, label=f"{lab}檢定（{len(g)} 條）", **({} if mk == "x" else {"edgecolors": "white"}))
ax.set_xscale("log"); ax.set_xticks([1, 11, 101, 1001, 10001]); ax.set_xticklabels(["0", "10", "100", "1,000", "10,000"]); ax.xaxis.set_minor_locator(plt.NullLocator())
ratio_axis(ax, "y", [.05, .1, .2, .5, 1, 2, 5]); ax.axhline(1, color=GREY, ls="--", lw=1)
ax.set_xlabel("挑規律段中，條件內屬於該代理情形的件數（對數刻度）"); ax.set_ylabel("相對父條件倍數（對數刻度）"); ax.legend(loc="lower right"); save(fig, "test_pass", "沒有通過檢定的規則，多半是件數太少")
ck.ok("同方向 399 條＝通過 152＋沒通過 247", len(F) == 399 and F.sel_holm_pass.sum() == 152)

# ---------- 第六章：各案由的代理情形 ----------
MC = pd.read_parquet(ROOT / "data/cases_M.parquet", columns=["end_year", "quadrant", "cause_group"]); MC = MC[MC.end_year <= 2022]
cs = pd.crosstab(MC.cause_group, MC.quadrant, normalize="index")[Q4] * 100; cs = cs.sort_values("00"); cn = MC.cause_group.value_counts()
fig, ax = plt.subplots(figsize=(7.4, 6.3)); ax.axhline(.5, color="black", lw=.8)
stacked(ax, [al[Q4]] + list(cs.to_numpy()), [f"全部案件（{len(MC):,} 件）"] + [f"{c}（{cn[c]:,} 件）" for c in cs.index]); ax.set_ylim(len(cs) + .6, -.6)
save(fig, "causes", f"雙方都沒有律師的比例，從{cs.index[0]}的 {cs['00'].iloc[0]:.1f}% 到{cs.index[-1]}的 {cs['00'].iloc[-1]:.1f}%")

# ---------- 第六章：最強的規則，三段資料的倍數 ----------
TR = rd("final_test/test_rules.csv", dtype={"target": str}); TR = TR[TR.set == "v3 B（主要）"]
FR = rd("final_test/frozen_rules_v3_B.csv", dtype={"target": str}).merge(TR[["rule_id", "test_lift_vs_parent", "enough"]], on="rule_id")
nice = lambda s: " ∧ ".join(x.split("=")[1] for x in s.split(" & "))
fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.9))
for a, q in zip(ax, ["01", "10"]):
    g = FR[(FR.target == q) & FR.enough]
    g = pd.concat([g[g.類型 == f"強化型・{t}"].sort_values("conservative", ascending=False).head(5) for t in ["集中", "缺乏"]]); y = np.r_[0:5, 5.6:10.6]
    side = np.sign(np.log(g[["lift_vs_parent", "sel_lift_vs_parent", "test_lift_vs_parent"]].to_numpy(float))); ck.ok(f"{q} 最強的 10 條規則在三段資料同方向", len(g) == 10 and (np.abs(side.sum(axis=1)) == 3).all())
    a.hlines(y, g[["lift_vs_parent", "sel_lift_vs_parent", "test_lift_vs_parent"]].min(axis=1), g[["lift_vs_parent", "sel_lift_vs_parent", "test_lift_vs_parent"]].max(axis=1), color="#c9ced6", lw=2, zorder=1)
    for col, c, mk, lab in [("lift_vs_parent", C1, "o", "找規律段"), ("sel_lift_vs_parent", C2, "s", "挑規律段"), ("test_lift_vs_parent", C3, "D", "最終測試段")]:
        a.scatter(g[col], y, color=c, marker=mk, s=30, edgecolors="white", lw=.7, label=lab, zorder=3)
    a.set_yticks(y); a.set_yticklabels([nice(x) for x in g.condition], fontsize=7.5); a.invert_yaxis(); a.axvline(1, color=GREY, ls="--", lw=1); a.set_xlim(.035, 10)
    ratio_axis(a, "x", [.05, .1, .2, .5, 1, 2, 5]); a.set_xlabel("相對父條件倍數（對數刻度）"); a.set_title(f"{q} {QN[q]}"); a.grid(axis="y", visible=False)
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(.55, -.05)); save(fig, "top_rules", "最強的規則在三段資料中方向都相同")

# ---------- 第六章：最終測試 ----------
T = TR[TR.enough]; fig, ax = plt.subplots(figsize=(4.9, 4.4)); lim = (.04, 9)
ax.fill_between([lim[0], 1], 1, lim[1], color="#f3f4f6", zorder=0); ax.fill_between([1, lim[1]], lim[0], 1, color="#f3f4f6", zorder=0)
ax.plot(lim, lim, color=GREY, ls=":", lw=1); ax.axhline(1, color=GREY, lw=1); ax.axvline(1, color=GREY, lw=1)
for q, mk in [("01", "o"), ("10", "s")]:
    g = T[T.target == q]; ax.scatter(g.frozen_lift_vs_parent, g.test_lift_vs_parent, s=26, color=QCOLOR[q], marker=mk, edgecolors="white", lw=.6, label=f"{q} {QN[q]}（{len(g)} 條）", zorder=3)
for (_, r), (dx, dy, ha) in zip(T[~T.same_direction].iterrows(), [(-8, 2, "right"), (-8, 5, "right"), (8, -8, "left")]):
    ax.scatter(r.frozen_lift_vs_parent, r.test_lift_vs_parent, s=85, facecolors="none", edgecolors="black", lw=1.1, zorder=4)
    ax.annotate(nice(r.condition), (r.frozen_lift_vs_parent, r.test_lift_vs_parent), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.5, color=INK)
for w in "xy": ratio_axis(ax, w, [.05, .1, .2, .5, 1, 2, 5])
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("2017 到 2022 年的相對父條件倍數（找規律段，對數刻度）"); ax.set_ylabel("2023 到 2025 年的相對父條件倍數（對數刻度）"); ax.legend(loc="upper left", fontsize=7.5); save(fig, "final_test", f"{len(T)} 條規則中，{int(T.same_direction.sum())} 條在新年份方向相同")
ck.ok("最終測試：120 條中 117 條同方向", len(T) == 120 and T.same_direction.sum() == 117)

# ---------- 第六章：打亂新資料 ----------
NU = rd("post_test/rules_test_null.csv").same_direction_pct; ac = T.same_direction.mean() * 100; fig, ax = plt.subplots(figsize=(6.6, 2.8))
ax.hist(NU, bins=np.arange(25 - 1.25, 100 + 2.5, 2.5), color="#9aa5b1", edgecolor="white", lw=.6); top = ax.get_ylim()[1] * 1.12; ax.set_ylim(0, top)
ax.text(NU.mean(), top * .97, f"打亂 {len(NU):,} 次，平均 {NU.mean():.1f}%，最高 {NU.max():.1f}%", ha="center", va="top", fontsize=8.5, color=INK); ax.axvline(ac, color=C2, lw=2); ax.text(ac - 1, top * .55, f"實際資料\n{ac:.1f}%", ha="right", va="center", color=INK)
ax.set_xlim(25, 101); ax.set_xlabel("在 2023 到 2025 年同方向的規則比例（%）"); ax.set_ylabel(f"次數（共 {len(NU):,} 次）"); ax.grid(axis="x", visible=False); save(fig, "test_null", "規則在新年份同方向的比例，遠高於碰巧的結果")
ck.ok("打亂的最大值小於實際值", NU.max() < ac)

# ---------- 第六章：四組比較 × 分層方式 ----------
T4 = rd("final_test/test_4A.csv"); T4 = T4[(T4.definition == "全勝") & (T4.strategy == "S1")].set_index("contrast"); SS = [f"S{i}" for i in range(6)]
SN = ["S0 不分層", "S1 主要分層", "S2 換特徵", "S3 結局分群", "S4 傾向分數", "S5 決策樹"]
fig, ax = plt.subplots(2, 2, figsize=(6.8, 5.6), sharey=True, sharex=True); ax = ax.ravel()
for a, c in zip(ax, CON):
    a.axvline(0, color=GREY, lw=1, zorder=1)
    g = full[full.contrast == c].set_index("strategy").loc[SS]; col = ["#9aa5b1", C1] + ["#7fb3ec"] * 4
    for i, s in enumerate(SS):
        r = g.loc[s] ; a.errorbar(r.adj_diff * 100, i, xerr=[[(r.adj_diff - r.ci_lo) * 100], [(r.ci_hi - r.adj_diff) * 100]], fmt="o", ms=6, color=col[i], capsize=2, lw=1.2)
        a.text(r.adj_diff * 100, i - .28, sign(r.adj_diff * 100), ha="center", fontsize=7.5, color=INK, bbox=dict(fc="white", ec="none", pad=.4))
    r = T4.loc[c]; a.errorbar(r.adj_diff * 100, 6.4, xerr=[[(r.adj_diff - r.ci_lo) * 100], [(r.ci_hi - r.adj_diff) * 100]], fmt="D", ms=6, color=C3, capsize=2, lw=1.2); a.text(r.adj_diff * 100, 6.12, sign(r.adj_diff * 100), ha="center", fontsize=7.5, color=INK, bbox=dict(fc="white", ec="none", pad=.4))
    a.axhline(5.65, color="#c9ced6", lw=.8); a.set_title(CON[c].replace("\n", ""), fontsize=8.5); a.grid(axis="y", visible=False)
ax[0].set_yticks(list(range(6)) + [6.4], SN + ["S1（2023 到 2025 年）"], fontsize=8); ax[2].tick_params(axis="y", labelsize=8); ax[0].set_ylim(6.9, -.8); ax[0].set_xlim(-36, 48); fig.supxlabel("有律師和沒有律師的差距（百分點）", fontsize=8.5); save(fig, "outcome_gap", "被告端的差距大而且穩定，原告端的差距小而且不穩定")

# ---------- 第六章：逐年差距 ----------
YG = rd("post_test/yearly_4A.csv"); YG = YG[YG.definition == "全勝"]; SPAN = 13
fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True)
for a, c in zip(ax.ravel(), CON):
    g = YG[YG.contrast == c].sort_values("year"); v = g.adj_diff.to_numpy() * 100; yr = g.year.to_numpy(); old = yr <= 2022; lo, hi = v[old].min(), v[old].max()
    a.axhspan(lo, hi, color="#e3e6ea", zorder=0); a.plot(yr, v, color="#9aa5b1", lw=1.5, zorder=2)
    a.errorbar(yr, v, yerr=[v - g.ci_lo * 100, g.ci_hi * 100 - v], fmt="none", color="#9aa5b1", lw=1, capsize=2, zorder=2)
    a.scatter(yr[old], v[old], color=C1, s=34, zorder=3, label="2017 到 2022 年"); a.scatter(yr[~old], v[~old], color=C3, marker="D", s=38, zorder=3, label="2023 到 2025 年")
    for x, y, e in zip(yr, v, g.ci_hi * 100): a.text(x, e + .35, sign(y), ha="center", va="bottom", fontsize=7.5, color=INK)
    mid = (v.min() + v.max()) / 2; a.set_ylim(mid - SPAN / 2, mid + SPAN / 2 + .8); a.set_title(CON[c].replace("\n", ""), fontsize=8.5); a.axvline(2022.5, color=GREY, ls="--", lw=.8); a.grid(axis="x", visible=False); a.set_xticks(yr)
    if a.get_ylim()[0] < 0 < a.get_ylim()[1]: a.axhline(0, color=GREY, lw=1)
for a in ax[:, 0]: a.set_ylabel("差距（百分點）")
for a, tg in zip(ax.ravel(), "abcd"): graph(a, f"({tg})", a.get_title())
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(.5, -.04)); save(fig, "yearly_gap", "被告端的差距沒有縮小，原告端的 01 vs 00 逐年擴大")

# ---------- 第六章：難案假設 ----------
H = rd("stage4A/hard_case.csv"); H = H[H.cut.str.startswith("80/20")].assign(p=0); H2 = rd("final_test/test_hard_case.csv").assign(p=1); HH = pd.concat([H, H2])
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.8))
for a, (c, t, yl) in zip(ax, [("q01−q00", "原告端（01 vs 00）", (-14, 1)), ("q10−q00", "被告端（10 vs 00）", (0, 37))]):
    for j, (d, col) in enumerate([("一面倒", "#9aa5b1"), ("較不明朗", C1)]):
        g = HH[(HH.contrast == c) & (HH.difficulty == d)].sort_values("p"); v = g.adj_diff * 100; x = g.p + (j - .5) * .34
        a.bar(x, v, width=.32, color=col, label=f"{d}的案件"); a.errorbar(x, v, yerr=[v - g.ci_lo * 100, g.ci_hi * 100 - v], fmt="none", color=INK, lw=1, capsize=2)
        for xx, vv, lo, hi in zip(x, v, g.ci_lo * 100, g.ci_hi * 100): a.text(xx, hi + .6 if vv > 0 else lo - .3, sign(vv), ha="center", va="bottom" if vv > 0 else "top", fontsize=8, color=INK)
    a.axhline(0, color=GREY, lw=1); a.set_ylim(yl); a.set_xticks([0, 1]); a.set_xticklabels(["2017 到 2022 年\n（挑規律段）", "2023 到 2025 年"]); a.set_title(t); a.set_ylabel("差距（百分點）"); a.grid(axis="x", visible=False)
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(.5, -.07)); save(fig, "hard_case", "原告端在兩個期間的模式相反，整體不支持難案假設")

# ---------- 第六章：配置類型 ----------
P = rd("stage4B/typology_profiles.csv"); fig, ax = plt.subplots(figsize=(7.4, 1.9))
stacked(ax, P[["p00", "p01", "p10", "p11"]].to_numpy(), [f"第{a}群\n（{n:,} 件）" for a, n in zip("一二", P.n_cases)]); save(fig, "typology", "約六成四的案件，雙方幾乎都沒有律師")

# ---------- 第六章：換門檻總覽 ----------
TL = rd("robustness/threshold_lift_grid.csv"); TRU = rd("robustness/threshold_rules.csv").set_index("setting"); TE = rd("robustness/threshold_E4E5.csv"); K = "formal_exact_or_similar_pct"
rows = [("最少件數（採用 300 件）", f"{int(m):,} 件", v) for m, v in TRU[(TRU.lift == 1.5) & (TRU.mmin != 300)][["mmin", K]].to_numpy(float)]
rows += [("明顯的門檻（採用 1.5 倍）", f"{r.lift:g} 倍", getattr(r, K)) for r in TL.itertuples() if r.lift != 1.5]
for p, main, t, u in [("e_parent_min", 10, "父條件預期件數（採用 10 件）", "件"), ("min_year_n", 100, "每年最少件數（採用 100 件）", "件"), ("exceptions", 1, "容許例外（採用 1 年）", "年")]:
    rows += [(t, f"{int(r.value)} {u}", getattr(r, K)) for r in TE[(TE.param == p) & (TE.value != main)].itertuples()]
rows += [("特徵（採用 6 個）", "拿掉法院", TRU.loc["拿掉法院特徵", K])]
fig, ax = plt.subplots(figsize=(7.2, 5.4)); y, pos, last = 0, [], None
for g, lab, v in rows:
    if g != last: y += .9; ax.text(0, y - .05, g, fontsize=8, color="black", va="center"); y += .85; last = g
    ax.barh(y, v, color=C1 if v >= 90 else C2, height=.7); ax.text(v + 1, y, f"{v:.1f}%", va="center", fontsize=8, color=INK); pos.append((y, lab)); y += 1
ax.axvline(90, color="black", ls="--", lw=1); ax.text(90, -.15, "標準 90%", ha="center", fontsize=8); ax.set_yticks([a for a, _ in pos]); ax.set_yticklabels([b for _, b in pos], fontsize=8); ax.set_ylim(y - .3, .2); ax.set_xlim(0, 110)
for c, lab in [(C1, "達到標準"), (C2, "沒有達到標準")]: ax.barh(-9, 0, color=c, label=lab)
ax.set_ylim(y - .3, .2); ax.grid(axis="y", visible=False); ax.set_xlabel("主要規則（122 條）仍被找到的比例（%）"); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.1), ncol=2)
NP = sum(v >= 90 for *_, v in rows); save(fig, "threshold_overview", f"試過 {len(rows)} 種換法，{NP} 種仍找回九成以上的主要規則"); print("換門檻：", len(rows), NP, [(g[:4], l, v) for g, l, v in rows if v < 90])

# ---------- 第六章：置換檢定 ----------
N = rd("robustness/permutation_null.csv"); act = int(rd("robustness/permutation_summary.csv").query("metric=='n_selected'").actual.iloc[0])
fig, ax = plt.subplots(figsize=(6.6, 2.8))
for k, c, lab in [("全體打亂", "#9aa5b1", "全部打亂"), ("案由內打亂", C1, "在同一個案由內打亂")]:
    v = N[N.null == k].n_selected; ax.hist(v, bins=np.arange(-.5, 131.5, 1), color=c, label=f"{lab}（平均 {v.mean():.{2 if v.mean() < 1 else 1}f} 條）")
ax.axvline(act, color=C2, lw=2); ax.text(act - 1.5, 60, f"實際資料\n{act} 條", ha="right", va="center", color=INK)
ax.set_xlim(-3, 131); ax.set_xlabel("找到的規則數"); ax.set_ylabel("次數（共 100 次）"); ax.legend(loc="upper center"); ax.grid(axis="x", visible=False); save(fig, "permutation", f"打亂資料後，找到的規則遠少於實際的 {act} 條")

# ---------- 第六章：固定特徵後打亂 ----------
PF = rd("robustness/permutation_fixed_summary.csv").sort_values("null_mean", ascending=False); y = np.arange(len(PF)); fig, ax = plt.subplots(figsize=(6.6, 2.9))
ax.barh(y, PF.real_kept_mean, color=C1, height=.6, edgecolor="white", lw=1, label="和實際規則相同"); ax.barh(y, PF.null_mean - PF.real_kept_mean, left=PF.real_kept_mean, color="#c9ced6", height=.6, edgecolor="white", lw=1, label="和實際規則不同")
for i, r in zip(y, PF.itertuples()): ax.text(r.null_mean + 1.2, i, f"{r.null_mean:.1f}", va="center", color=INK)
ax.axvline(act, color=C2, lw=2); ax.text(act + 1.5, 5.6, f"實際資料\n{act} 條", va="center", color=INK); ax.set_yticks(y); ax.set_yticklabels([s.replace("×", " × ").replace("  ", " ") if s != "專業" else "專業類別" for s in PF.fixed]); ax.invert_yaxis()
ax.set_xlim(0, 145); ax.set_xlabel("打亂後平均找到的規則數"); ax.set_ylabel("固定的特徵"); ax.legend(loc="lower center", bbox_to_anchor=(.45, 1), ncol=2); ax.grid(axis="y", visible=False); save(fig, "permutation_fixed", "大部分的規則和案由、金額、程序有關")

# ---------- 第五章：S3 三群的結局 ----------
CP = rd("stage4A/cluster_profiles.csv")
fig, a3 = plt.subplots(figsize=(6.8, 2.5)); ax = [a3]
CP["其他結局"] = CP["pct_移送管轄"] + CP["pct_撤回、和解、其他"]; left = np.zeros(len(CP))
for col, lab, c in [("pct_原告勝訴", "原告勝訴", C1), ("pct_勝敗互見", "勝敗互見", C4), ("pct_原告敗訴", "原告敗訴", C2), ("pct_裁定駁回", "裁定駁回", "#9aa5b1"), ("其他結局", "其他", "#dfe3e8")]:
    ax[0].barh(range(len(CP)), CP[col], left=left, color=c, height=.6, edgecolor="white", lw=1.2, label=lab)
    for i, v in enumerate(CP[col]):
        if v >= 7: ax[0].text(left[i] + v / 2, i, f"{v:.1f}%", ha="center", va="center", fontsize=7.5, color="black")
    left += CP[col].to_numpy()
ax[0].set_yticks(range(len(CP))); ax[0].set_yticklabels([f"第{a}群" for a in "一二三"]); ax[0].invert_yaxis(); ax[0].set_xlim(0, 100); ax[0].grid(axis="y", visible=False)
ax[0].set_xlabel("雙方都沒有律師時，各種結局的比例（%）"); ax[0].legend(loc="upper center", bbox_to_anchor=(.5, -.3), ncol=5, fontsize=7.5, columnspacing=1, handlelength=1)
save(fig, "strata_methods", "結局相似的案件放在同一群")

# ---------- 第五章：S2 到 S5 的選擇依據 ----------
SUB = rd("experiments/strata/strata_subsets.csv").fillna({"strata": ""}); GR = rd("experiments/strata/strata_greedy.csv"); FN = {"cause_group": "案由", "amount_bin": "金額", "procedure": "程序", "court_type": "法院類型", "specialty": "專業", "court": "法院"}
fig, ax = plt.subplots(2, 2, figsize=(7.8, 6.2)); ax = ax.ravel(); u = SUB[SUB.contrast == "q01−q00"].set_index("strata"); gr = GR[GR.contrast == "q01−q00"].sort_values("step").iloc[:5]; cur = []
for st in gr.itertuples():
    if st.step:
        cd = [(f, u.loc["×".join(x for x in FN if x in cur + [f])]) for f in FN if f not in cur]; cd = [(f, r_) for f, r_ in cd if r_.coverage_pct >= 90]
        ax[0].scatter([st.step] * len(cd), [r_.adj_diff * 100 for _, r_ in cd], color="#b8bec7", s=20, zorder=2, label="其他候選特徵" if st.step == 1 else None); cur.append(st.added)
ax[0].plot(gr.step, gr.adj_diff * 100, color=C1, marker="o", lw=2, ms=6, zorder=3, label="選中的特徵")
for st in gr.itertuples(): ax[0].annotate(sign(st.adj_diff * 100), (st.step, st.adj_diff * 100), xytext=(0, 8) if st.step else (9, -3), textcoords="offset points", ha="center" if st.step else "left", fontsize=7.5, color=INK)
ax[0].set_xticks(gr.step); ax[0].set_xticklabels(["不分層"] + [f"＋{x}" for x in gr.added_name[1:].str.replace("專業", "專業類別")], fontsize=7.5); ax[0].set_ylim(-30, 3); ax[0].set_xlim(-.4, 4.4); ax[0].set_xlabel("依序加入的特徵"); ax[0].set_ylabel("調整後差距（百分點）"); ax[0].legend(loc="lower right"); graph(ax[0], "(a)", "S2：先加入影響最大的特徵")
KS = rd("stage4A/cluster_k_selection.csv"); ax[1].plot(KS.K, KS.ARI, color=C1, marker="o", lw=2, ms=6); ax[1].axhline(.8, color=GREY, ls="--", lw=1); ax[1].text(12, .81, "標準 0.8", ha="right", va="bottom", fontsize=7.5, color=INK)
for r_ in KS[KS.K <= 4].itertuples(): ax[1].annotate(f"{r_.ARI:.3f}", (r_.K, r_.ARI), xytext=(7, 4 if r_.K != 2 else -13), textcoords="offset points", fontsize=7.5, color=INK)
kb = KS[KS.chosen].iloc[0]; ax[1].scatter(kb.K, kb.ARI, s=130, facecolors="none", edgecolors="black", lw=1.2, zorder=4); ax[1].set_ylim(.35, 1.03); ax[1].set_xticks(range(2, 13)); ax[1].set_xlabel("群數"); ax[1].set_ylabel("兩次分群的一致程度（ARI）"); graph(ax[1], "(b)", f"S3：選 {int(kb.K)} 群")
PSR = rd("stage4A/ps_summary.csv").set_index("contrast").loc["q01−q00"]; p5 = [PSR[f"q{k}_n_a"] / (PSR[f"q{k}_n_a"] + PSR[f"q{k}_n_c"]) * 100 for k in range(1, 6)]
ax[2].bar(range(5), p5, color=C1, width=.6, zorder=2); ax[2].set_xticks(range(5)); ax[2].set_xticklabels(["1\n（最低）", "2", "3", "4", "5\n（最高）"], fontsize=7.5); ax[2].set_ylim(0, 47); ax[2].set_xlabel("依請律師的機率分成五組"); ax[2].set_ylabel("只有原告有律師的比例（%）")
for i, v in enumerate(p5): ax[2].text(i, v + .8, f"{v:.1f}", ha="center", fontsize=7.5, color=INK)
graph(ax[2], "(c)", "S4：機率越高，請律師的越多"); TD = rd("stage4A/tree_depth_selection.csv"); tb = TD[TD.chosen].iloc[0]
ax[3].plot(TD.depth, TD.logloss_select, color=C1, marker="o", lw=1.8, ms=3.5); ax[3].scatter(tb.depth, tb.logloss_select, s=110, facecolors="none", edgecolors="black", lw=1.2, zorder=4); ax[3].annotate(f"深度 {int(tb.depth)}，誤差最小", (tb.depth, tb.logloss_select), xytext=(-4, 22), textcoords="offset points", ha="right", fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=GREY, lw=.8))
ax[3].set_xlabel("樹的深度"); ax[3].set_ylabel("挑規律段的預測誤差"); graph(ax[3], "(d)", "S5：深度 20 之後幾乎不再改善"); save(fig, "strata_choice", "S2 到 S5 的設定怎麼決定")

# ---------- 第五章：兩條規則的逐年倍數 ----------
YM = pd.read_parquet(ROOT / "data/cases_M.parquet", columns=["end_year", "quadrant", "cause_group", "specialty", "court"]); YM = YM[YM.end_year <= 2022]


def yr_ratio(par, ct):
    g, h_ = YM[par], YM[par & (YM.court == ct)]; n_ = h_.groupby("end_year").size(); o_ = (h_.quadrant == "10").groupby(h_.end_year).sum(); return (o_ + .5) / (n_ * (g.quadrant == "10").groupby(g.end_year).mean() + .5)


fig, ax = plt.subplots(figsize=(6.4, 3.0))
for v, lab, c, mk, ls in [(yr_ratio(YM.specialty == "保險", "臺北地方法院"), "保險 ∧ 臺北地方法院（保留）", C1, "o", "-"), (yr_ratio(YM.cause_group == "買賣", "桃園地方法院"), "買賣 ∧ 桃園地方法院（排除）", C2, "s", "--")]:
    ax.plot(v.index, v, color=c, marker=mk, ls=ls, lw=2, ms=6, label=lab)
    for x_, y_ in v.items(): ax.annotate(f"{y_:.2f}", (x_, y_), xytext=(0, 7 if mk == "o" or x_ != 2019 else -14), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
ax.axhline(1, color=GREY, ls="--", lw=1); ax.text(2022.35, .93, "1 倍：和父條件相同", ha="right", va="top", fontsize=7.5, color=INK); ax.set_ylim(0, 7.4); ax.set_xlim(2016.6, 2022.4); ax.set_xlabel("終結年"); ax.set_ylabel("相對父條件倍數"); ax.legend(loc="upper left", ncol=2); graph(ax); save(fig, "rule_yearly", "一條規則每年都成立，另一條只有 2019 年特別高")

# ---------- 第五章：特徵平衡 ----------
BL = rd("stage4A/strata_balance.csv"); fig, ax = plt.subplots(figsize=(6.8, 3.4)); SL = ["S0 不分層", "S1 主要分層", "S2 換特徵", "S3 結局分群", "S4 傾向分數", "S5 決策樹"]
for (c, t), col, mk, off in zip(CON.items(), [C1, C3, C2, C4], "oDs^", [-.21, -.07, .07, .21]):
    v = BL[BL.contrast == c].set_index("strategy").max_abs_smd.reindex(SS); ax.scatter(v, np.arange(6) + off, color=col, marker=mk, s=42, edgecolors="white", lw=.6, zorder=3, label=t.split("\n")[1].strip("（）"))
ax.axvline(.1, color="black", ls="--", lw=1); ax.text(.115, -.45, "慣例 0.1", fontsize=8, va="center"); ax.set_yticks(range(6)); ax.set_yticklabels(SL); ax.set_ylim(5.55, -.7); ax.set_xlim(0, 1.22); ax.set_xlabel("兩組差最多的特徵差多少（標準化差異，越小越相近）")
for y_ in np.arange(.5, 5): ax.axhline(y_, color="#e3e3e3", lw=.8)
ax.legend(loc="lower right", ncol=2, title="四組比較", title_fontsize=8); graph(ax); ax.grid(axis="y", visible=False); save(fig, "strata_balance", "S1 在四組比較中都接近慣例的 0.1")

# ---------- 第六章：兩種「贏」的定義 ----------
fig, ax = plt.subplots(figsize=(6.8, 3.1)); two = tri[tri.strategy == "S1"].set_index(["contrast", "definition"])
for j, (d_, c_) in enumerate([("全勝", C1), ("至少部分勝訴", C4)]):
    g = two.xs(d_, level="definition").loc[list(CON)]; v = g.adj_diff.to_numpy() * 100; x_ = np.arange(4) + (j - .5) * .36; ax.bar(x_, v, width=.34, color=c_, label=d_); ax.errorbar(x_, v, yerr=[v - g.ci_lo * 100, g.ci_hi * 100 - v], fmt="none", color=INK, lw=1, capsize=2)
    for a_, b_, lo, hi in zip(x_, v, g.ci_lo * 100, g.ci_hi * 100): ax.text(a_, hi + .7 if b_ > 0 else lo - .7, sign(b_), ha="center", va="bottom" if b_ > 0 else "top", fontsize=8, color=INK)
ax.axhline(0, color=GREY, lw=1); ax.set_xticks(range(4)); ax.set_xticklabels([f"{t.split('：')[0]}\n{t.split(chr(10))[1].strip('（）')}" for t in CON.values()]); ax.set_ylim(-9, 34); ax.set_ylabel("調整後差距（百分點）"); ax.legend(loc="upper left", title="「贏」的定義", title_fontsize=8); ax.grid(axis="x", visible=False); save(fig, "win_definition", "被告端不受定義影響，原告端的 01 vs 00 方向會反過來")

# ---------- 附錄 A：明顯的門檻 ----------
G = rd("robustness/threshold_lift_grid.csv"); fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.9))
ax[0].plot(G.lift, G.n_robust, color=C1, marker="o", lw=2, ms=6)
for r in G.itertuples(): ax[0].annotate(str(r.n_robust), (r.lift, r.n_robust), xytext=(5, 5), textcoords="offset points", fontsize=7.5, color=INK)
ax[0].set_ylabel("規則名單的條數"); ax[0].set_ylim(0, 245)
ax[1].plot(G.lift, G.formal_eligible_exact_or_similar_pct, color=C1, marker="o", lw=2, ms=6, label="仍符合新門檻的主要規則")
ax[1].plot(G.lift, G.formal_exact_or_similar_pct, color=C2, marker="s", lw=2, ms=5, ls="--", label="全部主要規則（122 條）"); ax[1].set_ylabel("仍被找到的比例（%）"); ax[1].set_ylim(0, 108); ax[1].legend(loc="lower left")
for a in ax: a.axvline(1.5, color=GREY, ls="--", lw=1); a.set_xlabel("「明顯」的門檻（倍）"); a.set_xticks([1.25, 1.5, 1.75, 2, 2.25, 2.5])
chosen(ax[0], 1.5, "採用 1.5 倍"); chosen(ax[1], 1.5, "採用 1.5 倍", y=.5)
graph(ax[0], "(a)", "規則有幾條"); graph(ax[1], "(b)", "主要規則找回多少"); save(fig, "strength_threshold", "門檻提高時，規則逐漸減少，沒有突然改變的地方")

# ---------- 附錄 A：每層最少件數 ----------
MS = rd("robustness/threshold_4A_minscan.csv"); MS = MS[MS.definition == "全勝"]; xs = sorted(MS.min_per_stratum.unique()); fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.1))
for (c, t), col, mk, st_ in zip(CON.items(), [C1, C3, C2, C4], "oDs^", ["-", "--", "-.", ":"]):
    g = MS[MS.contrast == c].sort_values("min_per_stratum"); lab = t.split("\n")[1].strip("（）") + ("（原告端）" if t.startswith("原") else "（被告端）")
    ax[0].plot(range(len(xs)), g.adj_diff * 100, color=col, marker=mk, ls=st_, lw=2, ms=5, label=lab); ax[1].plot(range(len(xs)), g.coverage_pct, color=col, marker=mk, ls=st_, lw=2, ms=5)
for a in ax: a.axvspan(xs.index(10), xs.index(100), color="#eef5fd", zorder=0); a.axvline(xs.index(30), color=GREY, ls="--", lw=1); a.set_xticks(range(len(xs))); a.set_xticklabels(xs, fontsize=7.5); a.set_xlabel("每層兩組各至少幾件")
chosen(ax[0], xs.index(30), "採用 30 件", y=.5); chosen(ax[1], xs.index(30), "採用 30 件", y=.3)
ax[0].axhline(0, color=GREY, lw=1); ax[0].set_ylabel("調整後差距（百分點）"); ax[1].set_ylabel("有律師組被涵蓋的比例（%）"); ax[1].set_ylim(0, 104)
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.07)); graph(ax[0], "(a)", "差距"); graph(ax[1], "(b)", "涵蓋的案件"); save(fig, "stratum_size", "每層 10 到 100 件之間，差距的變化不到 0.8 個百分點")
ck.ok("26 張圖都已輸出", len(list(O.glob("data_*.png"))) == 26); ck.report()
