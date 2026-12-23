from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent; T, F = ROOT/"tables", ROOT/"figures"
font = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
fm.fontManager.addfont(font)
plt.rcParams.update({"font.family": fm.FontProperties(fname=font).get_name(), "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999", "savefig.dpi": 200})
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
COMBOS = ["雙方無", "僅原告", "僅被告", "雙方有"]; COL = [BLUE, ORANGE, AQUA, YELLOW]
def done(fig, name): fig.savefig(F/name, bbox_inches="tight"); plt.close(fig)
def stacked(d, labels, title, name):
    fig, ax = plt.subplots(figsize=(9, 0.42*len(d)+1.4)); left = np.zeros(len(d)); y = np.arange(len(d))
    for c, col in zip(COMBOS, COL):
        v = d[c+"%"].values
        ax.barh(y, v, left=left, color=col, label=c, height=0.68, edgecolor="white", linewidth=1.5)
        for i, (l, w) in enumerate(zip(left, v)):
            if w >= 7: ax.text(l+w/2, i, f"{w:.0f}", ha="center", va="center", fontsize=8, color="#111111")
        left += v
    ax.set_yticks(y, labels); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("占該類案件比例（%）")
    ax.set_title(title, loc="left", pad=28); ax.legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
    done(fig, name)
a = pd.read_csv(T/"S2_代理分布_金額.csv"); a = a[a.period=="main"].set_index("amt")
order = ["(0,1萬]","(1萬,10萬]","(10萬,50萬]","(50萬,150萬]","(150萬,500萬]","(500萬,1000萬]","(1000萬,∞)","金額缺失"]
stacked(a.loc[order], order, "圖1　各金額級距的律師代理組合（2017–2022）", "fig1_代理_金額.png")
c = pd.read_csv(T/"S2_代理分布_案由.csv"); c = c[c.period=="main"].nlargest(15, "n").sort_values("雙方無%", ascending=False)
stacked(c, [f"{r.cause_group}（{r.n:,}）" for r in c.itertuples()], "圖2　件數前15案由的律師代理組合（2017–2022）", "fig2_代理_案由.png")

r = pd.read_csv(T/"S1_穩健性.csv")
names = ["被告無律師時，原告請律師","被告有律師時，原告請律師","原告無律師時，被告請律師","原告有律師時，被告請律師"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, sharex=True)
for ax, per, t in zip(axes, ["main","extension"], ["2017–2022", "2023–2025"]):
    for ver, lab, col, off, mk in [("主版本","只算全勝",BLUE,-0.16,"o"), ("至少部分勝訴","部分勝訴也算",ORANGE,0.16,"s")]:
        d = r[(r.版本==ver)&(r.period==per)].set_index("比較").loc[names]; y = np.arange(4)+off
        ax.errorbar(d.分層差pp, y, xerr=[d.分層差pp-d.差_CI低, d.差_CI高-d.分層差pp], fmt=mk, color=col, ms=6, label=lab, capsize=2)
        for v, yy in zip(d.分層差pp, y): ax.text(v, yy-0.1, f"{v:+.1f}", ha="center", va="bottom", fontsize=8)
    ax.axvline(0, color="#666666", lw=1); ax.set_title(t); ax.set_xlabel("請律師那一方的勝率差（百分點）"); ax.set_xlim(-16, 44)
axes[0].set_yticks(range(4), names); axes[0].set_ylim(3.6, -0.6)
axes[1].legend(frameon=False, loc="upper right", bbox_to_anchor=(1.02, -0.18), ncol=2)
fig.suptitle("圖3　固定對方狀態的四組比較（控制案由×金額）", x=0.01, ha="left"); fig.tight_layout(); done(fig, "fig3_四組比較.png")

b = pd.read_csv(T/"S1_各案由比較.csv"); b = b[b.period=="main"]
d0 = b[b.比較==names[2]]; causes = d0.nlargest(15, "M件數").案由.tolist()
fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharey=True, sharex=True)
for ax, nm, t, col in [(axes[0], names[0], "原告請律師（被告無）", BLUE), (axes[1], names[2], "被告請律師（原告無）", ORANGE)]:
    d = b[b.比較==nm].set_index("案由").reindex(causes); y = np.arange(len(causes))
    ax.barh(y, d.分層差pp, color=col, height=0.6, xerr=[d.分層差pp-d.差_CI低, d.差_CI高-d.分層差pp], error_kw={"ecolor":"#555555","lw":1})
    ax.axvline(0, color="#666666", lw=1); ax.set_title(t); ax.set_xlabel("全勝率差（百分點）")
axes[0].set_yticks(range(len(causes)), causes); axes[0].invert_yaxis()
fig.suptitle("圖4　各案由的勝率差（控制金額，2017–2022）", x=0.01, ha="left"); fig.tight_layout(); done(fig, "fig4_各案由差距.png")

h = pd.read_csv(T/"S1_難度檢驗_延伸期.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, th in zip(axes, ["80/20","70/30"]):
    for k, col, off in [("一面倒", BLUE, -0.2), ("較不明朗", ORANGE, 0.2)]:
        d = h[(h.門檻==th)&(h.難度==k)].set_index("比較").loc[names]; y = np.arange(4)+off
        ax.barh(y, d.分層差pp, height=0.36, color=col, label=k)
        for v, yy in zip(d.分層差pp, y): ax.text(v+(0.6 if v>=0 else -0.6), yy, f"{v:+.1f}", va="center", ha="left" if v>=0 else "right", fontsize=8)
    ax.axvline(0, color="#666666", lw=1); ax.set_title(f"門檻 {th}"+("（主要）" if th=="80/20" else "（穩健性）")); ax.set_xlim(-25, 39); ax.set_xlabel("勝率差（百分點）")
axes[0].set_yticks(range(4), names); axes[0].invert_yaxis(); axes[1].legend(frameon=False, loc="upper right")
fig.suptitle("圖5　難案猜想檢驗：以2017–2022分類，看2023–2025", x=0.01, ha="left"); fig.tight_layout(); done(fig, "fig5_難度檢驗.png")

d = d0[d0.案由!="其他"]
fig, ax = plt.subplots(figsize=(8, 5.2))
ax.scatter(d.雙方無律師百分比 if "雙方無律師百分比" in d else d["雙方無律師%"], d.分層差pp, s=50, color=BLUE, edgecolor="white")
for _, x in d.iterrows():
    if x.案由 in ["借貸","信用卡及消費款","分割共有物","強制執行事件","保險事件","繼承","買賣","僱傭及勞動","損害賠償(侵權行為)"]:
        ax.annotate(x.案由, (x["雙方無律師%"], x.分層差pp), fontsize=8, xytext=(4, 3), textcoords="offset points")
ax.axhline(0, color="#666666", lw=1); ax.set_xlabel("該案由雙方都無律師的比例（%）"); ax.set_ylabel("被告請律師的全勝率差（百分點）"); ax.set_xlim(30, 108)
ax.set_title("圖6　兩階段對照：律師稀少程度與勝率差", loc="left"); done(fig, "fig6_兩階段對照.png")
print("案由數", len(d), "Spearman", round(d["雙方無律師%"].corr(d.分層差pp, method="spearman"), 3))
e = b[b.案由.isin(causes)]
