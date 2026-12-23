"""以精確分數判定 4A 的整體辛普森反轉。"""
from argparse import ArgumentParser
from fractions import Fraction
from pathlib import Path
from collections import Counter
import math
import platform
import os
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "simpson/results"
VERIFY = ROOT / "verification/results"
PERIODS = ("2017–2022", "2023–2025")
PAIRS = ("01−00", "11−10", "10−00", "11−01")
MODES = ("全勝", "至少部分勝訴")
STRATA = ("cause_group", "amount_bin", "procedure")
MINIMUM = 30


def rate(wins, n):
    return Fraction(wins, n) if n else None


def sign(value):
    if value is None:
        return None
    return int(value > 0) - int(value < 0)


def gap(x, y):
    return x - y if x is not None and y is not None else None


def flips(x, y):
    return x is not None and y is not None and x * y < 0


def scale(value, factor=100):
    return float(value * factor) if value is not None else None


def exact(value):
    return str(value) if value is not None else None


def classify(b, directions):
    counts = Counter(directions)
    if not directions:
        return "無合格層"
    if len(directions) == 1:
        return "僅一個合格層"
    if counts[0]:
        return "含零差層"
    if counts[1] and counts[-1]:
        return "分層正負混合"
    if b == 0:
        return "B為零"
    if all(d == -sign(b) for d in directions):
        return "嚴格反轉"
    return "各層同向且與B一致"


def evaluate(all_counts, layer_counts):
    """all_counts 和每層值依序是兩組分母與勝訴件數。"""
    a_n, a_w, c_n, c_w = all_counts
    eligible = {layer: row for layer, row in layer_counts.items() if min(row[0], row[2]) >= MINIMUM}
    en_a, ew_a, en_c, ew_c = (sum(r[i] for r in eligible.values()) for i in range(4))
    A = gap(rate(a_w, a_n), rate(c_w, c_n))
    B = gap(rate(ew_a, en_a), rate(ew_c, en_c))
    # 共同權重使用有律師組分母；對照權重用於解釋 B→C。
    detail = []
    by_sign = Counter()
    weight_by_sign = Counter()
    common_control = Fraction()
    composition = Fraction()
    for layer, (n1, w1, n0, w0) in sorted(eligible.items()):
        p1, p0 = Fraction(w1, n1), Fraction(w0, n0)
        w, w0_own = Fraction(n1, en_a), Fraction(n0, en_c)
        d = p1 - p0
        direction = sign(d)
        by_sign[direction] += 1
        weight_by_sign[direction] += w
        common_control += w * p0
        # 以合格對照組原始均值中心化，總和仍完全等於 C−B。
        part = (w0_own - w) * (p0 - Fraction(ew_c, en_c))
        composition += part
        detail.append(dict(zip(STRATA, layer), n_a=n1, wins_a=w1, n_c=n0, wins_c=w0,
                           rate_a_pct=scale(p1), rate_c_pct=scale(p0), rd_pp=scale(d),
                           rd_exact=exact(d), direction=direction, weight=float(w),
                           weight_exact=exact(w), control_own_weight=float(w0_own),
                           C_minus_B_component_pp=scale(part)))
    C = Fraction(ew_a, en_a) - common_control if eligible else None
    if eligible:
        assert C - B == composition and (B - A) + (C - B) == C - A
        assert sum(weight_by_sign.values()) == 1
    reason = classify(B, [row["direction"] for row in detail])
    s = dict(n_all_a=a_n, wins_all_a=a_w, n_all_c=c_n, wins_all_c=c_w,
             rate_all_a_pct=scale(rate(a_w, a_n)), rate_all_c_pct=scale(rate(c_w, c_n)),
             n_eligible_a=en_a, wins_eligible_a=ew_a, n_eligible_c=en_c, wins_eligible_c=ew_c,
             rate_eligible_a_pct=scale(rate(ew_a, en_a)), rate_eligible_c_pct=scale(rate(ew_c, en_c)),
             standard_control_pct=scale(common_control) if eligible else None,
             coverage_a_pct=scale(rate(en_a, a_n)), coverage_c_pct=scale(rate(en_c, c_n)),
             n_strata=len(eligible), A_pp=scale(A), B_pp=scale(B), C_pp=scale(C),
             A_exact=exact(A), B_exact=exact(B), C_exact=exact(C),
             A_sign=sign(A), B_sign=sign(B), C_sign=sign(C),
             A_B_flip=flips(A, B), B_C_flip=flips(B, C), A_C_flip=flips(A, C),
             strict=reason == "嚴格反轉", strict_status=reason,
             strict_both_ge_1pp=(reason == "嚴格反轉" and min(abs(B), abs(C)) >= Fraction(1, 100)),
             zero_present=bool(by_sign[0]), mixed=bool(by_sign[-1] and by_sign[1]),
             B_minus_A_pp=scale(gap(B, A)), C_minus_B_pp=scale(gap(C, B)), C_minus_A_pp=scale(gap(C, A)),
             identity_exact=(gap(B, A) + gap(C, B) == gap(C, A)) if eligible else None)
    for name, x in (("A_B", A), ("B_C", B), ("A_C", A)):
        y = B if name == "A_B" else C
        s[f"{name}_shrink"] = x is not None and y is not None and sign(x) == sign(y) and abs(y) < abs(x)
        s[f"{name}_expand"] = x is not None and y is not None and sign(x) == sign(y) and abs(y) > abs(x)
    for name, d in (("positive", 1), ("negative", -1), ("zero", 0)):
        s[f"{name}_n"] = by_sign[d]
        s[f"{name}_weight_pct"] = scale(weight_by_sign[d]) if eligible else None
    return s, detail


def run_tests():
    def fixture(rows):
        return evaluate(tuple(map(sum, zip(*rows))), {(str(i), "金額", "程序"): r for i, r in enumerate(rows)})[0]

    strict = [(90, 36, 30, 9), (30, 24, 90, 63)]
    assert fixture(strict)["strict"] and fixture(strict)["B_C_flip"]
    mixed = fixture(strict + [(30, 14, 30, 15)])
    assert mixed["B_C_flip"] and mixed["mixed"] and not mixed["strict"]
    shrink = fixture([(30, 12, 90, 27), (90, 72, 30, 21)])
    assert shrink["A_C_shrink"] and not shrink["A_C_flip"] and not shrink["strict"]
    zero = fixture(strict + [(30, 15, 60, 30)])
    assert zero["zero_present"] and zero["strict_status"] == "含零差層"
    assert fixture([strict[0]])["strict_status"] == "僅一個合格層"
    empty = fixture([(29, 20, 30, 20)])
    assert empty["strict_status"] == "無合格層" and empty["C_pp"] is None
    excluded = fixture([(30, 20, 30, 10), (30, 20, 30, 10), (150, 0, 0, 0)])
    assert excluded["A_B_flip"] and excluded["A_C_flip"] and not excluded["B_C_flip"] and not excluded["strict"]
    # 反轉小於 1 百分點也要成立。B=0 屬另一類。
    tiny = fixture([(300, 3, 30, 0), (30, 3, 300, 29)])
    assert tiny["strict"] and not tiny["strict_both_ge_1pp"]
    balanced = fixture([(90, 45, 30, 0), (30, 15, 90, 60)])
    assert balanced["B_sign"] == 0 and not balanced["strict"] and balanced["mixed"]
    print("人工測試通過：七種指定情況，以及不足1百分點的反轉與 B 為零。")


def aggregate():
    fields = ["period", "quadrant", "result", "in_Mj", *STRATA]
    data = pd.read_parquet(ROOT / "data/cases_M.parquet", columns=fields)
    sample = data.loc[data.in_Mj]
    expected = {"原告勝訴", "原告敗訴", "勝敗互見"}
    if set(sample.result) != expected or set(sample.period) != set(PERIODS):
        raise ValueError("Mj 勝敗或期間超出正式定義")
    cell = sample.groupby(["period", *STRATA, "quadrant", "result"], dropna=False, observed=True).size()
    total = sample.groupby(["period", "quadrant", "result"], observed=True).size()
    return cell, total


def build():
    cell, total = aggregate()
    summary, strata = [], []
    for period in PERIODS:
        period_counts = cell.xs(period).unstack(["quadrant", "result"], fill_value=0)
        for pair in PAIRS:
            a, c = pair.split("−")
            full = "原告勝訴" if pair in PAIRS[:2] else "原告敗訴"
            for mode in MODES:
                wins = [full] if mode == MODES[0] else [full, "勝敗互見"]
                all_counts = []
                for q in (a, c):
                    t = total.loc[period, q]
                    all_counts.extend([int(t.sum()), sum(int(t.get(w, 0)) for w in wins)])
                layer_counts = {}
                for layer, g in period_counts.iterrows():
                    if any(pd.isna(x) for x in layer):
                        continue
                    values = []
                    for q in (a, c):
                        values.extend([int(g[q].sum()), sum(int(g.get((q, w), 0)) for w in wins)])
                    layer_counts[layer] = tuple(values)
                key = dict(period=period, comparison=pair, outcome=mode, win_label=full)
                result, details = evaluate(tuple(all_counts), layer_counts)
                summary.append({**key, **result})
                strata.extend({**key, **row} for row in details)
    return pd.DataFrame(summary), pd.DataFrame(strata)


def compare_references(summary, strata):
    baseline = pd.read_csv(VERIFY / "stage4A_validation.csv", dtype={"比較": str})
    layer_ref = pd.read_csv(VERIFY / "stage4A_strata.csv", dtype={**dict.fromkeys(STRATA, str), "比較": str})
    full = summary.loc[summary.outcome.eq(MODES[0])]
    new_layers = strata.loc[strata.outcome.eq(MODES[0])]
    summary_ref = baseline.set_index(["期間", "比較"])
    old_layers = layer_ref.set_index(["期間", "比較", *STRATA])
    assert summary_ref.index.is_unique and old_layers.index.is_unique
    new_index = new_layers.set_index(["period", "comparison", *STRATA]).index
    assert {(p, f"q{cmp.replace('−', '−q')}") for p, cmp in zip(full.period, full.comparison)} == set(summary_ref.index)
    assert {(p, "q" + cmp.replace("−", "−q"), *layer) for p, cmp, *layer in new_index} == set(old_layers.index)
    summary_fields = {
        "n_all_a": "n_有律師組", "n_all_c": "n_對照組",
        "wins_all_a": "有律師組勝訴件數", "wins_all_c": "對照組勝訴件數",
        "n_eligible_a": "合格層有律師組件數", "n_eligible_c": "合格層對照組件數",
        "wins_eligible_a": "合格層有律師組勝訴件數", "wins_eligible_c": "合格層對照組勝訴件數",
        "n_strata": "可比較層數", "coverage_a_pct": "涵蓋有律師組%", "coverage_c_pct": "涵蓋對照組%",
        "A_pp": "原始差距", "B_pp": "可比較層內原始差距", "C_pp": "調整後差距",
    }
    for row in full.to_dict("records"):
        key = row["period"], "q" + row["comparison"].replace("−", "−q")
        ref = summary_ref.loc[key]
        for new, old in summary_fields.items():
            if new.startswith(("n_", "wins_")):
                assert row[new] == ref[old], (key, new)
            else:
                multiplier = 100 if new in {"A_pp", "B_pp", "C_pp"} else 1
                assert math.isclose(row[new], ref[old] * multiplier, abs_tol=1e-10), (key, new)
    for row in new_layers.to_dict("records"):
        key = row["period"], "q" + row["comparison"].replace("−", "−q"), *(row[k] for k in STRATA)
        ref = old_layers.loc[key]
        for field in ("n_a", "n_c", "wins_a", "wins_c", "direction"):
            assert row[field] == ref[field], (key, field)
        assert math.isclose(row["rd_pp"], 100 * ref["difference"], abs_tol=1e-10), key
        assert math.isclose(row["weight"], ref["weight_share"], abs_tol=1e-12), key
    return len(full), len(new_layers)


def comparisons(summary, strata):
    lookup = summary.set_index(["period", "comparison", "outcome"])
    overlaps, sensitivity = [], []
    for pair in PAIRS:
        layer_sets = {}
        for period in PERIODS:
            full = strata.loc[(strata.period == period) & (strata.comparison == pair) & (strata.outcome == MODES[0])]
            alt = strata.loc[(strata.period == period) & (strata.comparison == pair) & (strata.outcome == MODES[1])]
            layer_sets[period] = set(full[list(STRATA)].itertuples(index=False, name=None))
            assert layer_sets[period] == set(alt[list(STRATA)].itertuples(index=False, name=None))
            f, g = (lookup.loc[period, pair, mode] for mode in MODES)
            row = dict(period=period, comparison=pair, n_strata=f.n_strata)
            for mode, vals in zip(("full", "partial"), (f, g)):
                for field in ("A_pp", "B_pp", "C_pp", "A_sign", "B_sign", "C_sign",
                              "strict", "strict_status", "A_B_flip", "B_C_flip", "A_C_flip",
                              "positive_n", "negative_n", "zero_n"):
                    row[f"{mode}_{field}"] = vals[field]
            for label in ("A", "B", "C"):
                row[f"{label}_sign_changed_between_outcomes"] = f[f"{label}_sign"] != g[f"{label}_sign"]
            sensitivity.append(row)
        first, second = (layer_sets[period] for period in PERIODS)
        for layer in sorted(first | second):
            overlaps.append(dict(comparison=pair, **dict(zip(STRATA, layer)),
                                 main=layer in first, extension=layer in second,
                                 membership="兩期共有" if layer in first & second else
                                 "僅主分析期" if layer in first else "僅延伸期",
                                 n_main=len(first), n_extension=len(second), n_shared=len(first & second),
                                 n_main_only=len(first - second), n_extension_only=len(second - first)))
    return pd.DataFrame(sensitivity), pd.DataFrame(overlaps)


def figures(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import BoundaryNorm, ListedColormap
    import numpy as np

    font = Path("C:/Windows/Fonts/msjh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    colors = ("#49546a", "#31838a", "#c45b36")
    fig, axs = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True, layout="constrained")
    for ax, (mode, period) in zip(axs.flat, ((m, p) for m in MODES for p in PERIODS)):
        sub = summary.loc[(summary.period == period) & (summary.outcome == mode)].set_index("comparison").loc[list(PAIRS)]
        y = np.arange(len(PAIRS))
        for offset, (column, label, color) in enumerate(zip(("A_pp", "B_pp", "C_pp"),
                ("A 全體原始", "B 合格層原始", "C 合格層共同權重"), colors)):
            ax.scatter(sub[column], y + (offset - 1) * .15, c=color, label=label, s=32)
        ax.axvline(0, color="#888888", lw=.8)
        ax.set(yticks=y, yticklabels=[p.replace("−", "-") for p in PAIRS], title=f"{period}｜{mode}", xlabel="有律師組與對照組勝率差（百分點）")
        ax.grid(axis="x", alpha=.2)
    handles, names = axs.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=3)
    fig.suptitle("三種全勝／至少部分勝訴率差｜Mj；合格層每組至少 30 件")
    fig.savefig(OUT / "rd_comparison.png", dpi=175)
    plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True, layout="constrained")
    for ax, (mode, period) in zip(axs.flat, ((m, p) for m in MODES for p in PERIODS)):
        sub = summary.loc[(summary.period == period) & (summary.outcome == mode)].set_index("comparison").loc[list(PAIRS)]
        left = np.zeros(len(PAIRS))
        for name, label, color in (("negative", "負差", "#a24943"), ("zero", "零差", "#b8bdc8"),
                                    ("positive", "正差", "#27817a")):
            width = sub[name + "_weight_pct"].fillna(0).to_numpy()
            ax.barh([p.replace("−", "-") for p in PAIRS], width, left=left, color=color, label=label)
            for idx, (l, w, n) in enumerate(zip(left, width, sub[name + "_n"])):
                if w >= 8:
                    ax.text(l + w / 2, idx, f"{n} 層", color="white" if name != "zero" else "black",
                            ha="center", va="center", fontsize=9)
            left += width
        ax.set(title=f"{period}｜{mode}", xlabel="合格層有律師組案件權重（%）", xlim=(0, 100))
    handles, labels = axs.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    fig.suptitle("逐層勝率差方向｜Mj；標籤為層數，完整正／負／零層數見摘要表")
    fig.savefig(OUT / "stratum_directions.png", dpi=175)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
    columns = ["strict", "A_B_flip", "B_C_flip", "A_C_flip"]
    labels = ["嚴格反轉", "A 與 B", "B 與 C", "A 與 C"]
    for ax, mode in zip(axs, MODES):
        sub = summary.loc[summary.outcome.eq(mode)].set_index(["period", "comparison"])
        ordered = sub.loc[[(p, c) for p in PERIODS for c in PAIRS], columns]
        ax.imshow(ordered.astype(int).to_numpy(), cmap=ListedColormap(["#e6ebee", "#a24943"]),
                  norm=BoundaryNorm([-.5, .5, 1.5], 2), aspect="auto")
        ax.set(xticks=range(4), xticklabels=labels, yticks=range(8),
               yticklabels=[f"{p}  {q.replace(chr(8722), chr(45))}" for p, q in ordered.index], title=mode)
        ax.axhline(3.5, color="white", lw=3)
        for y, row in enumerate(ordered.to_numpy()):
            for x, val in enumerate(row):
                ax.text(x, y, "是" if val else "否", ha="center", va="center",
                        color="white" if val else "#263744")
    fig.suptitle("兩期整體反轉判定｜Mj；每列為一個期間與代理對比")
    fig.savefig(OUT / "period_reversal_comparison.png", dpi=175)
    plt.close(fig)


def report(summary, strata, sensitivity, overlap, reference):
    f = summary.loc[summary.outcome.eq(MODES[0])]
    def checks(df):
        return "、".join(f"{label} {int(df[name].sum())} 組" for label, name in
                        (("嚴格反轉", "strict"), ("A 與 B 異號", "A_B_flip"),
                         ("B 與 C 異號", "B_C_flip"), ("A 與 C 異號", "A_C_flip")))
    def rd(x):
        return f"{x:+.2f}" if pd.notna(x) else "不適用"
    lines = [
        "# Phase 2 整體辛普森反轉識別", "",
        f"Python {platform.python_version()}、pandas {pd.__version__}。"
        f"全勝結果與第一階段的 {reference[0]} 個對比、{reference[1]} 個合格層核對一致。",
        "", "依正規化 Mj、案由 × 金額級距 × 程序分層。每組每層至少 30 件。"
        "A 用全體比較樣本，B 用合格層，C 對同一批合格層套用有律師組件數權重。"
        "以精確分數判斷方向；變動以百分點呈現。",
        "", "嚴格反轉要求至少兩個合格層、B 非零，且每層差皆非零並與 B 相反。"
        "A↔B、B↔C、A↔C 只有兩值非零且異號才算反轉，效果量門檻另行記錄。",
        "", f"全勝：{checks(f)}。", f"至少部分勝訴：{checks(summary.loc[summary.outcome.eq(MODES[1])])}。",
        "", "## 全勝主要結果", "",
        "| 期間 | 比較 | A | B | C | 正／負／零層 | 兩組涵蓋率 |", "|---|---|---:|---:|---:|---:|---:|"
    ]
    for r in f.itertuples(index=False):
        lines.append(f"| {r.period} | {r.comparison} | {rd(r.A_pp)} | {rd(r.B_pp)} | {rd(r.C_pp)} | "
                     f"{r.positive_n}/{r.negative_n}/{r.zero_n} | {r.coverage_a_pct:.2f}%／{r.coverage_c_pct:.2f}% |")
    key = f.loc[(f.period == PERIODS[0]) & (f.comparison == PAIRS[0])].iloc[0]
    weights = strata.loc[(strata.period == PERIODS[0]) & (strata.comparison == PAIRS[0]) & (strata.outcome == MODES[0])]
    lines += ["", "## 主分析期 01−00 的差距縮小", "",
              f"B−A 為 {rd(key.B_minus_A_pp)} 個百分點，C−B 為 {rd(key.C_minus_B_pp)}，"
              f"C−A 為 {rd(key.C_minus_A_pp)}；在精確分數下前兩項的和等於第三項。",
              f"合格層有律師組／對照組各 {key.n_eligible_a:,}／{key.n_eligible_c:,} 件。"
              f"有律師組合格層原始勝率 {key.rate_eligible_a_pct:.2f}%；"
              f"對照組用自己的加權分布為 {key.rate_eligible_c_pct:.2f}%，改用共同權重後為 {key.standard_control_pct:.2f}%。"
              "有律師組均值不變，調整主要來自對照組加權均值的下降。",
              "", "下表列出對 C−B 的中心化分項絕對值最高的五層。分項為（對照組原權重減共同權重）"
              "乘以（該層對照組勝率減合格層對照組總勝率）。全部分項已核對可加總至 C−B。",
              "", "| 案由／金額／程序 | 有律師／對照勝率 | 共同／原對照權重 | 分項（百分點） |",
              "|---|---:|---:|---:|"]
    top = weights.loc[weights.C_minus_B_component_pp.abs().nlargest(5).index]
    for r in top.itertuples(index=False):
        lines.append(f"| {r.cause_group}／{r.amount_bin}／{r.procedure} | {r.rate_a_pct:.2f}%／{r.rate_c_pct:.2f}% | "
                     f"{r.weight*100:.2f}%／{r.control_own_weight*100:.2f}% | {rd(r.C_minus_B_component_pp)} |")
    lines += ["", "## 預先指定的勝敗定義敏感度", "",
              "| 期間 | 比較 | 全勝 A／B／C | 至少部分勝訴 A／B／C | 定義變動時的異號欄位 |",
              "|---|---|---:|---:|---|"]
    for r in sensitivity.itertuples(index=False):
        a = "／".join(rd(getattr(r, f"full_{x}_pp")) for x in "ABC")
        b = "／".join(rd(getattr(r, f"partial_{x}_pp")) for x in "ABC")
        diff = "、".join(x for x in "ABC" if getattr(r, f"{x}_sign_changed_between_outcomes")) or "無"
        lines.append(f"| {r.period} | {r.comparison} | {a} | {b} | {diff} |")
    lines += ["", "變更勝敗定義會改變結果事件。上表最後一欄記錄定義敏感度。至少部分勝訴的 01−00 於兩期均在同一定義內出現 B 至 C 由負轉正，A 與 B 同號。主期有 70 正、42 負、1 零差層，延伸期有 64 正、30 負、1 零差層，所以兩期均未達嚴格判準。",
              "", "## 跨期合格層", "",
              "| 比較 | 主期 | 延伸期 | 交集 | 僅主期 | 僅延伸期 |", "|---|---:|---:|---:|---:|---:|"]
    for r in overlap.drop_duplicates("comparison").itertuples(index=False):
        lines.append(f"| {r.comparison} | {r.n_main} | {r.n_extension} | {r.n_shared} | {r.n_main_only} | {r.n_extension_only} |")
    lines += ["", "兩期各用自己的合格層及共同權重。交集表只對照各層是否合格，"
              "沒有固定跨期樣本或權重。B−A、C−B 及 C−A 是統計處理差異，"
              "無法據此識別案情、代理或資料收錄的因果作用。未進行局部條件搜尋或 IPW。",
              "", "## 圖表", "",
              "- rd_comparison.png：三種勝率差。", "- stratum_directions.png：層別方向與權重分布。",
              "- period_reversal_comparison.png：同一定義下的兩期反轉旗標。"]
    (OUT / "simpson_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--self-test-only", action="store_true")
    args = parser.parse_args()
    run_tests()
    if args.self_test_only:
        return
    summary, strata = build()
    reference = compare_references(summary, strata)
    assert summary.identity_exact.dropna().all()
    sensitivity, overlap = comparisons(summary, strata)
    names = ["period", "comparison", "outcome"]
    detail_cols = names + list(STRATA) + ["n_a", "n_c", "rate_a_pct", "rate_c_pct",
                   "weight", "control_own_weight", "C_minus_B_component_pp"]
    composition = strata[detail_cols].merge(
        summary[names + ["B_minus_A_pp", "C_minus_B_pp", "C_minus_A_pp", "identity_exact"]],
        on=names, validate="many_to_one")
    OUT.mkdir(exist_ok=True)
    for name, data in (("global_simpson_summary", summary), ("global_simpson_strata", strata),
                       ("composition_diagnostics", composition), ("outcome_sensitivity", sensitivity),
                       ("period_overlap", overlap)):
        data.to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig")
    with TemporaryDirectory(prefix="group6-mpl-") as cache:
        os.environ["MPLCONFIGDIR"] = cache
        figures(summary)
    report(summary, strata, sensitivity, overlap, reference)
    print(f"第一階段對帳通過：{reference[0]} 個摘要、{reference[1]} 個合格層。")
    print(summary[["period", "comparison", "outcome", "A_pp", "B_pp", "C_pp", "strict_status",
                   "positive_n", "negative_n", "zero_n", "A_B_flip", "B_C_flip", "A_C_flip"]].to_string(index=False))


if __name__ == "__main__":
    main()
