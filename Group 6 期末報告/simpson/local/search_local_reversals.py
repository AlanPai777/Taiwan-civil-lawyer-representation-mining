"""Phase 3：只探勘發布版固定的 185 個案件條件。"""
from argparse import ArgumentParser
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import platform
import runpy
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "results"
SOURCE = ROOT / "results/四象限配對主表.csv"
VERSION = "a00b7ceaf9f68129123d3a4ffa87cb90ad6fa1e8"
# 只載入已測試的純判定函式，不執行 Phase 2 的 main 或寫檔流程。
phase2 = runpy.run_path(str(HERE.parent / "evaluate_reversals.py"))
evaluate = phase2["evaluate"]
PERIODS, PAIRS, MODES, STRATA, MINIMUM = (
    phase2[name] for name in ("PERIODS", "PAIRS", "MODES", "STRATA", "MINIMUM")
)
COLS = {"案由": "cause_group", "金額": "amount_bin", "程序": "procedure",
        "專業": "specialty", "法院類型": "court_type", "法院": "court"}
FKEY = ("z_id", "comparison", "outcome")
POP = np.array([n.bit_count() for n in range(256)])


def terms(condition):
    parsed = []
    for term in condition.split(" & "):
        name, value = term.split("=", 1)
        if not value:
            raise ValueError(f"空白條件值：{condition}")
        parsed.append((COLS[name], value))
    if len({col for col, _ in parsed}) != len(parsed):
        raise ValueError(f"條件欄位重複：{condition}")
    return tuple(parsed)


def select(data, filters):
    mask = np.ones(len(data), dtype=bool)
    for col, val in filters:
        mask &= data[col].eq(val).fillna(False).to_numpy(dtype=bool)
    return mask


def availability(local_n, a, c, eligible):
    if local_n == 0:
        return "條件內無案件"
    if a == c == 0:
        return "兩個比較組皆缺"
    if a == 0:
        return "有律師組缺少"
    if c == 0:
        return "對照組缺少"
    if min(a, c) < MINIMUM:
        return "至少一組全體不足30件"
    if eligible == 0:
        return "兩組總數足夠但無合格層"
    if eligible == 1:
        return "僅一個合格層"
    return "至少兩個合格層"


def direction_pattern(row):
    return (row["B_sign"], row["C_sign"]) if row["B_C_flip"] else None


def cross_label(main, ext):
    first, second = direction_pattern(main), direction_pattern(ext)
    if first and not ext["strict_eligible"]:
        return "主期反轉、延伸期樣本不足或無法識別"
    if first and second and first != second:
        return "主期反轉、延伸期反向反轉"
    if first and not second:
        return "主期反轉、延伸期不反轉"
    if second and not first:
        return "僅延伸期出現反轉"
    if first and second:
        if main["strict"] and ext["strict"]:
            return "兩期同方向嚴格反轉"
        if main["strict"]:
            return "主期嚴格、延伸期同方向非嚴格"
        if ext["strict"]:
            return "主期非嚴格、延伸期同方向嚴格"
        return "兩期同方向非嚴格反轉"
    return "兩期無B至C反轉"


def jaccard(left, right):
    common = int(POP[np.bitwise_and(left, right)].sum())
    union = int(POP[np.bitwise_or(left, right)].sum())
    return common, union, Fraction(common, union) if union else None


def tests():
    phase2["run_tests"]()
    f = pd.DataFrame({"cause_group": ["甲", "甲", "乙", None],
                      "procedure": ["普通", "簡易", "普通", "普通"]})
    mask = select(f, terms("案由=甲"))
    assert mask.tolist() == [True, True, False, False]
    assert select(f, terms("案由=甲 & 程序=簡易")).tolist() == [False, True, False, False]
    example = {("甲", "一", "普通"): (90, 36, 30, 9),
               ("甲", "二", "普通"): (30, 24, 90, 63)}
    full, _ = evaluate((120, 60, 120, 72), example)
    reduced, _ = evaluate((120, 60, 120, 72), {("固定", *k[1:]): v for k, v in example.items()})
    assert full["strict"] and full == reduced
    assert availability(0, 0, 0, 0) == "條件內無案件"
    assert availability(9, 0, 0, 0) == "兩個比較組皆缺"
    assert availability(100, 0, 100, 0) == "有律師組缺少"
    assert availability(100, 100, 0, 0) == "對照組缺少"
    assert availability(100, 29, 71, 0) == "至少一組全體不足30件"
    assert availability(100, 30, 70, 0) == "兩組總數足夠但無合格層"
    assert availability(100, 30, 70, 1) == "僅一個合格層"
    assert availability(100, 30, 70, 2) == "至少兩個合格層"
    single, _ = evaluate((90, 36, 30, 9), dict(list(example.items())[:1]))
    assert single["n_strata"] == 1 and not single["strict"]
    first = {**full, "strict_eligible": True}
    second = {**reduced, "strict_eligible": True}
    assert cross_label(first, second) == "兩期同方向嚴格反轉"
    assert cross_label(first, {**second, "strict": False}) == "主期嚴格、延伸期同方向非嚴格"
    assert cross_label(first, {**second, "B_sign": 1, "C_sign": -1}) == "主期反轉、延伸期反向反轉"
    assert cross_label(first, {**second, "strict_eligible": False, "B_C_flip": False}) == "主期反轉、延伸期樣本不足或無法識別"
    assert cross_label(first, {**second, "B_C_flip": False}) == "主期反轉、延伸期不反轉"
    assert cross_label({**first, "B_C_flip": False}, second) == "僅延伸期出現反轉"
    a = np.packbits([1, 0, 1, 1])
    b = np.packbits([1, 0, 1, 0])
    assert jaccard(a, b) == (2, 3, Fraction(2, 3))
    assert jaccard(a, a) == (3, 3, 1)
    print("Phase 3 人工測試通過：條件篩選、固定欄位、執行資格、跨期分類及實際案件集合重疊。")


def registry():
    raw = SOURCE.read_bytes()
    table = pd.read_csv(SOURCE, dtype=str, usecols=["z_id", "condition"], encoding="utf-8-sig")
    if len(table) != 185 or not table.z_id.is_unique or not table.condition.is_unique:
        raise ValueError("發布條件清單不是 185 個唯一條件")
    rows = []
    for record in table.to_dict("records"):
        filters = terms(record["condition"])
        rows.append({**record, "terms_json": json.dumps(dict(filters), ensure_ascii=False),
                     "columns": "｜".join(c for c, _ in filters),
                     "values": "｜".join(v for _, v in filters),
                     "fixed_strata": "｜".join(c for c, _ in filters if c in STRATA),
                     "source_path": SOURCE.relative_to(ROOT).as_posix(),
                     "source_commit": VERSION, "source_sha256": sha256(raw).hexdigest()})
    return rows


def subsets():
    columns = ["case_id", "period", "quadrant", "in_Mj", "result", *COLS.values()]
    raw = pd.read_parquet(ROOT / "data/cases_M.parquet", columns=columns)
    frame = raw.loc[raw.in_Mj].reset_index(drop=True)
    if (frame.case_id.isna().any() or not frame.case_id.is_unique or
            set(frame.period) != set(PERIODS) or set(frame.quadrant) != {"00", "01", "10", "11"} or
            set(frame.result) != {"原告勝訴", "原告敗訴", "勝敗互見"} or
            frame[list(STRATA)].isna().any(axis=None)):
        raise ValueError("Mj 資料欄位、案件 ID 或分層缺失與基準不一致")
    joint = (frame.groupby(["period", *COLS.values(), "quadrant", "result"], observed=True, dropna=False)
             .size().rename("n").reset_index())
    return frame, joint


def count_pairs(cells, pair, mode):
    a, c = pair.split("−")
    outcome = "原告勝訴" if pair in PAIRS[:2] else "原告敗訴"
    wins = [outcome] if mode == MODES[0] else [outcome, "勝敗互見"]
    comp = cells.loc[cells.quadrant.isin([a, c])].copy()
    comp["wins"] = comp["n"].where(comp.result.isin(wins), 0)
    comp = comp.groupby([*STRATA, "quadrant"], observed=True)[["n", "wins"]].sum()
    totals = comp.groupby(level="quadrant").sum().reindex([a, c], fill_value=0)
    all_counts = tuple(int(x) for x in totals.to_numpy().ravel())
    layers = comp.unstack(fill_value=0).reindex(columns=[(field, q) for q in (a, c) for field in ("n", "wins")],
                                                fill_value=0)
    return all_counts, {layer: tuple(map(int, counts)) for layer, counts in zip(layers.index, layers.to_numpy())}


def mine(reg, joint):
    summary, detail = [], []
    layer_map = {}
    for record in reg:
        filters = terms(record["condition"])
        subset = joint.loc[select(joint, filters)]
        for period in PERIODS:
            cells = subset.loc[subset.period.eq(period)]
            local_n = int(cells.n.sum())
            for pair in PAIRS:
                for mode in MODES:
                    counts, layers = count_pairs(cells, pair, mode)
                    row, strata = evaluate(counts, layers)
                    strict_eligible = row["n_strata"] >= 2
                    key = {**{k: record[k] for k in ("z_id", "condition")}, "period": period,
                           "comparison": pair, "outcome": mode, "local_Mj_n": local_n}
                    summary.append({**key, **row, "strict_eligible": strict_eligible,
                                    "execution_status": availability(local_n, counts[0], counts[2], row["n_strata"]),
                                    "non_strict": row["B_C_flip"] and not row["strict"],
                                    "only_same_sign_shrink": row["A_C_shrink"] and not any(row[f] for f in ("A_B_flip", "B_C_flip", "A_C_flip")),
                                    "only_same_sign_expand": row["A_C_expand"] and not any(row[f] for f in ("A_B_flip", "B_C_flip", "A_C_flip")),
                                    "abs_B_ge_1pp": abs(Fraction(row["B_exact"])) >= Fraction(1, 100) if row["B_exact"] else None,
                                    "abs_C_ge_1pp": abs(Fraction(row["C_exact"])) >= Fraction(1, 100) if row["C_exact"] else None,
                                    "abs_C_minus_B_ge_1pp": abs(Fraction(row["C_exact"]) - Fraction(row["B_exact"])) >= Fraction(1, 100)
                                    if row["B_exact"] and row["C_exact"] else None})
                    detail.extend({**key, **layer} for layer in strata)
                    layer_map[record["z_id"], pair, mode, period] = {
                        k: v for k, v in layers.items() if min(v[0], v[2]) >= MINIMUM
                    }
    assert len(summary) == len(reg) * len(PERIODS) * len(PAIRS) * len(MODES) == 2960
    assert len(layer_map) == len(summary) and all(row["identity_exact"] is not False for row in summary)
    outputs = pd.DataFrame(summary)
    assert outputs.groupby("z_id").size().eq(16).all()
    return outputs, pd.DataFrame(detail), layer_map


def cross_period(summary, layer_map):
    rows, memberships = [], []
    for key, group in summary.groupby(list(FKEY), sort=False):
        m, e = (group.loc[group.period.eq(p)].iloc[0].to_dict() for p in PERIODS)
        layers = [layer_map[(*key, p)] for p in PERIODS]
        sets = list(map(set, layers))
        shared = sets[0] & sets[1]
        union = sets[0] | sets[1]
        if m["B_C_flip"] or e["B_C_flip"] or m["A_B_flip"] or e["A_B_flip"]:
            for layer in sorted(union):
                memberships.append({**dict(zip(FKEY, key)), **dict(zip(STRATA, layer)),
                                    "main": layer in sets[0], "extension": layer in sets[1]})
        row = {**dict(zip(FKEY, key)), "condition": m["condition"],
               "n_shared": len(shared), "n_main_only": len(sets[0] - shared), "n_extension_only": len(sets[1] - shared),
               "cross_status": cross_label(m, e)}
        keys = ("execution_status", "strict", "non_strict", "A_B_flip", "B_C_flip", "A_C_flip",
                "A_pp", "B_pp", "C_pp", "B_sign", "C_sign", "n_strata", "coverage_a_pct", "coverage_c_pct")
        for prefix, period_result in (("main", m), ("extension", e)):
            row.update({f"{prefix}_{k}": period_result[k] for k in keys})
        check_common = row["cross_status"] == "兩期同方向嚴格反轉"
        row["common_checked"] = check_common
        row["common_same_direction_strict"] = None
        if check_common:
            results = []
            for prefix, current in zip(("main", "extension"), layers):
                table = {layer: current[layer] for layer in shared}
                totals = tuple(sum(v[i] for v in table.values()) for i in range(4))
                r, _ = evaluate(totals, table)
                results.append(r)
                for field in ("B_pp", "C_pp", "strict", "strict_status"):
                    row[f"common_{prefix}_{field}"] = r[field]
            row["common_same_direction_strict"] = all(r["strict"] for r in results) and (
                direction_pattern(results[0]) == direction_pattern(results[1]) == direction_pattern(m))
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(memberships, columns=[*FKEY, *STRATA, "main", "extension"])


def overlap_and_representatives(frame, summary, reg):
    candidates = summary.loc[summary[["A_B_flip", "B_C_flip", "A_C_flip"]].any(axis=1)].copy()
    definitions = {r["z_id"]: frozenset(terms(r["condition"])) for r in reg}
    assert frame.case_id.is_unique  # Each bit represents one actual case ID, never a sampled or aggregated count.
    @cache
    def condition_mask(zid):
        return select(frame, definitions[zid])
    @cache
    def bits(period, zid, pair):
        subset = frame.period.eq(period).to_numpy()
        if pair:
            subset &= frame.quadrant.isin(pair.split("−")).to_numpy()
        return np.packbits(subset & condition_mask(zid))
    rows, representatives = [], []
    def diagnostic(period, a, b, pair=None, mode=None, pattern=None):
        both, either, sim = jaccard(bits(period, a, pair), bits(period, b, pair))
        a_terms, b_terms = definitions[a], definitions[b]
        relation = ("left_parent" if a_terms < b_terms else "right_parent" if b_terms < a_terms
                    else "equal_terms" if a_terms == b_terms else "neither")
        record = dict(period=period, left=a, right=b, comparison=pair, outcome=mode, pattern=pattern,
                      sample=("比較兩組案件ID" if pair else "局部Mj全部案件ID"), intersection=both, union=either,
                      jaccard=float(sim) if sim is not None else None, equal_case_sets=bool(either and both == either),
                      high_overlap=sim is not None and sim >= Fraction(9, 10), relation=relation)
        rows.append(record)
        return record["high_overlap"]
    for period, group in candidates.groupby("period"):
        for a, b in combinations(sorted(group.z_id.unique()), 2):
            diagnostic(period, a, b)
    candidates["pattern"] = candidates.apply(
        lambda r: "|".join([str(r.strict), str(r.A_B_flip), str(r.B_C_flip), str(r.A_C_flip),
                             str(r.A_sign), str(r.B_sign), str(r.C_sign)]), axis=1
    ) if len(candidates) else pd.Series(dtype=str)
    candidates["effect_min"] = candidates[["B_pp", "C_pp"]].abs().min(axis=1)
    for (period, pair, mode, pattern), group in candidates.groupby(["period", "comparison", "outcome", "pattern"]):
        ordered = group.sort_values(["n_strata", "effect_min", "z_id"], ascending=[False, False, True])
        high = {}
        for a, b in combinations(ordered.z_id, 2):
            high[frozenset([a, b])] = diagnostic(period, a, b, pair, mode, pattern)
        chosen = []
        for row in ordered.to_dict("records"):
            match = next((a for a in chosen if high[frozenset([a, row["z_id"]])]), None)
            if match is None:
                chosen.append(row["z_id"])
            representatives.append({**row, "representative_id": match or row["z_id"], "is_representative": match is None})
    fields = ["period", "left", "right", "comparison", "outcome", "pattern", "sample", "intersection", "union",
              "jaccard", "equal_case_sets", "high_overlap", "relation"]
    return pd.DataFrame(rows, columns=fields), pd.DataFrame(representatives, columns=[
        *candidates.columns, "representative_id", "is_representative"])


def pick_case(reps, cross):
    if reps.empty:
        return None
    cases = reps.loc[reps.is_representative].merge(
        cross[[*FKEY, "cross_status", "common_same_direction_strict"]], on=list(FKEY), validate="many_to_one")
    cases["priority"] = np.select(
        [cases.common_same_direction_strict.eq(True), cases.strict, cases.cross_status.eq("兩期同方向非嚴格反轉"),
         cases.B_C_flip], [0, 1, 2, 3], default=4)
    return cases.sort_values(["priority", "effect_min", "n_strata", "z_id", "period"],
                             ascending=[True, False, False, True, True]).iloc[0]


def headings():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = Path("C:/Windows/Fonts/msjh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = [font_manager.FontProperties(fname=font).get_name(), "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def figures(summary, cross, strata, case):
    plt = headings()
    def save(fig, name):
        fig.savefig(OUT / (name + ".png"), dpi=165, bbox_inches="tight")
        plt.close(fig)
    def placeholder(ax, message):
        ax.text(.5, .5, message, ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    labels = [p.replace("−", "-") for p in PAIRS]
    colors = ["#b9c4cb", "#a57740", "#4e8790", "#a74947", "#623a78"]
    fig, axs = plt.subplots(2, 2, figsize=(11, 6), sharex=True, sharey=True, layout="constrained")
    for ax, (mode, period) in zip(axs.flat, ((m, p) for m in MODES for p in PERIODS)):
        group = summary.loc[summary.period.eq(period) & summary.outcome.eq(mode)]
        values = []
        for pair in PAIRS:
            s = group.loc[group.comparison.eq(pair)]
            values.append([(s.n_strata == 0).sum(), (s.n_strata == 1).sum(),
                           (s.strict_eligible & ~s.B_C_flip).sum(), s.non_strict.sum(), s.strict.sum()])
        left = np.zeros(4)
        for i, name in enumerate(("無合格層", "單一合格層", "至少兩層且 B 與 C 未反轉", "非嚴格反轉", "嚴格反轉")):
            values_i = np.array(values)[:, i]
            ax.barh(labels, values_i, left=left, color=colors[i], label=name)
            for j, n in enumerate(values_i):
                if n >= 9:
                    ax.text(left[j] + n / 2, j, str(n), va="center", ha="center", fontsize=8,
                            color="black" if i == 0 else "white")
            left += values_i
        ax.set(title=f"{period}｜{mode}", xlabel="比較筆數（每個代理對比共 185 個 Mj 局部條件）")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3)
    fig.suptitle("局部比較的分析資格與 B 至 C 反轉")
    save(fig, "local_eligibility_counts")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for ax, flag, label in zip(axs, ("strict", "non_strict"), ("嚴格反轉", "非嚴格反轉")):
        group = summary.loc[summary[flag]]
        ax.set_title(label)
        if group.empty:
            placeholder(ax, "依正式判準無此類候選")
            continue
        for (period, mode), g in group.groupby(["period", "outcome"]):
            ax.scatter(g.B_pp, g.C_pp, label=f"{period}｜{mode}", alpha=.7)
        ax.axhline(0, color="#555555", lw=.8)
        ax.axvline(0, color="#555555", lw=.8)
        ax.set(xlabel="B 合格層合併差（百分點）", ylabel="C 共同權重調整差（百分點）")
        ax.legend(fontsize=8)
    fig.suptitle("局部反轉效果量｜Mj，每層兩組至少 30 件")
    save(fig, "local_reversal_effects")

    g = cross.loc[cross.main_B_C_flip | cross.extension_B_C_flip]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, value in zip(axs, ("B_pp", "C_pp")):
        ax.set_title("B 合格層合併差" if value == "B_pp" else "C 共同權重調整差")
        valid = g.dropna(subset=[f"main_{value}", f"extension_{value}"])
        if valid.empty:
            placeholder(ax, "無兩期皆可計算的反轉候選")
            continue
        missing = len(g) - len(valid)
        for mode, sub in valid.groupby("outcome"):
            ax.scatter(sub[f"main_{value}"], sub[f"extension_{value}"], label=mode, alpha=.7)
        ax.axvline(0, color="#555555", lw=.8)
        ax.axhline(0, color="#555555", lw=.8)
        ax.set(xlabel="2017–2022（百分點）", ylabel="2023–2025（百分點）")
        ax.text(.02, .02, f"延伸或主期不可計算 {missing} 筆", transform=ax.transAxes, fontsize=8)
        ax.legend(fontsize=8)
    fig.suptitle("任一期 B 至 C 異號候選的跨期比較｜Mj；各期使用各自合格層")
    save(fig, "local_cross_period")

    if case is not None:
        d = strata.loc[strata.z_id.eq(case.z_id) & strata.comparison.eq(case.comparison) &
                       strata.outcome.eq(case.outcome) & strata.period.eq(case.period)]
        # 顯示實際兩組率與個別分層分母，優先保留最大權重的層以維持可讀性。
        selected = d.nlargest(12, "weight")
        rows = [("全體合併", case.rate_all_a_pct, case.rate_all_c_pct, case.n_all_a, case.n_all_c),
                ("合格層合併", case.rate_eligible_a_pct, case.rate_eligible_c_pct,
                 case.n_eligible_a, case.n_eligible_c)]
        rows.extend((f"{r.cause_group}／{r.amount_bin}／{r.procedure}", r.rate_a_pct, r.rate_c_pct, r.n_a, r.n_c)
                    for r in selected.itertuples(index=False))
        fig, ax = plt.subplots(figsize=(10, max(3, .4 * len(rows) + 1.8)), layout="constrained")
        y = np.arange(len(rows))
        for idx, (_, r1, r0, _, _) in enumerate(rows):
            ax.plot([r1, r0], [idx, idx], color="#a1acb5", lw=1)
        ax.scatter([r[1] for r in rows], y, color="#aa5144", label="有律師組")
        ax.scatter([r[2] for r in rows], y, color="#317e83", label="對照組")
        ax.set(yticks=y, yticklabels=[f"{r[0]}（{r[3]:,}／{r[4]:,} 件）" for r in rows],
               xlim=(0, 100), xlabel="Mj 實際勝率（%）；括號為有律師組／對照組分母")
        ax.invert_yaxis()
        cmp = case.comparison.replace("−", "-")
        ax.set_title(f"{case.z_id}｜{case.period}｜{cmp}｜{case.outcome}\n{case.condition}")
        ax.legend(loc="lower right")
        if len(d) > len(selected):
            fig.supxlabel(f"依共同權重呈現前 {len(selected)} 層；全體 {len(d)} 層見逐層表", fontsize=9)
        save(fig, "local_representative")


def markdown_table(lines, columns, rows):
    lines.extend(["", "| " + " | ".join(columns) + " |",
                  "|" + "|".join("---" for _ in columns) + "|"])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)


def report(summary, strata, cross, diag, reps, case):
    strict, non = (summary.loc[summary[key]] for key in ("strict", "non_strict"))
    rep = reps.loc[reps.is_representative] if len(reps) else reps
    bc_rep = rep.loc[rep.B_C_flip] if len(rep) else rep
    fmt = lambda x: f"{x:+.2f}" if pd.notna(x) else "無法計算"
    lines = ["# Phase 3 局部辛普森反轉探勘", "",
             f"Python {platform.python_version()}、pandas {pd.__version__}。分析固定的 185 個發布條件，"
             "每個條件含四組比較、兩期及兩種勝敗定義，共 2,960 列。",
             "", f"嚴格反轉 {len(strict)} 筆，涉及 {strict.z_id.nunique()} 個條件。非嚴格 B 至 C 異號 {len(non)} 筆，"
             f"涉及 {non.z_id.nunique()} 個條件。按期間、代理對比、勝敗定義及反轉型態去重後，"
             f"B 至 C 代表現象 {len(bc_rep)} 筆，其中嚴格 {int(bc_rep.strict.sum())} 筆。"
             f"若納入其他 A、B、C 異號旗標，共 {len(reps)} 筆原始候選及 {len(rep)} 筆代表現象。",
             "", "A 是局部比較組全體差，B 是局部合格層合併差，C 是同一合格樣本套用有律師組權重之差。"
             "至少兩個合格層、B 非零、各層差全非零且同方向並與 B 相反，才是嚴格反轉。"
             "絕對差達 1 個百分點及同一樣本標準化變動達 1 個百分點均為描述性標記。",
             "", "## 執行資格"]
    markdown_table(lines, ["狀態", "筆數"], summary.execution_status.value_counts().items())
    lines += ["", "## 依期間、對比與結果定義"]
    markdown_table(lines, ["期間", "比較", "定義", "至少兩層", "嚴格", "非嚴格", "A、B異號", "A、C異號",
                           "A到C同向縮小", "A到C同向擴大", "標準化變動至少1百分點"],
                   [(*key, *[int(g[c].sum()) for c in ("strict_eligible", "strict", "non_strict", "A_B_flip", "A_C_flip",
                                               "only_same_sign_shrink", "only_same_sign_expand", "abs_C_minus_B_ge_1pp")])
                    for key, g in summary.groupby(["period", "comparison", "outcome"], sort=False)])
    lines += ["", "## 跨期核對"]
    markdown_table(lines, ["同一條件 × 對比 × 勝敗定義的跨期狀態", "筆數"], cross.cross_status.value_counts().items())
    common = cross.loc[cross.common_checked]
    lines += ["", f"兩期同方向嚴格反轉有 {len(common)} 組須檢查共同合格層。檢查後維持同方向嚴格反轉 "
              f"{int(common.common_same_direction_strict.eq(True).sum())} 組。沒有候選時不執行共同層檢查。"
              "交集、主期獨有與延伸期獨有層數見跨期表。任一期有反轉的各層名單另行保存。",
              "", "## 條件重疊及案例"]
    context = diag.loc[diag.comparison.isna()]
    same = diag.loc[diag.comparison.notna()]
    lines += ["", f"局部 Mj 條件配對共 {len(context)} 筆，Jaccard ≥ 0.90 有 {int(context.high_overlap.sum())} 筆，"
              f"相同案件集合有 {int(context.equal_case_sets.sum())} 筆，父子條件有 "
              f"{int(context.relation.isin(['left_parent', 'right_parent']).sum())} 筆。"
              f"同一期間、比較、定義與方向型態的兩組案件 ID 配對共 {len(same)} 筆，其中 "
              f"{int(same.high_overlap.sum())} 筆達 0.90。直接重疊規則不作傳遞合併，完整原始列保留。"]
    if case is not None:
        lines += ["", f"代表案例為 **{case.z_id}｜{case.condition}｜{case.period}｜{case.comparison}｜{case.outcome}**。"
                  f"局部 Mj 共 {case.local_Mj_n:,} 件。全體兩組分母為 {case.n_all_a:,}／{case.n_all_c:,}，"
                  f"勝訴件數為 {case.wins_all_a:,}／{case.wins_all_c:,}；合格層分母為 "
                  f"{case.n_eligible_a:,}／{case.n_eligible_c:,}，勝訴件數為 {case.wins_eligible_a:,}／{case.wins_eligible_c:,}。"
                  f"A、B、C 依序為 {fmt(case.A_pp)}、{fmt(case.B_pp)}、{fmt(case.C_pp)} 個百分點。"
                  f"正、負、零差分層數為 {case.positive_n}、{case.negative_n}、{case.zero_n}，跨期判定為「{case.cross_status}」。"]
        layers = strata.loc[strata.z_id.eq(case.z_id) & strata.period.eq(case.period) &
                           strata.comparison.eq(case.comparison) & strata.outcome.eq(case.outcome)]
        markdown_table(lines, ["案由／金額／程序", "有律師／對照分母", "有律師／對照勝率", "差（百分點）", "共同權重"],
                       [(f"{r.cause_group}／{r.amount_bin}／{r.procedure}", f"{r.n_a:,}／{r.n_c:,}",
                         f"{r.rate_a_pct:.2f}%／{r.rate_c_pct:.2f}%", fmt(r.rd_pp), f"{r.weight:.2%}")
                        for r in layers.nlargest(12, "weight").itertuples(index=False)])
        lines += ["", f"表列 {min(12, len(layers))} 個最高權重層；完整 {len(layers)} 層可在逐層表查閱。"]
    lines += ["", "## 解讀界線", "",
              "185 個條件由既有 E0–E6 產生，先前已使用跨期資訊。這裡的跨期比較是同一固定條件與判準的核對，"
              "不具獨立外部驗證的意義。兩期各以自己的合格層與權重為基準，共同層檢查也保留各期權重。"
              "條件可共享案件，代表現象也不可當作互相獨立的發現。"
              "同一結果定義內的異號與變更結果定義後的差異須分開解讀。"
              "未做統計顯著檢定、上游母體納排驗證或因果識別；結果仍依賴現有 Mj 與可用欄位。"]
    (OUT / "local_simpson_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--self-test-only", action="store_true")
    args = parser.parse_args()
    tests()
    if args.self_test_only:
        return
    reg = registry()
    frame, joint = subsets()
    summary, strata, layer_map = mine(reg, joint)
    cross, memberships = cross_period(summary, layer_map)
    diag, reps = overlap_and_representatives(frame, summary, reg)
    case = pick_case(reps, cross)
    OUT.mkdir(exist_ok=True)
    for name, table in (
        ("local_condition_registry", pd.DataFrame(reg)),
        ("local_simpson_summary", summary),
        ("local_simpson_strata", strata),
        ("local_strict_reversals", summary.loc[summary.strict]),
        ("local_non_strict_reversals", summary.loc[summary.non_strict]),
        ("local_cross_period_validation", cross),
        ("local_overlap_diagnostics", diag),
        ("local_representatives", reps),
        ("local_candidate_layer_membership", memberships),
    ):
        table.to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig")
    with TemporaryDirectory(prefix="group6-local-mpl-") as config:
        os.environ["MPLCONFIGDIR"] = config
        figures(summary, cross, strata, case)
    report(summary, strata, cross, diag, reps, case)
    print("完整比較", len(summary), "逐層資料", len(strata), "跨期固定條件對比", len(cross))
    print(summary.execution_status.value_counts().to_string())
    print("嚴格", int(summary.strict.sum()), "非嚴格", int(summary.non_strict.sum()))
    print(cross.cross_status.value_counts().to_string())


if __name__ == "__main__":
    main()
