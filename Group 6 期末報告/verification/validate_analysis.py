"""以既定新版分析表獨立核對代理配置、規則及 4A。"""
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from functools import cache
from pathlib import Path
import argparse
import hashlib
import math
import platform
import subprocess

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent
REPO = REPORT.parent
OUT = HERE / "results"
BASELINE = "a00b7ceaf9f68129123d3a4ffa87cb90ad6fa1e8"
PERIODS = ("2017–2022", "2023–2025")
QUADS = ("00", "01", "10", "11")
NAMES = dict(zip(QUADS, ("雙方皆無", "僅原告有", "僅被告有", "雙方皆有")))
LABELS = {"勝訴": "原告勝訴", "敗訴": "原告敗訴", "勝敗互見": "勝敗互見"}
FEATURES = dict(zip(("案由", "金額", "程序", "專業", "法院類型", "法院"),
                    ("cause_group", "amount_bin", "procedure", "specialty", "court_type", "court")))
STRATA = ["cause_group", "amount_bin", "procedure"]
PAIRS = (("01", "00", "原告勝訴"), ("11", "10", "原告勝訴"),
         ("10", "00", "原告敗訴"), ("11", "01", "原告敗訴"))
STABLE = {"每年同方向", "僅一年例外"}


def read_csv(path):
    return pd.read_csv(REPORT / path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def write_table(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig")


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=REPO, text=True).strip()


def sign(value):
    return int(value > 0) - int(value < 0)


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, area, key, metric, old, new, kind="int", note=""):
        difference = None
        if kind == "new":
            status = "新增診斷"
        elif kind == "unverified":
            status = "無法驗證"
        else:
            if kind == "text":
                same = old == new
            elif old in ("", None) or new is None:
                same = old in ("", None) and new is None
            elif kind == "int":
                difference = new - int(old)
                same = difference == 0
            else:
                difference = float(new) - float(old)
                same = math.isclose(round(float(new), kind), float(old), rel_tol=0, abs_tol=1e-10)
            status = "通過" if same else "不一致"
        row = dict(驗證項目=area, 識別鍵=key, 指標=metric, 原有數值=old,
                   獨立計算數值=new, 差異=difference, 判定狀態=status, 說明=note)
        self.rows.append(row)
        return row


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_parquet(path, name, decode=False):
    file = pq.ParquetFile(path)
    rows = file.metadata.num_rows
    if decode and sum(batch.num_rows for batch in file.iter_batches()) != rows:
        raise ValueError(f"Parquet 解碼筆數與中繼資料不符：{path}")
    return dict(資料=name, 位元組=path.stat().st_size, 筆數=rows, 欄位數=len(file.schema_arrow),
                sha256=sha256(path)), [
        dict(資料=name, 欄位=field.name, Parquet型態=str(field.type)) for field in file.schema_arrow
    ]


def classify_outcome(value):
    if pd.isna(value):
        return None
    substantive = set(value.split(">")) & LABELS.keys()
    return LABELS[next(iter(substantive))] if len(substantive) == 1 else None


def basic_cases(frame, checks):
    start = len(checks.rows)
    key = frame.case_id
    checks.add("基礎", "全表", "case_id 缺失", 0, int(key.isna().sum()))
    checks.add("基礎", "全表", "case_id 重複列（超出首筆）", 0, int(key.duplicated().sum()))
    checks.add("基礎", "全表", "case_id 空白字串", 0, int(key.str.strip().eq("").sum()))
    valid = frame[["defendant_lawyer", "plaintiff_lawyer"]].isin([0, 1]).all(axis=1)
    quadrants = (frame.defendant_lawyer.astype("Int64").astype("string")
                 + frame.plaintiff_lawyer.astype("Int64").astype("string")).where(valid)
    class_map = {value: classify_outcome(value) for value in frame.outcome_sequence.dropna().unique()}
    result = frame.outcome_sequence.map(class_map)
    period = frame.end_year.map(lambda year: PERIODS[0] if 2017 <= year <= 2022 else
                                PERIODS[1] if 2023 <= year <= 2025 else None, na_action="ignore")
    for field, stored, actual in (
        ("原／被告律師值非 0/1", valid, pd.Series(True, index=frame.index)),
        ("代理象限", frame.quadrant, quadrants),
        ("代理象限名稱", frame.quadrant_name, quadrants.map(NAMES)),
        ("in_Mj", frame.in_Mj, result.notna()),
        ("result", frame.result, result),
        ("期間", frame.period, period),
    ):
        matches = (stored.eq(actual) | (stored.isna() & actual.isna())).fillna(False)
        checks.add("基礎", "全表", field + " 不一致列", 0, int((~matches).sum()))
    for field in ("period", "quadrant", "end_year", "outcome_sequence", *FEATURES.values()):
        checks.add("基礎", "必要欄位", field + " 缺失", 0, int(frame[field].isna().sum()))
    keys = frame.assign(period=period, quadrant=quadrants, result=result)
    pop = read_csv("data/reconciliation.csv").set_index("步驟")
    published = read_csv("mappings/quadrant_counts.csv").set_index("quadrant")
    outcomes = read_csv("mappings/outcome_mapping.csv")
    by_result = outcomes.loc[outcomes.in_Mj.eq("True")].groupby("res")[list(PERIODS)].agg(
        lambda counts: sum(map(int, counts))
    )
    for label, selected in [("M", keys), ("Mj", keys.loc[result.notna()])]:
        ref = pop.loc["= " + label]
        checks.add("基礎", "合計", label, ref["剩餘件數"], len(selected))
        for per in PERIODS:
            part = selected.loc[selected.period.eq(per)]
            checks.add("基礎", per, label, ref[per], len(part))
            if label == "M":
                for q in QUADS:
                    n = int(part.quadrant.eq(q).sum())
                    checks.add("基礎", per + "｜" + q, "象限件數", published.at[q, per], n)
                    checks.add("基礎", per + "｜" + q, "象限比例", int(published.at[q, per]) / int(ref[per]),
                               n / len(part), 12, "比較基準由原表整數件數及同期間 M 換算")
            else:
                for outcome in LABELS.values():
                    checks.add("基礎", per + "｜" + outcome, "勝敗件數", by_result.at[outcome, per],
                               int(part.result.eq(outcome).sum()))
    return keys, checks.rows[start:]


def table_for_condition(cells, terms):
    """從六特徵×年度×象限的聯合分布累計條件件數。"""
    subset = cells
    if terms != "全部案件":
        for item in terms.split(" & "):
            feature, value = item.split("=", 1)
            subset = subset.loc[subset[FEATURES[feature]].eq(value)]
    return (subset.groupby(["end_year", "quadrant"], observed=True)["size"].sum()
            .unstack(fill_value=0).reindex(index=range(2017, 2026), columns=QUADS, fill_value=0)
            .fillna(0).astype("int64"))


def yearly_evidence(observed, child_n, parent_target, parent_n, main_high):
    if child_n < 100:
        return None, None, "條件不足100件"
    if parent_n == 0:
        return None, None, "父條件空集合"
    expected = Fraction(child_n * parent_target, parent_n)
    if expected == 0 and observed == 0:
        return None, None, "觀察與預期皆零"
    ratio = (observed + Fraction(1, 2)) / (expected + Fraction(1, 2))
    return ratio, (ratio > 1) == main_high, "有效"


def validate_rules(cases, checks):
    cells = cases.groupby([*FEATURES.values(), "end_year", "quadrant"],
                          observed=True, dropna=False).size().rename("size").reset_index()
    counts = cache(lambda condition: table_for_condition(cells, condition))
    conditions = read_csv("results/四象限配對主表.csv")
    rules = read_csv("experiments/E4/E4_精選規則.csv")
    for frame, key in ((conditions, "z_id"), (conditions, "condition"), (rules, "rule_id")):
        if not frame[key].is_unique:
            raise ValueError(f"固定清單識別鍵重複：{key}")
    condition_ids = conditions.set_index("condition")["z_id"].to_dict()
    q_rows = []
    for row in conditions.to_dict("records"):
        annual = counts(row["condition"])
        for idx, (p, years) in enumerate(zip(PERIODS, (slice(2017, 2022), slice(2023, 2025)))):
            period_counts = annual.loc[years].sum()
            prefix = ("main", "ext")[idx]
            key = row["z_id"] + "｜" + p
            q_rows.append(dict(z_id=row["z_id"], condition=row["condition"], period=p,
                               **{f"n{q}": int(period_counts[q]) for q in QUADS}))
            checks.add("四象限", key, "條件件數", row[f"{prefix}_n_z"], int(period_counts.sum()))
            for q in QUADS:
                actual = int(period_counts[q])
                checks.add("四象限", key, q + " 件數", row[f"{prefix}_n{q}"], actual)
                checks.add("四象限", key, q + " 條件比例", row[f"{prefix}_p{q}"],
                           actual / int(period_counts.sum()) if period_counts.sum() else None, 5)
    r_rows, years_rows = [], []
    for row in rules.to_dict("records"):
        child, parent = counts(row["condition"]), counts(row["best_parent"])
        target = row["target"]
        main_child, main_parent = child.loc[2017:2022].sum(), parent.loc[2017:2022].sum()
        main_high = Decimal(row["lift_vs_parent"]) > 1
        calculated_high = (int(main_child[target]) * int(main_parent.sum())
                           > int(main_parent[target]) * int(main_child.sum()))
        ratios, same = [], 0
        for year in range(2017, 2026):
            a, b = child.loc[year], parent.loc[year]
            ratio, agrees, eligible = yearly_evidence(
                int(a[target]), int(a.sum()), int(b[target]), int(b.sum()), main_high
            )
            if ratio is not None:
                ratios.append(ratio)
                same += int(agrees)
            years_rows.append(dict(rule_id=row["rule_id"], year=year, target=target,
                                   condition=row["condition"], parent=row["best_parent"],
                                   condition_n=int(a.sum()), condition_target_n=int(a[target]),
                                   parent_n=int(b.sum()), parent_target_n=int(b[target]),
                                   ratio=float(ratio) if ratio is not None else None,
                                   agrees=agrees, eligibility=eligible))
        total = len(ratios)
        status = ("件數不足" if not total else "每年同方向" if same == total else
                  "僅一年例外" if same == total - 1 else "多年不一致")
        r_rows.append(dict(rule_id=row["rule_id"], z_id=condition_ids[row["condition"]], condition=row["condition"],
                           target=target, best_parent=row["best_parent"], 有效年數=total, 同方向年數=same,
                           逐年相對父條件最小=float(min(ratios)) if ratios else None,
                           逐年相對父條件最大=float(max(ratios)) if ratios else None,
                           逐年穩定=status, 穩健=status in STABLE, 固定主期集中=main_high,
                           重算主期集中=calculated_high))

    published_yearly = read_csv("results/逐年四象限計數.csv").set_index(["z_id", "end_year"])
    for row in conditions.itertuples(index=False):
        for year, annual in counts(row.condition).iterrows():
            key = (row.z_id, str(year))
            exists = key in published_yearly.index
            if not exists and annual.sum() == 0:
                continue
            checks.add("條件逐年", "｜".join(key), "年度列存在", exists, bool(annual.sum()), "text")
            if exists:
                original = published_yearly.loc[key]
                for q in QUADS:
                    checks.add("條件逐年", "｜".join(key), q + " 件數", original["n" + q], int(annual[q]))
    ref = read_csv("results/規則評估表.csv").set_index("rule_id")
    published_keys = set(zip(ref.index, ref.z_id, ref.condition, ref.target, ref.best_parent))
    new_keys = {tuple(r[col] for col in ("rule_id", "z_id", "condition", "target", "best_parent")) for r in r_rows}
    stable_before = {key for key in published_keys if ref.at[key[0], "逐年穩定"] in STABLE}
    stable_after = {tuple(r[col] for col in ("rule_id", "z_id", "condition", "target", "best_parent"))
                    for r in r_rows if r["穩健"]}
    for key in sorted(published_keys | new_keys):
        checks.add("規則集合", "｜".join(key), "229條清單成員", key in published_keys, key in new_keys, "text")
    for key in sorted(stable_before | stable_after):
        checks.add("穩健集合", "｜".join(key), "穩健清單成員", key in stable_before, key in stable_after, "text")
    for row in r_rows:
        key = row["rule_id"]
        checks.add("逐年規則", key, "主分析期相對父條件方向",
                   row["固定主期集中"], row["重算主期集中"], "text")
        for field, precision in (("有效年數", "int"), ("同方向年數", "int"), ("逐年穩定", "text"),
                                 ("逐年相對父條件最小", 5), ("逐年相對父條件最大", 5)):
            if key in ref.index:
                checks.add("逐年規則", key, field, ref.at[key, field], row[field], precision)
    return q_rows, r_rows, years_rows, len(stable_before), len(stable_after)


def measure_pair(block, a, c, outcome, minimum=30):
    """從分層交叉表計算。以有理數辨別真正的零差。"""
    total = block.groupby(["quadrant", "result"], observed=True)["size"].sum()
    def totals(q):
        entries = total.loc[q] if q in total.index.get_level_values(0) else pd.Series(dtype=int)
        return int(entries.sum()), int(entries.get(outcome, 0))

    na, wa = totals(a)
    nc, wc = totals(c)
    pa = Fraction(wa, na) if na else None
    pc = Fraction(wc, nc) if nc else None
    raw = pa - pc if pa is not None and pc is not None else None
    directions = {-1: [0, 0], 0: [0, 0], 1: [0, 0]}
    ea = ec = ewa = ewc = 0
    weighted = Fraction()
    details = []
    for layer, group in block.dropna(subset=STRATA).groupby(STRATA, observed=True):
        cross = group.pivot(index="result", columns="quadrant", values="size").fillna(0)
        if a not in cross or c not in cross:
            continue
        n1, n0 = int(cross[a].sum()), int(cross[c].sum())
        if min(n1, n0) < minimum:
            continue
        w1, w0 = (int(cross.loc[outcome, q]) if outcome in cross.index else 0 for q in (a, c))
        diff = Fraction(w1, n1) - Fraction(w0, n0)
        direction = sign(diff)
        directions[direction][0] += 1
        directions[direction][1] += n1
        ea, ec, ewa, ewc = ea + n1, ec + n0, ewa + w1, ewc + w0
        weighted += diff * n1
        details.append(dict(zip(STRATA, layer), n_a=n1, n_c=n0, wins_a=w1, wins_c=w0,
                            difference=float(diff), direction=direction))
    adjusted = weighted / ea if ea else None
    matched = Fraction(ewa, ea) - Fraction(ewc, ec) if ea else None
    def pct(n, d):
        return 100 * n / d if d else None
    def number(x):
        return None if x is None else float(x)
    metrics = {
        "n_有律師組": na, "n_對照組": nc, "有律師組勝訴件數": wa, "對照組勝訴件數": wc,
        "有律師組比例": number(pa), "對照組比例": number(pc), "原始差距": number(raw),
        "可比較層數": len(details), "合格層有律師組件數": ea, "合格層對照組件數": ec,
        "合格層有律師組勝訴件數": ewa, "合格層對照組勝訴件數": ewc,
        "涵蓋有律師組%": pct(ea, na), "涵蓋對照組%": pct(ec, nc),
        "可比較層內原始差距": number(matched), "調整後差距": number(adjusted),
        "與原始同向的層（加權）%": pct(directions[sign(raw)][1], ea) if raw is not None else None,
        "與調整後同向的層（加權）%": pct(directions[sign(adjusted)][1], ea) if adjusted is not None else None,
    }
    for direction, name in [(-1, "負"), (0, "零"), (1, "正")]:
        n, w = directions[direction]
        metrics.update({name + "差層數": n, name + "差層權重件數": w, name + "差層權重%": pct(w, ea)})
    for row in details:
        row["weight_share"] = row["n_a"] / ea
    return metrics, details


def validate_stage4a(cases, checks):
    blocks = (cases.loc[cases.result.notna()]
              .groupby(["period", *STRATA, "quadrant", "result"], observed=True, dropna=False)
              .size().rename("size").reset_index())
    rows, strata = [], []
    for period in PERIODS:
        block = blocks.loc[blocks.period.eq(period)]
        for a, c, outcome in PAIRS:
            key = dict(期間=period, 比較=f"q{a}−q{c}", 結果="原告全勝" if outcome == "原告勝訴" else "被告全勝")
            metrics, details = measure_pair(block, a, c, outcome)
            rows.append({**key, **metrics})
            strata.extend({**key, **layer} for layer in details)
    baseline = read_csv("stage4A/4A_1_主比較.csv").set_index(["期間", "比較", "結果"])
    for row in rows:
        key = tuple(row[field] for field in ("期間", "比較", "結果"))
        old = baseline.loc[key]
        for field, value in row.items():
            if field in ("期間", "比較", "結果"):
                continue
            kind = ("int" if isinstance(value, int) else 4) if field in old.index else "new"
            checks.add("4A", "｜".join(key), field, old.get(field), value, kind)
    return rows, strata


def test_boundaries():
    assert classify_outcome(None) is None
    assert classify_outcome("勝訴>撤回>勝訴") == "原告勝訴"
    assert classify_outcome("勝訴>敗訴") is None
    assert classify_outcome("撤回") is None
    joint = pd.DataFrame([
        (2017, "00", "A", 4), (2017, "01", "A", 3),
        (2017, "10", "A", 2), (2017, "11", "A", 1),
        (2017, "01", None, 7), (2018, "10", "A", 9),
    ], columns=["end_year", "quadrant", "cause_group", "size"])
    c = table_for_condition(joint, "案由=A")
    assert c.loc[2017].tolist() == [4, 3, 2, 1] and c.loc[2018].tolist() == [0, 0, 9, 0]
    assert table_for_condition(joint, "全部案件").loc[2017, "01"] == 10
    assert not table_for_condition(joint, "案由=B").to_numpy().any()
    assert yearly_evidence(2, 99, 2, 100, True)[0] is None
    assert yearly_evidence(2, 100, 0, 0, True)[0] is None
    assert yearly_evidence(0, 100, 0, 100, False)[0] is None
    assert yearly_evidence(2, 100, 2, 100, False)[:2] == (1, True)
    rows = []
    for cause, a, c, aw, cw in [
        ("threshold", 30, 30, 30, 0), ("weighted", 60, 30, 0, 15),
        ("tie", 30, 60, 10, 20), ("excluded", 29, 30, 29, 0),
        (None, 30, 30, 30, 0),
    ]:
        for q, n, w in (("01", a, aw), ("00", c, cw)):
            for result, size in (("原告勝訴", w), ("原告敗訴", n - w)):
                rows.append((cause, "金額", "程序", q, result, size))
    layers = pd.DataFrame(rows, columns=[*STRATA, "quadrant", "result", "size"])
    get, detail = measure_pair(layers, "01", "00", "原告勝訴")
    assert get["n_有律師組"] == 179 and get["n_對照組"] == 180
    assert len(detail) == 3 and get["合格層有律師組件數"] == 120
    assert get["調整後差距"] == 0 and get["可比較層內原始差距"] == 5 / 120
    assert (get["正差層數"], get["負差層數"], get["零差層數"]) == (1, 1, 1)
    assert get["負差層權重%"] == 50 and get["零差層權重%"] == 25
    assert measure_pair(layers, "11", "00", "原告勝訴")[0]["調整後差距"] is None
    print("人工資料測試通過：四象限、缺失、結果標籤、逐年門檻、30件門檻、分層加權與零差")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test-only", action="store_true")
    args = parser.parse_args()
    test_boundaries()
    if args.self_test_only:
        return
    m_path = REPORT / "data/cases_M.parquet"
    master = REPO / "data_preprocessing/deliverables/cases_master.parquet"
    excluded = REPORT / "data/excluded_cases.csv"
    data_meta, schema = inspect_parquet(m_path, "cases_M")
    metadata = [data_meta]
    master_info = None
    if master.exists():
        master_info, master_schema = inspect_parquet(master, "cases_master", decode=True)
        metadata.append(master_info)
        schema.extend(master_schema)
    frame = pd.read_parquet(m_path)
    for row in schema:
        if row["資料"] == "cases_M":
            column = frame[row["欄位"]]
            row["pandas型態"] = str(column.dtype)
            row["缺失件數"] = int(column.isna().sum())
            row["缺失比例"] = column.isna().mean()
            if pd.api.types.is_object_dtype(column):
                row["空白字串件數"] = int(column.eq("").sum())
    checks = Checks()
    cases, basic = basic_cases(frame, checks)
    q_rows, rules, years, expected_stable, actual_stable = validate_rules(cases, checks)
    stage, strata = validate_stage4a(cases, checks)
    required_master = {"case_key", "first_instance_class", "period", "official_case_group", "special_procedure",
                       "raw_plaintiff_lawyer", "raw_defendant_lawyer", "raw_subject_amount",
                       "raw_outcome1", "raw_outcome2", "raw_outcome3", "raw_outcome4"}
    master_fields = {row["欄位"] for row in schema if row["資料"] == "cases_master"}
    if master_info:
        basic.append(checks.add("上游", "cases_master", "可解碼實際筆數", 1316341, master_info["筆數"]))
        basic.append(checks.add("上游", "cases_master", "母體驗證必要欄位缺少數", 0,
                                len(required_master - master_fields)))
    else:
        basic.append(checks.add("上游", "cases_master", "可解碼實際筆數", 1316341, None, "unverified"))
    basic.append(checks.add("上游", "excluded_cases.csv", "本機檔案存在", None, excluded.exists(),
                            "new", "本階段無須使用排除清單"))
    checks.add("範圍", "母體", "從上游獨立重建 M₀／M 納排", None, None, "unverified")
    checks.add("範圍", "候選規則", "獨立重跑 E2–E4 搜尋篩選", None, None, "unverified")
    checks.add("範圍", "逐年規則", "逐條逐年的父條件件數、比值與比值方向",
               None, None, "unverified", "原版未發布逐規則逐年明細。已重算明細、核對既有逐年摘要及條件年度四格。")

    OUT.mkdir(exist_ok=True)
    for filename, rows in (
        ("basic_data_validation", basic), ("quadrant_validation", q_rows),
        ("rule_validation", rules), ("rule_yearly_validation", years),
        ("stage4A_validation", stage), ("stage4A_strata", strata),
        ("dataset_inventory", metadata), ("dataset_schema", schema),
        ("analysis_differences", checks.rows),
    ):
        write_table(filename, rows)
    counts = Counter(row["判定狀態"] for row in checks.rows)
    failures = [row for row in checks.rows if row["判定狀態"] == "不一致"]
    comparison = read_csv("stage4A/4A_1_主比較.csv").set_index(["期間", "比較", "結果"])
    content = [
        "# 第一階段獨立驗證結果", "",
        f"執行環境為 Python {platform.python_version()}、pandas {pd.__version__}、PyArrow {pa.__version__}。",
        f"執行分支為 {git('branch', '--show-current')}，HEAD 為 {git('rev-parse', 'HEAD')}。",
        f"已發布結果基準為 {BASELINE}。驗證以新版分析表為共同起點。", "",
        f"分析表有 {len(cases):,} 筆、{frame.shape[1]} 欄，重算 Mj 為 {cases.result.notna().sum():,} 筆。",
        f"重算 {len(q_rows) // 2} 個條件、{len(rules)} 條規則。穩健規則預期 {expected_stable} 條，"
        f"重算 {actual_stable} 條；完整識別鍵逐條比較見差異表。", "",
        f"上游主表{'已完整解碼，共 ' + format(master_info['筆數'], ',') + ' 筆' if master_info else '缺少'}。"
        f"排除清單{'存在' if excluded.exists() else '缺少'}。本階段僅檢查上游可用性。",
        "欄位型態及分析表逐欄缺失詳見 dataset_schema.csv。", "",
        "| 比較項目狀態 | 筆數 |", "|---|---:|",
        *[f"| {status} | {counts[status]} |" for status in ("通過", "不一致", "新增診斷", "無法驗證")],
        "", "## 4A 全勝主要對比", "",
        "差距以百分點呈現，原值來自提交的 4A 表。",
        "", "| 期間 | 比較 | 原始差（原／重算） | 合格層原始差（原／重算） | 調整差（原／重算） |",
        "|---|---|---:|---:|---:|",
    ]
    for row in stage:
        old = comparison.loc[(row["期間"], row["比較"], row["結果"])]
        values = [f'{float(old[f])*100:.2f}／{row[f]*100:.2f}'
                  for f in ("原始差距", "可比較層內原始差距", "調整後差距")]
        content.append("| " + " | ".join([row["期間"], row["比較"], *values]) + " |")
    content += ["", "## 差異與限制", ""]
    if failures:
        content.append("所有差異保留於 analysis_differences.csv。")
        for item in failures[:20]:
            content.append(f'- {item["驗證項目"]}／{item["識別鍵"]}／{item["指標"]}，'
                           f'原值 {item["原有數值"]}，重算 {item["獨立計算數值"]}。')
    else:
        content.append("所有有對應基準的檢查一致。原表未提供的項目列為新增診斷。")
    content += ["", "未重建母體納排、重做候選規則搜尋，或進行辛普森反轉搜尋、IPW 等模型。"]
    (OUT / "validation_report.md").write_text("\n".join(content) + "\n", encoding="utf-8")
    print("比較狀態", dict(counts))
    print("穩健集合", expected_stable, actual_stable)
    print(pd.DataFrame(stage)[["期間", "比較", "原始差距", "可比較層內原始差距", "調整後差距"]].to_string(index=False))
    if failures:
        print(pd.DataFrame(failures).head(20).to_string(index=False))


if __name__ == "__main__":
    main()
