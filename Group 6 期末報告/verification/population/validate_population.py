"""從 A/B 完整主表獨立重建新版研究母體。"""
from argparse import ArgumentParser
from collections import Counter
from functools import cache
import hashlib
from pathlib import Path
import platform
import re
import unicodedata

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[1]
ROOT = REPORT.parent
OUT = HERE / "results"
MASTER = ROOT / "data_preprocessing/deliverables/cases_master.parquet"
PUBLISHED = REPORT / "data/cases_M.parquet"
BASELINE = "a00b7ceaf9f68129123d3a4ffa87cb90ad6fa1e8"
PERIODS = ("2017–2022", "2023–2025")
QUADS = dict(zip(("00", "01", "10", "11"), ("雙方皆無", "僅原告有", "僅被告有", "雙方皆有")))
RESULTS = {"勝訴": "原告勝訴", "敗訴": "原告敗訴", "勝敗互見": "勝敗互見"}
ID_PARTS = ["raw_court_name", "raw_case_year", "raw_case_word", "raw_case_no"]
RAW_OUTCOMES = [f"raw_outcome{i}" for i in range(1, 5)]
AMOUNT_LABELS = ["10萬以下", "10萬–50萬", "50萬–150萬", "150萬–500萬", "500萬–1000萬", "1000萬以上"]
PROC = {"民事第一審小額": "小額", "民事一審簡易": "簡易", "民事訴訟": "通常"}
SOURCE_COLUMNS = ID_PARTS + RAW_OUTCOMES + [
    "case_key", "period", "end_date", "end_year", "first_instance_class", "special_procedure",
    "official_case_group", "outcome_seq", "outcome_set", "conflict_kind", "field_count_ok",
    "raw_end_y", "raw_end_m", "raw_end_d", "raw_plaintiff_lawyer", "raw_defendant_lawyer",
    "raw_counterclaim", "raw_counterclaim_outcome", "raw_subject_amount", "raw_cause",
    "cause_group_draft", "base_word", "file_court_code", "remand_round",
]
SPEC = [
    ("M₀ 審級", "獨立驗證規格 §1 要求正面認定可確認一審",
     "01_build_dataset.py 排除非一審與待確認兩類",
     "依上游 first_instance_class 正面白名單；額外列未知類別的步驟，不自行重判 B1"),
    ("M₀ 期間", "規格使用上游 period；研究設計以全案終結日期劃期",
     "01 使用 period，直接取 end_year/end_date",
     "依規格以 period 納排；另外從原始民國日期重建年、日與期間，查其逐案一致性"),
    ("純改分及 Mj", "獨立驗證規格 §§2、5 用去空白的四原始欄",
     "01 使用 B3 正規化的 outcome_set/outcome_seq",
     "依文字使用原始非空標籤決定納排與勝敗；另重建正規化序列並記錄是否改變結果"),
    ("母體品質與實質衝突", "研究母體設計提品質檢查；決策 v1 D1 明定保留上游最新版",
     "01 未額外排除實質衝突",
     "以已建立的 A/B 主表為起點，盤點 field_count_ok；不另增排除規則或證實版本挑選"),
    ("純移送及反訴", "決策 v1 D1、D5：純移送保留 M；反訴保留並標記",
     "01 以 outcome_set 判純移送、已轉型反訴旗標",
     "從原始集合判純移送、原始反訴欄判旗標；純移送自然無實體結果"),
    ("終結方式與序列", "決策 v1 D4 的優先序；獨立規格未定義序列正規化",
     "01 沿用 B3 序列，方式依該序列",
     "終結方式依原始去空白標籤與 v1 優先序；序列獨立套用 B3 文件規則並另外查核"),
    ("金額", "獨立驗證規格 §6 以原始金額轉數值；左開右閉；空白為無金額",
     "01 使用上游 amount_num",
     "空白轉 null；非空且不能解析、非有限或非正值另行診斷，不納入正常級距"),
    ("案由、程序與專業", "決策 v1 D6–D8 與已發布分類表",
     "01 使用 cause_group_draft、official_case_group、base_word",
     "使用已發布分類對照自已建立的上游標籤映射；未驗證原始案由到清大分類、歷史字別判定"),
    ("M₀ 及排除清單基準", "既有 M₀ 只有彙總件數",
     "01 產出 M 外排除名單，但本機缺少",
     "M₀ 比對總量；M 和 Mj 比較完整集合；另列全量首次排除清單與單項命中次數"),
    ("勝敗二元指標", "決策 v1 D3 與 4A：全勝與至少部分勝訴",
     "分析表存 result，未存四個二元旗標",
     "兩側各自從重建原始結果及發布 result 推導，限共同 Mj；其他案件留空"),
    ("更審旗標", "A/B 欄位字典規定 -1 為有更審字尾、未載次數",
     "01 以輪次不等於零判定；首次獨立嘗試以正輪次遺漏未載次數案件",
     "依規格直接辨認原始字別更審字尾；首輪差異另存，沒有改動原表或納排規則"),
    ("金額精度與缺失", "原始金額允許數值型別轉換",
     "分析表以 double 儲存金額",
     "float 嚴格比對，無額外容忍；兩側均為 null 視為一致，空字串與 null 區分"),
]


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def output(name, rows):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def profile(path):
    file = pq.ParquetFile(path)
    nulls = np.zeros(len(file.schema_arrow), dtype=np.int64)
    rows = 0
    for batch in file.iter_batches(batch_size=65536):
        rows += batch.num_rows
        nulls += [col.null_count for col in batch.columns]
    assert rows == file.metadata.num_rows
    columns = [dict(檔案=path.name, 欄位=field.name, Arrow型態=str(field.type),
                    可空=field.nullable, 實際缺失=int(n))
               for field, n in zip(file.schema_arrow, nulls)]
    return dict(檔案=path.relative_to(ROOT).as_posix(), 筆數=rows, 欄位數=len(columns),
                位元組=path.stat().st_size, SHA256=digest(path)), columns


@cache
def normalized(label):
    text = unicodedata.normalize("NFKC", label).translate(str.maketrans({"—": "-", "–": "-", "－": "-"}))
    parts = re.split(r"(\([^()]*\))", text)
    return "".join(part for part in parts if not (
        part.startswith("(") and part.endswith(")") and (part == "(前審)" or "法" in part or "條" in part)
    )).strip()


@cache
def outcomes(a, b, c, d):
    raw = tuple(x.strip() for x in (a, b, c, d) if x.strip())
    clean = tuple(y for y in map(normalized, raw) if y)
    labels = frozenset(raw)
    wins = labels.intersection(RESULTS)
    nwins = frozenset(clean).intersection(RESULTS)
    result = RESULTS[next(iter(wins))] if len(wins) == 1 else None
    if wins:
        mode = "實體判決"
    else:
        order = (({"和解", "調解成立"}, "和解或調解"), ({"撤回"}, "撤回"),
                 ({"裁定駁回"}, "裁定駁回"), ({"移送管轄"}, "移送管轄"))
        mode = next((name for tokens, name in order if labels & tokens), "其他")
    return (len(wins), result, mode, len(wins) == 1 and bool(labels - RESULTS.keys()),
            labels == {"移送管轄"}, labels == {"改分審理庭"}, ">".join(raw), ">".join(clean),
            "+".join(sorted(set(clean))), len(nwins), len(raw) != len(labels),
            len(clean) != len(set(clean)), nwins == wins)


OUT_FIELDS = ["n_substantive_labels", "result", "termination_mode", "result_with_other_labels",
              "is_pure_transfer", "pure_reassignment", "raw_sequence", "outcome_sequence",
              "normalized_set", "normalized_substantive_n", "raw_repeated_label",
              "normalized_repeated_label", "raw_normalized_same_substantive"]


def period_labels(year):
    return pd.Series(pd.NA, index=year.index, dtype="string").mask(
        year.between(2017, 2022).fillna(False), PERIODS[0]).mask(
        year.between(2023, 2025).fillna(False), PERIODS[1])


def roc_date(frame):
    parts = pd.DataFrame({name: pd.to_numeric(frame[f"raw_end_{key}"], errors="coerce")
                          for name, key in (("year", "y"), ("month", "m"), ("day", "d"))})
    parts["year"] += 1911
    return pd.to_datetime(parts, errors="coerce")


def amount_bins(value):
    valid = value.gt(0) & np.isfinite(value)
    return (pd.cut(value.where(valid), [0, 100000, 500000, 1500000, 5000000, 10000000, np.inf],
                   labels=AMOUNT_LABELS, right=True).astype("string")
            .mask(value.isna(), "無金額"))


def flags(value):
    return value.astype("string").str.strip().map({"0": 0, "1": 1}).astype("Int8")


def keys(frame):
    result = frame[ID_PARTS[0]].astype("string")
    for part in ID_PARTS[1:]:
        result = result.str.cat(frame[part].astype("string"), sep="|")
    return result.mask(frame[ID_PARTS].eq("").any(axis=1))


def id_sets(left, right):
    if left.has_duplicates or right.has_duplicates or left.hasnans or right.hasnans:
        raise ValueError("案件鍵重複或缺失，無法執行逐案比較")
    return left.difference(right, sort=False), right.difference(left, sort=False)


def ordered_exclusion(source, parsed):
    cls = source.first_instance_class
    rules = [
        ("M0", "非第一審", cls.eq("非一審")),
        ("M0", "審級待確認", cls.eq("待確認")),
        ("M0", "其他非正式一審碼或缺失", ~cls.isin(["可確認一審", "非一審", "待確認"])),
        ("M0", "終結年不在2017–2025", ~source.period.isin(["main", "extension"])),
        ("M", "除權判決", source.special_procedure.eq("除權判決")),
        ("M", "選舉訴訟", source.special_procedure.eq("選舉訴訟")),
        ("M", "國家賠償", source.official_case_group.eq("國賠－訴訟")),
        ("M", "純改分審理庭", parsed.pure_reassignment),
        ("Mj", "無實體結果（裁定駁回、純移送、撤回、和解等）", parsed.n_substantive_labels.eq(0)),
        ("Mj", "兩種以上實體結果互相矛盾", parsed.n_substantive_labels.ge(2)),
    ]
    active = np.ones(len(source), dtype=bool)
    first = np.full(len(source), -1, dtype=np.int8)
    snapshots, summary = {}, []
    for i, (stage, reason, rule) in enumerate(rules):
        hit = rule.fillna(False).to_numpy(dtype=bool)
        removed = active & hit
        start = int(active.sum())
        first[removed] = i
        active &= ~removed
        summary.append(dict(順序=i + 1, 階段=stage, 理由=reason, 開始件數=start,
                            全主表單項命中=int(hit.sum()), 先前已排除而重疊=int((hit & ~removed).sum()),
                            依序排除=int(removed.sum()), 剩餘件數=int(active.sum())))
        snapshots[stage] = active.copy()
    return snapshots, first, summary


def map_table(path, source_field, dest_field):
    values = read_csv(path)[[source_field, dest_field]].drop_duplicates()
    if values[source_field].duplicated().any():
        raise ValueError(f"對照表有歧義：{path.name}／{source_field}")
    return values.set_index(source_field)[dest_field]



def remand_suffix(word):
    """字尾「更」已足以表示更審，未載次數與非更審須分開。"""
    token = unicodedata.normalize("NFKC", word).strip()
    base, separator, tail = token.rpartition("更")
    if not base or not separator:
        return False
    if tail.startswith("(") and tail.endswith(")"):
        tail = tail[1:-1]
        if not tail:
            return False
    return not tail or tail.isdecimal() or all(c in "一二三四五六七八九十" for c in tail)


def derive(master, parsed, masks, case_ids, dates):
    m = masks["M"]
    x, p = master.loc[m], parsed.loc[m]
    amount = pd.to_numeric(x.raw_subject_amount.str.strip().replace("", pd.NA), errors="coerce")
    plaintiff, defendant = (flags(x[f"raw_{party}_lawyer"]) for party in ("plaintiff", "defendant"))
    quad = defendant.astype("string").str.cat(plaintiff.astype("string"))
    end_date = dates.loc[m]
    cause = map_table(REPORT / "mappings/cause_group_mapping.csv", "cause_draft", "cause_group")
    specialty = map_table(REPORT / "mappings/procedure_mapping.csv", "base_word", "specialty")
    return pd.DataFrame({
        "case_id": case_ids.loc[m], "period": period_labels(end_date.dt.year), "end_year": end_date.dt.year.astype("Int64"),
        "end_date": end_date.dt.date, "court": x.raw_court_name, "court_type": x.file_court_code.str[-2:].map({"DV": "地方法院", "EV": "簡易庭"}),
        "case_word": x.raw_case_word, "procedure": x.official_case_group.map(PROC), "specialty": x.base_word.map(specialty),
        "plaintiff_lawyer": plaintiff, "defendant_lawyer": defendant, "quadrant": quad,
        "quadrant_name": quad.map(QUADS), "cause_raw": x.raw_cause, "cause_group": x.cause_group_draft.map(cause),
        "amount": amount, "amount_bin": amount_bins(amount), "amount_suspect": amount.gt(1e10),
        "outcome_sequence": p.outcome_sequence, "n_substantive_labels": p.n_substantive_labels,
        "termination_mode": p.termination_mode, "in_Mj": masks["Mj"][m], "result": p.result,
        "result_with_other_labels": p.result_with_other_labels, "is_pure_transfer": p.is_pure_transfer,
        "has_counterclaim": flags(x.raw_counterclaim).map({0: False, 1: True}),
        "counterclaim_outcome": x.raw_counterclaim_outcome.replace("", None),
        "is_remand": x.raw_case_word.map(remand_suffix),
        "is_continued_trial": x.base_word.isin(["續", "續小", "續簡", "重續", "勞續"]),
        "is_mediation_arbitration": x.base_word.isin(["調訴", "調簡", "調小", "他調訴", "他調簡", "他調小", "仲訴", "仲簡"]),
        "dup_resolved_latest": x.conflict_kind.eq("substantive"),
    }).set_index("case_id", verify_integrity=True)


def compare_values(new, old):
    return (new.eq(old) | (new.isna() & old.isna())).fillna(False)


def check_columns(new, old, validations, differences, scope, dependencies=None):
    dependencies = dependencies or {}
    # Arrow-backed string and Python object indexes can hold identical IDs.
    assert new.index.astype(object).equals(old.index.astype(object))
    old = old.set_axis(new.index)
    for col in new:
        left, right = new[col], old[col]
        match = compare_values(left, right)
        bad = ~match
        validations.append(dict(範圍=scope, 欄位=col, 已比較=len(left), 相同=int(match.sum()),
                                不一致=int(bad.sum()), 重建缺失=int(left.isna().sum()), 基準缺失=int(right.isna().sum()),
                                重建型態=str(left.dtype), 基準型態=str(right.dtype),
                                依賴=dependencies.get(col, "原始欄位或獨立規格"),
                                狀態="不一致" if bad.any() else "一致"))
        if bad.any():
            def typed(x):
                return "<NULL>" if pd.isna(x) else repr(x)
            differences.append(pd.DataFrame(dict(
                case_id=left.index[bad], 範圍=scope, 欄位=col,
                重建值=left[bad].map(typed).to_numpy(), 基準值=right[bad].map(typed).to_numpy()
            )))


def dependent_notes():
    return {
        "cause_group": "上游清大案由候選標籤＋正式案由整併表",
        "procedure": "上游官方事件類別＋文字規格",
        "specialty": "上游基本字別＋已發布專業對照",
        "court_type": "上游檔名法院碼的後綴",
        "is_remand": "獨立辨認原始更審字尾；以 A/B 字典確認無次數仍是更審",
        "is_continued_trial": "上游基本字別",
        "is_mediation_arbitration": "上游基本字別",
        "dup_resolved_latest": "上游已去重且標記實質衝突；只核對旗標",
        "cause_group_nthu": "只沿用上游清大分類；未從原始案由重新分類",
    }


def comparison(new, old, master, parsed, case_ids, dates):
    ids, details = [], []
    populations = [("M", new.index, old.index),
                   ("Mj", new.index[new.in_Mj], old.index[old.in_Mj])]
    for name, left, right in populations:
        only_new, only_old = id_sets(left, right)
        ids.append(dict(母體=name, 重建件數=len(left), 原有件數=len(right),
                        共有=len(left) - len(only_new), 僅重建=len(only_new), 僅原有=len(only_old),
                        集合一致=not len(only_new) and not len(only_old)))
        details.extend(dict(母體=name, case_id=x, 差異="僅重建") for x in only_new)
        details.extend(dict(母體=name, case_id=x, 差異="僅原有") for x in only_old)
    output("case_id_comparison", ids)
    output("case_id_differences", pd.DataFrame(details, columns=["母體", "case_id", "差異"]))
    common = new.index.intersection(old.index, sort=False)
    a, b = new.loc[common], old.loc[common]
    validations, differences = [], []
    fields = list(new.columns)
    check_columns(a[fields], b[fields], validations, differences, "共同M", dependent_notes())
    def victory(frame):
        p, d, split = (frame.result.eq(label) for label in ("原告勝訴", "原告敗訴", "勝敗互見"))
        return pd.DataFrame({"原告全勝": p, "被告全勝": d, "原告至少部分勝訴": p | split,
                             "被告至少部分勝訴": d | split}, index=frame.index)
    same_mj = a.in_Mj & b.in_Mj
    check_columns(victory(a.loc[same_mj]), victory(b.loc[same_mj]), validations, differences,
                  "共同Mj；基準旗標由已發布result推導")

    def indexed(data):
        return data.set_axis(pd.Index(case_ids, name="case_id"))
    recompute = indexed(pd.DataFrame({
        "case_key": case_ids, "end_date": dates, "end_year": dates.dt.year.astype("Int64"),
        "period": period_labels(dates.dt.year).map({PERIODS[0]: "main", PERIODS[1]: "extension"}).fillna("out_of_scope"),
        "outcome_seq": parsed.outcome_sequence, "outcome_set": parsed.normalized_set,
        "純改分判定": parsed.pure_reassignment, "純移送判定": parsed.is_pure_transfer,
        "實體標籤種數": parsed.n_substantive_labels,
    }))
    upstream = indexed(master[["case_key", "end_date", "end_year", "period", "outcome_seq", "outcome_set"]].assign(
        純改分判定=master.outcome_set.eq("改分審理庭"), 純移送判定=master.outcome_set.eq("移送管轄"),
        實體標籤種數=parsed.normalized_substantive_n,
    ))
    check_columns(recompute, upstream, validations, differences, "上游全主表", {
        "實體標籤種數": "原始逐欄標籤 vs 獨立正規化後逐欄標籤",
        "純改分判定": "原始逐欄集合 vs 上游正規化集合",
        "純移送判定": "原始逐欄集合 vs 上游正規化集合",
    })
    for col in ("first_instance_class", "special_procedure", "official_case_group", "base_word",
                "cause_group_nthu", "上游先前已選定的代表紀錄"):
        validations.append(dict(範圍="上游依賴", 欄位=col, 已比較=0, 狀態="未獨立重建",
                                依賴=dependent_notes().get(col, "沿用 A/B 判定或代表紀錄")))
    output("field_validation", validations)
    schema = ["case_id", "範圍", "欄位", "重建值", "基準值"]
    discrepancy = pd.concat(differences, ignore_index=True) if differences else pd.DataFrame(columns=schema)
    # 附原始關鍵資訊，僅針對真實差異列。
    if len(discrepancy):
        trace = indexed(master[RAW_OUTCOMES + ["raw_subject_amount", "raw_end_y", "raw_end_m", "raw_end_d",
                                               "remand_round", "base_word"]]).join(
            indexed(parsed[["raw_sequence", "outcome_sequence"]])
        )
        discrepancy = discrepancy.join(trace, on="case_id")
    output("field_differences", discrepancy)
    return ids, validations


def totals_and_exclusions(master, new, old, masks, summary):
    reference = read_csv(REPORT / "data/reconciliation.csv").set_index("步驟")
    ledger = []
    for entry in summary:
        step = "排除：" + entry["理由"]
        if step in reference.index:
            ref = reference.loc[step]
            n, remain = int(ref["排除件數"]), int(ref["剩餘件數"])
        else:
            n, remain = 0, None
        ledger.append({**entry, "基準排除件數": n, "排除差": entry["依序排除"] - n,
                       "基準剩餘件數": remain, "剩餘差": None if remain is None else entry["剩餘件數"] - remain})
    output("exclusion_summary", ledger)
    counts = []

    def record(scope, per, label, independent, expected, src):
        counts.append(dict(範圍=scope, 期間=per, 類別=label, 重建=int(independent), 基準=int(expected),
                           差異=int(independent) - int(expected), 基準來源=src))
    record("主表", "兩期及期間外", "全部", len(master), reference.at["主表全部案件", "剩餘件數"], "reconciliation")
    for name in ("M0", "M", "Mj"):
        ref = reference.loc[f"= {name}"]
        record(name, "兩期", "全部", masks[name].sum(), ref["剩餘件數"], "reconciliation")
        for period in PERIODS:
            if ref[period]:
                period_rows = new if name == "M" else new.loc[new.in_Mj]
                record(name, period, "全部", period_rows.period.eq(period).sum(), ref[period], "reconciliation")
    for scope, field in (("M", "quadrant"), ("Mj", "result"), ("M", "amount_bin"), ("M", "cause_group"),
                         ("M", "procedure"), ("M", "specialty"), ("M", "court_type")):
        def group(data):
            selected = data.loc[data.in_Mj] if scope == "Mj" else data
            tally = selected.groupby(["period", field], dropna=False).size()
            return {(str(period) if pd.notna(period) else "<NULL>", str(k) if pd.notna(k) else "<NULL>"): n
                    for (period, k), n in tally.items()}
        left, right = group(new), group(old)
        for per, label in sorted(left.keys() | right.keys()):
            record(scope + " × " + field, per, label, left.get((per, label), 0), right.get((per, label), 0), "cases_M")
    output("population_counts", counts)
    return counts, ledger


def test():
    y = pd.Series([2016, 2017, 2022, 2023, 2025, 2026, pd.NA], dtype="Int64")
    assert period_labels(y).fillna("-").tolist() == ["-", PERIODS[0], PERIODS[0], PERIODS[1], PERIODS[1], "-", "-"]
    assert [remand_suffix(w) for w in ("訴更", "簡更一", "重訴更（二）", "更", "續訴", "訴更()")] == [True, True, True, False, False, False]
    dates = roc_date(pd.DataFrame({"raw_end_y": ["109", "110", ""], "raw_end_m": ["2", "2", "12"],
                                  "raw_end_d": ["29", "29", "31"]}))
    assert dates.notna().tolist() == [True, False, False]
    assert outcomes("改分審理庭", " 改分審理庭 ", "", "")[5]
    assert not outcomes("改分審理庭", "撤回", "", "")[5]
    assert outcomes("移送管轄", "", "", "")[4]
    assert outcomes("勝敗互見", "", "", "")[:4] == (1, "勝敗互見", "實體判決", False)
    assert outcomes("勝訴", "撤回", "勝訴", "")[:4] == (1, "原告勝訴", "實體判決", True)
    assert outcomes("勝訴", "敗訴", "", "")[:4] == (2, None, "實體判決", False)
    assert outcomes("撤回", "調解成立", "裁定駁回", "")[2] == "和解或調解"
    assert outcomes("勝訴（前審）", "", "", "")[0] == 0 and outcomes("勝訴（前審）", "", "", "")[9] == 1
    assert outcomes("", "", "", "")[:3] == (0, None, "其他")
    q = flags(pd.Series(["0", "0", "1", "1", ""])).astype("string").str.cat(
        flags(pd.Series(["0", "1", "0", "1", "0"])).astype("string")
    )
    assert q.fillna("-").tolist() == ["00", "01", "10", "11", "-"]
    amounts = pd.Series([0, 1, 100000, 100001, 500000, 1500000, 5000000, 10000000, 10000001, None])
    assert amount_bins(amounts).fillna("-").tolist() == ["-", AMOUNT_LABELS[0], *AMOUNT_LABELS[:2],
        *AMOUNT_LABELS[1:5], AMOUNT_LABELS[5], "無金額"]
    mock = pd.DataFrame({
        "first_instance_class": ["非一審", "待確認", "可確認一審", "可確認一審", "可確認一審", "可確認一審", None],
        "period": ["out_of_scope", "main", "main", "main", "main", "main", "main"],
        "special_procedure": ["除權判決", "", "選舉訴訟", "", "", "", ""],
        "official_case_group": ["", "", "國賠－訴訟", "", "", "", ""],
    })
    labels = ["勝訴", "", "移送管轄", "改分審理庭", "移送管轄", "勝敗互見", "撤回"]
    parsed = pd.DataFrame([outcomes(v, "", "", "") for v in labels], columns=OUT_FIELDS)
    masks, first, ledger = ordered_exclusion(mock, parsed)
    assert first.tolist() == [0, 1, 5, 7, 8, -1, 2]
    assert [x.sum() for x in masks.values()] == [4, 2, 1]
    assert ledger[6]["全主表單項命中"] == 1 and ledger[6]["依序排除"] == 0
    left, right = id_sets(pd.Index(["甲", "乙"]), pd.Index(["乙", "丙"]))
    assert left.tolist() == ["甲"] and right.tolist() == ["丙"]
    try:
        id_sets(pd.Index(["甲", "甲"]), pd.Index(["甲"]))
    except ValueError:
        pass
    else:
        raise AssertionError("重複 ID 應拒絕")
    assert compare_values(pd.Series(["", None, 0]), pd.Series([None, None, 0.0])).tolist() == [False, True, True]
    print("人工測試通過：期間、審級與優先序、純改分與純移送、混合及衝突標籤、代理、缺失、金額、案件鍵。")


def write_report(inventory, counts, ledger, ids, validations, diagnostics):
    def table(columns, rows):
        return ["", "| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|",
                *["| " + " | ".join(str(x) if x is not None else "—" for x in row) + " |" for row in rows]]
    differences = [r for r in validations if r["狀態"] == "不一致"]
    common_changes = [r for r in differences if r["範圍"].startswith("共同")]
    published_ids_equal = all(r["集合一致"] for r in ids)
    clean = published_ids_equal and not common_changes
    lines = ["# Phase 4 研究母體獨立驗證", "",
             f"Python {platform.python_version()}、pandas {pd.__version__}、PyArrow {pa.__version__}。",
             f"比較基準版本為 {BASELINE}。以已完成 A/B 的一案一列主表為驗證起點。",
             "先依文字規格重建 M₀、M、Mj 並產出排除紀錄，再讀發布版分析表與件數檢查。"
             "審級、特殊程序、官方類別與已選代表紀錄仍依賴上游資料。",
             "", "## 輸入與完整性",
             *table(["檔案", "筆數", "欄數", "SHA-256"],
                    [(r["檔案"], r["筆數"], r["欄位數"], r["SHA256"]) for r in inventory[:2]]),
             "", "兩份 Parquet 已完整解碼。這兩份本機 SHA-256 與 Phase 1 清冊對照，詳見 source_inventory.csv。"
             "GitHub Release 頁面與 API 未能取得正式遠端摘要，因此未聲稱遠端雜湊已驗證。",
             f"原組員 excluded_cases.csv {'存在，但這次不以其決定母體' if (REPORT/'data/excluded_cases.csv').exists() else '本機缺少，無法逐案比對原排除清單'}。",
             "", "## 母體及逐案集合",
             *table(["母體", "期間", "重建", "基準", "差"],
                    [(r["範圍"], r["期間"], r["重建"], r["基準"], r["差異"])
                     for r in counts if "×" not in r["範圍"]]),
             *table(["母體", "共有案件", "僅重建", "僅原有"],
                    [(r["母體"], r["共有"], r["僅重建"], r["僅原有"]) for r in ids]),
             "", "## 排除步驟",
             *table(["理由", "開始", "單項命中", "已先排除", "依序排除", "剩餘", "依序排除差"],
                    [(r["理由"], r["開始件數"], r["全主表單項命中"], r["先前已排除而重疊"],
                      r["依序排除"], r["剩餘件數"], r["排除差"]) for r in ledger]),
             "", "單項命中以全主表為分母，包含已被前序規則排除的紀錄；每個案件只記第一個排除原因。",
             "", "## 欄位對帳及差異",
             f"共有 {sum(r['狀態']=='一致' for r in validations)} 個欄位檢查一致、"
             f"{len(differences)} 個欄位檢查有差異，"
             f"{sum(r['狀態']=='未獨立重建' for r in validations)} 項列為上游依賴。",
             *table(["範圍", "欄位", "不一致列"],
                    [(r["範圍"], r["欄位"], r["不一致"]) for r in differences]),
             "", "差異表逐列保留案件鍵、欄位、型態可辨的原值與重算值及相關原始欄位。"
             "欄位型態允許無損數值型別差異，金額按浮點實值精確比對，空字串與缺失分開。",
             "", "## 特殊案件及口徑診斷",
             *table(["診斷", "件數"], diagnostics.items()),
             "", "首次旗標診斷：以正輪次辨識更審會漏掉未載更審次數的案件。A/B 字典將其記為 -1，"
             "原建表將其視為更審。依原始字尾重新判定後再對照發布旗標，首輪差異仍保留在"
             " remand_omitted_round_diagnostic.csv。此旗標沒有用於 Phase 1–3 的本次已執行主分析。",
             "", "## 影響與限制",
             ("分析表 M、Mj 集合及所有已核對的共同分析欄位一致，未見需由本次母體結果觸發 "
              "Phase 1–3 重建的差異。" if clean else
              "存在分析層級差異。保留兩個版本並先定位差異是否涉及代理、勝敗、分層欄位或案件選擇，"
              "再判斷 Phase 1–3 敏感度。未重新執行或覆蓋既有成果。"),
             "本階段沒有司法院原始 TXT 的獨立解碼、解析、歷史字別重判、案由初次分類或去重驗證。"
             "既有主表中的代表紀錄、分類、品質檢查為前提。"]
    (OUT / "population_validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--self-test-only", action="store_true")
    args = parser.parse_args()
    test()
    if args.self_test_only:
        return
    OUT.mkdir(exist_ok=True)
    inventory, schema = [], []
    prior_hash = read_csv(REPORT / "verification/results/dataset_inventory.csv").set_index("資料")
    for path in (MASTER, PUBLISHED):
        info, cols = profile(path)
        info["Phase1本機雜湊一致"] = info["SHA256"] == prior_hash.at[path.stem, "sha256"]
        info["GitHubRelease遠端雜湊"] = "未取得"
        inventory.append(info)
        schema.extend(cols)
    for rel in ("README.md", "docs/01_研究母體設計.pdf", "data_preprocessing/deliverables/cases_master_columns.csv",
                "data_preprocessing/tools/B1_一審篩選/B1_case_word_rules.py",
                "data_preprocessing/tools/B3_終結情形/B3_outcome_label_rules.py"):
        path = ROOT / rel
        inventory.append(dict(檔案=rel, SHA256=digest(path), 位元組=path.stat().st_size, Git基準=BASELINE))
    for rel in ("README.md", "docs/獨立驗證規格.md", "docs/決策紀錄_v1.pdf", "report/完整報告_初稿.pdf",
                "mappings/cause_group_mapping.csv", "mappings/procedure_mapping.csv", "mappings/outcome_mapping.csv",
                "data/reconciliation.csv", "code/01_build_dataset.py", "code/02_check_dataset.py",
                "verification/results/dataset_inventory.csv", "verification/results/dataset_schema.csv"):
        path = REPORT / rel
        inventory.append(dict(檔案=path.relative_to(ROOT).as_posix(), SHA256=digest(path),
                              位元組=path.stat().st_size, Git基準="Phase 1 本機成果" if rel.startswith("verification/") else BASELINE))
    output("source_inventory", inventory)
    output("source_schema", schema)
    output("specification_differences", pd.DataFrame(SPEC, columns=["項目", "文字規格", "原實作", "獨立處理"]))
    master = pd.read_parquet(MASTER, columns=SOURCE_COLUMNS)
    values = master[RAW_OUTCOMES].fillna("")
    parsed = pd.DataFrame.from_records(map(lambda row: outcomes(*row), values.itertuples(index=False, name=None)),
                                      columns=OUT_FIELDS, index=master.index)
    ids = keys(master)
    id_sets(pd.Index(ids), pd.Index(master.case_key))
    if master[ID_PARTS].isna().any(axis=None):
        raise ValueError("案件鍵的原始組成欄位有缺失")
    dates = roc_date(master)
    masks, first, steps = ordered_exclusion(master, parsed)
    new = derive(master, parsed, masks, ids, dates)
    drops = first >= 0
    excluded = pd.DataFrame({
        "case_id": ids, "階段": pd.Series(first, index=master.index).map({i: r["階段"] for i, r in enumerate(steps)}),
        "排除原因": pd.Series(first, index=master.index).map({i: r["理由"] for i, r in enumerate(steps)}),
        "審級": master.first_instance_class, "period": master.period, "終結年": dates.dt.year.astype("Int64"),
        "特殊程序": master.special_procedure, "官方事件類別": master.official_case_group,
        "原始終結序列": parsed.raw_sequence, "實體標籤種數": parsed.n_substantive_labels,
        "有反訴": flags(master.raw_counterclaim), "純移送": parsed.is_pure_transfer,
    }).loc[drops]
    excluded.to_csv(OUT / "independent_excluded_cases.csv.gz", index=False, encoding="utf-8-sig", compression="gzip")
    assert len(excluded) + int(masks["Mj"].sum()) == len(master)
    diagnostics = {
        "M0 中實質衝突案件（保留上游版本）": int((masks["M0"] & master.conflict_kind.eq("substantive")).sum()),
        "M 中實質衝突案件": int(new.dup_resolved_latest.sum()),
        "M 中純移送": int(new.is_pure_transfer.sum()),
        "Mj 中純移送": int((new.in_Mj & new.is_pure_transfer).sum()),
        "M 中反訴": int(new.has_counterclaim.sum()),
        "Mj 中反訴": int((new.in_Mj & new.has_counterclaim).sum()),
        "Mj 中一種實體結果另伴隨程序標籤": int(new.result_with_other_labels.sum()),
        "M 中無任何原始終結標籤": int(parsed.loc[masks["M"], "raw_sequence"].eq("").sum()),
        "M 中原始金額空白或缺失": int(master.loc[masks["M"], "raw_subject_amount"].str.strip().fillna("").eq("").sum()),
        "M 中金額轉數值失敗且原欄非空": int(new.amount.isna().sum() - master.loc[masks["M"], "raw_subject_amount"].str.strip().fillna("").eq("").sum()),
        "M 中重複寫入同一終結標籤": int(parsed.loc[masks["M"], "raw_repeated_label"].sum()),
        "全表原始／正規化序列字面不同": int(parsed.raw_sequence.ne(parsed.outcome_sequence).sum()),
        "M 中原始／正規化序列字面不同": int(parsed.loc[masks["M"], "raw_sequence"].ne(parsed.loc[masks["M"], "outcome_sequence"]).sum()),
        "全表原始／正規化實體標籤語義不同": int((~parsed.raw_normalized_same_substantive).sum()),
        "M 中原始／正規化實體標籤語義不同": int((~parsed.loc[masks["M"], "raw_normalized_same_substantive"]).sum()),
        "全表從原始終結欄獨立重建後與上游B3序列不同": int(parsed.outcome_sequence.ne(master.outcome_seq).sum()),
        "全表上游欄位數品質旗標未通過": int((~master.field_count_ok.fillna(False)).sum()),
    }
    output("population_diagnostics", [{"診斷": k, "件數": v} for k, v in diagnostics.items()])
    old = pd.read_parquet(PUBLISHED).set_index("case_id", verify_integrity=True)
    # 保留首次以正輪次當旗標的 47 筆差異，與依字典從原始字尾驗證分開。
    with_key = master.set_axis(pd.Index(ids, name="case_id"))
    omitted = with_key.loc[new.index, "remand_round"].eq(-1)
    diagnostic = new.loc[omitted, ["period", "in_Mj", "quadrant", "is_remand"]].copy()
    diagnostic["原始字別"] = with_key.loc[diagnostic.index, "raw_case_word"]
    diagnostic["上游更審輪次"] = with_key.loc[diagnostic.index, "remand_round"]
    diagnostic["初次正輪次算法"] = False
    diagnostic["發布更審旗標"] = old.is_remand.reindex(diagnostic.index)
    output("remand_omitted_round_diagnostic", diagnostic.reset_index())
    diagnostics.update({
        "M 中有更審字尾但未載次數": len(diagnostic),
        "Mj 中有更審字尾但未載次數": int(diagnostic.in_Mj.sum()),
        "原始字尾驗證與發布旗標仍不一致": int((~compare_values(diagnostic.is_remand, diagnostic["發布更審旗標"])).sum()),
    })
    ids_summary, validations = comparison(new, old, master, parsed, ids, dates)
    counts, ledger = totals_and_exclusions(master, new, old, masks, steps)
    write_report(inventory, counts, ledger, ids_summary, validations, diagnostics)
    output("output_sizes", [dict(檔案=p.name, 位元組=p.stat().st_size) for p in sorted(OUT.iterdir())
                            if p.is_file() and p.name != "output_sizes.csv"])
    print("母體", {k: int(m.sum()) for k, m in masks.items()})
    print("逐案集合", ids_summary)
    print("欄位", Counter(v["狀態"] for v in validations))
    print("欄位差異", [(v["範圍"],v["欄位"],v["不一致"]) for v in validations if v["狀態"]=="不一致"])
    print("排除清單", len(excluded), "筆，gzip", (OUT/"independent_excluded_cases.csv.gz").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
