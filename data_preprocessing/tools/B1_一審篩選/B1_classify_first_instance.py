"""B1 一審篩選：判斷每件案件的「案號字別」是不是第一審民事案件。

字別規則寫在 B1_case_word_rules.py，這個檔把規則套到資料上：
  1. 從資料學每個法院代碼的地名前綴（北、板、竹北……）；
  2. 拆開每一個（法院代碼, 原始字別），分成 可確認一審／非一審／待確認；
  3. 用終結情形做雙向檢查。官方字別表有列的字別，以官方為準，檢查結果只寫進依據當註記；
     官方表沒有列的字別，檢查不一致時改列待確認。
     （README 有說明：這個檢查無法證明分類正確，因為系統很可能就是依字別給標籤的。）

由 tools/B_合併輸出/B_build_cases_master.py（add_columns）和 B_write_summaries.py（write_summary）呼叫。
中間檔：data/interim/b1_word_table.parquet（每個法院代碼 × 字別一列）
"""

import pandas as pd

import B1_case_word_rules as cw
import B3_outcome_label_rules as L
from common import INTERIM, PERIODS, save_csv

OC = ["raw_outcome1", "raw_outcome2", "raw_outcome3", "raw_outcome4"]
SHARE_HIGHER_MAX = 0.05  # a 一審 word with more higher-instance labels than this goes to 待確認
SHARE_FIRST_MIN = 0.50   # a 非一審 word with at least this share of first-only labels goes to 待確認
WORD_TABLE = INTERIM / "b1_word_table.parquet"


def add_columns(cases):
    wc = {k: g.raw_case_word.value_counts().to_dict() for k, g in cases.groupby("file_court_code")}
    places = cw.learn_places(wc)
    words = cases.groupby(["file_court_code", "raw_case_word"]).size().reset_index(name="n_cases")
    parsed = pd.DataFrame([cw.parse_word(w, places[c])
                           for c, w in zip(words.file_court_code, words.raw_case_word)])
    words = pd.concat([words, parsed], axis=1)

    # label evidence per (court, word): share of cases having a first-only / higher-only label
    norm = cases[OC].fillna("").apply(lambda s: s.map(L.norm_label))
    cases["has_first_only_label"] = norm.isin(L.FIRST_ONLY).any(axis=1)
    cases["has_higher_only_label"] = norm.isin(L.HIGHER_ONLY).any(axis=1)
    ev = (cases.groupby(["file_court_code", "raw_case_word"])
          [["has_first_only_label", "has_higher_only_label"]].mean().reset_index()
          .rename(columns={"has_first_only_label": "share_first_only",
                           "has_higher_only_label": "share_higher_only"}))
    words = words.merge(ev, on=["file_court_code", "raw_case_word"])

    cls, basis = [], []
    for r in words.itertuples():
        c, b = r.class_by_rule, r.basis
        if r.official_case_group:  # 官方字別表有列：以官方為準，標籤檢查只寫進依據當註記
            if c == "可確認一審" and r.share_higher_only > SHARE_HIGHER_MAX:
                b += f"；註：二審以上類標籤占 {r.share_higher_only:.0%}"
            if c == "非一審" and r.share_first_only >= SHARE_FIRST_MIN:
                b += f"；註：一審專屬標籤占 {r.share_first_only:.0%}"
        elif c == "可確認一審" and r.share_higher_only > SHARE_HIGHER_MAX:
            c, b = "待確認", b + f"；但二審以上類標籤占 {r.share_higher_only:.0%}"
        elif c == "非一審" and r.share_first_only >= SHARE_FIRST_MIN:
            c, b = "待確認", b + f"；但一審專屬標籤占 {r.share_first_only:.0%}"
        cls.append(c)
        basis.append(b)
    words["first_instance_class"] = cls
    words["first_instance_basis"] = basis
    words.to_parquet(WORD_TABLE, index=False)

    keep = ["file_court_code", "raw_case_word", "base_word", "remand_round", "procedure_rule",
            "official_case_group", "case_level", "special_procedure",
            "first_instance_class", "first_instance_basis", "judicial_officer", "place",
            "indigenous", "pre_review"]
    cases = cases.merge(words[keep], on=["file_court_code", "raw_case_word"], how="left")
    cases = cases.rename(columns={"place": "word_place_prefix", "judicial_officer": "word_judicial_officer",
                                  "indigenous": "word_indigenous", "pre_review": "word_pre_review"})
    # record-level check: a 一審 case carrying a higher-instance-only label
    cases["label_level_mismatch"] = ((cases.first_instance_class == "可確認一審")
                                     & cases.has_higher_only_label)
    cases["court_type"] = cases.file_court_code.str[-2:].map({"DV": "地方法院", "EV": "簡易庭"})
    flipped = words[words.first_instance_class != words.class_by_rule]
    print(f"B1: label check changed class for {len(flipped)} words / {int(flipped.n_cases.sum())} cases")
    return cases


def write_summary(cm, ready):
    words = pd.read_parquet(WORD_TABLE).sort_values("n_cases", ascending=False)
    words["status"] = "依官方字別表判斷；特殊程序與待確認字別請小組確認"
    save_csv(words, "review/B1_case_word_mapping.csv")
    scope = cm[cm.period != "out_of_scope"]
    s = (scope.groupby(["first_instance_class", "base_word", "period"]).size()
         .unstack(fill_value=0).reindex(columns=PERIODS, fill_value=0))
    s["total"] = s.sum(axis=1)
    save_csv(s.sort_values("total", ascending=False).reset_index(), "summaries/B1_first_instance_class_summary.csv")
