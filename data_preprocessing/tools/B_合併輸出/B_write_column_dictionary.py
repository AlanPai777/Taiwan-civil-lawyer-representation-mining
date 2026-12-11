"""B 合併輸出：產生主表 cases_master.parquet 的欄位字典。

主表的每一欄都必須在這裡有說明；如果有欄位沒寫說明，或說明裡寫了已經不存在的欄位，
程式會直接失敗，這樣欄位字典就不會悄悄和主表對不上。

輸出：deliverables/cases_master_columns.csv（deliverables/excel/ 有 Excel 版）
執行方式（在 final_project/ 底下）：uv run --with pandas --with pyarrow python tools/B_合併輸出/B_write_column_dictionary.py
"""

import sys
from pathlib import Path

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir()]  # tools/*/

import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from common import DELIV, FIELDS, MASTER  # noqa: E402

# column: (group, source, description, missing handling)
D = {
    # --- keys / trace
    "case_key": ("鍵", "A3", "案件鍵＝法院別|案號年|字別|號（官方欄 2–5）；一案一列", "不會缺"),
    "rep_record_id": ("追溯", "A2/A3", "代表列的紀錄 ID＝<member_path>#L<行號>；最晚上傳、同月取行號大者", "不會缺"),
    "source_archive": ("追溯", "A1", "代表列所在的原始 7z（data/raw/cases/…），可對 raw_manifest.csv 的 SHA-256", "不會缺"),
    "member_path": ("追溯", "A2", "代表列的原始 txt（相對 data/interim/civil_txt/）", "不會缺"),
    "line_no": ("追溯", "A2", "代表列在原始 txt 的實體行號（1 起算）", "不會缺"),
    "package_period": ("追溯", "A1", "來源包期別：民國年（年度包）或民國年月（月包）", "不會缺"),
    "upload_ym": ("追溯", "A2", "代表列的上傳年月（檔名前 5 碼，民國）", "不會缺"),
    "first_upload": ("追溯", "A3", "此案最早出現的上傳年月", "不會缺"),
    "uploads": ("追溯", "A3", "此案所有版本的上傳年月，依時間排序，; 分隔", "不會缺"),
    "file_court_code": ("法院", "A2", "檔名法院代碼（..DV 地院、..EV 簡易庭）", "不會缺"),
    "court_type": ("法院", "B1", "地方法院／簡易庭（由 file_court_code 結尾判斷）", "不會缺"),
    "encoding": ("解析", "A2", "原始檔編碼：big5hkscs（106–112）或 utf-8（113 起）", "不會缺"),
    "line_has_replacement": ("解析", "A2", "代表列含 U+FFFD（Big5 案由 40 byte 截斷留下半字）", "不會缺"),
    "field_count_ok": ("解析", "A2", "0! 行切成 44 個 token 且最後為空", "不會缺"),
    "n_tokens": ("解析", "A2", "0! 行 split('!') 的 token 數（正常 44）", "不會缺"),
    "raw_line": ("原始", "A2", "代表列的整行原文（控制碼 0）", "不會缺"),
    "terminated": ("解析", "A2", "此事件是否由 # 行正常結束（False＝後面直接接另一筆 0! 行）", "不會缺"),
    "n_attachment_rows": ("國賠附屬", "A2", "控制碼 1 行數", "0＝無附屬資料"),
    "attachment_continuation": ("國賠附屬", "A2", "附屬資料有 3! 續行（已去 3! 後接回）", "不會缺"),
    "attachment_repeat_suspect": ("國賠附屬", "A2", "續行第一組與前一行最後一組相同（疑似重複，未刪）", "不會缺"),
    "attachment_raw": ("國賠附屬", "A2", "控制碼 1 原文（多行以換行分隔，續行已接回）", "空字串＝無"),
    # --- A3 dedup
    "jid_court_code": ("裁判書ID", "A3", "裁判書 ID 第 1 段：法院代碼", "不會缺"),
    "jid_date": ("裁判書ID", "A3", "裁判書 ID 第 5 段：裁判日期 YYYYMMDD（西元）", "不會缺"),
    "jid_seq": ("裁判書ID", "A3", "裁判書 ID 第 6 段：序號", "不會缺"),
    "jid_mismatch": ("裁判書ID", "A3", "裁判書 ID 的年／字別／號與欄 3–5 不一致（年份去前導 0 比較）", "不會缺"),
    "jid_court_differs_from_file": ("裁判書ID", "A3", "裁判書 ID 法院代碼與檔名代碼不同", "不會缺"),
    "content_sig": ("去重", "A3", "43 欄＋附屬資料原文的 MD5，用來判斷版本是否相同", "不會缺"),
    "n_versions": ("去重", "A3", "此案在所有上傳檔中出現的紀錄數", "不會缺"),
    "n_distinct_content": ("去重", "A3", "內容不同的版本數", "不會缺"),
    "n_member_files": ("去重", "A3", "出現在幾個不同的原始 txt", "不會缺"),
    "same_file_dup": ("去重", "A3", "同一個 txt 內出現多筆", "不會缺"),
    "dup_status": ("去重", "A3", "unique／exact_dup／conflict", "不會缺"),
    "conflict_fields": ("去重", "A3", "conflict 時不同的欄位（; 分隔）", "空字串＝非 conflict"),
    "amount_format_only": ("去重", "A3", "金額只差數字格式（如 250000 vs 250000.0）", "不會缺"),
    "conflict_kind": ("去重", "A3", "jid_only／format_only／substantive；非 conflict 為空字串", "空字串＝非 conflict"),
    "dup_conflict": ("去重", "A3", "dup_status == conflict", "不會缺"),
    "dup_provisional_rep": ("去重", "B", "conflict 但只差裁判書 ID 或金額格式 → 代表列暫定可用（提案，待小組確認）", "不會缺"),
    # --- B1
    "base_word": ("B1 一審", "B1", "字別去掉 司／地名／原／審 前綴與 更N 字尾後的基本字別", "不會缺"),
    "remand_round": ("B1 一審", "B1", "更審次數（更一＝1）；0＝非更審；-1＝有「更」但無次數", "不會缺"),
    "procedure_rule": ("B1 一審", "B1", "附表 1 規則判定的區段：一審／二審／更審／再審／抗告／第三人撤銷訴訟／待確認:…", "不會缺"),
    "official_case_group": ("B1 一審", "B1", "官方字別表裡這個字別的「案件種類」，例如 民事訴訟、民事二審、民事再審", "空字串＝官方表沒有這個字別"),
    "case_level": ("B1 一審", "B1", "層級：一審／二審／再審／抗告／第三人撤銷訴訟／調解等", "空字串＝無法判斷"),
    "special_procedure": ("B1 一審", "B1", "依官方表是第一審、但性質特殊的程序：除權判決／選舉訴訟", "空字串＝不是特殊程序"),
    "first_instance_class": ("B1 一審", "B1", "可確認一審／非一審／待確認（見 case_word_mapping.csv）", "不會缺"),
    "first_instance_basis": ("B1 一審", "B1", "分類依據文字", "不會缺"),
    "word_judicial_officer": ("B1 一審", "B1", "字別含「司」前綴（司法事務官）", "不會缺"),
    "word_place_prefix": ("B1 一審", "B1", "字別的地名前綴（北、板、竹北…）", "空字串＝無"),
    "word_indigenous": ("B1 一審", "B1", "字別含「原」前綴（原住民族專庭）", "不會缺"),
    "word_pre_review": ("B1 一審", "B1", "字別含「審」前綴", "不會缺"),
    "has_first_only_label": ("B1 一審", "B1", "四欄終結情形中有一審專屬標籤（勝訴、敗訴、勝敗互見、裁定駁回、支付命令撤回聲明異議）", "不會缺"),
    "has_higher_only_label": ("B1 一審", "B1", "四欄終結情形中有二審以上專屬標籤", "不會缺"),
    "label_level_mismatch": ("B1 一審", "B1", "判為一審但有二審以上專屬標籤", "不會缺"),
    # --- B2
    "plaintiff_lawyer": ("B2 律師", "B2", "原告是否有律師（欄 14）：1／0", "<NA>＝空白或非 0/1，不當成 0"),
    "defendant_lawyer": ("B2 律師", "B2", "被告是否有律師（欄 15）：1／0", "<NA>＝空白或非 0/1，不當成 0"),
    "lawyer_code_invalid": ("B2 律師", "B2", "欄 14 或 15 不是 0/1", "不會缺"),
    "lawyer_combo": ("B2 律師", "B2", "雙方無／僅原告／僅被告／雙方有；任一缺 → 缺失", "缺失"),
    # --- B3
    "n_outcome_labels": ("B3 終結", "B3", "四欄終結情形非空數", "不會缺"),
    "outcome_set": ("B3 終結", "B3", "正規化後標籤的集合（排序，+ 連接）", "不會缺"),
    "outcome_seq": ("B3 終結", "B3", "正規化後標籤依欄位順序（> 連接）", "不會缺"),
    "outcome_has_repeat": ("B3 終結", "B3", "同一案四欄中有重複標籤", "不會缺"),
    "outcome_label_unknown": ("B3 終結", "B3", "有標籤正規化後不在附表 1", "不會缺"),
    "transfer_shell": ("B3 終結", "B3", "終結情形只有「移送管轄」（受移送法院可能另有新案號）", "不會缺"),
    "reassigned": ("B3 終結", "B3", "終結情形含「改分審理庭」", "不會缺"),
    "counterclaim": ("B3 終結", "B3", "被告是否反訴（欄 27）：1／0", "<NA>＝空白"),
    # --- B4
    "amount_num": ("B4 金額", "B4", "訴訟標的金額（欄 30）轉數值（新台幣）", "NaN＝空白（多為不以財產價值計算）"),
    "amount_status": ("B4 金額", "B4", "ok／missing／non_numeric／zero／negative", "不會缺"),
    # --- B5
    "cause_norm": ("B5 案由", "B5", "案由（欄 6）NFKC 正規化並去空白", "不會缺"),
    "cause_group_draft": ("B5 案由", "B5", "案由候選分類＝清大裁判書實證研究平台的 27 類（依司法院統計處「地方法院民事第一審終結事件訴訟種類」）；草案，待小組確認", "其他＝不屬於任何一類"),
    "cause_group_source": ("B5 案由", "B5", "cause_group_draft 從哪裡來：清大對照（這個案由在清大平台上就是這一類）／關鍵字補充（清大沒有這個案由，用補充規則分）", "不會缺"),
    "cause_group_own_draft": ("B5 案由", "B5", "我們先前自訂的 18 類草案，只保留作對照", "其他＝沒有規則符合"),
    "cause_maybe_truncated": ("B5 案由", "B5", "案由 Big5 長度 ≥39 byte 或含半字，可能被 40 byte 上限截斷", "不會缺"),
    # --- B6 / period / filter
    "special_fields_nonempty": ("B6", "B6", "國賠或選罷特殊欄位（欄 35–41）任一非空", "不會缺"),
    "end_date": ("期間", "B", "全案終結日期（欄 16–18，民國轉西元）", "NaT＝無效日期"),
    "end_year": ("期間", "B", "終結年（西元）", "<NA>＝無效日期"),
    "period": ("期間", "B", "main（2017–2022）／extension（2023–2025）／out_of_scope", "不會缺"),
    "exclusion_reasons": ("篩選", "B", "排除原因代碼，固定順序以 ; 連接：PARSE_ERROR;DUP_CONFLICT;NOT_FIRST_INSTANCE;PENDING_FIRST_INSTANCE;SPECIAL_PROCEDURE;DATE_INVALID;OUT_OF_PERIOD", "空字串＝無排除原因"),
    "analysis_ready": ("篩選", "B", "沒有任何排除原因（正式分析母體，分類方案確認前為暫定）", "不會缺"),
}


def main():
    cols = pq.read_schema(MASTER)
    names = cols.names
    raw = {c: (n, zh) for n, c, zh in FIELDS}
    rows, missing = [], []
    for i, c in enumerate(names, start=1):
        dtype = str(cols.field(c).type)
        if c in raw:
            n, zh = raw[c]
            rows.append({"order": i, "column": c, "dtype": dtype, "group": "原始欄位", "source": f"官方欄 {n}",
                         "description": f"{zh}（原始字串，未轉型）", "missing": "空字串＝原始為空"})
        elif c in D:
            g, s, desc, miss = D[c]
            rows.append({"order": i, "column": c, "dtype": dtype, "group": g, "source": s,
                         "description": desc, "missing": miss})
        else:
            missing.append(c)
    stale = sorted(set(D) - set(names))
    assert not missing, f"columns without a dictionary entry: {missing}"
    assert not stale, f"dictionary entries for columns that no longer exist: {stale}"
    out = pd.DataFrame(rows)
    out.to_csv(DELIV / "cases_master_columns.csv", index=False, encoding="utf-8")
    (DELIV / "excel").mkdir(parents=True, exist_ok=True)
    out.to_csv(DELIV / "excel" / "cases_master_columns.csv", index=False, encoding="utf-8-sig")
    print(f"{len(out)} columns documented")


if __name__ == "__main__":
    main()
